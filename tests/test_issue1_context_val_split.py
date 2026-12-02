"""Regression tests for Issue #1 context-transfer validation splits and companion fixes."""

from __future__ import annotations

import json
import sys
import tomllib
from pathlib import Path
from types import ModuleType, SimpleNamespace

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
import torch

from models.biolord.context_config import BestValidationStateTracker, assign_biolord_splits
from models.cpa.context_config import assign_cpa_splits
from models.sams_vae_s.train_predict import (
    context_split_masks,
    encoded_arrays,
    verify_positive_perturbation_counts,
)
from models.state.context_config import (
    build_context_toml,
    model_conditions,
    state_steps_per_epoch,
    validation_by_context,
    validation_context_pairs,
)

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS_DIR = ROOT / "configs" / "experiments"


def _synthetic_context_adata(
    split: dict,
    *,
    cells_per_condition: int = 2,
    controls_per_context: int = 4,
) -> ad.AnnData:
    contexts = list(map(str, split["contexts"]))
    conditions = model_conditions(split, capability="point")
    obs_contexts: list[str] = []
    obs_perts: list[str] = []
    for context in contexts:
        obs_contexts.extend([context] * controls_per_context)
        obs_perts.extend(["control"] * controls_per_context)
        for condition in conditions:
            obs_contexts.extend([context] * cells_per_condition)
            obs_perts.extend([condition] * cells_per_condition)
    n_obs = len(obs_perts)
    obs = pd.DataFrame(
        {
            "context": obs_contexts,
            "cell_type": obs_contexts,
            "model_perturbation": obs_perts,
        },
        index=[f"cell-{i}" for i in range(n_obs)],
    )
    return ad.AnnData(
        X=sp.csr_matrix((n_obs, 4), dtype=np.float32),
        obs=obs,
        var=pd.DataFrame(index=["g1", "g2", "g3", "g4"]),
    )


@pytest.mark.parametrize(
    ("manifest_name", "expected_val_per_context"),
    [
        ("replogle-nadig-four-context-50-cell.json", [16, 16, 16]),
        ("sciplex3-nine-drug-context-transfer.json", [2, 2]),
    ],
)
def test_every_evaluated_perturbation_has_positive_training_cells_in_every_fold(
    tmp_path: Path,
    manifest_name: str,
    expected_val_per_context: list[int],
) -> None:
    split = json.loads((EXPERIMENTS_DIR / manifest_name).read_text())
    data = _synthetic_context_adata(split, cells_per_condition=2, controls_per_context=4)
    point_conditions = model_conditions(split, capability="point")
    population_conditions = model_conditions(split, capability="population")
    all_val_conditions = set(map(str, split["validation_conditions"]))
    contexts = sorted(map(str, split["contexts"]))

    for fold_index, fold_spec in enumerate(split["folds"]):
        train_contexts = list(map(str, fold_spec["train_contexts"]))
        by_context = validation_by_context(split, fold_index)
        assert [len(by_context[ctx]) for ctx in train_contexts] == expected_val_per_context
        # Disjoint across train contexts and covering all validation conditions
        union_val: set[str] = set()
        for ctx in train_contexts:
            assert union_val.isdisjoint(by_context[ctx])
            union_val.update(by_context[ctx])
        assert union_val == all_val_conditions
        assert len(validation_context_pairs(split, fold_index)) == len(all_val_conditions)

        # 1. STATE: verify TOML holds out each validation condition in only one train context
        toml_path = build_context_toml(
            split,
            fold_index,
            tmp_path / f"{split['id']}-fold-{fold_index}.toml",
            split["id"],
            tmp_path / "pert_data",
        )
        toml_cfg = tomllib.loads(toml_path.read_text())
        state_train_counts = dict.fromkeys(point_conditions, 0)
        for ctx in train_contexts:
            heldout_val = set(toml_cfg["fewshot"][f"{split['id']}.{ctx}"]["val"])
            assert toml_cfg["fewshot"][f"{split['id']}.{ctx}"]["test"] == []
            for cond in point_conditions:
                if cond not in heldout_val:
                    state_train_counts[cond] += 2
        assert all(state_train_counts[cond] > 0 for cond in point_conditions)
        assert all(state_train_counts[cond] > 0 for cond in population_conditions)

        # 2. CPA: verify every condition has > 0 cells in cpa_split == "train"
        cpa_data = assign_cpa_splits(data, split, fold_index)
        cpa_train = cpa_data.obs.loc[cpa_data.obs["cpa_split"] == "train", "model_perturbation"].value_counts()
        for cond in point_conditions:
            assert int(cpa_train.get(cond, 0)) > 0, f"CPA fold {fold_index} missing train cells for {cond}"

        # 3. bioLORD: verify every condition has > 0 cells in biolord_split == "train"
        biolord_data = assign_biolord_splits(data, split, fold_index)
        biolord_train = biolord_data.obs.loc[
            biolord_data.obs["biolord_split"] == "train", "model_perturbation"
        ].value_counts()
        for cond in point_conditions:
            assert int(biolord_train.get(cond, 0)) > 0, f"bioLORD fold {fold_index} missing train cells for {cond}"

        # 4. SAMS-VAE(S): verify development mask and encoded perturbation counts > 0
        dev_mask, val_mask = context_split_masks(data, split, fold_index)
        _, dev_perts, _ = encoded_arrays(
            data,
            dev_mask,
            conditions=point_conditions,
            contexts=contexts,
            perturbation_key="model_perturbation",
            context_key="context",
        )
        counts = dev_perts.sum(axis=0, dtype=np.float64)
        verify_positive_perturbation_counts(counts, point_conditions)
        assert (counts > 0).all()
        assert int(val_mask.sum()) == len(all_val_conditions) * 2


def test_context_validation_rejects_single_train_context_and_zero_sams_counts() -> None:
    degenerate_split = {
        "contexts": ["ctx-a", "ctx-b"],
        "perturbations": ["G1", "G2"],
        "validation_conditions": ["G1"],
        "folds": [{"test_context": "ctx-b", "train_contexts": ["ctx-a"]}],
    }
    with pytest.raises(ValueError, match="at least two training contexts"):
        validation_by_context(degenerate_split, 0)

    with pytest.raises(ValueError, match="zero training cells for conditions: \\['cond-b'\\]"):
        verify_positive_perturbation_counts(np.array([5.0, 0.0]), ["cond-a", "cond-b"])


def test_biolord_tracker_and_adapter_restore_best_validation_checkpoint(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # Direct unit test of BestValidationStateTracker in both max and min modes
    module = torch.nn.Linear(3, 2, bias=False)
    tracker = BestValidationStateTracker(monitor="val_biolord_metric", mode="max")
    with torch.no_grad():
        module.weight.fill_(1.0)
    assert tracker.update_from_metrics({"val_biolord_metric": torch.tensor(0.4)}, module, epoch=0)
    with torch.no_grad():
        module.weight.fill_(2.5)
    assert tracker.update_from_metrics({"val_biolord_metric": torch.tensor(0.85)}, module, epoch=10)
    with torch.no_grad():
        module.weight.fill_(-9.0)  # Overfitted terminal weights 200 epochs past optimum
    assert not tracker.update_from_metrics({"val_biolord_metric": torch.tensor(0.55)}, module, epoch=210)
    assert not tracker.update_from_metrics({"val_biolord_metric": float("nan")}, module, epoch=220)

    restored_epoch, restored_score = tracker.restore(module)
    assert restored_epoch == 10
    assert restored_score == pytest.approx(0.85)
    assert torch.allclose(module.weight, torch.full_like(module.weight, 2.5))

    min_tracker = BestValidationStateTracker(monitor="validation_loss", mode="min")
    with torch.no_grad():
        module.weight.fill_(4.0)
    assert min_tracker.update_from_metrics({"validation_loss": 1.2}, module, epoch=1)
    with torch.no_grad():
        module.weight.fill_(7.0)
    assert min_tracker.update_from_metrics({"validation_loss": 0.7}, module, epoch=2)
    with torch.no_grad():
        module.weight.fill_(99.0)
    assert not min_tracker.update_from_metrics({"validation_loss": 1.5}, module, epoch=3)
    min_epoch, min_score = min_tracker.restore(module)
    assert (min_epoch, min_score) == (2, pytest.approx(0.7))
    assert torch.allclose(module.weight, torch.full_like(module.weight, 7.0))

    # End-to-end adapter wiring check in models/biolord/train_predict.py
    import models.biolord.train_predict as biolord_adapter

    split = {
        "id": "toy-context",
        "contexts": ["ctx-a", "ctx-b", "ctx-c"],
        "perturbations": ["G1", "G2"],
        "validation_conditions": ["G1", "G2"],
        "folds": [{"id": "holdout-c", "test_context": "ctx-c", "train_contexts": ["ctx-a", "ctx-b"]}],
    }
    data_dir = tmp_path / "data" / "toy-context"
    data_dir.mkdir(parents=True)
    adata = _synthetic_context_adata(split, cells_per_condition=50, controls_per_context=60)
    raw_path = data_dir / "raw.h5ad"
    adata.write_h5ad(raw_path)
    manifest_path = data_dir / "raw.manifest.json"
    manifest_path.write_text(json.dumps({"output": {"sha256": "0" * 64}}) + "\n")
    split_path = tmp_path / "split.json"
    split_path.write_text(json.dumps(split) + "\n")

    captured: dict[str, object] = {}

    class FakeCallback:
        pass

    class FakeSaveCheckpoint:
        def __init__(self, **kwargs) -> None:
            self.kwargs = kwargs

    class FakeBiolord:
        @classmethod
        def setup_anndata(cls, adata: ad.AnnData, **kwargs) -> None:
            captured["setup_kwargs"] = kwargs

        def __init__(self, adata: ad.AnnData, **kwargs) -> None:
            self.adata = adata
            self.module = torch.nn.Linear(4, 4, bias=False)

        def train(self, **kwargs) -> None:
            captured["train_kwargs"] = kwargs
            callbacks = kwargs["callbacks"]
            save_ckpts = [cb for cb in callbacks if isinstance(cb, FakeSaveCheckpoint)]
            assert len(save_ckpts) == 1
            captured["save_checkpoint_kwargs"] = save_ckpts[0].kwargs
            val_cbs = [cb for cb in callbacks if hasattr(cb, "on_validation_end")]
            assert len(val_cbs) == 1
            pl_module = SimpleNamespace(module=self.module)
            # Epoch 10: best val_biolord_metric -> weight = 3.25
            with torch.no_grad():
                self.module.weight.fill_(3.25)
            val_cbs[0].on_validation_end(
                SimpleNamespace(sanity_checking=False, current_epoch=10, callback_metrics={"val_biolord_metric": 0.91}),
                pl_module,
            )
            # Epoch 210: terminal overfitted epoch -> weight = -42.0
            with torch.no_grad():
                self.module.weight.fill_(-42.0)
            val_cbs[0].on_validation_end(
                SimpleNamespace(
                    sanity_checking=False,
                    current_epoch=210,
                    callback_metrics={"val_biolord_metric": 0.40},
                ),
                pl_module,
            )

        def save(self, checkpoint_dir: Path, overwrite: bool = False) -> None:
            captured["weight_at_save"] = float(self.module.weight[0, 0].item())
            checkpoint_dir.mkdir(parents=True, exist_ok=True)
            torch.save(self.module.state_dict(), checkpoint_dir / "model.pt")
            pd.DataFrame({"epoch": [10, 210], "mode": ["valid", "valid"], "biolord_metric": [0.91, 0.40]}).to_csv(
                checkpoint_dir / "history.csv",
                index=False,
            )

        def compute_prediction_adata(
            self,
            adata: ad.AnnData,
            controls: ad.AnnData,
            target_attributes: list[str],
            add_attributes: list[str],
        ) -> ad.AnnData:
            captured["weight_at_predict"] = float(self.module.weight[0, 0].item())
            parts = []
            for cond in ["control", "G1", "G2"]:
                obs = pd.DataFrame(
                    {"model_perturbation": [cond] * controls.n_obs},
                    index=[f"{cond}-{i}" for i in range(controls.n_obs)],
                )
                parts.append(
                    ad.AnnData(
                        X=np.full((controls.n_obs, adata.n_vars), captured["weight_at_predict"], dtype=np.float32),
                        obs=obs,
                        var=adata.var.copy(),
                    )
                )
            return ad.concat(parts)

    fake_biolord_mod = ModuleType("biolord")
    fake_biolord_mod.Biolord = FakeBiolord  # type: ignore[attr-defined]
    fake_lightning = ModuleType("lightning")
    fake_lp = ModuleType("lightning.pytorch")
    fake_lpc = ModuleType("lightning.pytorch.callbacks")
    fake_lpc.Callback = FakeCallback  # type: ignore[attr-defined]
    fake_scvi = ModuleType("scvi")
    fake_scvi_train = ModuleType("scvi.train")
    fake_scvi_train.SaveCheckpoint = FakeSaveCheckpoint  # type: ignore[attr-defined]

    for mod_name, mod_obj in {
        "biolord": fake_biolord_mod,
        "lightning": fake_lightning,
        "lightning.pytorch": fake_lp,
        "lightning.pytorch.callbacks": fake_lpc,
        "scvi": fake_scvi,
        "scvi.train": fake_scvi_train,
    }.items():
        monkeypatch.setitem(sys.modules, mod_name, mod_obj)

    run_dir = tmp_path / "runs" / "toy-context" / "biolord" / "holdout-c" / "seed-42"
    for child in ["checkpoints", "logs", "predictions"]:
        (run_dir / child).mkdir(parents=True, exist_ok=True)

    def fake_begin_run(*args, **kwargs):
        captured["configuration"] = kwargs["configuration"]
        return SimpleNamespace(directory=run_dir, resolved_sha256="a" * 64, skipped=False)

    monkeypatch.setattr(biolord_adapter, "DATA_ROOT", tmp_path / "data")
    monkeypatch.setattr(biolord_adapter, "begin_run", fake_begin_run)
    monkeypatch.setattr(
        biolord_adapter,
        "build_prediction_manifest",
        lambda **kwargs: {"artifact": {"sha256": "b" * 64}},
    )
    monkeypatch.setattr(biolord_adapter, "complete_run", lambda *args, **kwargs: run_dir / "completion.json")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train_predict.py",
            "--dataset",
            "toy-context",
            "--split-manifest",
            str(split_path),
            "--fold",
            "0",
            "--runs-root",
            str(tmp_path / "runs"),
        ],
    )
    biolord_adapter.main()

    assert captured["configuration"]["enable_checkpointing"] is True  # type: ignore[index]
    assert captured["save_checkpoint_kwargs"]["monitor"] == "val_biolord_metric"  # type: ignore[index]
    assert captured["save_checkpoint_kwargs"]["mode"] == "max"  # type: ignore[index]
    assert captured["weight_at_save"] == pytest.approx(3.25)
    assert captured["weight_at_predict"] == pytest.approx(3.25)
    best_meta = json.loads((run_dir / "checkpoints" / "model" / "best_checkpoint.json").read_text())
    assert best_meta["best_epoch"] == 10
    assert best_meta["best_score"] == pytest.approx(0.91)


def test_state_val_freq_scales_from_sciplex3_to_large_gwps_and_respects_override(tmp_path: Path) -> None:
    # 1. Small dataset: sci-Plex3 chemical context transfer (~80 cells/treated condition, ~4000 controls/context)
    chemical = json.loads((EXPERIMENTS_DIR / "sciplex3-nine-drug-context-transfer.json").read_text())
    chem_adata = _synthetic_context_adata(chemical, cells_per_condition=80, controls_per_context=4000)
    chem_toml_path = build_context_toml(
        chemical,
        0,
        tmp_path / "sciplex.toml",
        chemical["id"],
        tmp_path / "pert_data",
    )
    chem_steps = state_steps_per_epoch(
        chem_adata.obs,
        tomllib.loads(chem_toml_path.read_text()),
        chemical["id"],
        perturbation_key="model_perturbation",
        cell_set_len=64,
        batch_size=64,
    )
    # 3 contexts * ceil(4000/64)=63 control sentences (189) + (2*36 - 4)=68 train groups * 2 sentences (136)
    # = 325 sentences -> ceil(325 / 64) = 6 steps/epoch (far below the old hardcoded 272!)
    assert chem_steps == 6
    assert 4 <= chem_steps <= 10

    # 2. Medium dataset: Replogle-Nadig 4-context genetic transfer (80 cells/gene, 8192 controls/context)
    genetic = json.loads((EXPERIMENTS_DIR / "replogle-nadig-four-context-50-cell.json").read_text())
    gen_adata = _synthetic_context_adata(genetic, cells_per_condition=80, controls_per_context=8192)
    gen_toml_path = build_context_toml(
        genetic,
        0,
        tmp_path / "genetic.toml",
        genetic["id"],
        tmp_path / "pert_data",
    )
    gen_steps = state_steps_per_epoch(
        gen_adata.obs,
        tomllib.loads(gen_toml_path.read_text()),
        genetic["id"],
        perturbation_key="model_perturbation",
        cell_set_len=64,
        batch_size=64,
    )
    # 4 * 128 = 512 control sentences + (3*480 - 48)=1392 * 2 = 2784 sentences -> ceil(3296 / 64) = 52
    assert gen_steps == 52

    # 3. Large dataset: K562 GWPS-scale unseen-perturbation fold with 17,408 training sentences -> 272 steps/epoch
    n_train_perts = 8640  # each with 80 cells -> 2 sentences = 17,280 sentences
    n_controls = 8192  # 8192 / 64 = 128 sentences -> total 17,408 sentences -> 17,408 / 64 = 272
    gwps_perts = ["control"] * n_controls + [f"G{i}" for i in range(n_train_perts) for _ in range(80)]
    gwps_perts.extend(["VAL_GENE"] * 80 + ["TEST_GENE"] * 80)
    gwps_obs = pd.DataFrame(
        {
            "cell_type": ["K562"] * len(gwps_perts),
            "perturbation": gwps_perts,
        }
    )
    gwps_toml = {
        "fewshot": {
            "gwps.K562": {
                "val": ["VAL_GENE"],
                "test": ["TEST_GENE"],
            }
        }
    }
    gwps_steps = state_steps_per_epoch(
        gwps_obs,
        gwps_toml,
        "gwps",
        perturbation_key="perturbation",
        cell_set_len=64,
        batch_size=64,
    )
    assert gwps_steps == 272

    # 4. Adapter CLI test: default omits --val-freq (uses dynamic 6), explicit --val-freq=123 overrides
    import models.state.train_predict as state_adapter

    data_dir = tmp_path / "state_data" / chemical["id"]
    data_dir.mkdir(parents=True)
    chem_adata.write_h5ad(data_dir / "raw.h5ad")
    (data_dir / "raw.manifest.json").write_text(json.dumps({"output": {"sha256": "0" * 64}}) + "\n")
    pert_dir = tmp_path / "pert_data_root" / chemical["id"]
    pert_fold_dir = pert_dir / "holdout-a549"
    pert_fold_dir.mkdir(parents=True)
    for ctx in chemical["contexts"]:
        (pert_fold_dir / f"{ctx}.h5ad").write_text("placeholder")

    recorded_configs: list[dict] = []

    def fake_begin_run(*args, **kwargs):
        recorded_configs.append(kwargs["configuration"])
        return SimpleNamespace(directory=tmp_path / "run", resolved_sha256="0" * 64, skipped=True)

    monkeypatch_mod = pytest.MonkeyPatch()
    try:
        monkeypatch_mod.setattr(state_adapter, "DATA_DIR", tmp_path / "state_data")
        monkeypatch_mod.setattr(state_adapter, "PERT_DATA_DIR", pert_dir.parent)
        monkeypatch_mod.setattr(state_adapter, "begin_run", fake_begin_run)
        base_argv = [
            "train_predict.py",
            "--dataset",
            chemical["id"],
            "--split-manifest",
            str(EXPERIMENTS_DIR / "sciplex3-nine-drug-context-transfer.json"),
            "--fold",
            "0",
            "--perturbation-key",
            "model_perturbation",
        ]
        monkeypatch_mod.setattr(sys, "argv", base_argv)
        state_adapter.main()
        monkeypatch_mod.setattr(sys, "argv", [*base_argv, "--val-freq", "123"])
        state_adapter.main()
    finally:
        monkeypatch_mod.undo()

    assert recorded_configs[0]["val_freq"] == 6
    assert recorded_configs[1]["val_freq"] == 123

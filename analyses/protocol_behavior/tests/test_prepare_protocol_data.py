from __future__ import annotations

import json
from pathlib import Path

from workflows.prepare_protocol_data import build_steps, main


def test_protocol_data_plan_covers_six_sources_and_three_views(tmp_path):
    config = {
        "schema_version": 1,
        "id": "test",
        "canonical_datasets": ["a", "b", "c", "d", "e", "f"],
        "views": [
            {
                "id": "gwps",
                "builder": "gwps",
                "inputs": ["a"],
                "config": "configs/gwps.json",
                "output": "models/data/gwps/raw.h5ad",
                "perturbation_key": "target_gene",
                "control_key": "control_class",
                "control_value": "non-targeting",
                "split_id": "gwps-five-fold",
            },
            {
                "id": "genetic",
                "builder": "context",
                "inputs": ["b", "c", "d", "e"],
                "config": "configs/genetic.json",
                "output": "models/data/genetic/raw.h5ad",
                "counts_output": "models/data/genetic/counts.h5ad",
            },
            {
                "id": "chemical",
                "builder": "context",
                "inputs": ["f"],
                "config": "configs/chemical.json",
                "output": "models/data/chemical/raw.h5ad",
                "counts_output": "models/data/chemical/counts.h5ad",
            },
        ],
    }

    steps = build_steps(config, repository_root=tmp_path, data_root=tmp_path / "data")

    assert sum(step.kind == "canonical" for step in steps) == 6
    assert sum(step.kind == "view" for step in steps) == 3
    assert steps[-1].id == "chemical"


def test_prepare_protocol_data_plan_mode_does_not_execute(tmp_path, capsys):
    config = tmp_path / "data-plan.json"
    config.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "id": "empty",
                "canonical_datasets": [],
                "views": [],
            }
        )
    )

    assert main(["--config", str(config), "--plan"]) == 0
    assert "empty" in capsys.readouterr().out


def test_current_protocol_data_config_uses_the_essential_screen():
    config = json.loads(Path("configs/protocol_behavior/data-v2.json").read_text())

    steps = build_steps(config)
    essential = next(
        step for step in steps if step.id == "replogle-weissman-2022-k562-essential" and step.kind == "view"
    )

    assert len(config["canonical_datasets"]) == 5
    assert len(config["views"]) == 3
    assert essential.kind == "view"
    assert len(essential.commands) == 2
    assert "models.data.prepare_data" in essential.commands[0]
    assert "replogle-weissman-2022-k562-essential" in essential.commands[0]
    assert "models.data.prepare_split" in essential.commands[1]
    assert any(path.name == "split_manifest.json" for path in essential.outputs)


def test_prepared_view_outputs_cover_every_production_v2_data_manifest():
    data_config = json.loads(Path("configs/protocol_behavior/data-v2.json").read_text())
    prod_manifest = json.loads(Path("configs/protocol_behavior/production-v2.json").read_text())

    steps = build_steps(data_config)
    produced = {output.resolve() for step in steps if step.kind == "view" for output in step.outputs}
    required = {(Path.cwd() / spec["data_manifest"]).resolve() for spec in prod_manifest["datasets"]}

    assert required <= produced

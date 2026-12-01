"""Regression tests ensuring sams-vae-s.toml accurately mirrors PUBLISHED_CONFIGURATION (A6.3)."""

from __future__ import annotations

import tomllib
from pathlib import Path

import pytest

from models.sams_vae_s.train_predict import PUBLISHED_CONFIGURATION

ROOT = Path(__file__).resolve().parents[1]


def test_sams_vae_s_toml_declares_complete_published_hpo_configuration_and_ablation_flags() -> None:
    config = tomllib.loads((ROOT / "configs" / "models" / "sams-vae-s.toml").read_text())
    assert config["id"] == "sams-vae-s"
    assert config["title"] == "SAMS-VAE(S)"

    implementation = config["implementation"]
    assert "disable_sparsity = true" in implementation["variant"]
    assert "disable_e_dist = true" in implementation["variant"]
    assert "Bereket & Karaletsos" in implementation["canonical_paper_difference"]
    assert "Optuna" in implementation["reference"]

    training = config["training"]
    assert training["disable_sparsity"] is True
    assert training["disable_e_dist"] is True
    assert training["upstream_hpo_tuned"] is True
    assert training["upstream_hpo_dataset"] == "SrivatsanTrapnell2020_sciplex3"
    assert "Optuna" in training["upstream_hpo_method"]
    assert "Optuna" in training["hyperparameter_policy"]
    assert "sci-Plex3" in training["hyperparameter_policy"]

    # Every key in PUBLISHED_CONFIGURATION must appear verbatim in sams-vae-s.toml's [training] block.
    for key, expected in PUBLISHED_CONFIGURATION.items():
        assert key in training, f"configs/models/sams-vae-s.toml [training] is missing {key!r}"
        actual = training[key]
        if isinstance(expected, float):
            assert actual == pytest.approx(expected, rel=1e-12)
        else:
            assert actual == expected

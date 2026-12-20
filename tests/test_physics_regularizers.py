"""Tests P12 — décision documentée : aucun régulariseur physique non approuvé."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from coenergy.training.physics_regularizers import (
    APPROVED_EXTRA_CONSTRAINTS,
    EXISTING_CONTRACT_CONSTRAINTS,
    PhysicsRegularizerError,
    available_physics_regularizers,
    get_physics_regularizer,
)


def test_protocol_declares_disabled_and_no_extra_constraint():
    root = Path(__file__).resolve().parents[1]
    config = yaml.safe_load((root / "configs/protocols/physics_informed_v001.yaml").read_text(encoding="utf-8"))
    assert config["enabled"] is False
    assert config["approved_extra_constraints"] == []
    assert config["test_batches_used"] is False
    assert any("HLC" in item for item in config["existing_contract_constraints"])
    assert (root / config["decision_document"]).is_file()
    assert APPROVED_EXTRA_CONSTRAINTS == ()
    assert available_physics_regularizers() == ()
    assert "HLC = HLC_mit + HLC_ext" in EXISTING_CONTRACT_CONSTRAINTS


def test_any_regularizer_request_is_refused_explicitly():
    with pytest.raises(PhysicsRegularizerError, match="Aucune contrainte"):
        get_physics_regularizer("energy_balance")
    with pytest.raises(PhysicsRegularizerError):
        get_physics_regularizer("arbitrary_penalty")


def test_existing_contract_invariants_remain_preserved():
    import torch

    from coenergy.models.gru import ThermalGRU

    model = ThermalGRU(hb_means=(1.0, 1.0), cdt_means=(1.0, 1.0, 1.0))
    outputs = model(torch.randn(2, 240, 2))
    assert bool((outputs["HLC"] > 0).all())
    assert bool((outputs["Hb"] > 0).all())
    assert bool((outputs["CDT"] > 0).all())
    assert torch.allclose(outputs["HLC"], outputs["Hb"].sum(dim=1, keepdim=True), atol=1e-3)

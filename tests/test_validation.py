"""Tests de validation d'un batch."""

from dataclasses import replace

import pytest
import torch

from coenergy.data.validation import (
    BatchValidationError,
    collect_validation_issues,
    validate_batch,
    validate_batch_report,
)


def test_validate_batch_1(batch_1):
    assert validate_batch(batch_1, "batch_1") is True


def test_rapport_batch_1(batch_1):
    report = validate_batch_report(batch_1, "batch_1")
    assert report.n_simulations == 50_000
    assert report.n_timesteps == 240
    assert report.constraint_max_abs_error < 1e-3
    assert report.nan_count == 0
    assert report.inf_count == 0
    assert report.hlc_min > 0
    assert report.hb_min > 0
    assert report.cdt_min > 0


def test_ordre_hb_invalide_leve_une_erreur(synthetic_batch):
    bad = replace(synthetic_batch, Hb_labels=["HLC_ext", "HLC_mit"])
    with pytest.raises(BatchValidationError, match="Hb_labels"):
        validate_batch(bad, "bad_order", expected_n=4, expected_t=5)


def test_contrainte_physique_violee(synthetic_batch):
    bad = replace(synthetic_batch, HLC=synthetic_batch.HLC + 1.0)
    with pytest.raises(BatchValidationError, match="contrainte"):
        validate_batch(bad, "bad_constraint", expected_n=4, expected_t=5)


def test_nan_detecte(synthetic_batch):
    HLC = synthetic_batch.HLC.clone()
    HLC[0] = torch.nan
    bad = replace(synthetic_batch, HLC=HLC)
    issues = collect_validation_issues(bad, "bad_nan", expected_n=4, expected_t=5)
    assert any("NaN" in issue for issue in issues)


def test_dimension_invalide_detectee(synthetic_batch):
    bad = replace(synthetic_batch, CDT=torch.zeros((4, 2), dtype=torch.float32))
    issues = collect_validation_issues(bad, "bad_shape", expected_n=4, expected_t=5)
    assert any("CDT" in issue for issue in issues)

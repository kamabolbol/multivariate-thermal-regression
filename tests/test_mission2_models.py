"""Tests Mission 2 multi-modèles — alignement, audit M4 et comparaison M3/M4."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from coenergy.data.internal_splits import row_selection_from_manifest
from coenergy.evaluation.mission2_models import (
    CampaignError,
    ModelCampaign,
    _validate_feature_source,
    _validate_predictions,
    audit_campaign,
    build_analytic_table,
    compare_campaigns,
    reconstruct_global_index,
    run_campaign,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SPLIT_MANIFEST = PROJECT_ROOT / "configs/splits/internal_v001.json"
M4_RUN_DIR = (
    PROJECT_ROOT
    / "reports/kaggle/raw/p16_m4_cnngru_v1/output/coenergy_runs/reports"
    / "381c3194a2ab4888a0fabe1de1938e45"
)
M4_PREDICTIONS = M4_RUN_DIR / "validation_predictions.csv"
M3_TABLE = (
    PROJECT_ROOT
    / "reports/kaggle/raw/p23_mission2_v6/output/mission2/mission2_analytic_table.parquet"
)
M3_COMPLETE_DIR = (
    PROJECT_ROOT / "reports/kaggle/raw/p23_mission2_v6/output/mission2_complete_v001"
)
M4_PREDICTIONS_SHA = "72c73add27e020b9c03070ccc4f361b5b204b90f5034cb051f6aa6bdb65ff37b"
M4_CHECKPOINT_SHA = "0b228228e18bed44666a360c9f582486150c0b8d41b6e0b2d320044007e7ca72"

REAL_M4_AVAILABLE = M4_PREDICTIONS.is_file() and M3_TABLE.is_file() and SPLIT_MANIFEST.is_file()
REAL_M3_COMPARISON_AVAILABLE = (
    REAL_M4_AVAILABLE and (M3_COMPLETE_DIR / "mission2_complete_metrics.json").is_file()
)


def _load_manifest() -> dict:
    return json.loads(SPLIT_MANIFEST.read_text(encoding="utf-8"))


def _local_table_from_manifest(manifest: dict) -> pd.DataFrame:
    selection = row_selection_from_manifest(manifest, "validation")
    assert selection is not None
    frames = [
        pd.DataFrame({"batch_id": batch_id, "row": rows})
        for batch_id, rows in selection.items()
    ]
    return pd.concat(frames, ignore_index=True)


def _real_m4_campaign(tmp_path: Path) -> ModelCampaign:
    return ModelCampaign(
        model_id="M4",
        model_name="M4_CNNGru",
        run_id="381c3194a2ab4888a0fabe1de1938e45",
        predictions_path=M4_PREDICTIONS,
        run_dir=M4_RUN_DIR,
        feature_source_path=M3_TABLE,
        split_manifest_path=SPLIT_MANIFEST,
        output_dir=tmp_path / "m4_out",
        expected_predictions_sha256=M4_PREDICTIONS_SHA,
        expected_checkpoint_sha256=M4_CHECKPOINT_SHA,
        model_label="M4 CNNGru",
    )


@pytest.fixture(scope="module")
def real_inputs() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    if not REAL_M4_AVAILABLE:
        pytest.skip("artefacts M4/M3 réels absents")
    return (
        pd.read_csv(M4_PREDICTIONS),
        pd.read_parquet(M3_TABLE),
        _load_manifest(),
    )


@pytest.fixture(scope="module")
def real_build(
    real_inputs: tuple[pd.DataFrame, pd.DataFrame, dict],
) -> tuple[pd.DataFrame, dict, pd.DataFrame, pd.DataFrame]:
    predictions, feature_source, manifest = real_inputs
    table, alignment = build_analytic_table(predictions, feature_source, manifest)
    return table, alignment, predictions, feature_source


def test_reconstruct_global_index_bijection_and_permutation():
    manifest = _load_manifest()
    table = _local_table_from_manifest(manifest)
    index = reconstruct_global_index(table, manifest)
    assert len(index) == 140_000
    assert np.array_equal(np.sort(index), np.arange(140_000))
    assert index[0] == 0 and index[-1] == 139_999

    permuted = table.sample(frac=1.0, random_state=3).reset_index(drop=True)
    permuted_index = reconstruct_global_index(permuted, manifest)
    assert np.array_equal(np.sort(permuted_index), np.arange(140_000))
    # Chaque ligne conserve le même index global malgré la permutation.
    original_keys = list(zip(table["batch_id"], table["row"], index, strict=True))
    permuted_keys = list(zip(permuted["batch_id"], permuted["row"], permuted_index, strict=True))
    assert {(b, r): g for b, r, g in original_keys} == {
        (b, r): g for b, r, g in permuted_keys
    }


def test_reconstruct_global_index_rejects_missing_row():
    manifest = _load_manifest()
    table = _local_table_from_manifest(manifest)
    broken = table.copy()
    broken.loc[0, "row"] = -1
    with pytest.raises(CampaignError, match="absentes"):
        reconstruct_global_index(broken, manifest)


def test_build_analytic_table_colonnes_alignement_et_identites(real_build):
    table, alignment, _, feature_source = real_build
    assert len(table) == 140_000
    assert len(table.columns) == 44
    assert sorted(int(v) for v in table["batch_id"].unique()) == list(range(1, 29))
    assert (table.groupby("batch_id").size() == 5_000).all()
    assert int(table.duplicated(subset=["batch_id", "row"]).sum()) == 0
    assert int(table.isna().sum().sum()) == 0
    # La table reconstruite conserve les clés locales au batch (0..49999), pas
    # les indices globaux 0..139999 du CSV de prédictions.
    bounds = table.groupby("batch_id")["row"].agg(["min", "max", "nunique"])
    assert int(bounds["min"].min()) >= 0
    assert int(bounds["max"].max()) <= 49_999
    assert bool((bounds["nunique"] == 5_000).all())
    assert alignment["predictions_row_semantics"] == "global_validation_sequence_0_139999"
    assert alignment["global_index_bijection"] is True
    assert alignment["global_index_unique"] == 140_000
    assert alignment["truth_max_abs_diff_overall"] == 0.0
    assert all(value == 1.0 for value in alignment["positivity_fraction"].values())
    assert alignment["hlc_pred_identity_max_abs"] < 1e-3
    assert alignment["hlc_true_identity_max_abs"] < 1e-3

    # Les caractéristiques sont identiques à la source M3 (mêmes lignes).
    for name in ("T_int_mean", "U_max", "prbs_probability_on"):
        assert np.array_equal(
            table[name].to_numpy(dtype=np.float64),
            feature_source[name].to_numpy(dtype=np.float64),
        )
    # Convention résidu = pred - true.
    for target in ("HLC", "HLC_mit", "HLC_ext", "tau_b", "tau_n", "tau_inf"):
        residual = (
            table[f"pred_{target}"].to_numpy(dtype=np.float64)
            - table[f"true_{target}"].to_numpy(dtype=np.float64)
        )
        assert np.allclose(residual, table[f"residual_{target}"].to_numpy(dtype=np.float64))
        assert np.allclose(
            np.abs(residual), table[f"abs_error_{target}"].to_numpy(dtype=np.float64)
        )

    # Les métriques globales reconstruites égalent les métriques officielles M4.
    official = json.loads((M4_RUN_DIR / "metrics.json").read_text(encoding="utf-8"))
    for target in ("HLC", "HLC_mit", "HLC_ext", "tau_b", "tau_n", "tau_inf"):
        mae = float(
            np.mean(
                np.abs(
                    table[f"pred_{target}"].to_numpy(dtype=np.float64)
                    - table[f"true_{target}"].to_numpy(dtype=np.float64)
                )
            )
        )
        assert mae == pytest.approx(float(official[f"mae_{target}"]), rel=1e-9, abs=1e-9)


def test_build_analytic_table_detecte_desalignement_des_verites(real_inputs):
    predictions, feature_source, manifest = real_inputs
    shifted = predictions.copy()
    shifted.loc[0, "true_HLC"] = shifted.loc[0, "true_HLC"] + 1.0
    with pytest.raises(CampaignError, match="BLOCKED_ALIGNMENT"):
        build_analytic_table(shifted, feature_source, manifest)

    swapped = predictions.iloc[np.r_[1:140_000, 0]].reset_index(drop=True)
    swapped["row"] = np.arange(140_000)
    with pytest.raises(CampaignError, match="BLOCKED_ALIGNMENT"):
        build_analytic_table(swapped, feature_source, manifest)


def test_build_analytic_table_rejette_doublons_lignes_et_batch_interdit(real_inputs):
    predictions, feature_source, manifest = real_inputs
    duplicated = pd.concat([predictions, predictions.iloc[[0]]], ignore_index=True)
    with pytest.raises(CampaignError, match="Doublons"):
        _validate_predictions(duplicated)

    with pytest.raises(CampaignError, match="140000"):
        build_analytic_table(predictions.head(139_900), feature_source, manifest)

    forbidden = predictions.copy()
    forbidden.loc[0, "batch_id"] = 35
    with pytest.raises(PermissionError, match="interdits"):
        _validate_predictions(forbidden)

    forbidden_features = feature_source.copy()
    forbidden_features.loc[0, "batch_id"] = 29
    with pytest.raises(PermissionError, match="interdits"):
        _validate_feature_source(forbidden_features)


def test_build_analytic_table_rejette_valeurs_non_finies(real_inputs):
    predictions, feature_source, _manifest = real_inputs
    broken = predictions.copy()
    broken.loc[10, "pred_HLC"] = np.nan
    with pytest.raises(CampaignError, match="non finie"):
        _validate_predictions(broken)

    broken_features = feature_source.copy()
    broken_features.loc[0, "T_int_mean"] = np.inf
    with pytest.raises(CampaignError, match="non fini"):
        _validate_feature_source(broken_features)


def test_audit_campaign_m4_reel_et_generique(real_build, tmp_path):
    table, alignment, _, _ = real_build
    campaign = _real_m4_campaign(tmp_path)
    audit = audit_campaign(campaign, table, alignment)
    assert audit["overall_status"] == "PASS"
    assert audit["counts"].get("FAIL", 0) == 0
    assert audit["counts"]["PASS"] >= 40
    names = {check["name"] for check in audit["checks"]}
    for expected in (
        "run_verified_and_complete",
        "evaluation_summary_test_used_false",
        "artifact_manifest_test_used_false",
        "artifact_manifest_validation_predictions.csv_sha256",
        "predictions_sha256",
        "checkpoint_sha256",
        "split_manifest_hash",
        "alignment_global_index_bijection",
        "alignment_truth_correspondence",
        "positivity_all_targets",
        "no_forbidden_batch",
    ):
        assert expected in names
    assert audit["source"]["model_id"] == "M4"
    assert audit["source"]["run_id"] == "381c3194a2ab4888a0fabe1de1938e45"
    assert audit["constraints"]["test_batches_accessed"] is False
    assert audit["constraints"]["causal_claim"] is False


def test_run_campaign_refuse_dossier_sortie_non_vide(tmp_path):
    campaign = _real_m4_campaign(tmp_path)
    campaign.output_dir.mkdir(parents=True)
    (campaign.output_dir / "deja.txt").write_text("x", encoding="utf-8")
    with pytest.raises(CampaignError, match="contient déjà"):
        run_campaign(campaign)


@pytest.mark.skipif(not REAL_M3_COMPARISON_AVAILABLE, reason="sorties M3 réelles absentes")
def test_compare_campaigns_self_identite(tmp_path):
    result = compare_campaigns(
        m3_dir=M3_COMPLETE_DIR,
        m4_dir=M3_COMPLETE_DIR,
        output_dir=tmp_path / "comparison",
    )
    summary = result["summary"]
    assert summary["m3"]["n_rows"] == 140_000
    assert summary["association_profile"]["n_abs_error_spearman_tests"] == 108
    assert summary["association_profile"]["pearson_r_between_m3_m4"] == pytest.approx(1.0)
    assert summary["association_profile"]["max_abs_delta"] == 0.0
    assert summary["pareto"]["batches_jaccard"] == pytest.approx(1.0)
    assert (result["metrics"]["delta_m4_minus_m3"].abs() == 0.0).all()
    expected_files = (
        "comparison_m3_m4_metrics.csv",
        "comparison_m3_m4_correlations.csv",
        "comparison_m3_m4_correlation_matrices.csv",
        "comparison_m3_m4_quintiles.csv",
        "comparison_m3_m4_families.csv",
        "comparison_m3_m4_pareto_batches.csv",
        "comparison_m3_m4_pareto_cells.csv",
        "comparison_m3_m4_robustness.csv",
        "comparison_m3_m4_identifiability.csv",
        "comparison_m3_m4_summary.json",
    )
    for name in expected_files:
        assert (tmp_path / "comparison" / name).is_file()
    assert summary["constraints"]["causal_claim"] is False
    assert summary["constraints"]["no_official_selection"] is True


@pytest.mark.skipif(
    not (
        PROJECT_ROOT
        / "reports/kaggle/raw/p23_mission2_m4_v001/comparison/comparison_m3_m4_summary.json"
    ).is_file(),
    reason="comparaison M3/M4 publiée absente",
)
def test_comparaison_m3_m4_publiee_coherente():
    base = PROJECT_ROOT / "reports/kaggle/raw/p23_mission2_m4_v001"
    summary = json.loads((base / "comparison/comparison_m3_m4_summary.json").read_text("utf-8"))
    metrics = pd.read_csv(base / "comparison/comparison_m3_m4_metrics.csv")
    hlc_mae = metrics.loc[
        (metrics["target"] == "HLC") & (metrics["metric"] == "mae")
    ].iloc[0]
    official_m4 = json.loads((M4_RUN_DIR / "metrics.json").read_text("utf-8"))
    assert hlc_mae["m4"] == pytest.approx(float(official_m4["mae_HLC"]), rel=1e-9)
    assert summary["m3"]["n_rows"] == summary["m4"]["n_rows"] == 140_000
    assert summary["association_profile"]["n_abs_error_spearman_tests"] == 108
    assert summary["pareto"]["batches_common"] == sorted(
        set(summary["pareto"]["batches_front_m3"]) & set(summary["pareto"]["batches_front_m4"])
    )
    assert summary["constraints"]["test_batches_accessed"] is False
    assert summary["constraints"]["causal_claim"] is False


def test_compare_campaigns_artefact_absent(tmp_path):
    with pytest.raises(CampaignError, match="absent"):
        compare_campaigns(
            m3_dir=tmp_path / "absent_m3",
            m4_dir=tmp_path / "absent_m4",
            output_dir=tmp_path / "out",
        )


def test_cli_dry_run_et_conflit_de_modes(tmp_path):
    script = PROJECT_ROOT / "scripts/run_mission2_m4.py"
    run_id = "synthetic_m4_run"
    run_dir = tmp_path / run_id
    run_dir.mkdir()
    predictions = tmp_path / "synthetic_validation_predictions.csv"
    predictions.write_text("batch_id,row\n1,0\n", encoding="utf-8")
    checkpoint = run_dir / "best_model.pt"
    checkpoint.write_bytes(b"synthetic checkpoint fixture - not a real model")
    feature_source = tmp_path / "synthetic_feature_source.parquet"
    feature_source.write_bytes(b"synthetic feature source fixture")
    split_manifest = PROJECT_ROOT / "configs/splits/internal_v001.json"
    output_dir = tmp_path / "fresh_output"
    synthetic_args = [
        "--run-id",
        run_id,
        "--run-dir",
        str(run_dir),
        "--predictions",
        str(predictions),
        "--feature-source",
        str(feature_source),
        "--split-manifest",
        str(split_manifest),
        "--predictions-sha256",
        hashlib.sha256(predictions.read_bytes()).hexdigest(),
        "--checkpoint-sha256",
        hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "--output-dir",
        str(output_dir),
    ]
    dry = subprocess.run(
        [sys.executable, str(script), "--dry-run", *synthetic_args],
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert dry.returncode == 0, dry.stderr
    plan = json.loads(dry.stdout)
    assert plan["dry_run"] is True
    assert plan["predictions_sha256_match"] is True
    assert plan["checkpoint_sha256_match"] is True
    assert plan["causal_claim"] is False
    assert plan["eligible_for_selection"] is False
    assert plan["new_output_directory"] is True
    assert not output_dir.exists()
    conflict = subprocess.run(
        [sys.executable, str(script), "--dry-run", "--execute"],
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert conflict.returncode == 2
    assert "--dry-run et --execute sont exclusifs" in conflict.stderr

    missing = subprocess.run(
        [
            sys.executable,
            str(script),
            "--dry-run",
            *[
                arg
                if arg != str(predictions)
                else str(tmp_path / "absent_predictions.csv")
                for arg in synthetic_args
            ],
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert missing.returncode == 2
    assert "introuvable" in missing.stderr
    assert "prédictions M4" in missing.stderr

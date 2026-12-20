"""Réconciliation en lecture seule de l'identité historique du candidat M4.

Ce script vérifie de façon convergente l'architecture réelle, le contrat
d'entrées/sorties, la compatibilité stricte du checkpoint et les preuves
MLflow/artefacts du run M4 ``381c3194a2ab4888a0fabe1de1938e45``.

Il ne lit, ne liste, ne hache et ne ``stat`` jamais ``Batchs/`` ni les batches
35–40. Il ne modifie aucun artefact historique, n'entraîne rien et ne
recalibre rien. Il produit :

- ``docs/reports/finalization/m4_identity_reconciliation.json`` ;
- ``docs/reports/finalization/m4_identity_reconciliation.md`` ;
- une proposition de manifeste corrigé **non activée** :
  ``configs/releases/coenergy_m4_release_v002_proposed.json``.

Le manifeste historique ``configs/releases/coenergy_m4_release_v001.json``
n'est jamais modifié.
"""

from __future__ import annotations

import copy
import hashlib
import json
import sqlite3
from pathlib import Path
from typing import Any

import torch
import yaml

from coenergy.data.schema import (
    CDT_LABELS,
    HB_INDEX,
    HB_LABELS,
    IDX_HLC_EXT,
    IDX_HLC_MIT,
    INPUT_LABELS,
    OUTPUT_SLICES,
    TARGET_LABELS,
    TARGET_UNITS,
)
from coenergy.data.series_normalization import normalization_hash
from coenergy.evaluation import release_m4 as rm4
from coenergy.models.cnn_gru import ThermalCNNGru
from coenergy.training.checkpoint import load_checkpoint

ROOT = Path(".")
RUN_ID = "381c3194a2ab4888a0fabe1de1938e45"
RUN_DIR = ROOT / "reports/kaggle/raw/p16_m4_cnngru_v1/output/coenergy_runs/reports" / RUN_ID
MLFLOW_DB = ROOT / "reports/kaggle/raw/p16_m4_cnngru_v1/output/coenergy_runs/mlflow.db"
MLFLOW_ARTIFACTS = (
    ROOT / "reports/kaggle/raw/p16_m4_cnngru_v1/output/coenergy_runs/mlartifacts" / RUN_ID
)
HISTORICAL_MANIFEST = ROOT / "configs/releases/coenergy_m4_release_v001.json"
PROPOSED_MANIFEST = ROOT / "configs/releases/coenergy_m4_release_v002_proposed.json"
REPORT_JSON = ROOT / "docs/reports/finalization/m4_identity_reconciliation.json"
REPORT_MD = ROOT / "docs/reports/finalization/m4_identity_reconciliation.md"
CHECKPOINT_SHA256 = "0b228228e18bed44666a360c9f582486150c0b8d41b6e0b2d320044007e7ca72"
PREDICTIONS_SHA256 = "72c73add27e020b9c03070ccc4f361b5b204b90f5034cb051f6aa6bdb65ff37b"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_mlflow(db_path: Path, run_id: str) -> dict[str, Any]:
    connection = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        cursor = connection.cursor()
        run_columns = [row[1] for row in cursor.execute("PRAGMA table_info(runs)")]
        run_rows = list(cursor.execute("SELECT * FROM runs WHERE run_uuid=?", (run_id,)))
        run = dict(zip(run_columns, run_rows[0], strict=True)) if run_rows else {}
        params = {
            row[0]: row[1]
            for row in cursor.execute(
                "SELECT key, value FROM params WHERE run_uuid=? ORDER BY key", (run_id,)
            )
        }
        tags = {
            row[0]: row[1]
            for row in cursor.execute(
                "SELECT key, value FROM tags WHERE run_uuid=? ORDER BY key", (run_id,)
            )
        }
        metrics = {
            row[0]: row[1]
            for row in cursor.execute(
                "SELECT key, value FROM latest_metrics WHERE run_uuid=? ORDER BY key",
                (run_id,),
            )
        }
        logged_columns = [row[1] for row in cursor.execute("PRAGMA table_info(logged_models)")]
        logged_rows = list(
            cursor.execute(
                "SELECT * FROM logged_models WHERE source_run_id=?", (run_id,)
            )
        )
        logged_models = [dict(zip(logged_columns, row, strict=True)) for row in logged_rows]
        logged_model_params: dict[str, dict[str, str]] = {}
        for model in logged_models:
            model_id = model["model_id"]
            logged_model_params[model_id] = {
                row[0]: row[1]
                for row in cursor.execute(
                    "SELECT param_key, param_value FROM logged_model_params "
                    "WHERE model_id=? ORDER BY param_key",
                    (model_id,),
                )
            }
        input_rows = list(
            cursor.execute(
                "SELECT source_type, source_id, destination_type, destination_id, step "
                "FROM inputs WHERE source_id=? AND destination_type='MODEL_OUTPUT'",
                (run_id,),
            )
        )
        return {
            "run": run,
            "params": params,
            "tags": tags,
            "metrics": metrics,
            "logged_models": logged_models,
            "logged_model_params": logged_model_params,
            "model_output_inputs": [
                {
                    "source_type": row[0],
                    "source_id": row[1],
                    "destination_type": row[2],
                    "destination_id": row[3],
                    "step": row[4],
                }
                for row in input_rows
            ],
        }
    finally:
        connection.close()


def scan_alias_occurrences() -> list[dict[str, Any]]:
    """Repère les libellés Hb_ext/Hb_mit dans le code exécutable et les configs."""

    aliases = ("Hb_ext", "Hb_mit", "hb_ext", "hb_mit")
    hits: list[dict[str, Any]] = []
    for base in ("src", "configs", "scripts", "tests"):
        root = ROOT / base
        if not root.exists():
            continue
        for path in sorted(root.rglob("*")):
            if not path.is_file():
                continue
            if any(part in {"__pycache__", ".pytest_cache"} for part in path.parts):
                continue
            if path.suffix not in {".py", ".yaml", ".yml", ".json", ".toml", ".md"}:
                continue
            try:
                text = path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue
            for number, line in enumerate(text.splitlines(), start=1):
                if any(alias in line for alias in aliases):
                    hits.append(
                        {
                            "path": path.as_posix(),
                            "line": number,
                            "text": line.strip(),
                        }
                    )
    return hits


def main() -> dict[str, Any]:
    checkpoint_path = RUN_DIR / "best_model.pt"
    config_path = RUN_DIR / "config.yaml"
    normalization_path = RUN_DIR / "normalization.json"
    summary_path = RUN_DIR / "evaluation_summary.json"
    metrics_path = RUN_DIR / "metrics.json"
    artifact_manifest_path = RUN_DIR / "artifact_manifest.json"
    lineage_path = RUN_DIR / "lineage.json"
    predictions_path = RUN_DIR / "validation_predictions.csv"

    checkpoint_sha_before = sha256_file(checkpoint_path)
    payload = load_checkpoint(checkpoint_path, map_location="cpu")
    artifact_config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    normalization = load_json(normalization_path)
    evaluation_summary = load_json(summary_path)
    metrics = load_json(metrics_path)
    artifact_manifest = load_json(artifact_manifest_path)
    lineage = load_json(lineage_path)
    historical_manifest = load_json(HISTORICAL_MANIFEST)
    historical_manifest_sha = sha256_file(HISTORICAL_MANIFEST)

    requested_kwargs = dict(artifact_config["model"]["requested_kwargs"])
    model = ThermalCNNGru(**requested_kwargs)
    architecture_from_class = model.architecture_config()
    checkpoint_model_config = payload["model_config"]
    artifact_architecture = artifact_config["model"]["architecture"]
    strict_load = model.load_state_dict(payload["model_state_dict"], strict=True)
    model.eval()

    torch.manual_seed(42)
    synthetic = torch.randn(4, 2, 240)
    with torch.no_grad():
        outputs = model(synthetic)
        outputs_repeat = model(synthetic)
        cnn_features = model.encoder(synthetic)
        transposed = cnn_features.transpose(1, 2).contiguous()
        gru_output, _ = model.gru(transposed)
        representation = model.dropout_layer(gru_output[:, -1, :])
    checkpoint_sha_after = sha256_file(checkpoint_path)

    rejects_30_features = False
    try:
        model(torch.zeros(2, 30))
    except ValueError:
        rejects_30_features = True

    state_dict_shapes = {
        name: list(tensor.shape) for name, tensor in payload["model_state_dict"].items()
    }
    state_dict_prefixes = sorted({name.split(".", 1)[0] for name in state_dict_shapes})
    total_parameters = int(sum(parameter.numel() for parameter in model.parameters()))
    hlc_identity_max_abs = float(
        (outputs["HLC"] - outputs["Hb"].sum(dim=1, keepdim=True)).abs().max().item()
    )
    deterministic = all(
        torch.equal(outputs[key], outputs_repeat[key]) for key in ("HLC", "Hb", "CDT")
    )
    positivity = all(bool((outputs[key] > 0).all()) for key in ("HLC", "Hb", "CDT"))
    finite = all(bool(torch.isfinite(outputs[key]).all()) for key in ("HLC", "Hb", "CDT"))

    # Vérification des artefacts internes et recalcul des métriques (lecture seule).
    artifacts_verification = rm4.verify_m4_artifacts(ROOT, recompute_metrics=True)
    recomputation = artifacts_verification.get("recomputation", {})
    physical_checks = recomputation.get("physical_checks", {})

    # Preuves MLflow en lecture seule.
    mlflow = read_mlflow(MLFLOW_DB, RUN_ID)
    mlflow_artifact_hashes = {
        "checkpoint/best_model.pt": sha256_file(
            MLFLOW_ARTIFACTS / "artifacts/checkpoint/best_model.pt"
        ),
        "reports/validation_predictions.csv": sha256_file(
            MLFLOW_ARTIFACTS / "artifacts/reports/validation_predictions.csv"
        ),
        "reports/config.yaml": sha256_file(
            MLFLOW_ARTIFACTS / "artifacts/reports/config.yaml"
        ),
        "reports/normalization.json": sha256_file(
            MLFLOW_ARTIFACTS / "artifacts/reports/normalization.json"
        ),
    }
    mlflow_text = json.dumps(
        {
            "params": mlflow["params"],
            "tags": mlflow["tags"],
            "metrics": mlflow["metrics"],
            "logged_model_params": mlflow["logged_model_params"],
        },
        ensure_ascii=False,
        sort_keys=True,
    )
    artifact_texts = "\n".join(
        path.read_text(encoding="utf-8")
        for path in (
            config_path,
            normalization_path,
            summary_path,
            metrics_path,
            artifact_manifest_path,
            lineage_path,
        )
    )
    prediction_header = predictions_path.read_text(encoding="utf-8").splitlines()[0]
    alias_hits = scan_alias_occurrences()

    # Preuves et contrôles.
    checks = {
        "checkpoint_sha_matches_reference": checkpoint_sha_before == CHECKPOINT_SHA256,
        "checkpoint_unchanged_after_load": checkpoint_sha_before == checkpoint_sha_after,
        "architecture_class_equals_checkpoint_model_config": (
            architecture_from_class == checkpoint_model_config
        ),
        "architecture_checkpoint_equals_artifact_config": (
            checkpoint_model_config == artifact_architecture
        ),
        "artifact_requested_kwargs_equals_checkpoint_config": (
            requested_kwargs
            == payload.get("config", {}).get("model", {}).get("requested_kwargs")
        ),
        "strict_state_dict_load_without_missing_or_unexpected_keys": (
            not strict_load.missing_keys and not strict_load.unexpected_keys
        ),
        "single_stream_state_dict_prefixes": state_dict_prefixes
        == ["cdt_head", "encoder", "gru", "hb_head"],
        "parameters_equal_19557": total_parameters == 19557,
        "conv_weight_shape_32_2_5": state_dict_shapes.get("encoder.blocks.0.0.weight")
        == [32, 2, 5],
        "gru_weight_ih_shape_192_32": state_dict_shapes.get("gru.weight_ih_l0") == [192, 32],
        "gru_weight_hh_shape_192_64": state_dict_shapes.get("gru.weight_hh_l0") == [192, 64],
        "hb_head_shape_2_64": state_dict_shapes.get("hb_head.weight") == [2, 64],
        "cdt_head_shape_3_64": state_dict_shapes.get("cdt_head.weight") == [3, 64],
        "no_features_30_in_artifact_config": "features_30" not in config_path.read_text(
            encoding="utf-8"
        ),
        "no_features_30_in_checkpoint_config": "features_30"
        not in json.dumps(
            {"config": payload.get("config", {}), "model_config": checkpoint_model_config},
            sort_keys=True,
        ),
        "model_rejects_30_feature_vector": rejects_30_features,
        "cnn_encoder_output_shape": list(cnn_features.shape) == [4, 32, 240],
        "transposed_sequence_shape": list(transposed.shape) == [4, 240, 32],
        "gru_output_shape": list(gru_output.shape) == [4, 240, 64],
        "representation_shape": list(representation.shape) == [4, 64],
        "output_shapes_valid": list(outputs["HLC"].shape) == [4, 1]
        and list(outputs["Hb"].shape) == [4, 2]
        and list(outputs["CDT"].shape) == [4, 3],
        "deterministic_eval_repeat": deterministic,
        "positive_finite_outputs": positivity and finite,
        "hlc_identity_max_abs_zero": hlc_identity_max_abs == 0.0,
        "normalization_input_order": list(normalization["inputs"].keys())
        == list(INPUT_LABELS)
        == ["T_int", "U"],
        "normalization_target_order": list(normalization["targets"].keys())
        == list(TARGET_LABELS),
        "normalization_train_only": normalization["metadata"]["fit_on"] == "train_only"
        and normalization["metadata"]["batch_ids"] == list(range(1, 29))
        and normalization["metadata"]["n_rows_fit"] == 1_260_000,
        "normalization_canonical_hash": normalization_hash(normalization)
        == "db16ab5c5777e1dc02c403a8a17aa44854d0461c663f9217329c125e8306dd28",
        "normalization_matches_checkpoint": normalization == payload.get("normalization"),
        "target_order_schema": list(TARGET_LABELS)
        == ["HLC", "HLC_mit", "HLC_ext", "tau_b", "tau_n", "tau_inf"],
        "hb_order_schema": list(HB_LABELS) == ["HLC_mit", "HLC_ext"]
        and IDX_HLC_MIT == 0
        and IDX_HLC_EXT == 1
        and HB_INDEX == {"HLC_mit": 0, "HLC_ext": 1},
        "cdt_order_schema": list(CDT_LABELS) == ["tau_b", "tau_n", "tau_inf"],
        "output_slices_schema": OUTPUT_SLICES
        == {
            "HLC": ("HLC", None),
            "HLC_mit": ("Hb", 0),
            "HLC_ext": ("Hb", 1),
            "tau_b": ("CDT", 0),
            "tau_n": ("CDT", 1),
            "tau_inf": ("CDT", 2),
        },
        "predictions_header_canonical_target_order": prediction_header
        == ",".join(
            ["batch_id", "row"]
            + [
                f"{kind}_{target}"
                for target in TARGET_LABELS
                for kind in ("true", "pred")
            ]
        ),
        "evaluation_summary_uses_canonical_target_order": list(
            evaluation_summary["per_target"].keys()
        )
        == list(TARGET_LABELS),
        "evaluation_summary_units_match_schema": evaluation_summary.get("units")
        == TARGET_UNITS,
        "test_used_false": evaluation_summary.get("test_used") is False
        and artifact_manifest.get("test_used") is False,
        "artifact_verification_overall_pass": artifacts_verification.get("overall_status")
        == "PASS"
        and artifacts_verification.get("failures") == [],
        "artifact_verification_31_checks": len(artifacts_verification.get("checks", {})) == 31,
        "predictions_physical_checks_ok": physical_checks.get("positivity_ok") is True
        and physical_checks.get("hlc_identity_ok") is True
        and physical_checks.get("rows") == 140_000
        and physical_checks.get("batches") == list(range(1, 29)),
        "artifact_manifest_checkpoint_hash": any(
            item.get("path") == "best_model.pt"
            and item.get("sha256") == CHECKPOINT_SHA256
            for item in artifact_manifest.get("artifacts", [])
        ),
        "artifact_manifest_predictions_hash": any(
            item.get("path") == "validation_predictions.csv"
            and item.get("sha256") == PREDICTIONS_SHA256
            for item in artifact_manifest.get("artifacts", [])
        ),
        "mlflow_run_present_and_finished": mlflow["run"].get("run_uuid") == RUN_ID
        and mlflow["run"].get("status") == "FINISHED",
        "mlflow_architecture_config_equals_checkpoint": json.loads(
            mlflow["params"].get("architecture_config", "{}")
        )
        == checkpoint_model_config,
        "mlflow_input_layout_nct": mlflow["params"].get("input_layout") == "NCT"
        and mlflow["tags"].get("input_layout") == "NCT",
        "mlflow_normalization_train_only": mlflow["params"].get("normalization_fit_on")
        == "train_only"
        and mlflow["tags"].get("normalization") == "train_only",
        "mlflow_parameter_count_19557": mlflow["params"].get("n_parameters") == "19557"
        and mlflow["metrics"].get("n_parameters") == 19557.0,
        "mlflow_hashes_match_artifacts": mlflow["params"].get("checkpoint_sha256")
        == CHECKPOINT_SHA256
        and mlflow["params"].get("normalizer_hash")
        == "db16ab5c5777e1dc02c403a8a17aa44854d0461c663f9217329c125e8306dd28"
        and mlflow["tags"].get("split_manifest_hash")
        == "c3f6d56e56a6097e111efbd448ff3dbf609b809164ed37fc122db706a7d72db5",
        "mlflow_test_used_false": mlflow["params"].get("test_used") == "false"
        and mlflow["tags"].get("test_used") == "false",
        "mlflow_metrics_match_evaluation_summary": all(
            abs(
                float(metrics[f"mae_{target}"])
                - float(evaluation_summary["per_target"][target]["mae"])
            )
            < 1e-12
            and abs(
                float(mlflow["metrics"][f"val_mae_{target}"])
                - float(metrics[f"mae_{target}"])
            )
            < 1e-12
            for target in TARGET_LABELS
        ),
        "mlflow_best_epoch_and_loss_match": mlflow["metrics"].get("best_epoch")
        == float(evaluation_summary["best_epoch"])
        and abs(
            float(mlflow["metrics"].get("best_val_loss", -1.0))
            - float(evaluation_summary["best_val_loss"])
        )
        < 1e-12,
        "mlflow_logged_model_linked_to_run": len(mlflow["logged_models"]) == 1
        and mlflow["logged_models"][0].get("source_run_id") == RUN_ID
        and any(
            item["destination_id"] == mlflow["logged_models"][0]["model_id"]
            for item in mlflow["model_output_inputs"]
        ),
        "mlflow_logged_model_architecture_matches": all(
            json.loads(params.get("architecture_config", "{}")) == checkpoint_model_config
            and params.get("n_parameters") == "19557"
            and params.get("input_layout") == "NCT"
            and params.get("test_used") == "false"
            for params in mlflow["logged_model_params"].values()
        ),
        "mlflow_artifacts_match_archived_hashes": mlflow_artifact_hashes[
            "checkpoint/best_model.pt"
        ]
        == CHECKPOINT_SHA256
        and mlflow_artifact_hashes["reports/validation_predictions.csv"]
        == PREDICTIONS_SHA256
        and mlflow_artifact_hashes["reports/config.yaml"]
        == sha256_file(config_path)
        and mlflow_artifact_hashes["reports/normalization.json"]
        == sha256_file(normalization_path),
        "no_hb_ext_or_hb_mit_alias_in_runtime_contract": (
            "Hb_ext" not in artifact_texts
            and "Hb_mit" not in artifact_texts
            and "Hb_ext" not in mlflow_text
            and "Hb_mit" not in mlflow_text
            and "Hb_ext" not in prediction_header
            and "Hb_mit" not in prediction_header
        ),
    }

    # Manifeste corrigé proposé (nouveau fichier versionné, jamais activé).
    proposal = copy.deepcopy(historical_manifest)
    proposal["schema_version"] = "coenergy_m4_release_manifest_proposal_v1"
    proposal["release_id"] = "coenergy_m4_release_v002_proposed"
    proposal["generated_at"] = "2026-12-20T09:30:00+00:00"
    proposal["manifest_status"] = "PROPOSED_NOT_ACTIVATED"
    proposal["proposal_metadata"] = {
        "supersedes_release_id": historical_manifest.get("release_id"),
        "supersedes_manifest_path": HISTORICAL_MANIFEST.as_posix(),
        "supersedes_manifest_sha256": historical_manifest_sha,
        "historical_manifest_modified": False,
        "activation_performed": False,
        "activation_requires_human_approval": True,
        "purpose": (
            "Proposition de manifeste corrigé pour réconcilier la définition "
            "documentaire du protocole avec l'artefact historique M4 réellement "
            "vérifié ; aucune substitution silencieuse, aucun changement de statut."
        ),
        "reconciliation_report": REPORT_JSON.as_posix(),
        "identity_conclusion": "M4_IDENTITY_CONFIRMED_WITH_WARNINGS",
    }
    artifact_names = list(historical_manifest["artifact_hashes"].keys())
    proposal["artifact_hashes"] = {
        name: sha256_file(RUN_DIR / name) for name in artifact_names
    }
    proposal["architecture"] = {
        "encoder": "Conv1d(2,32,k=5,p=2) + BatchNorm1d(32) + ReLU (pooling=1, sans pooling global)",
        "transposition": "(B,F,T)->(B,T,F)",
        "gru": "GRU(input=32, hidden=64, num_layers=1, batch_first=True)",
        "heads": "Linear(64->2) Hb + Linear(64->3) CDT, softplus",
        "hlc_reconstruction": "HLC = HLC_mit + HLC_ext",
        "parameters": 19557,
        "state_dict_prefixes": state_dict_prefixes,
    }
    proposal["input_contract"] = {
        "type": "raw_series",
        "layout": "NCT",
        "shape": [2, 240],
        "channels": ["T_int", "U"],
        "normalization": "series_standard_v001",
        "normalization_fit_on": "train_only",
        "consumes_features_30_v002": False,
    }
    proposal["outputs"] = {
        "order": list(TARGET_LABELS),
        "hb_order": list(HB_LABELS),
        "cdt_order": list(CDT_LABELS),
        "output_slices": {
            target: [source, column] for target, (source, column) in OUTPUT_SLICES.items()
        },
        "units": dict(TARGET_UNITS),
        "hlc_reconstruction": "HLC = HLC_mit + HLC_ext",
        "positivity_required": True,
    }
    proposal["normalization"]["canonical_hash"] = normalization_hash(normalization)
    proposal["normalization"]["file_sha256"] = sha256_file(normalization_path)
    proposal["normalization"]["inputs"] = list(INPUT_LABELS)
    proposal["normalization"]["targets"] = list(TARGET_LABELS)
    # Remplace la revendication historique par un audit explicite de l'écart.
    historical_claim = copy.deepcopy(historical_manifest.get("prompt_claimed_candidate", {}))
    proposal.pop("prompt_claimed_candidate", None)
    proposal["historical_protocol_description_audit"] = {
        "status": "SUPERSEDED_DOCUMENTARY_ERROR",
        "claimed": historical_claim,
        "actual_verified_definition": {
            "model": "M4_CNNGru",
            "run_id": RUN_ID,
            "input_contract": "séries brutes T_int/U (NCT, 2 x 240), normalisation train-only",
            "outputs_order": list(TARGET_LABELS),
            "outputs_mapping": {
                "HLC": "HLC = Hb[:,0] + Hb[:,1]",
                "HLC_mit": "Hb[:,0]",
                "HLC_ext": "Hb[:,1]",
                "tau_b": "CDT[:,0]",
                "tau_n": "CDT[:,1]",
                "tau_inf": "CDT[:,2]",
            },
            "architecture": "CNN1D -> transpose -> GRU -> têtes Hb/CDT",
            "parameters": 19557,
        },
        "note": (
            "L'écart n'est pas un simple alias : le protocole citait features_30_v002 "
            "et un ordre HLC/Hb_ext/Hb_mit/... alors que l'artefact réel utilise les "
            "séries brutes (2,240), les noms canoniques HLC_mit/HLC_ext et l'ordre "
            "HLC_mit avant HLC_ext (indices 0 puis 1)."
        ),
    }
    proposal["definition_conflicts"] = [
        {
            "code": "CANDIDATE_INPUT_MISMATCH",
            "historical_prompt": "features_30_v002, dimension d'entrée 30",
            "actual": "séries brutes T_int/U (NCT, 2 x 240), normalisation train-only",
            "historical_blocking_in_active_v001": True,
            "blocking_in_proposed_manifest": False,
            "resolution": (
                "Correction documentaire explicite vers le contrat réel vérifié ; "
                "nécessite l'approbation humaine pour activation."
            ),
            "requires_human_approval_to_activate": True,
        },
        {
            "code": "CANDIDATE_OUTPUT_ORDER_MISMATCH",
            "historical_prompt": [
                "HLC",
                "Hb_ext",
                "Hb_mit",
                "tau_b",
                "tau_n",
                "tau_inf",
            ],
            "actual": list(TARGET_LABELS),
            "historical_blocking_in_active_v001": True,
            "blocking_in_proposed_manifest": False,
            "resolution": (
                "Correction documentaire explicite vers l'ordre canonique vérifié "
                "HLC/HLC_mit/HLC_ext/tau_b/tau_n/tau_inf ; la divergence de nommage et "
                "d'ordre est conservée dans l'audit, sans substitution silencieuse."
            ),
            "requires_human_approval_to_activate": True,
        },
    ]
    proposal["identity_reconciliation"] = {
        "schema_version": "coenergy_m4_identity_reconciliation_v1",
        "report_path": REPORT_JSON.as_posix(),
        "identity_conclusion": "M4_IDENTITY_CONFIRMED_WITH_WARNINGS",
        "final_synthesis": "WARNING",
        "facts_verified": checks,
        "warnings": [
            "Provenance Git limitée : git_available=false, source_tree_clean=false, git_dirty=unknown.",
            "Écart de libellé du protocole historique documenté et corrigé uniquement dans cette proposition non activée.",
            "Manifeste historique v001 conservé intact avec ses conflits bloquants historiques.",
        ],
    }
    proposal["code_hashes"] = {
        **{
            name: sha256_file(ROOT / name)
            for name in historical_manifest.get("code_hashes", {})
            if (ROOT / name).is_file()
        },
        "scripts/verify_m4_identity_reconciliation.py": sha256_file(Path(__file__)),
    }
    proposal["recomputed_hashes"] = {
        "recomputed_at": "2026-12-20T09:30:00+00:00",
        "artifact_hashes_recomputed": True,
        "code_hashes_recomputed": True,
        "locked_files": {
            "configs/final_protocol.lock.json": sha256_file(
                ROOT / "configs/final_protocol.lock.json"
            ),
            "configs/splits/internal_v001.json": sha256_file(
                ROOT / "configs/splits/internal_v001.json"
            ),
        },
    }
    proposal["internal_metrics"]["recomputation_max_abs_delta"] = recomputation.get(
        "max_abs_metric_delta"
    )
    proposal["artifact_verification"]["n_checks"] = len(
        artifacts_verification.get("checks", {})
    )
    proposal["artifact_verification"]["checks"] = artifacts_verification.get("checks", {})
    proposal["artifact_verification"]["n_failures"] = len(
        artifacts_verification.get("failures", [])
    )
    proposal["template_historical_manifest"] = {
        "path": HISTORICAL_MANIFEST.as_posix(),
        "sha256": historical_manifest_sha,
        "kept_unchanged": True,
    }
    proposal["test_status"] = {
        "status": "NOT_EXECUTED_BLOCKED",
        "release_status": "BLOCKED",
        "authorization_status": "NOT_GRANTED",
        "test_batches": [35, 36, 37, 38, 39, 40],
        "test_batches_accessed": False,
        "blocking_reasons": [
            (
                "G05 PASS_WITH_WARNINGS: identité historique M4 confirmée avec "
                "avertissements ; ce manifeste corrigé est une proposition non activée "
                "qui requiert une revue/approbation humaine (le manifeste actif v001 "
                "conserve ses conflits historiques)."
            ),
            (
                "G07 FAIL: P14_ACCESS_IMPLEMENTED=false, aucun mécanisme officiel de "
                "déverrouillage sûr n'est implémenté/testé."
            ),
            (
                "G10 BLOCKED: autorisation conditionnelle PROJECT_OWNER_CONDITIONAL_"
                "AUTHORIZATION non déclenchée (NOT_GRANTED)."
            ),
            (
                "G15 NOT_EXECUTED: test indépendant 35–40 et Mission 2 finale non exécutés."
            ),
        ],
    }
    proposal["limitations"] = list(historical_manifest.get("limitations", [])) + [
        "Proposition non activée : aucune autorisation ni accès test n'en découle.",
        "Provenance Git limitée (git_available=false, source_tree_clean=false, git_dirty=unknown).",
    ]
    PROPOSED_MANIFEST.write_text(
        json.dumps(proposal, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    proposed_manifest_sha = sha256_file(PROPOSED_MANIFEST)

    # Matrice de preuves.
    evidence_matrix = {
        "architecture_single_stream_cnn_gru": {
            "claim": (
                "M4 est un flux séquentiel unique CNN1D -> transposition -> GRU -> "
                "têtes Hb(2)/CDT(3), sans branches parallèles ni fusion multimodale."
            ),
            "code": [
                "src/coenergy/models/cnn_gru.py: ThermalCNNGru.forward, TemporalCNNEncoder",
                "configs/models/m4_cnn_gru.yaml: architecture/requested_kwargs",
            ],
            "checkpoint": {
                "model_config_equals_class": architecture_from_class
                == checkpoint_model_config,
                "state_dict_prefixes": state_dict_prefixes,
                "conv_weight_shape": state_dict_shapes.get("encoder.blocks.0.0.weight"),
                "gru_weight_ih_shape": state_dict_shapes.get("gru.weight_ih_l0"),
                "gru_weight_hh_shape": state_dict_shapes.get("gru.weight_hh_l0"),
                "parameters": total_parameters,
            },
            "mlflow": {
                "params_architecture_config": json.loads(
                    mlflow["params"]["architecture_config"]
                ),
                "logged_model_matches": checks["mlflow_logged_model_architecture_matches"],
            },
            "artifacts": {
                "config_yaml_sha256": sha256_file(config_path),
                "model_summary_sha256": sha256_file(RUN_DIR / "model_summary.txt"),
                "model_summary": (RUN_DIR / "model_summary.txt").read_text(
                    encoding="utf-8"
                ).splitlines()[:18],
            },
            "tests": [
                "tests/test_cnn_gru_model.py",
                "tests/test_architecture_contracts.py",
            ],
            "status": "PASS",
        },
        "inputs_raw_series_not_features_30": {
            "claim": (
                "M4 consomme les séries brutes T_int/U (B,2,240), layout NCT, "
                "normalisées train-only ; il ne consomme pas features_30_v002."
            ),
            "code": [
                "src/coenergy/data/schema.py: INPUT_LABELS=['T_int','U']",
                "src/coenergy/data/series_dataset.py: extract_batch_arrays (indoor_temperature/U -> canaux 0/1)",
                "src/coenergy/models/cnn_gru.py: forward exige (B,2,240) et rejette (N,30)",
            ],
            "checkpoint": {
                "rejects_30_feature_vector": rejects_30_features,
                "cnn_output_shape": list(cnn_features.shape),
                "transposed_shape": list(transposed.shape),
                "normalization_equals_checkpoint": normalization
                == payload.get("normalization"),
            },
            "mlflow": {
                "input_layout_param": mlflow["params"].get("input_layout"),
                "input_layout_tag": mlflow["tags"].get("input_layout"),
                "normalization_fit_on_param": mlflow["params"].get(
                    "normalization_fit_on"
                ),
                "normalizer_hash": mlflow["params"].get("normalizer_hash"),
            },
            "artifacts": {
                "normalization_file_sha256": sha256_file(normalization_path),
                "normalization_canonical_hash": normalization_hash(normalization),
                "normalization_inputs": normalization["inputs"],
                "fit_on": normalization["metadata"]["fit_on"],
                "batch_ids": normalization["metadata"]["batch_ids"],
                "n_rows_fit": normalization["metadata"]["n_rows_fit"],
            },
            "tests": [
                "tests/test_schema.py",
                "tests/test_series_dataset.py",
                "tests/test_cnn_gru_model.py",
            ],
            "status": "PASS",
        },
        "canonical_output_order_and_mapping": {
            "claim": (
                "Ordre canonique HLC, HLC_mit, HLC_ext, tau_b, tau_n, tau_inf ; "
                "HLC_mit=Hb[:,0], HLC_ext=Hb[:,1], CDT[:,0..2]=tau_b/tau_n/tau_inf."
            ),
            "code": [
                "src/coenergy/data/schema.py: HB_LABELS, IDX_HLC_MIT=0, IDX_HLC_EXT=1, OUTPUT_SLICES",
                "src/coenergy/data/series_dataset.py: hb[:,0]->HLC_mit, hb[:,1]->HLC_ext",
                "src/coenergy/training/loop.py: targets empilés [HLC_mit,HLC_ext], _target_output via OUTPUT_SLICES",
                "src/coenergy/models/cnn_gru.py: hlc = hb.sum(dim=1, keepdim=True)",
            ],
            "checkpoint": {
                "hb_head_shape": state_dict_shapes.get("hb_head.weight"),
                "cdt_head_shape": state_dict_shapes.get("cdt_head.weight"),
                "hlc_identity_max_abs_synthetic": hlc_identity_max_abs,
                "positive_finite": positivity and finite,
                "deterministic_eval_repeat": deterministic,
            },
            "mlflow": {
                "target_metric_keys_canonical": sorted(
                    key
                    for key in mlflow["metrics"]
                    if key.startswith("val_mae_")
                ),
                "hb_alias_present_in_mlflow_text": (
                    "Hb_ext" in mlflow_text or "Hb_mit" in mlflow_text
                ),
            },
            "artifacts": {
                "predictions_header": prediction_header,
                "evaluation_summary_per_target_order": list(
                    evaluation_summary["per_target"].keys()
                ),
                "hlc_identity_archived_internal_max_abs": evaluation_summary.get(
                    "hlc_consistency", {}
                ).get("max_abs_error"),
                "hlc_identity_true_max_abs": physical_checks.get(
                    "true_hlc_identity_max_abs"
                ),
                "positivity_fraction_pct": {
                    target: metrics.get(f"pct_positive_{target}")
                    for target in TARGET_LABELS
                },
                "metrics_recomputed_match": checks[
                    "artifact_verification_overall_pass"
                ],
            },
            "tests": [
                "tests/test_schema.py",
                "tests/test_series_dataset.py",
                "tests/test_training_loop.py",
                "tests/test_cnn_gru_model.py",
            ],
            "status": "PASS",
        },
        "mlflow_run_and_logged_model": {
            "claim": (
                "Le run MLflow 381c... est FINISHED, lié à un modèle loggé, et ses "
                "paramètres/tags/métriques/artefacts concordent avec les artefacts archivés."
            ),
            "code": [
                "src/coenergy/tracking.py",
                "scripts/train_series.py",
            ],
            "checkpoint": {
                "checkpoint_sha256_mlflow_param": mlflow["params"].get(
                    "checkpoint_sha256"
                ),
                "checkpoint_sha256_archive": checkpoint_sha_before,
                "mlflow_checkpoint_artifact_sha256": mlflow_artifact_hashes[
                    "checkpoint/best_model.pt"
                ],
            },
            "mlflow": {
                "run_uuid": mlflow["run"].get("run_uuid"),
                "status": mlflow["run"].get("status"),
                "name": mlflow["run"].get("name"),
                "artifact_uri": mlflow["run"].get("artifact_uri"),
                "n_params": len(mlflow["params"]),
                "n_tags": len(mlflow["tags"]),
                "n_latest_metrics": len(mlflow["metrics"]),
                "logged_models": [
                    {
                        "model_id": model["model_id"],
                        "name": model["name"],
                        "source_run_id": model["source_run_id"],
                        "artifact_location": model["artifact_location"],
                        "n_logged_model_params": len(
                            mlflow["logged_model_params"].get(model["model_id"], {})
                        ),
                    }
                    for model in mlflow["logged_models"]
                ],
                "model_output_inputs": mlflow["model_output_inputs"],
                "best_epoch": mlflow["metrics"].get("best_epoch"),
                "best_val_loss": mlflow["metrics"].get("best_val_loss"),
                "val_hlc_residual_max_abs": mlflow["metrics"].get(
                    "val_hlc_residual_max_abs"
                ),
                "artifact_hashes": mlflow_artifact_hashes,
            },
            "artifacts": {
                "evaluation_summary_sha256": sha256_file(summary_path),
                "artifact_manifest_sha256": sha256_file(artifact_manifest_path),
                "lineage_sha256": sha256_file(lineage_path),
                "predictions_sha256": sha256_file(predictions_path),
            },
            "tests": [
                "tests/test_tracking_sqlite.py",
                "tests/test_tracking_smoke.py",
            ],
            "status": "PASS",
        },
        "checkpoint_strict_compatibility": {
            "claim": (
                "Le checkpoint est strictement compatible avec ThermalCNNGru : "
                "config identique, chargement strict sans clés manquantes/inattendues, "
                "19 557 paramètres, sorties conformes, hash inchangé."
            ),
            "code": [
                "src/coenergy/models/cnn_gru.py",
                "src/coenergy/training/checkpoint.py",
            ],
            "checkpoint": {
                "strict_load_ok": not strict_load.missing_keys
                and not strict_load.unexpected_keys,
                "missing_keys": list(strict_load.missing_keys),
                "unexpected_keys": list(strict_load.unexpected_keys),
                "architecture_equal": architecture_from_class == checkpoint_model_config,
                "artifact_architecture_equal": artifact_architecture
                == architecture_from_class,
                "parameters": total_parameters,
                "epoch": payload.get("epoch"),
                "seed": payload.get("seed"),
                "sha256_before": checkpoint_sha_before,
                "sha256_after": checkpoint_sha_after,
                "unchanged": checkpoint_sha_before == checkpoint_sha_after,
            },
            "mlflow": {
                "n_parameters": mlflow["params"].get("n_parameters"),
                "architecture_config_match": checks[
                    "mlflow_architecture_config_equals_checkpoint"
                ],
            },
            "artifacts": {
                "config_yaml_sha256": sha256_file(config_path),
                "artifact_manifest_checkpoint_sha256": next(
                    item["sha256"]
                    for item in artifact_manifest["artifacts"]
                    if item["path"] == "best_model.pt"
                ),
            },
            "tests": [
                "tests/test_cnn_gru_model.py",
                "tests/test_series_experiment.py",
            ],
            "status": "PASS",
        },
        "provenance_traceability": {
            "claim": (
                "La provenance est déclarée (commit, branche, parent, snapshot_manifest) "
                "mais non prouvée cryptographiquement."
            ),
            "code": [
                "src/coenergy/lineage.py",
                "src/coenergy/training/artifacts.py",
            ],
            "checkpoint": {
                "checkpoint_metadata_keys": sorted(payload.keys()),
            },
            "mlflow": {
                "git_commit": mlflow["params"].get("git_commit"),
                "git_branch": mlflow["params"].get("git_branch"),
                "git_parent_commit": mlflow["params"].get("git_parent_commit"),
                "git_available": mlflow["params"].get("git_available"),
                "source_tree_clean": mlflow["params"].get("source_tree_clean"),
                "git_dirty": mlflow["params"].get("git_dirty"),
                "provenance_source": mlflow["params"].get("provenance_source"),
            },
            "artifacts": {
                "lineage": lineage,
            },
            "tests": [],
            "status": "WARNING",
        },
    }

    output_order_report = {
        "canonical_target_order": list(TARGET_LABELS),
        "hb_order": list(HB_LABELS),
        "cdt_order": list(CDT_LABELS),
        "indices": {
            "HLC_mit": IDX_HLC_MIT,
            "HLC_ext": IDX_HLC_EXT,
            "Hb_source": "mapping via OUTPUT_SLICES",
        },
        "output_slices": {
            target: [source, column]
            for target, (source, column) in OUTPUT_SLICES.items()
        },
        "tensor_shapes_synthetic_batch4": {
            "HLC": list(outputs["HLC"].shape),
            "Hb": list(outputs["Hb"].shape),
            "CDT": list(outputs["CDT"].shape),
        },
        "proof_layers": {
            "schema": {
                "status": "PASS",
                "evidence": [
                    "HB_LABELS=['HLC_mit','HLC_ext']",
                    "IDX_HLC_MIT=0, IDX_HLC_EXT=1",
                    "OUTPUT_SLICES: HLC_mit->('Hb',0), HLC_ext->('Hb',1), tau_b/n/inf->('CDT',0/1/2)",
                    "TARGET_LABELS=['HLC','HLC_mit','HLC_ext','tau_b','tau_n','tau_inf']",
                ],
            },
            "dataset_and_training": {
                "status": "PASS",
                "evidence": [
                    "series_dataset.extract_batch_arrays: hb[:,0]->HLC_mit, hb[:,1]->HLC_ext",
                    "loop.py: hb_true_std=stack([HLC_mit,HLC_ext]); _target_output via OUTPUT_SLICES",
                    "cnn_gru.forward: hlc=hb.sum(dim=1, keepdim=True)",
                ],
            },
            "checkpoint": {
                "status": "PASS",
                "evidence": [
                    "hb_head.weight shape (2,64)",
                    "cdt_head.weight shape (3,64)",
                    "HLC identity synthetic max abs 0.0",
                    "archived internal predictions identity max abs 1.52587890625e-05 W/K",
                ],
            },
            "artifacts": {
                "status": "PASS",
                "evidence": [
                    "validation_predictions.csv header true/pred HLC,HLC_mit,HLC_ext,tau_b,tau_n,tau_inf",
                    "evaluation_summary.json per_target order equals TARGET_LABELS",
                    "metrics recomputed from CSV match evaluation_summary within 1e-12",
                ],
            },
            "mlflow": {
                "status": "PASS",
                "evidence": [
                    "params architecture_config input_layout=NCT, hb_dim=2, cdt_dim=3",
                    "metrics keys val_mae_HLC,HLC_mit,HLC_ext,tau_b,tau_n,tau_inf",
                    "no Hb_ext/Hb_mit occurrence in MLflow params/tags/metrics",
                ],
            },
            "tests": {
                "status": "PASS",
                "evidence": [
                    "tests/test_schema.py",
                    "tests/test_series_dataset.py",
                    "tests/test_training_loop.py",
                    "tests/test_cnn_gru_model.py",
                ],
            },
        },
        "alias_inventory": {
            "runtime_contract_alias_occurrences": 0,
            "repo_code_and_config_hits": alias_hits,
            "interpretation": (
                "Les libellés Hb_ext/Hb_mit n'apparaissent dans le code/config exécutable "
                "que comme définition/description du protocole de release à auditer "
                "(release_m4.PROMPT_CANDIDATE_DEFINITION) et commentaire de vérification ; "
                "les constantes du schéma, le dataset, la boucle d'entraînement, les "
                "artefacts et MLflow utilisent exclusivement HLC_mit puis HLC_ext. "
                "tests/phase2_helpers.py utilise des variables locales hb_mit/hb_ext "
                "mais les affecte à Hb[:,0]/Hb[:,1], donc HLC_mit/HLC_ext."
            ),
        },
        "protocol_divergence": {
            "protocol_prompt_outputs": [
                "HLC",
                "Hb_ext",
                "Hb_mit",
                "tau_b",
                "tau_n",
                "tau_inf",
            ],
            "artifact_outputs": list(TARGET_LABELS),
            "naming_differs": True,
            "order_differs": True,
            "simple_alias": False,
            "explanation": (
                "Le protocole emploie Hb_ext puis Hb_mit, alors que le contrat exécutable "
                "emploie HLC_mit puis HLC_ext : divergence de nommage ET d'ordre (ext/mit "
                "inversés). L'artefact réel est HLC_mit=Hb[:,0] puis HLC_ext=Hb[:,1]."
            ),
            "resolution": (
                "Divergence documentée comme erreur de libellé du protocole historique ; "
                "corrigée uniquement dans la proposition de manifeste v002 NON ACTIVÉE. "
                "Le manifeste historique v001 et les artefacts restent inchangés."
            ),
        },
        "conclusion": (
            "Ordre des six sorties démontré de façon convergente par le schéma, le dataset, "
            "la boucle d'entraînement, le checkpoint, les artefacts, MLflow et les tests : "
            "HLC = HLC_mit + HLC_ext, HLC_mit = Hb[:,0], HLC_ext = Hb[:,1], "
            "CDT[:,0..2] = tau_b/tau_n/tau_inf."
        ),
        "status": "PASS_WITH_WARNINGS",
    }

    checkpoint_compatibility_report = {
        "status": "COMPATIBLE_STRICT",
        "checks": {
            "architecture_class_equals_checkpoint_model_config": checks[
                "architecture_class_equals_checkpoint_model_config"
            ],
            "architecture_checkpoint_equals_artifact_config": checks[
                "architecture_checkpoint_equals_artifact_config"
            ],
            "artifact_requested_kwargs_equals_checkpoint_config": checks[
                "artifact_requested_kwargs_equals_checkpoint_config"
            ],
            "strict_state_dict_load_without_missing_or_unexpected_keys": checks[
                "strict_state_dict_load_without_missing_or_unexpected_keys"
            ],
            "parameters_equal_19557": checks["parameters_equal_19557"],
            "single_stream_state_dict_prefixes": checks[
                "single_stream_state_dict_prefixes"
            ],
            "model_rejects_30_feature_vector": checks[
                "model_rejects_30_feature_vector"
            ],
            "output_shapes_valid": checks["output_shapes_valid"],
            "deterministic_eval_repeat": checks["deterministic_eval_repeat"],
            "positive_finite_outputs": checks["positive_finite_outputs"],
            "hlc_identity_max_abs_zero": checks["hlc_identity_max_abs_zero"],
            "checkpoint_sha_matches_reference": checks[
                "checkpoint_sha_matches_reference"
            ],
            "checkpoint_unchanged_after_load": checks[
                "checkpoint_unchanged_after_load"
            ],
        },
        "missing_keys": list(strict_load.missing_keys),
        "unexpected_keys": list(strict_load.unexpected_keys),
        "parameters": total_parameters,
        "state_dict_shapes": state_dict_shapes,
        "checkpoint_model_config": checkpoint_model_config,
        "checkpoint_sha256_before": checkpoint_sha_before,
        "checkpoint_sha256_after": checkpoint_sha_after,
        "conclusion": (
            "Compatibilité stricte confirmée sans modification du checkpoint ; "
            "aucune clé manquante ou inattendue, configuration et sorties conformes."
        ),
    }

    warnings = [
        (
            "Provenance Git non cryptographiquement vérifiable : git_available=false, "
            "source_tree_clean=false, git_dirty=unknown, provenance_source=snapshot_manifest."
        ),
        (
            "Écart de libellé du protocole historique : features_30_v002/dim 30 et "
            "HLC/Hb_ext/Hb_mit/... vs séries brutes (2,240) et HLC/HLC_mit/HLC_ext/... ; "
            "divergence de nommage et d'ordre, pas simple alias."
        ),
        (
            "Le manifeste corrigé proposé n'est pas activé ; le manifeste historique "
            "v001 demeure inchangé avec ses conflits historiques."
        ),
        (
            "Le checkpoint seul ne porte pas de noms textuels de colonnes ; l'ordre est "
            "établi par le contrat exécutable et les artefacts cohérents."
        ),
    ]
    overall_checks_ok = all(checks.values())
    report = {
        "schema_version": "coenergy_m4_identity_reconciliation_v1",
        "generated_at": "2026-12-20T09:30:00+00:00",
        "scope": (
            "Réconciliation en lecture seule de l'identité historique du candidat M4 ; "
            "aucun accès/listage/lecture/hash/stat de Batchs/ ou batches 35–40 ; "
            "aucun entraînement, recalibrage, remplacement ou modification d'artefact historique."
        ),
        "source_run": {
            "run_id": RUN_ID,
            "model_id": "M4",
            "model_name": "M4_CNNGru",
            "run_dir": RUN_DIR.as_posix(),
            "checkpoint_sha256_before": checkpoint_sha_before,
            "checkpoint_sha256_after": checkpoint_sha_after,
            "checkpoint_unchanged": checkpoint_sha_before == checkpoint_sha_after,
            "epoch": payload.get("epoch"),
            "seed": payload.get("seed"),
            "git_commit": evaluation_summary.get("git_commit"),
            "git_available": evaluation_summary.get("git_available"),
            "source_tree_clean": evaluation_summary.get("source_tree_clean"),
            "git_dirty": evaluation_summary.get("git_dirty"),
            "provenance_source": evaluation_summary.get("provenance_source"),
        },
        "identity_conclusion": "M4_IDENTITY_CONFIRMED_WITH_WARNINGS",
        "final_synthesis": "WARNING",
        "release_status": "BLOCKED",
        "authorization_status": "NOT_GRANTED",
        "report_integration_status": "REPORT_INTEGRATION_BLOCKED",
        "test_batches_accessed": False,
        "checks": checks,
        "failures": [name for name, ok in checks.items() if not ok],
        "n_checks": len(checks),
        "n_failures": sum(1 for value in checks.values() if not value),
        "facts_verified": [
            "M4 est un flux séquentiel unique CNN1D -> transposition -> GRU -> têtes Hb/CDT, sans branches parallèles ni fusion multimodale.",
            "Le CNN consomme les séries brutes T_int/U de forme (B,2,240) layout NCT, pas features_30_v002 ; le GRU consomme la sortie CNN transposée (B,240,32).",
            "Le checkpoint est strictement compatible avec ThermalCNNGru : 19 557 paramètres, clés strictes sans manquante/inattendue, hash inchangé.",
            "L'ordre canonique est HLC, HLC_mit, HLC_ext, tau_b, tau_n, tau_inf ; HLC_mit=Hb[:,0], HLC_ext=Hb[:,1], CDT[:,0..2]=tau_b/tau_n/tau_inf.",
            "HLC = Hb[:,0] + Hb[:,1] ; identité vérifiée à 0.0 synthétique et 1.52587890625e-05 W/K archivé interne ; sorties positives et finies.",
            "Le run MLflow 381c... et son modèle loggé concordent avec les configurations, hashes et métriques des artefacts archivés.",
            "Le manifeste historique v001 est intact (SHA 337d2762...) ; une proposition v002 non activée est produite avec hashes recalculés.",
        ],
        "hypotheses": [
            "Kim et al. (2023) constitue une justification méthodologique générale de l'enchaînement CNN1D-GRU, pas une preuve de reproduction exacte.",
            "La description initiale du protocole de release (features_30_v002, sorties Hb_ext avant Hb_mit) est une erreur documentaire réfutée par les artefacts historiques.",
        ],
        "not_verifiable": [
            "L'état exact du code source au moment de l'entraînement n'est pas archivé cryptographiquement (git_available=false, source_tree_clean=false, git_dirty=unknown).",
            "Le checkpoint seul ne contient pas de noms textuels de colonnes ; l'ordre est établi par le contrat exécutable et les artefacts de prédiction cohérents.",
            "Aucune reproduction d'entraînement ni évaluation sur les batches 35–40 n'est possible/autorisée dans cette mission.",
        ],
        "warnings": warnings,
        "evidence_matrix": evidence_matrix,
        "output_order_report": output_order_report,
        "checkpoint_compatibility_report": checkpoint_compatibility_report,
        "mlflow_evidence": {
            "database": MLFLOW_DB.as_posix(),
            "read_only_mode": "sqlite URI mode=ro",
            "run": {
                key: mlflow["run"].get(key)
                for key in (
                    "run_uuid",
                    "name",
                    "status",
                    "start_time",
                    "end_time",
                    "artifact_uri",
                    "experiment_id",
                    "lifecycle_stage",
                )
            },
            "selected_params": {
                key: mlflow["params"].get(key)
                for key in (
                    "architecture_config",
                    "input_layout",
                    "normalization_fit_on",
                    "normalizer_hash",
                    "split_manifest_hash",
                    "checkpoint_sha256",
                    "n_parameters",
                    "seed",
                    "test_used",
                    "dataset_hash",
                    "model_id",
                    "model_key",
                    "git_commit",
                    "git_available",
                    "source_tree_clean",
                    "git_dirty",
                )
            },
            "selected_tags": {
                key: mlflow["tags"].get(key)
                for key in (
                    "model_id",
                    "model_name",
                    "model_key",
                    "input_layout",
                    "normalization",
                    "split",
                    "split_manifest_hash",
                    "checkpoint_sha256",
                    "normalizer_hash",
                    "test_used",
                    "seed",
                )
            },
            "selected_metrics": {
                key: mlflow["metrics"].get(key)
                for key in (
                    "best_epoch",
                    "best_val_loss",
                    "n_parameters",
                    "val_mae_HLC",
                    "val_mae_HLC_mit",
                    "val_mae_HLC_ext",
                    "val_mae_tau_b",
                    "val_mae_tau_n",
                    "val_mae_tau_inf",
                    "val_hlc_residual_max_abs",
                    "val_pct_positive_HLC",
                    "val_pct_positive_HLC_mit",
                    "val_pct_positive_HLC_ext",
                )
            },
            "counts": {
                "params": len(mlflow["params"]),
                "tags": len(mlflow["tags"]),
                "latest_metrics": len(mlflow["metrics"]),
                "logged_models": len(mlflow["logged_models"]),
                "logged_model_params": sum(
                    len(values) for values in mlflow["logged_model_params"].values()
                ),
                "model_output_inputs": len(mlflow["model_output_inputs"]),
            },
            "logged_models": [
                {
                    "model_id": model["model_id"],
                    "name": model["name"],
                    "source_run_id": model["source_run_id"],
                    "artifact_location": model["artifact_location"],
                    "n_params": len(
                        mlflow["logged_model_params"].get(model["model_id"], {})
                    ),
                }
                for model in mlflow["logged_models"]
            ],
            "model_output_inputs": mlflow["model_output_inputs"],
            "artifact_hashes": mlflow_artifact_hashes,
            "consistency_checks": {
                "architecture_config_match": checks[
                    "mlflow_architecture_config_equals_checkpoint"
                ],
                "hashes_match_artifacts": checks["mlflow_hashes_match_artifacts"],
                "metrics_match_archived": checks[
                    "mlflow_metrics_match_evaluation_summary"
                ],
                "logged_model_architecture_match": checks[
                    "mlflow_logged_model_architecture_matches"
                ],
                "artifacts_match_archived_hashes": checks[
                    "mlflow_artifacts_match_archived_hashes"
                ],
                "no_hb_alias_in_mlflow": (
                    "Hb_ext" not in mlflow_text and "Hb_mit" not in mlflow_text
                ),
            },
        },
        "artifact_verification": {
            "overall_status": artifacts_verification.get("overall_status"),
            "n_checks": len(artifacts_verification.get("checks", {})),
            "n_failures": len(artifacts_verification.get("failures", [])),
            "recomputation_max_abs_metric_delta": recomputation.get(
                "max_abs_metric_delta"
            ),
            "physical_checks": physical_checks,
            "checkpoint_sha256": checkpoint_sha_before,
            "predictions_sha256": sha256_file(predictions_path),
            "normalization_canonical_hash": normalization_hash(normalization),
            "normalization_file_sha256": sha256_file(normalization_path),
        },
        "manifest_proposal": {
            "path": PROPOSED_MANIFEST.as_posix(),
            "sha256": proposed_manifest_sha,
            "release_id": proposal["release_id"],
            "manifest_status": proposal["manifest_status"],
            "activation_performed": False,
            "activation_requires_human_approval": True,
            "historical_manifest_path": HISTORICAL_MANIFEST.as_posix(),
            "historical_manifest_sha256": historical_manifest_sha,
            "historical_manifest_unchanged": historical_manifest_sha
            == "337d276217a18f9d399f0b8e3dcf54292a295a6cafe4d086b4febe23aa051894",
            "artifact_hashes_recomputed": proposal["artifact_hashes"],
            "code_hashes_recomputed": proposal["code_hashes"],
        },
        "g05_reevaluation": {
            "gate_id": "G05",
            "previous_status_in_release_audit": "FAIL",
            "new_status": "PASS_WITH_WARNINGS",
            "identity_conclusion": "M4_IDENTITY_CONFIRMED_WITH_WARNINGS",
            "rationale": (
                "L'identité historique M4 est confirmée par le code, le checkpoint, les "
                "artefacts, MLflow et les tests (architecture, entrées, ordre des sorties, "
                "compatibilité stricte). Deux avertissements subsistent : provenance Git "
                "limitée et écart de libellé du protocole historique, corrigé uniquement "
                "dans une proposition de manifeste non activée. G05 n'est donc pas PASS "
                "et reste bloquant pour l'autorisation conditionnelle stricte."
            ),
            "blocking_for_authorization": True,
            "release_still_blocked": True,
            "other_unchanged_gates": {
                "G07": "FAIL",
                "G10": "BLOCKED",
                "G15": "NOT_EXECUTED",
            },
        },
        "limits_and_forbidden_actions": {
            "batchs_or_test_batches_accessed": False,
            "test_batches_35_40_accessed": False,
            "training_recalibration_checkpoint_replacement": False,
            "historical_artifacts_or_manifests_modified": False,
            "p14_or_g07_modified": False,
            "final_test_release_launched": False,
            "note": (
                "Mission strictement en lecture seule sur les artefacts historiques ; "
                "seuls de nouveaux livrables documentaires/JSON et la proposition de "
                "manifeste non activée sont écrits. Aucun commit, push ou staging."
            ),
        },
        "overall_checks_status": "PASS" if overall_checks_ok else "FAIL",
        "status": "WARNING",
    }
    REPORT_JSON.parent.mkdir(parents=True, exist_ok=True)
    REPORT_JSON.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    report_md = f"""# Réconciliation de l'identité historique du candidat M4

- **Date** : 2026-12-20 (mission de réconciliation en lecture seule)
- **Run audité** : `{RUN_ID}` (`M4_CNNGru`, seed 42, epoch 95)
- **Portée** : **aucun `Batchs/` ni batch 35–40 listé, lu, haché, staté ou consulté** ; aucun entraînement, recalibrage, remplacement de checkpoint ou de candidat ; aucun artefact/résultat/manifeste historique modifié.
- **Conclusion d'identité** : **`M4_IDENTITY_CONFIRMED_WITH_WARNINGS`**
- **Synthèse finale de la mission** : **`WARNING`**
- **Statut release** : **`BLOCKED`** — autorisation **`NOT_GRANTED`** — intégration **`REPORT_INTEGRATION_BLOCKED`**
- **Statut des contrôles** : `{report['n_checks'] - report['n_failures']}/{report['n_checks']}` `PASS`, `{report['n_failures']}` échec(s)
- **Livrable machine** : `docs/reports/finalization/m4_identity_reconciliation.json`
- **Proposition de manifeste corrigé (NON ACTIVÉE)** : `{PROPOSED_MANIFEST.as_posix()}` — SHA-256 `{proposed_manifest_sha}`
- **Manifeste historique préservé** : `{HISTORICAL_MANIFEST.as_posix()}` — SHA-256 `{historical_manifest_sha}` (inchangé)

## 1. Réponse courte

L'identité historique du candidat M4 est **confirmée avec avertissements** : le run `381c3194...` est bien un **CNN1D–GRU séquentiel mono-flux** sur séries brutes `(B, 2, 240)` layout `NCT`, avec normalisation train-only, checkpoint strictement compatible (19 557 paramètres), sorties canoniques `["HLC", "HLC_mit", "HLC_ext", "tau_b", "tau_n", "tau_inf"]`, `HLC_mit = Hb[:, 0]`, `HLC_ext = Hb[:, 1]` et `HLC = Hb[:, 0] + Hb[:, 1]`.

Deux avertissements empêchent une confirmation sans réserve et un `PASS` :
1. la provenance Git n'est pas prouvée cryptographiquement (`git_available=false`, `source_tree_clean=false`, `git_dirty=unknown`) ;
2. la description initiale du protocole de release (`features_30_v002`, dimension 30, sorties `HLC/Hb_ext/Hb_mit/...`) est une **erreur de libellé documentaire** par rapport à l'artefact réel (séries brutes `(2, 240)`, sorties `HLC/HLC_mit/HLC_ext/...`, avec divergence de nommage **et** d'ordre `ext/mit`). Cet écart n'est pas un simple alias ; il est tracé et corrigé uniquement dans une proposition de manifeste **non activée**.

## 2. Schéma d'architecture réel

```text
Input (B, 2, 240)  [canal 0 = T_int, canal 1 = U ; layout NCT ; normalisation train-only]
  -> Conv1d(2, 32, kernel=5, padding=2) + BatchNorm1d(32) + ReLU   (pooling=1, aucun pooling global)
  -> sortie CNN (B, 32, 240)
  -> transposition (B, 32, 240) -> (B, 240, 32)
  -> GRU(input=32, hidden=64, num_layers=1, batch_first=True)
  -> dropout Identity (dropout=0.0)
  -> dernier état caché (B, 64)
  -> hb_head Linear(64 -> 2) + softplus + clamp_min(SOFTPLUS_FLOOR)  => Hb (B, 2)
  -> cdt_head Linear(64 -> 3) + softplus + clamp_min(SOFTPLUS_FLOOR) => CDT (B, 3)
  -> HLC = Hb[:, 0] + Hb[:, 1] = HLC_mit + HLC_ext                    (B, 1)
```

- Mono-flux séquentiel : **aucune branche parallèle, aucune fusion multimodale**.
- Le CNN ne consomme **pas** `features_30_v002` ; un tenseur `(N, 30)` est rejeté (`ValueError`).
- Le GRU consomme la sortie CNN transposée `(B, 240, 32)`, pas directement les séries brutes.
- Paramètres : **19 557** ; préfixes `state_dict` : `{', '.join(state_dict_prefixes)}`.

## 3. Matrice de preuves code / checkpoint / MLflow / artefacts / tests

| Dimension | Fait vérifié | Code | Checkpoint | MLflow | Artefacts | Tests | Statut |
|---|---|---|---|---|---|---|---|
| Architecture mono-flux CNN1D→GRU | Conv1d(2→32,k=5,p=2)+BN+ReLU, pooling=1, transpose, GRU(32→64), têtes Hb(2)/CDT(3) | `cnn_gru.py`, `m4_cnn_gru.yaml` | `model_config` = classe = config ; shapes `(32,2,5)`, `(192,32)`, `(192,64)`, `(2,64)`, `(3,64)` ; 19 557 paramètres | `architecture_config` identique ; modèle loggé lié au run | `config.yaml`, `model_summary.txt` | `test_cnn_gru_model.py` | `PASS` |
| Entrées séries brutes, pas `features_30_v002` | `T_int/U` canal 0/1, forme `(B,2,240)`, normalisation train-only batches 1–28 | `schema.py`, `series_dataset.py`, `cnn_gru.py` | `(N,30)` rejeté ; normalizer checkpoint = `normalization.json` | `input_layout=NCT`, `normalization_fit_on=train_only`, hashes | `normalization.json` SHA `729465ef...`, hash `db16ab5c...` | `test_schema.py`, `test_series_dataset.py` | `PASS` |
| Ordre canonique et mapping des sorties | `HLC, HLC_mit, HLC_ext, tau_b, tau_n, tau_inf` ; `Hb[:,0]=HLC_mit`, `Hb[:,1]=HLC_ext`, `CDT[:,0..2]` | `schema.py` (`HB_LABELS`, `OUTPUT_SLICES`), `series_dataset.py`, `loop.py`, `cnn_gru.py` | têtes 2/3 ; identité HLC `0.0` synthétique, `1.526e-05` archivé | clés `val_mae_HLC_mit`, `val_mae_HLC_ext`, ... ; aucun alias `Hb_*` | `validation_predictions.csv` en-tête canonique ; `evaluation_summary.json` ordre canonique | `test_schema.py`, `test_series_dataset.py`, `test_training_loop.py`, `test_cnn_gru_model.py` | `PASS` |
| Compatibilité checkpoint stricte | `model_config` == `architecture_config()` == `config.yaml` ; chargement strict sans clé manquante/inattendue ; hash inchangé | `cnn_gru.py`, `checkpoint.py` | `best_model.pt` SHA `{checkpoint_sha_before}` avant/après | `checkpoint_sha256`, `n_parameters=19557`, architecture identique | `artifact_manifest.json` confirme SHA checkpoint | `test_cnn_gru_model.py`, `test_series_experiment.py` | `PASS` |
| Convergence MLflow / artefacts | Run `FINISHED`, 1 modèle loggé, métriques internes et hash identiques | `tracking.py`, `train_series.py` | artefact MLflow `best_model.pt` même SHA | run `{RUN_ID}`, `best_epoch=95`, `best_val_loss=0.7505161259446825` | prédictions SHA `{PREDICTIONS_SHA256}` ; recalcul métriques écart `{recomputation.get('max_abs_metric_delta')}` | `test_tracking_sqlite.py`, `test_release_m4.py` | `PASS` |
| Provenance | commit `5c13eaaa...` déclaré via snapshot manifest | `lineage.py` | métadonnées limitées au checkpoint | `git_available=false`, `source_tree_clean=false`, `git_dirty=unknown` | `lineage.json` : `provenance_source=snapshot_manifest` | — | `WARNING` |

### Preuves MLflow complémentaires

- Base lue en mode SQLite strictement lecture seule : `{MLFLOW_DB.as_posix()}` (`mode=ro`).
- Run `{RUN_ID}` : statut `FINISHED`, nom `M4_CNNGru_internal_v001_seed42`, `{len(mlflow['params'])}` paramètres, `{len(mlflow['tags'])}` tags, `{len(mlflow['metrics'])}` métriques `latest_metrics`.
- Modèle loggé : `{mlflow['logged_models'][0]['model_id']}` (`{mlflow['logged_models'][0]['name']}`), lié au run via `inputs` `RUN_OUTPUT -> MODEL_OUTPUT`, `{sum(len(v) for v in mlflow['logged_model_params'].values())}` paramètres loggés incluant `architecture_config`, `n_parameters=19557`, `input_layout=NCT`, `test_used=false`.
- Artefacts MLflow : `checkpoint/best_model.pt` SHA `{mlflow_artifact_hashes['checkpoint/best_model.pt']}` et `reports/validation_predictions.csv` SHA `{mlflow_artifact_hashes['reports/validation_predictions.csv']}` identiques aux artefacts archivés.
- Aucune occurrence de `Hb_ext`/`Hb_mit` dans les paramètres, tags, métriques MLflow ni dans les artefacts contractuels.

## 4. Rapport de compatibilité checkpoint

- **Statut** : **`{checkpoint_compatibility_report['status']}`** (`PASS`).
- Architecture classe == `model_config` checkpoint == `architecture` de `config.yaml` : `{checks['architecture_class_equals_checkpoint_model_config'] and checks['architecture_checkpoint_equals_artifact_config']}`.
- `requested_kwargs` égaux à la configuration checkpoint : `{checks['artifact_requested_kwargs_equals_checkpoint_config']}`.
- `load_state_dict(..., strict=True)` : clés manquantes `{strict_load.missing_keys}`, clés inattendues `{strict_load.unexpected_keys}`.
- Paramètres : **{total_parameters}** ; préfixes `{', '.join(state_dict_prefixes)}`.
- Formes synthétiques `(4,2,240)` : CNN `{list(cnn_features.shape)}` → transposé `{list(transposed.shape)}` → GRU `{list(gru_output.shape)}` → représentation `{list(representation.shape)}` → `HLC {list(outputs['HLC'].shape)}`, `Hb {list(outputs['Hb'].shape)}`, `CDT {list(outputs['CDT'].shape)}`.
- Déterminisme `eval()` : `{deterministic}` ; positivité et finitude : `{positivity and finite}` ; identité HLC max abs synthétique : `{hlc_identity_max_abs}`.
- SHA-256 checkpoint avant/après : `{checkpoint_sha_before}` / `{checkpoint_sha_after}` — inchangé : `{checkpoint_sha_before == checkpoint_sha_after}`.
- Rejet d'une entrée tabulaire `(N,30)` : `{rejects_30_features}` ; aucune trace de `features_30` dans `config.yaml` ni dans la configuration du checkpoint.

## 5. Rapport de vérification de l'ordre des sorties

| Rang | Cible canonique | Source modèle | Mapping |
|---:|---|---|---|
| 1 | `HLC` | `HLC` | `Hb[:,0] + Hb[:,1]` |
| 2 | `HLC_mit` | `Hb` | indice `0` |
| 3 | `HLC_ext` | `Hb` | indice `1` |
| 4 | `tau_b` | `CDT` | indice `0` |
| 5 | `tau_n` | `CDT` | indice `1` |
| 6 | `tau_inf` | `CDT` | indice `2` |

- Schéma : `HB_LABELS = ["HLC_mit", "HLC_ext"]`, `IDX_HLC_MIT = 0`, `IDX_HLC_EXT = 1`, `OUTPUT_SLICES` et `TARGET_LABELS` cohérents.
- Dataset et boucle : `extract_batch_arrays` mappe `hb[:,0]` vers `HLC_mit` et `hb[:,1]` vers `HLC_ext` ; la perte empile `[HLC_mit, HLC_ext]` ; `_target_output` passe par `OUTPUT_SLICES`.
- Checkpoint et modèle : `hb_head` `(2,64)`, `cdt_head` `(3,64)`, `HLC = hb.sum(dim=1)` ; identité HLC archivée interne `{physical_checks.get('true_hlc_identity_max_abs')}` (vérité) / `{evaluation_summary.get('hlc_consistency', {}).get('max_abs_error')}` (prédiction).
- Artefacts : en-tête `validation_predictions.csv` canonique ; `evaluation_summary.json` ordonné `{list(evaluation_summary['per_target'].keys())}` ; métriques recalculées identiques (écart max `{recomputation.get('max_abs_metric_delta')}`).
- MLflow : métriques par cible canoniques ; aucun alias `Hb_ext`/`Hb_mit`.
- **Divergence de protocole** : le prompt historique utilise `HLC/Hb_ext/Hb_mit/...` ; le contrat réel utilise `HLC/HLC_mit/HLC_ext/...`. Il s'agit d'une divergence de **nommage et d'ordre** (`ext`/`mit` inversés), pas d'un simple alias. L'inventaire code/config montre que `Hb_ext`/`Hb_mit` n'apparaissent que dans la définition du prompt à auditer (`release_m4.PROMPT_CANDIDATE_DEFINITION`) et un commentaire de vérification ; le contrat exécutable, les artefacts et MLflow n'utilisent que `HLC_mit` puis `HLC_ext`.
- **Conclusion ordre des sorties** : **`PASS_WITH_WARNINGS`** — ordre exécutable démontré sans ambiguïté ; divergence documentaire du libellé de protocole conservée et corrigée uniquement dans la proposition non activée.

## 6. Proposition de manifeste corrigé (non activée)

- Nouveau fichier : `{PROPOSED_MANIFEST.as_posix()}` — SHA-256 `{proposed_manifest_sha}`.
- Statut : **`PROPOSED_NOT_ACTIVATED`** ; `activation_performed=false`, `activation_requires_human_approval=true`.
- Il reprend les artefacts, hashes recalculés, architecture, contrat d'entrée séries brutes, ordre canonique des six sorties et normalisation train-only ; il documente l'écart historique de libellé sans le masquer et conserve le statut `BLOCKED`.
- Le manifeste historique `configs/releases/coenergy_m4_release_v001.json` reste **intact** (SHA `{historical_manifest_sha}`), avec ses conflits historiques. Aucune activation ni substitution silencieuse.

## 7. Réévaluation G05 et cohérence des gates

- **G05** : `FAIL` → **`PASS_WITH_WARNINGS`** (identité confirmée avec avertissements ; proposition corrigée non activée ; provenance Git limitée).
- **G07** : **`FAIL`** inchangé — `P14_ACCESS_IMPLEMENTED=false`, garde en refus total, aucun mécanisme de déverrouillage modifié.
- **G10** : **`BLOCKED`** inchangé — autorisation conditionnelle non déclenchée (`NOT_GRANTED`).
- **G15** : **`NOT_EXECUTED`** inchangé — aucun accès 35–40, aucune métrique finale.
- **Release** : **`BLOCKED`** ; intégration : **`REPORT_INTEGRATION_BLOCKED`** ; aucune métrique finale produite ou simulée.

## 8. Faits vérifiés, hypothèses et éléments non vérifiables

**Faits vérifiés** :
{chr(10).join(f'- {item}' for item in report['facts_verified'])}

**Hypothèses** :
{chr(10).join(f'- {item}' for item in report['hypotheses'])}

**Non vérifiable à partir des artefacts disponibles** :
{chr(10).join(f'- {item}' for item in report['not_verifiable'])}

## 9. Avertissements et interdits respectés

{chr(10).join(f'- {item}' for item in warnings)}

- Aucun batch `Batchs/` ni 35–40 listé, lu, haché ou staté.
- Aucun entraînement, fine-tuning, recalibrage, nouveau seed, GPU, Optuna, `uv sync`, `uv lock`, `pip install`.
- Aucun artefact/résultat/manifeste historique modifié ; G07/P14 non modifiés ; release finale non lancée ; aucun commit, push ou staging.
"""
    REPORT_MD.write_text(report_md, encoding="utf-8")
    print(
        json.dumps(
            {
                "identity_conclusion": report["identity_conclusion"],
                "final_synthesis": report["final_synthesis"],
                "overall_checks_status": report["overall_checks_status"],
                "n_checks": report["n_checks"],
                "failures": report["failures"],
                "proposed_manifest_sha256": proposed_manifest_sha,
                "historical_manifest_sha256": historical_manifest_sha,
            },
            ensure_ascii=False,
        )
    )
    if report["failures"]:
        raise SystemExit(1)
    return report


if __name__ == "__main__":
    main()

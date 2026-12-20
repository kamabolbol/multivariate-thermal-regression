"""Campagne d'évaluation indépendante M0–M5 sur les batches 35–40.

Le module :
- vérifie les prérequis (verrou P13, cohorte préenregistrée, artefacts M0–M5,
  manifestes du dataset final, autorisation humaine hashée) sans ouvrir les
  batches avant validation ;
- exécute une unique passe d'inférence (aucun entraînement, aucune
  calibration, aucune sélection) sur les six batches ;
- calcule les métriques globales, par batch, la variabilité inter-batch, les
  contrôles physiques et les ressources d'inférence ;
- écrit prédictions CSV/Parquet, tables CSV, figures PNG/PDF, rapports
  Markdown/JSON, journaux, manifestes et vérification indépendante.
"""

from __future__ import annotations

import json
import math
import os
import platform
import resource
import subprocess
import sys
import time
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml

from coenergy.data.schema import (
    CONSTRAINT_TOLERANCE,
    INPUT_LABELS,
    N_PER_BATCH,
    OUTPUT_SLICES,
    TARGET_LABELS,
    TARGET_UNITS,
    T,
)
from coenergy.data.series_dataset import extract_batch_arrays
from coenergy.data.series_normalization import normalization_hash
from coenergy.evaluation.final_test_guard import (
    AUTHORIZED_BATCHES,
    AUTHORIZED_MODELS,
    FinalTestAccessError,
    authorized_final_test_session,
    sha256_file,
    validate_authorization_record,
    verify_p13_prerequisites,
)
from coenergy.evaluation.metrics import evaluate_all
from coenergy.features.extraction import extract_features
from coenergy.features.schema import FEATURE_NAMES
from coenergy.models.base import validate_model_output
from coenergy.models.factory import build_model
from coenergy.training.checkpoint import load_checkpoint

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_AUTHORIZATION_RECORD = Path(
    "configs/authorizations/final_test_campaign_m0_m5_v001.json"
)
DEFAULT_OUTPUT_DIR = Path("reports/kaggle/final_test_campaign")
CAMPAIGN_ID = "coenergy_final_test_m0_m5_campaign_v001"
CAMPAIGN_TITLE = "CoEnergy — Final Independent Test Campaign — M0-M5"
METRIC_NAMES_EXTENDED = (
    "mae",
    "mse",
    "rmse",
    "r2",
    "bias",
    "nmbe",
    "median_abs_error",
    "p90_abs_error",
    "p95_abs_error",
    "p99_abs_error",
    "max_abs_error",
    "cv_rmse",
    "residual_std",
    "relative_mae_pct",
    "pearson_true_pred",
    "std_ratio_pred_true",
    "pct_positive",
    "n",
)
PREDICTION_COLUMNS = ["batch_id", "row"] + [
    f"{kind}_{target}" for target in TARGET_LABELS for kind in ("true", "pred")
]
FEATURE_DTYPE = torch.float32
ZERO_TOLERANCE = 1e-12


def utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _sanitize_json(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _sanitize_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_json(item) for item in value]
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.floating, float)):
        numeric = float(value)
        return numeric if math.isfinite(numeric) else None
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, Path):
        return str(value)
    return value


def write_json(path: Path, payload: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = (
        json.dumps(
            _sanitize_json(payload),
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
        + "\n"
    )
    path.write_text(text, encoding="utf-8")
    return path


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def resolve_dataset_root(project_root: Path, dataset_root: str | Path | None = None) -> Path:
    if dataset_root is not None:
        return Path(dataset_root).resolve()
    env_value = os.environ.get("COENERGY_FINAL_TEST_DATASET")
    if env_value:
        return Path(env_value).expanduser().resolve()
    kaggle_mount = Path("/kaggle/input/coenergy-final-test")
    if kaggle_mount.is_dir():
        return kaggle_mount
    return (Path.home() / "kaggle_upload" / "coenergy-final-test").resolve()


def _find_run_report_dir(project_root: Path, run_id: str) -> Path:
    pattern = f"reports/kaggle/raw/*/output/coenergy_runs/reports/{run_id}"
    matches = [path for path in project_root.glob(pattern) if path.is_dir()]
    if len(matches) != 1:
        raise RuntimeError(
            f"Répertoire de run unique attendu pour {run_id} ; trouvé {len(matches)} : {matches}"
        )
    return matches[0]


def _git_snapshot(project_root: Path) -> dict[str, Any]:
    def run(*args: str) -> str:
        result = subprocess.run(
            ["git", *args], cwd=project_root, check=False, capture_output=True, text=True
        )
        return result.stdout.strip() if result.returncode == 0 else ""

    commit = run("rev-parse", "HEAD")
    branch = run("rev-parse", "--abbrev-ref", "HEAD")
    status = run("status", "--porcelain")
    return {
        "branch": branch or None,
        "commit": commit or None,
        "working_tree_dirty": bool(status),
        "status_entry_count": len(status.splitlines()) if status else 0,
    }


def collect_environment(project_root: Path, device: torch.device) -> dict[str, Any]:
    try:
        import matplotlib
        import pyarrow
        import scipy
        import seaborn
        import sklearn

        versions = {
            "torch": torch.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "pyarrow": pyarrow.__version__,
            "scikit-learn": sklearn.__version__,
            "scipy": scipy.__version__,
            "matplotlib": matplotlib.__version__,
            "seaborn": seaborn.__version__,
        }
    except Exception:  # noqa: BLE001
        versions = {
            "torch": torch.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
        }
    cpu_model = platform.processor() or "unknown"
    try:
        cpuinfo = Path("/proc/cpuinfo").read_text(encoding="utf-8")
        for line in cpuinfo.splitlines():
            if line.lower().startswith("model name"):
                cpu_model = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    total_ram_gb = None
    try:
        meminfo = Path("/proc/meminfo").read_text(encoding="utf-8")
        for line in meminfo.splitlines():
            if line.startswith("MemTotal:"):
                total_ram_gb = round(int(line.split()[1]) / (1024 * 1024), 3)
                break
    except OSError:
        pass
    gpu = {
        "available": bool(torch.cuda.is_available()),
        "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "cuda_version": torch.version.cuda,
        "vram_gb": (
            round(torch.cuda.get_device_properties(0).total_memory / 1e9, 3)
            if torch.cuda.is_available()
            else None
        ),
    }
    return {
        "schema_version": "coenergy_campaign_environment_v1",
        "collected_at_utc": utc_now(),
        "python": sys.version.split()[0],
        "executable": str(Path(sys.executable).name),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_model": cpu_model,
        "cpu_count": os.cpu_count(),
        "total_ram_gb": total_ram_gb,
        "gpu": gpu,
        "execution_device": str(device),
        "versions": versions,
        "env_flags": {
            "COENERGY_FINAL_TEST_DATASET": os.environ.get("COENERGY_FINAL_TEST_DATASET"),
            "COENERGY_CODE_ROOT": os.environ.get("COENERGY_CODE_ROOT"),
            "kaggle_input_present": Path("/kaggle/input").is_dir(),
        },
        "git": _git_snapshot(project_root),
    }


def audit_campaign_prerequisites(
    *,
    project_root: str | Path = PROJECT_ROOT,
    dataset_root: str | Path | None = None,
    authorization_record_path: str | Path = DEFAULT_AUTHORIZATION_RECORD,
    lock_path: str | Path = "configs/final_protocol.lock.json",
) -> dict[str, Any]:
    """Audit complet sans ouvrir ni lister les batches 35–40."""

    root = Path(project_root).resolve()
    record_path = Path(authorization_record_path)
    if not record_path.is_absolute():
        record_path = root / record_path
    effective_lock = Path(lock_path)
    if not effective_lock.is_absolute():
        effective_lock = root / effective_lock
    dataset = resolve_dataset_root(root, dataset_root)
    audit: dict[str, Any] = {
        "schema_version": "coenergy_campaign_audit_v1",
        "campaign_id": CAMPAIGN_ID,
        "audited_at_utc": utc_now(),
        "verdict": "AUDIT_PENDING",
        "project_root": str(root),
        "dataset_root": str(dataset),
        "batch_pt_read_during_audit": False,
    }
    lock_report = verify_p13_prerequisites(effective_lock, protocol_dir=root)
    audit["p13_lock"] = {
        **lock_report,
        "lock_path": str(effective_lock.relative_to(root))
        if effective_lock.is_relative_to(root)
        else str(effective_lock),
        "lock_sha256": sha256_file(effective_lock),
    }
    if lock_report["test_access_authorized"] is not False:
        raise FinalTestAccessError("Le verrou P13 autorise le test : audit refusé.")
    if lock_report.get("selected_candidate") is not None:
        raise FinalTestAccessError("selected_candidate non nul : benchmark M0–M5 refusé.")
    if lock_report.get("release_run_ids"):
        raise FinalTestAccessError("release_run_ids non vide : benchmark M0–M5 refusé.")

    authorization = validate_authorization_record(
        record_path,
        project_root=root,
        lock_path=effective_lock,
        dataset_root=dataset,
    )
    # La validation ci-dessus vérifie les hashes des manifestes (pas les .pt).
    audit["authorization"] = {
        "path": str(record_path.relative_to(root))
        if record_path.is_relative_to(root)
        else str(record_path),
        "sha256": sha256_file(record_path),
        "authorization_id": authorization["authorization_id"],
        "approved_at_utc": authorization["approved_at_utc"],
        "approver": authorization["approver"],
        "state": authorization["state"],
        "scope": authorization["scope"],
        "checksum": authorization["checksum"],
        "test_manifest_bundle_sha256": authorization["test_dataset"].get(
            "manifest_bundle_sha256"
        ),
        "batch_hashes": authorization["test_dataset"]["batch_sha256"],
        "manifest_files": authorization["test_dataset"]["manifest_files"],
    }
    audit["gates_legacy_release"] = json.loads(
        (root / "docs/reports/release/gates_g01_g15.json").read_text(encoding="utf-8")
    )
    audit["gates_legacy_authorization"] = json.loads(
        (root / "docs/reports/release/authorization_status.json").read_text(encoding="utf-8")
    )

    cohort_path = root / authorization["protocol"]["cohort_manifest_path"]
    cohort = json.loads(cohort_path.read_text(encoding="utf-8"))
    audit["cohort_manifest"] = {
        "path": authorization["protocol"]["cohort_manifest_path"],
        "sha256": sha256_file(cohort_path),
        "cohort_id": cohort.get("cohort_id"),
        "status": cohort.get("status"),
        "selection_policy": cohort.get("selection_policy"),
    }
    model_checks = []
    auth_models = {entry["id"]: entry for entry in authorization["models"]}
    for model_entry in cohort["models"]:
        model_id = str(model_entry["id"])
        auth_entry = auth_models[model_id]
        config_path = root / model_entry["config_path"]
        config_sha = sha256_file(config_path) if config_path.is_file() else None
        report_dir = _find_run_report_dir(root, model_entry["run_id"])
        normalization_path = report_dir / "normalization.json"
        normalization = json.loads(normalization_path.read_text(encoding="utf-8"))
        computed_norm_hash = normalization_hash(normalization)
        artifact_norm_sha = sha256_file(normalization_path)
        checkpoint_checks = []
        checkpoint_ok = True
        if model_id != "M0":
            for copy in (model_entry.get("checkpoint") or {}).get("copies", []):
                copy_path = root / copy["path"]
                exists = copy_path.is_file()
                sha = sha256_file(copy_path) if exists else None
                size_ok = exists and copy_path.stat().st_size == int(copy.get("size_bytes", -1))
                hash_ok = sha == str(copy.get("sha256"))
                checkpoint_checks.append(
                    {
                        "path": copy["path"],
                        "exists": exists,
                        "size_ok": size_ok,
                        "hash_ok": hash_ok,
                        "sha256": sha,
                    }
                )
                checkpoint_ok = checkpoint_ok and exists and size_ok and hash_ok
        normalizer_ok = (
            artifact_norm_sha == str(auth_entry["normalizer_sha256"])
            and computed_norm_hash == str(normalization.get("hash"))
            and normalization.get("metadata", {}).get("fit_on") == "train_only"
            and normalization.get("metadata", {}).get("batch_ids") == list(range(1, 29))
            and normalization.get("metadata", {}).get("n_rows_fit") == 1_260_000
            and list(normalization.get("inputs", {}).keys()) == list(INPUT_LABELS)
            and set(normalization.get("targets", {}).keys()) == set(TARGET_LABELS)
        )
        if model_entry.get("normalizer", {}).get("normalization_hash"):
            normalizer_ok = normalizer_ok and (
                computed_norm_hash
                == str(model_entry["normalizer"]["normalization_hash"])
            )
        config_ok = config_sha == str(auth_entry["config_sha256"]) == str(
            model_entry["config_sha256"]
        )
        proof_dir = root / model_entry["provenance"]["proof_directory"]
        model_checks.append(
            {
                "id": model_id,
                "model_name": model_entry["model_name"],
                "model_key": model_entry["model_key"],
                "run_id": model_entry["run_id"],
                "config_path": model_entry["config_path"],
                "config_sha256": config_sha,
                "config_ok": config_ok,
                "run_report_dir": str(report_dir.relative_to(root)),
                "normalization_path": str(normalization_path.relative_to(root)),
                "normalization_file_sha256": artifact_norm_sha,
                "normalization_hash": computed_norm_hash,
                "expected_normalization_hash": model_entry.get("normalizer", {}).get(
                    "normalization_hash"
                ),
                "normalizer_ok": normalizer_ok,
                "normalizer_fit_on": normalization.get("metadata", {}).get("fit_on"),
                "normalizer_batch_ids": normalization.get("metadata", {}).get("batch_ids"),
                "normalizer_n_rows_fit": normalization.get("metadata", {}).get("n_rows_fit"),
                "checkpoint_status": (model_entry.get("checkpoint") or {}).get("status"),
                "checkpoint_sha256": auth_entry.get("checkpoint_sha256"),
                "checkpoint_checks": checkpoint_checks,
                "checkpoint_ok": checkpoint_ok,
                "proof_directory": model_entry["provenance"]["proof_directory"],
                "proof_directory_exists": proof_dir.is_dir(),
                "parameters_total_declared": model_entry.get("parameters_total"),
                "input_contract": model_entry.get("input_contract"),
                "output_contract": model_entry.get("output_contract"),
                "features_contract": model_entry.get("features_contract"),
            }
        )
    registry_path = root / "configs/model_registry.toml"
    extension_path = root / "configs/model_registry_extensions/m5_lstm.toml"
    audit["models"] = model_checks
    audit["registry"] = {
        "primary_registry": "configs/model_registry.toml",
        "primary_sha256": sha256_file(registry_path),
        "m5_extension": "configs/model_registry_extensions/m5_lstm.toml",
        "m5_extension_present": extension_path.is_file(),
        "m5_extension_sha256": sha256_file(extension_path) if extension_path.is_file() else None,
    }
    audit["dataset_manifest_audit"] = {
        "manifest_files": authorization["test_dataset"]["manifest_files"],
        "manifest_bundle_sha256": authorization["test_dataset"]["manifest_bundle_sha256"],
        "n_files_declared": authorization["test_dataset"]["n_files"],
        "total_bytes_declared": authorization["test_dataset"]["total_bytes"],
        "batches_declared": authorization["test_dataset"]["batches"],
        "dataset_metadata": json.loads(
            (dataset / "manifests/dataset-metadata.json").read_text(encoding="utf-8")
        ),
        "split_manifest": json.loads(
            (dataset / "manifests/split.json").read_text(encoding="utf-8")
        ),
    }
    audit["environment"] = collect_environment(
        root, torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    failures = []
    if not all(item["config_ok"] for item in model_checks):
        failures.append("model_config_hash_mismatch")
    if not all(item["normalizer_ok"] for item in model_checks):
        failures.append("model_normalizer_mismatch")
    if not all(item["checkpoint_ok"] for item in model_checks):
        failures.append("model_checkpoint_mismatch")
    if not all(item["proof_directory_exists"] for item in model_checks):
        failures.append("model_proof_directory_missing")
    metadata = audit["dataset_manifest_audit"]["dataset_metadata"]
    if metadata.get("isPrivate") is not True:
        failures.append("final_test_dataset_not_private")
    if metadata.get("id") != "boulbebabouchelliga/coenergy-final-test":
        failures.append("final_test_dataset_id_mismatch")
    split = audit["dataset_manifest_audit"]["split_manifest"]
    test_group = (split.get("groups") or {}).get("test") or {}
    expected_n_files = int(authorization["test_dataset"]["n_files"])
    expected_total_bytes = int(authorization["test_dataset"]["total_bytes"])
    if (
        test_group.get("n_files") != expected_n_files
        or int(test_group.get("bytes", 0)) != expected_total_bytes
    ):
        failures.append("final_test_split_manifest_mismatch")
    audit["audit_failures"] = failures
    audit["verdict"] = "AUDIT_COMPLETE" if not failures else "AUDIT_FAILED"
    if failures:
        raise FinalTestAccessError(f"Audit préalable échoué : {failures}")
    return audit


def load_campaign_models(
    *,
    project_root: str | Path = PROJECT_ROOT,
    authorization_record_path: str | Path = DEFAULT_AUTHORIZATION_RECORD,
    device: str | torch.device | None = None,
) -> dict[str, Any]:
    root = Path(project_root).resolve()
    record_path = Path(authorization_record_path)
    if not record_path.is_absolute():
        record_path = root / record_path
    record = validate_authorization_record(record_path, project_root=root)
    auth_models = {entry["id"]: entry for entry in record["models"]}
    cohort_path = root / record["protocol"]["cohort_manifest_path"]
    cohort = json.loads(cohort_path.read_text(encoding="utf-8"))
    cohort_models = {entry["id"]: entry for entry in cohort["models"]}
    resolved_device = torch.device(
        device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    specs: dict[str, Any] = {}
    for model_id in AUTHORIZED_MODELS:
        entry = cohort_models[model_id]
        auth_entry = auth_models[model_id]
        report_dir = _find_run_report_dir(root, entry["run_id"])
        config_path = root / entry["config_path"]
        config_sha = sha256_file(config_path)
        if config_sha != str(auth_entry["config_sha256"]):
            raise RuntimeError(f"Config altérée pour {model_id}.")
        config_payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        normalization_path = report_dir / "normalization.json"
        normalization_sha = sha256_file(normalization_path)
        if normalization_sha != str(auth_entry["normalizer_sha256"]):
            raise RuntimeError(f"Normalizer altéré pour {model_id}.")
        normalization = json.loads(normalization_path.read_text(encoding="utf-8"))
        computed_hash = normalization_hash(normalization)
        if computed_hash != str(normalization.get("hash")):
            raise RuntimeError(f"Hash interne normalizer incohérent pour {model_id}.")
        targets = normalization["targets"]
        hb_means = (
            float(targets["HLC_mit"]["mean"]),
            float(targets["HLC_ext"]["mean"]),
        )
        cdt_means = (
            float(targets["tau_b"]["mean"]),
            float(targets["tau_n"]["mean"]),
            float(targets["tau_inf"]["mean"]),
        )
        checkpoint_payload = None
        checkpoint_path = None
        if model_id != "M0":
            copies = (entry.get("checkpoint") or {}).get("copies") or []
            if not copies:
                raise RuntimeError(f"Aucune copie de checkpoint pour {model_id}.")
            checkpoint_path = root / copies[0]["path"]
            if not checkpoint_path.is_file():
                raise RuntimeError(f"Checkpoint introuvable pour {model_id}: {checkpoint_path}")
            ckpt_sha = sha256_file(checkpoint_path)
            if ckpt_sha != str(auth_entry["checkpoint_sha256"]):
                raise RuntimeError(f"Checkpoint hash non conforme pour {model_id}.")
            checkpoint_payload = load_checkpoint(checkpoint_path, map_location="cpu")
        model_key = str(entry["model_key"])
        if model_id == "M0":
            kwargs = {
                "hlc_mit_mean": hb_means[0],
                "hlc_ext_mean": hb_means[1],
                "tau_b_mean": cdt_means[0],
                "tau_n_mean": cdt_means[1],
                "tau_inf_mean": cdt_means[2],
            }
            contract_shape = (30,)
            layout = "none"
            input_shape = (2, 30)
        elif model_id == "M1":
            model_cfg = checkpoint_payload["model_config"]
            kwargs = {
                "input_dim": int(model_cfg["input_dim"]),
                "hidden_dims": [int(v) for v in model_cfg["hidden_dims"]],
                "hb_dim": int(model_cfg["hb_dim"]),
                "cdt_dim": int(model_cfg["cdt_dim"]),
                "hb_means": hb_means,
                "cdt_means": cdt_means,
            }
            contract_shape = None
            layout = "tabular"
            input_shape = (2, 30)
        elif model_id == "M2":
            model_cfg = checkpoint_payload["model_config"]
            kwargs = {
                "input_channels": int(model_cfg["input_channels"]),
                "sequence_length": int(model_cfg["sequence_length"]),
                "conv_channels": [int(v) for v in model_cfg["conv_channels"]],
                "kernels": [int(v) for v in model_cfg["kernels"]],
                "paddings": [int(v) for v in model_cfg["paddings"]],
                "pool_sizes": [
                    None if value is None else int(value)
                    for value in model_cfg["pool_sizes"]
                ],
                "activation": str(model_cfg.get("activation", "relu")),
                "dropout": float(model_cfg.get("dropout", 0.0)),
                "hb_dim": int(model_cfg["hb_dim"]),
                "cdt_dim": int(model_cfg["cdt_dim"]),
                "hb_means": hb_means,
                "cdt_means": cdt_means,
            }
            contract_shape = None
            layout = "NCT"
            input_shape = (2, 240)
        elif model_id == "M3":
            model_cfg = checkpoint_payload["model_config"]
            kwargs = {
                "input_channels": int(model_cfg["input_channels"]),
                "sequence_length": int(model_cfg["sequence_length"]),
                "hidden_size": int(model_cfg["hidden_size"]),
                "num_layers": int(model_cfg["num_layers"]),
                "dropout": float(model_cfg.get("dropout", 0.0)),
                "hb_dim": int(model_cfg["hb_dim"]),
                "cdt_dim": int(model_cfg["cdt_dim"]),
                "hb_means": hb_means,
                "cdt_means": cdt_means,
            }
            contract_shape = None
            layout = "NTC"
            input_shape = (240, 2)
        elif model_id == "M4":
            model_cfg = checkpoint_payload["model_config"]
            encoder_cfg = model_cfg["encoder"]
            kwargs = {
                "input_channels": int(model_cfg["input_channels"]),
                "sequence_length": int(model_cfg["sequence_length"]),
                "conv_channels": [int(v) for v in encoder_cfg["conv_channels"]],
                "kernels": [int(v) for v in encoder_cfg["kernels"]],
                "paddings": [int(v) for v in encoder_cfg["paddings"]],
                "pool_sizes": [int(v) for v in encoder_cfg["pool_sizes"]],
                "activation": str(encoder_cfg.get("activation", "relu")),
                "dropout": float(model_cfg.get("dropout", 0.0)),
                "hidden_size": int(model_cfg["hidden_size"]),
                "num_layers": int(model_cfg["num_layers"]),
                "hb_dim": int(model_cfg["hb_dim"]),
                "cdt_dim": int(model_cfg["cdt_dim"]),
                "hb_means": hb_means,
                "cdt_means": cdt_means,
            }
            contract_shape = None
            layout = "NCT"
            input_shape = (2, 240)
        elif model_id == "M5":
            model_cfg = checkpoint_payload["model_config"]
            kwargs = {
                "input_channels": int(model_cfg["input_channels"]),
                "sequence_length": int(model_cfg["sequence_length"]),
                "hidden_size": int(model_cfg["hidden_size"]),
                "num_layers": int(model_cfg["num_layers"]),
                "dropout": float(model_cfg.get("dropout", 0.0)),
                "bidirectional": bool(model_cfg.get("bidirectional", False)),
                "hb_dim": int(model_cfg["hb_dim"]),
                "cdt_dim": int(model_cfg["cdt_dim"]),
                "hb_means": hb_means,
                "cdt_means": cdt_means,
            }
            contract_shape = None
            layout = "NTC"
            input_shape = (240, 2)
        else:  # pragma: no cover - garde-fou
            raise RuntimeError(f"Modèle non supporté : {model_id}")

        model = build_model(
            model_key,
            device=resolved_device,
            validate=True,
            contract_input_shape=contract_shape,
            **kwargs,
        )
        if checkpoint_payload is not None:
            try:
                model.load_state_dict(checkpoint_payload["model_state_dict"], strict=True)
            except RuntimeError as exc:
                raise RuntimeError(f"Chargement strict impossible pour {model_id}: {exc}") from exc
        model.eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        parameter_count = int(sum(parameter.numel() for parameter in model.parameters()))
        specs[model_id] = {
            "id": model_id,
            "name": str(entry["model_name"]),
            "model_key": model_key,
            "model": model,
            "normalization": normalization,
            "normalization_hash": computed_hash,
            "normalization_file_sha256": normalization_sha,
            "config_path": str(entry["config_path"]),
            "config_sha256": config_sha,
            "checkpoint_path": str(checkpoint_path.relative_to(root))
            if checkpoint_path is not None
            else None,
            "checkpoint_sha256": auth_entry.get("checkpoint_sha256"),
            "run_id": str(entry["run_id"]),
            "normalization_path": str(normalization_path.relative_to(root)),
            "checkpoint_metadata": {
                "epoch": checkpoint_payload.get("epoch") if checkpoint_payload else None,
                "seed": checkpoint_payload.get("seed") if checkpoint_payload else None,
                "best_val_loss": checkpoint_payload.get("best_val_loss")
                if checkpoint_payload
                else None,
                "git_commit": checkpoint_payload.get("git_commit") if checkpoint_payload else None,
            },
            "parameters_total": parameter_count,
            "parameters_total_declared": entry.get("parameters_total"),
            "layout": layout,
            "input_shape": list(input_shape),
            "input_contract": {
                "layout": layout,
                "shape": list(input_shape),
                "input_labels": list(INPUT_LABELS),
                "channels": ["T_int", "U"],
                "sequence_length": T,
            },
            "output_contract": {
                "targets_order": list(TARGET_LABELS),
                "units": dict(TARGET_UNITS),
                "hlc_identity": "HLC = HLC_mit + HLC_ext",
                "positivity_required": True,
                "positivity_tolerance": CONSTRAINT_TOLERANCE,
            },
            "features_contract": entry.get("features_contract"),
            "architecture_config": model.architecture_config(),
            "config_payload": config_payload,
        }
    return {
        "schema_version": "coenergy_campaign_loaded_models_v1",
        "device": str(resolved_device),
        "models": specs,
        "authorization_record_path": str(record_path),
    }


def _outputs_to_predictions(
    outputs: Mapping[str, torch.Tensor],
    *,
    start: int,
    end: int,
    predictions: Mapping[str, np.ndarray],
) -> None:
    validate_model_output(outputs, batch_size=end - start)
    for target in TARGET_LABELS:
        source, column = OUTPUT_SLICES[target]
        values = outputs[source].detach().cpu()
        selected = values.squeeze(1) if column is None else values[:, column]
        predictions[target][start:end] = selected.numpy().astype(np.float64)


@torch.no_grad()
def predict_series_batch(
    spec: Mapping[str, Any],
    series: torch.Tensor,
    *,
    device: torch.device,
) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """Inférence d'un modèle sur un batch canonique ``(N, 2, 240)``."""

    model = spec["model"]
    model.eval()
    n_rows = int(series.shape[0])
    predictions = {
        target: np.empty(n_rows, dtype=np.float64) for target in TARGET_LABELS
    }
    model_id = spec["id"]
    normalization = spec["normalization"]
    started = time.perf_counter()
    if model_id == "M0":
        chunk_size = 8192
        for start in range(0, n_rows, chunk_size):
            end = min(start + chunk_size, n_rows)
            dummy = torch.zeros((end - start, 30), dtype=torch.float32, device=device)
            outputs = model(dummy)
            _outputs_to_predictions(outputs, start=start, end=end, predictions=predictions)
    elif model_id == "M1":
        chunk_size = 4096
        feature_stats = normalization["features"]
        feature_names = list(feature_stats["names"])
        if tuple(feature_names) != tuple(FEATURE_NAMES):
            raise RuntimeError("Ordre des features M1 différent de features_30_v002.")
        mean = torch.tensor(feature_stats["mean"], dtype=torch.float32)
        std = torch.tensor(feature_stats["std"], dtype=torch.float32)
        temperature = series[:, 0, :].detach().cpu()
        power = series[:, 1, :].detach().cpu()
        for start in range(0, n_rows, chunk_size):
            end = min(start + chunk_size, n_rows)
            features = extract_features(
                temperature[start:end].to(FEATURE_DTYPE), power[start:end].to(FEATURE_DTYPE)
            )
            matrix = torch.stack([features[name] for name in FEATURE_NAMES], dim=1)
            standardized = ((matrix - mean) / std).to(device)
            outputs = model(standardized)
            _outputs_to_predictions(outputs, start=start, end=end, predictions=predictions)
    else:
        chunk_size = 512 if model_id in {"M2", "M4"} else 1024
        input_stats = normalization["inputs"]
        means = torch.tensor(
            [float(input_stats[label]["mean"]) for label in INPUT_LABELS],
            dtype=torch.float32,
            device=device,
        ).view(1, -1, 1)
        scales = torch.tensor(
            [float(input_stats[label]["std"]) for label in INPUT_LABELS],
            dtype=torch.float32,
            device=device,
        ).view(1, -1, 1)
        layout = spec["layout"]
        for start in range(0, n_rows, chunk_size):
            end = min(start + chunk_size, n_rows)
            chunk = series[start:end].to(dtype=torch.float32, device=device)
            normalized = (chunk - means) / scales
            if layout == "NTC":
                normalized = normalized.transpose(1, 2).contiguous()
            outputs = model(normalized)
            _outputs_to_predictions(outputs, start=start, end=end, predictions=predictions)
    elapsed = time.perf_counter() - started
    return predictions, {"seconds": float(elapsed)}


def preflight_models(
    *,
    models: Mapping[str, Any],
    seed: int = 42,
    sample_size: int = 4,
) -> dict[str, Any]:
    """Préflight synthétique des six modèles sans aucun batch réel."""

    device = torch.device(models["device"])
    checks: dict[str, Any] = {}
    generator = torch.Generator(device="cpu").manual_seed(seed)
    synthetic_series = torch.randn((sample_size, 2, T), generator=generator, dtype=torch.float32)
    synthetic_series = (synthetic_series * 0.5 + 1.0).clamp_min(0.01)
    for model_id in AUTHORIZED_MODELS:
        spec = models["models"][model_id]
        first, _ = predict_series_batch(spec, synthetic_series, device=device)
        second, _ = predict_series_batch(spec, synthetic_series, device=device)
        finite = all(np.isfinite(values).all() for values in first.values())
        positive = all(float(values.min()) >= 0.0 for values in first.values())
        deterministic = all(np.array_equal(first[t], second[t]) for t in TARGET_LABELS)
        identity = float(
            np.max(np.abs(first["HLC"] - (first["HLC_mit"] + first["HLC_ext"])))
        )
        shapes_ok = all(first[t].shape == (sample_size,) for t in TARGET_LABELS)
        checks[model_id] = {
            "status": "PASS"
            if finite and positive and deterministic and identity <= CONSTRAINT_TOLERANCE and shapes_ok
            else "FAIL",
            "finite": finite,
            "positive": positive,
            "deterministic": deterministic,
            "shapes_ok": shapes_ok,
            "hlc_identity_max_abs": identity,
            "prediction_minima": {t: float(first[t].min()) for t in TARGET_LABELS},
        }
        if checks[model_id]["status"] != "PASS":
            raise RuntimeError(f"Préflight modèle {model_id} échoué : {checks[model_id]}")
    return {
        "schema_version": "coenergy_campaign_model_preflight_v1",
        "generated_at_utc": utc_now(),
        "seed": seed,
        "sample_size": sample_size,
        "synthetic_only": True,
        "test_batches_read": False,
        "models": checks,
        "status": "PASS",
    }


def _gpu_peak_mb() -> float | None:
    if not torch.cuda.is_available():
        return None
    return round(float(torch.cuda.max_memory_allocated()) / (1024 * 1024), 3)


def execute_authorized_inference(
    *,
    project_root: str | Path,
    dataset_root: str | Path,
    authorization_record_path: str | Path,
    models: Mapping[str, Any],
    access_log_dir: str | Path,
    expected_rows_per_batch: int | None = None,
) -> dict[str, Any]:
    """Exécute l'unique passe autorisée : 6 batches × 6 modèles, inférence seule."""

    root = Path(project_root).resolve()
    dataset = Path(dataset_root).resolve()
    device = torch.device(models["device"])
    expected_rows = int(
        N_PER_BATCH if expected_rows_per_batch is None else expected_rows_per_batch
    )
    started = utc_now()
    inference_started = time.perf_counter()
    truths_chunks: dict[str, list[np.ndarray]] = {t: [] for t in TARGET_LABELS}
    batch_id_chunks: list[np.ndarray] = []
    row_chunks: list[np.ndarray] = []
    preds_chunks: dict[str, dict[str, list[np.ndarray]]] = {
        model_id: {t: [] for t in TARGET_LABELS} for model_id in AUTHORIZED_MODELS
    }
    model_seconds = {model_id: 0.0 for model_id in AUTHORIZED_MODELS}
    model_batch_seconds: dict[str, dict[str, float]] = {
        model_id: {} for model_id in AUTHORIZED_MODELS
    }
    gpu_peak_by_model: dict[str, float | None] = {
        model_id: None for model_id in AUTHORIZED_MODELS
    }
    batches_summary: list[dict[str, Any]] = []
    manifest_verification: dict[str, Any] = {}
    access_journal_path = Path(access_log_dir) / "access_journal.jsonl"
    with authorized_final_test_session(
        authorization_record_path=authorization_record_path,
        dataset_root=dataset,
        project_root=root,
        log_dir=access_log_dir,
    ) as session:
        manifest_verification = session.manifest_verification
        for batch_id, batch, meta in session.iter_batches():
            batch_started = time.perf_counter()
            raw = extract_batch_arrays(batch, batch_id)
            n_rows = int(raw.length)
            if n_rows != expected_rows:
                raise RuntimeError(
                    f"Batch {batch_id} : {n_rows} lignes au lieu de {expected_rows} attendu."
                )
            series_cpu = raw.series.detach().cpu().to(dtype=torch.float32)
            truths_batch = {
                target: raw.targets_physical[target].detach().cpu().numpy().astype(np.float64)
                for target in TARGET_LABELS
            }
            for target in TARGET_LABELS:
                truths_chunks[target].append(truths_batch[target])
            batch_id_chunks.append(np.full(n_rows, batch_id, dtype=np.int64))
            row_chunks.append(np.arange(n_rows, dtype=np.int64))
            for model_id in AUTHORIZED_MODELS:
                if torch.cuda.is_available():
                    torch.cuda.reset_peak_memory_stats()
                predictions, timing = predict_series_batch(
                    models["models"][model_id], series_cpu, device=device
                )
                seconds = float(timing["seconds"])
                model_seconds[model_id] += seconds
                model_batch_seconds[model_id][str(batch_id)] = seconds
                if torch.cuda.is_available():
                    peak = _gpu_peak_mb()
                    if peak is not None:
                        previous = gpu_peak_by_model[model_id]
                        gpu_peak_by_model[model_id] = (
                            max(previous, peak) if previous is not None else peak
                        )
                for target in TARGET_LABELS:
                    preds_chunks[model_id][target].append(predictions[target])
            batches_summary.append(
                {
                    "batch_id": batch_id,
                    "n_rows": n_rows,
                    "sha256": meta["sha256"],
                    "size_bytes": meta["size_bytes"],
                    "elapsed_seconds": round(time.perf_counter() - batch_started, 3),
                    "models_inferred": list(AUTHORIZED_MODELS),
                }
            )
            del batch, raw, series_cpu, truths_batch
    inference_elapsed = time.perf_counter() - inference_started
    truths = {
        target: np.concatenate(chunks).astype(np.float64, copy=False)
        for target, chunks in truths_chunks.items()
    }
    predictions = {
        model_id: {
            target: np.concatenate(preds_chunks[model_id][target]).astype(
                np.float64, copy=False
            )
            for target in TARGET_LABELS
        }
        for model_id in AUTHORIZED_MODELS
    }
    batch_ids = np.concatenate(batch_id_chunks)
    rows = np.concatenate(row_chunks)
    total_rows = int(batch_ids.size)
    if total_rows != len(AUTHORIZED_BATCHES) * expected_rows:
        raise RuntimeError(
            f"Couverture incomplète : {total_rows} lignes au lieu de "
            f"{len(AUTHORIZED_BATCHES) * expected_rows}."
        )
    if sorted(int(v) for v in np.unique(batch_ids)) != list(AUTHORIZED_BATCHES):
        raise RuntimeError("Les batches chargés ne couvrent pas exactement 35–40.")
    cpu_peak_rss_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 3)
    resources = {
        "device": str(device),
        "total_inference_seconds": round(float(inference_elapsed), 3),
        "per_model_seconds": {
            model_id: round(model_seconds[model_id], 3) for model_id in AUTHORIZED_MODELS
        },
        "per_model_per_batch_seconds": model_batch_seconds,
        "per_model_gpu_peak_allocated_mb": gpu_peak_by_model,
        "process_cpu_peak_rss_mb": cpu_peak_rss_mb,
        "cpu_count": os.cpu_count(),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "memory_note": (
            "Pic GPU mesuré par modèle pendant l'inférence (torch.cuda.max_memory_allocated) ; "
            "pic RSS CPU global du processus. Aucune mesure mémoire n'est remplacée par zéro."
        ),
    }
    return {
        "schema_version": "coenergy_campaign_inference_result_v1",
        "campaign_id": CAMPAIGN_ID,
        "started_at_utc": started,
        "finished_at_utc": utc_now(),
        "device": str(device),
        "truths": truths,
        "predictions": predictions,
        "batch_ids": batch_ids,
        "rows": rows,
        "total_rows": total_rows,
        "batch_summary": batches_summary,
        "manifest_verification": manifest_verification,
        "access_log_dir": str(Path(access_log_dir)),
        "access_journal_path": str(access_journal_path),
        "resources": resources,
        "training_performed": False,
        "fine_tuning_performed": False,
        "calibration_performed": False,
        "model_selection_performed": False,
        "single_pass": True,
    }


def _metric_values(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    true = np.asarray(y_true, dtype=np.float64).reshape(-1)
    pred = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    n = int(true.size)
    if n == 0:
        return {name: (float("nan") if name != "n" else 0.0) for name in METRIC_NAMES_EXTENDED}
    errors = pred - true
    abs_errors = np.abs(errors)
    mse = float(np.mean(errors**2))
    rmse = float(math.sqrt(mse))
    mean_true = float(np.mean(true))
    std_true = float(np.std(true))
    std_pred = float(np.std(pred))
    ss_tot = float(np.sum((true - mean_true) ** 2))
    r2_value = float(1.0 - np.sum(errors**2) / ss_tot) if ss_tot > ZERO_TOLERANCE else float("nan")
    denominator = float(np.sum(true))
    nmbe_value = (
        100.0 * float(np.sum(true - pred)) / denominator
        if abs(denominator) > ZERO_TOLERANCE
        else float("nan")
    )
    cv_rmse_value = (
        100.0 * rmse / abs(mean_true) if abs(mean_true) > ZERO_TOLERANCE else float("nan")
    )
    relative_mae = (
        100.0 * float(np.mean(abs_errors)) / abs(mean_true)
        if abs(mean_true) > ZERO_TOLERANCE
        else float("nan")
    )
    pearson = (
        float(np.corrcoef(true, pred)[0, 1])
        if std_true > ZERO_TOLERANCE and std_pred > ZERO_TOLERANCE
        else float("nan")
    )
    std_ratio = std_pred / std_true if std_true > ZERO_TOLERANCE else float("nan")
    return {
        "mae": float(np.mean(abs_errors)),
        "mse": mse,
        "rmse": rmse,
        "r2": r2_value,
        "bias": float(np.mean(errors)),
        "nmbe": nmbe_value,
        "median_abs_error": float(np.median(abs_errors)),
        "p90_abs_error": float(np.percentile(abs_errors, 90)),
        "p95_abs_error": float(np.percentile(abs_errors, 95)),
        "p99_abs_error": float(np.percentile(abs_errors, 99)),
        "max_abs_error": float(np.max(abs_errors)),
        "cv_rmse": cv_rmse_value,
        "residual_std": float(np.std(errors)),
        "relative_mae_pct": relative_mae,
        "pearson_true_pred": pearson,
        "std_ratio_pred_true": std_ratio,
        "pct_positive": float(100.0 * np.mean(pred >= 0.0)),
        "n": float(n),
    }


def _compare_existing_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    base = evaluate_all(
        {target: y_true for target in TARGET_LABELS},
        {target: y_pred for target in TARGET_LABELS},
    )
    return {
        "mae": base["mae_HLC"],
        "rmse": base["rmse_HLC"],
        "r2": base["r2_HLC"],
        "bias": base["bias_HLC"],
        "nmbe": base["nmbe_HLC"],
    }


def compute_campaign_metrics(
    result: Mapping[str, Any],
    models: Mapping[str, Any],
) -> dict[str, Any]:
    truths = result["truths"]
    predictions = result["predictions"]
    batch_ids = np.asarray(result["batch_ids"])
    global_metrics: dict[str, dict[str, dict[str, float]]] = {}
    per_batch_metrics: dict[str, dict[str, dict[str, dict[str, float]]]] = {}
    batch_summary: dict[str, dict[str, dict[str, dict[str, float]]]] = {}
    physical_checks: dict[str, Any] = {}
    for model_id in AUTHORIZED_MODELS:
        model_preds = predictions[model_id]
        global_metrics[model_id] = {}
        per_batch_metrics[model_id] = {}
        batch_summary[model_id] = {}
        for target in TARGET_LABELS:
            global_metrics[model_id][target] = _metric_values(
                truths[target], model_preds[target]
            )
            per_batch_metrics[model_id][target] = {}
            metric_rows: dict[str, list[float]] = {
                metric_name: []
                for metric_name in METRIC_NAMES_EXTENDED
                if metric_name not in {"n", "pct_positive"}
            }
            for batch_id in AUTHORIZED_BATCHES:
                mask = batch_ids == batch_id
                metrics_batch = _metric_values(
                    truths[target][mask], model_preds[target][mask]
                )
                per_batch_metrics[model_id][target][str(batch_id)] = metrics_batch
                for metric_name, metric_values in metric_rows.items():
                    metric_values.append(float(metrics_batch[metric_name]))
            summary: dict[str, float] = {}
            for metric_name, values in metric_rows.items():
                array = np.asarray(values, dtype=np.float64)
                finite = np.isfinite(array)
                if not finite.any():
                    summary[f"{metric_name}_mean"] = float("nan")
                    summary[f"{metric_name}_std"] = float("nan")
                    summary[f"{metric_name}_min"] = float("nan")
                    summary[f"{metric_name}_max"] = float("nan")
                    summary[f"{metric_name}_cv_pct"] = float("nan")
                else:
                    mean = float(np.nanmean(array))
                    std = float(np.nanstd(array))
                    summary[f"{metric_name}_mean"] = mean
                    summary[f"{metric_name}_std"] = std
                    summary[f"{metric_name}_min"] = float(np.nanmin(array))
                    summary[f"{metric_name}_max"] = float(np.nanmax(array))
                    summary[f"{metric_name}_cv_pct"] = (
                        100.0 * std / abs(mean)
                        if abs(mean) > ZERO_TOLERANCE
                        else float("nan")
                    )
                summary[f"{metric_name}_n_nan_batches"] = int((~finite).sum())
            batch_summary[model_id][target] = summary

        # Physical checks on concatenated rows.
        non_finite = int(
            sum(
                int(np.size(values) - np.isfinite(values).sum())
                for values in [*truths.values(), *model_preds.values()]
            )
        )
        positivity = {
            target: float(100.0 * np.mean(model_preds[target] >= 0.0))
            for target in TARGET_LABELS
        }
        min_pred = {
            target: float(np.min(model_preds[target])) for target in TARGET_LABELS
        }
        max_pred = {
            target: float(np.max(model_preds[target])) for target in TARGET_LABELS
        }
        hlc_error = np.abs(
            model_preds["HLC"]
            - (model_preds["HLC_mit"] + model_preds["HLC_ext"])
        )
        true_hlc_error = np.abs(
            truths["HLC"] - (truths["HLC_mit"] + truths["HLC_ext"])
        )
        duplicates = int(
            pd.DataFrame({"batch_id": batch_ids, "row": np.asarray(result["rows"])})
            .duplicated(subset=["batch_id", "row"])
            .sum()
        )
        physical_checks[model_id] = {
            "rows": int(batch_ids.size),
            "batches": sorted(int(v) for v in np.unique(batch_ids)),
            "n_rows_per_batch_expected": N_PER_BATCH,
            "duplicates_batch_row": duplicates,
            "non_finite_count": non_finite,
            "positivity_fraction_pct": positivity,
            "positivity_min_prediction": min_pred,
            "positivity_max_prediction": max_pred,
            "positivity_ok": all(value == 100.0 for value in positivity.values()),
            "hlc_identity_max_abs": float(hlc_error.max()),
            "hlc_identity_mae": float(hlc_error.mean()),
            "hlc_identity_violation_rate": float((hlc_error >= CONSTRAINT_TOLERANCE).mean()),
            "hlc_identity_tolerance": CONSTRAINT_TOLERANCE,
            "hlc_identity_ok": bool(hlc_error.max() < CONSTRAINT_TOLERANCE),
            "true_hlc_identity_max_abs": float(true_hlc_error.max()),
        }
    return {
        "global": global_metrics,
        "per_batch": per_batch_metrics,
        "batch_summary": batch_summary,
        "physical_checks": physical_checks,
    }


def _flatten_metrics_table(
    global_metrics: Mapping[str, Mapping[str, Mapping[str, float]]],
    models: Mapping[str, Any],
) -> pd.DataFrame:
    rows = []
    for model_id in AUTHORIZED_MODELS:
        spec = models["models"][model_id]
        for target in TARGET_LABELS:
            entry = {"model_id": model_id, "model_name": spec["name"], "target": target,
                     "unit": TARGET_UNITS[target]}
            entry.update(global_metrics[model_id][target])
            rows.append(entry)
    return pd.DataFrame(rows)


def _flatten_batch_metrics_table(
    per_batch_metrics: Mapping[str, Mapping[str, Mapping[str, Mapping[str, float]]]],
    models: Mapping[str, Any],
) -> pd.DataFrame:
    rows = []
    for model_id in AUTHORIZED_MODELS:
        spec = models["models"][model_id]
        for target in TARGET_LABELS:
            for batch_id in AUTHORIZED_BATCHES:
                entry = {
                    "model_id": model_id,
                    "model_name": spec["name"],
                    "target": target,
                    "unit": TARGET_UNITS[target],
                    "batch_id": batch_id,
                }
                entry.update(per_batch_metrics[model_id][target][str(batch_id)])
                rows.append(entry)
    return pd.DataFrame(rows)


def _flatten_batch_summary_table(
    batch_summary: Mapping[str, Mapping[str, Mapping[str, float]]],
    models: Mapping[str, Any],
) -> pd.DataFrame:
    rows = []
    for model_id in AUTHORIZED_MODELS:
        spec = models["models"][model_id]
        for target in TARGET_LABELS:
            entry = {
                "model_id": model_id,
                "model_name": spec["name"],
                "target": target,
                "unit": TARGET_UNITS[target],
            }
            entry.update(batch_summary[model_id][target])
            rows.append(entry)
    return pd.DataFrame(rows)


def _flatten_physical_checks_table(physical_checks: Mapping[str, Any]) -> pd.DataFrame:
    rows = []
    for model_id in AUTHORIZED_MODELS:
        check = physical_checks[model_id]
        base = {
            "model_id": model_id,
            "rows": check["rows"],
            "batches": ",".join(str(v) for v in check["batches"]),
            "duplicates_batch_row": check["duplicates_batch_row"],
            "non_finite_count": check["non_finite_count"],
            "positivity_ok": check["positivity_ok"],
            "hlc_identity_max_abs": check["hlc_identity_max_abs"],
            "hlc_identity_mae": check["hlc_identity_mae"],
            "hlc_identity_violation_rate": check["hlc_identity_violation_rate"],
            "hlc_identity_tolerance": check["hlc_identity_tolerance"],
            "hlc_identity_ok": check["hlc_identity_ok"],
            "true_hlc_identity_max_abs": check["true_hlc_identity_max_abs"],
        }
        for target in TARGET_LABELS:
            base[f"pct_positive_{target}"] = check["positivity_fraction_pct"][target]
            base[f"min_pred_{target}"] = check["positivity_min_prediction"][target]
            base[f"max_pred_{target}"] = check["positivity_max_prediction"][target]
        rows.append(base)
    return pd.DataFrame(rows)


def build_resources_table(resources: Mapping[str, Any], models: Mapping[str, Any]) -> pd.DataFrame:
    rows = []
    for model_id in AUTHORIZED_MODELS:
        spec = models["models"][model_id]
        rows.append(
            {
                "model_id": model_id,
                "model_name": spec["name"],
                "parameters_total": spec["parameters_total"],
                "parameters_total_declared": spec["parameters_total_declared"],
                "layout": spec["layout"],
                "input_shape": str(spec["input_shape"]),
                "inference_seconds_total": resources["per_model_seconds"][model_id],
                "gpu_peak_allocated_mb": resources["per_model_gpu_peak_allocated_mb"][model_id],
                "device": resources["device"],
                "gpu_name": resources["gpu_name"],
                "cpu_count": resources["cpu_count"],
                "process_cpu_peak_rss_mb": resources["process_cpu_peak_rss_mb"],
                "per_batch_seconds_json": json.dumps(
                    resources["per_model_per_batch_seconds"][model_id], sort_keys=True
                ),
            }
        )
    return pd.DataFrame(rows)


def write_predictions_and_tables(
    *,
    output_dir: str | Path,
    result: Mapping[str, Any],
    metrics_result: Mapping[str, Any],
    models: Mapping[str, Any],
) -> dict[str, Any]:
    output = Path(output_dir)
    predictions_dir = output / "predictions"
    tables_dir = output / "tables"
    predictions_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)
    batch_ids = np.asarray(result["batch_ids"])
    rows = np.asarray(result["rows"])
    truths = result["truths"]
    prediction_files: dict[str, dict[str, Any]] = {}
    for model_id in AUTHORIZED_MODELS:
        data: dict[str, Any] = {"batch_id": batch_ids, "row": rows}
        for target in TARGET_LABELS:
            data[f"true_{target}"] = truths[target]
            data[f"pred_{target}"] = result["predictions"][model_id][target]
        frame = pd.DataFrame(data, columns=PREDICTION_COLUMNS)
        csv_path = predictions_dir / f"{model_id}_predictions.csv"
        parquet_path = predictions_dir / f"{model_id}_predictions.parquet"
        frame.to_csv(csv_path, index=False, float_format="%.12g", na_rep="NaN")
        frame.to_parquet(parquet_path, index=False, compression="snappy")
        prediction_files[model_id] = {
            "csv": str(csv_path.relative_to(output)),
            "csv_sha256": sha256_file(csv_path),
            "csv_bytes": csv_path.stat().st_size,
            "parquet": str(parquet_path.relative_to(output)),
            "parquet_sha256": sha256_file(parquet_path),
            "parquet_bytes": parquet_path.stat().st_size,
            "rows": len(frame),
        }
    global_table = _flatten_metrics_table(metrics_result["global"], models)
    batch_table = _flatten_batch_metrics_table(metrics_result["per_batch"], models)
    batch_summary_table = _flatten_batch_summary_table(metrics_result["batch_summary"], models)
    physical_table = _flatten_physical_checks_table(metrics_result["physical_checks"])
    resources_table = build_resources_table(result["resources"], models)
    tables = {
        "metrics_global_by_model_target.csv": global_table,
        "metrics_by_model_batch_target.csv": batch_table,
        "metrics_interbatch_summary.csv": batch_summary_table,
        "physical_checks_by_model.csv": physical_table,
        "inference_resources.csv": resources_table,
    }
    registry_rows = []
    for model_id in AUTHORIZED_MODELS:
        spec = models["models"][model_id]
        registry_rows.append(
            {
                "model_id": model_id,
                "model_name": spec["name"],
                "model_key": spec["model_key"],
                "run_id": spec.get("run_id"),
                "config_path": spec["config_path"],
                "config_sha256": spec["config_sha256"],
                "checkpoint_path": spec["checkpoint_path"],
                "checkpoint_sha256": spec["checkpoint_sha256"],
                "normalization_path": spec.get("normalization_path"),
                "normalization_file_sha256": spec["normalization_file_sha256"],
                "normalization_hash": spec["normalization_hash"],
                "parameters_total": spec["parameters_total"],
                "layout": spec["layout"],
                "input_shape": str(spec["input_shape"]),
                "output_targets_order": ",".join(TARGET_LABELS),
                "output_units_json": json.dumps(TARGET_UNITS, sort_keys=True),
                "hlc_identity": "HLC = HLC_mit + HLC_ext",
                "positivity_required": True,
            }
        )
    tables["model_registry_campaign.csv"] = pd.DataFrame(registry_rows)
    batch_verification_table = pd.DataFrame(
        [
            {
                "batch_id": entry["batch_id"],
                "n_rows": entry["n_rows"],
                "sha256": entry["sha256"],
                "size_bytes": entry["size_bytes"],
                "elapsed_seconds": entry["elapsed_seconds"],
                "models_inferred": ",".join(entry["models_inferred"]),
            }
            for entry in result["batch_summary"]
        ]
    )
    tables["batch_verification.csv"] = batch_verification_table
    table_manifest: dict[str, dict[str, Any]] = {}
    for name, frame in tables.items():
        path = tables_dir / name
        frame.to_csv(path, index=False, na_rep="NaN")
        table_manifest[name] = {
            "path": str(path.relative_to(output)),
            "sha256": sha256_file(path),
            "bytes": path.stat().st_size,
            "rows": len(frame),
            "columns": list(frame.columns),
        }
    return {
        "schema_version": "coenergy_campaign_predictions_tables_v1",
        "generated_at_utc": utc_now(),
        "predictions": prediction_files,
        "tables": table_manifest,
    }


def _apply_figure_style() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "figure.dpi": 120,
            "savefig.dpi": 160,
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "legend.fontsize": 7,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "axes.grid": True,
            "grid.alpha": 0.25,
        }
    )


def _figure_footer(fig: Any) -> None:
    fig.text(
        0.01,
        0.01,
        "Protocole coenergy_final_v001 — test indépendant 35–40 (300 000 lignes) — "
        "benchmark descriptif M0–M5, aucun gagnant officiel proclamé.",
        fontsize=7,
        color="#555555",
    )


def _save_figure(fig: Any, base_path: Path, manifest: dict[str, Any], title: str) -> None:
    png_path = base_path.with_suffix(".png")
    pdf_path = base_path.with_suffix(".pdf")
    fig.savefig(png_path, bbox_inches="tight", metadata={"Title": title})
    fig.savefig(pdf_path, bbox_inches="tight", metadata={"Title": title})
    manifest[base_path.name] = {
        "png": png_path.name,
        "png_sha256": sha256_file(png_path),
        "png_bytes": png_path.stat().st_size,
        "pdf": pdf_path.name,
        "pdf_sha256": sha256_file(pdf_path),
        "pdf_bytes": pdf_path.stat().st_size,
        "title": title,
    }


def generate_campaign_figures(
    *,
    output_dir: str | Path,
    result: Mapping[str, Any],
    metrics_result: Mapping[str, Any],
    models: Mapping[str, Any],
) -> dict[str, Any]:
    _apply_figure_style()
    import matplotlib.pyplot as plt

    output = Path(output_dir)
    figures_dir = output / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {}
    colors = {
        "M0": "#7f7f7f",
        "M1": "#1f77b4",
        "M2": "#ff7f0e",
        "M3": "#2ca02c",
        "M4": "#d62728",
        "M5": "#9467bd",
    }
    global_metrics = metrics_result["global"]
    per_batch = metrics_result["per_batch"]
    physical = metrics_result["physical_checks"]
    truths = result["truths"]
    predictions = result["predictions"]

    # 01–04: MAE / RMSE / R2 / bias per model and target.
    for fig_index, metric_name, label, title in (
        (1, "mae", "MAE", "MAE par modèle et cible"),
        (2, "rmse", "RMSE", "RMSE par modèle et cible"),
        (3, "r2", "R²", "R² par modèle et cible"),
        (4, "bias", "Biais moyen (prédit − réel)", "Biais moyen par modèle et cible"),
    ):
        fig, axes = plt.subplots(2, 3, figsize=(13, 7.5))
        for ax, target in zip(axes.ravel(), TARGET_LABELS, strict=True):
            values = [global_metrics[mid][target][metric_name] for mid in AUTHORIZED_MODELS]
            bars = ax.bar(
                list(AUTHORIZED_MODELS),
                values,
                color=[colors[mid] for mid in AUTHORIZED_MODELS],
            )
            ax.set_title(f"{target} — {label}")
            ax.set_xlabel("Modèle")
            ax.set_ylabel(
                f"{label} ({TARGET_UNITS[target]})"
                if metric_name != "r2"
                else "R² (sans unité)"
            )
            if metric_name == "bias":
                ax.axhline(0.0, color="black", linewidth=0.8)
            for bar, value in zip(bars, values, strict=True):
                if np.isfinite(value):
                    ax.annotate(
                        f"{value:.3g}",
                        xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                        xytext=(0, 3 if value >= 0 else -10),
                        textcoords="offset points",
                        ha="center",
                        fontsize=6,
                    )
        fig.suptitle(f"CoEnergy — {title} — test indépendant 35–40", fontsize=13)
        fig.tight_layout(rect=(0, 0.03, 1, 0.95))
        _figure_footer(fig)
        _save_figure(
            fig,
            figures_dir / f"fig{fig_index:02d}_{metric_name}_by_model_target",
            manifest,
            title,
        )
        plt.close(fig)

    # 05/05b: MAE and R2 per batch and target.
    for fig_index, metric_name, label, base_name in (
        (5, "mae", "MAE", "fig05_mae_by_batch_target"),
        (6, "r2", "R²", "fig05b_r2_by_batch_target"),
    ):
        fig, axes = plt.subplots(2, 3, figsize=(13, 7.5))
        for ax, target in zip(axes.ravel(), TARGET_LABELS, strict=True):
            for model_id in AUTHORIZED_MODELS:
                values = [
                    per_batch[model_id][target][str(batch_id)][metric_name]
                    for batch_id in AUTHORIZED_BATCHES
                ]
                ax.plot(
                    AUTHORIZED_BATCHES,
                    values,
                    marker="o",
                    linewidth=1.5,
                    color=colors[model_id],
                    label=f"{model_id} {models['models'][model_id]['name']}",
                )
            ax.set_title(f"{target} — {label} par batch")
            ax.set_xlabel("Batch de test")
            ax.set_xticks(list(AUTHORIZED_BATCHES))
            ax.set_ylabel(
                f"{label} ({TARGET_UNITS[target]})" if metric_name != "r2" else "R² (sans unité)"
            )
            ax.legend(loc="best", ncol=2)
        fig.suptitle(f"CoEnergy — {label} par batch et cible — test indépendant 35–40", fontsize=13)
        fig.tight_layout(rect=(0, 0.03, 1, 0.95))
        _figure_footer(fig)
        _save_figure(fig, figures_dir / base_name, manifest, f"{label} par batch et cible")
        plt.close(fig)

    # 07: absolute error distributions by target (boxplots, no fliers).
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.5))
    for ax, target in zip(axes.ravel(), TARGET_LABELS, strict=True):
        data = [
            np.abs(predictions[mid][target] - truths[target]) for mid in AUTHORIZED_MODELS
        ]
        ax.boxplot(data, tick_labels=list(AUTHORIZED_MODELS), showfliers=False, patch_artist=True)
        ax.set_title(f"{target} — distribution des erreurs absolues")
        ax.set_xlabel("Modèle")
        ax.set_ylabel(f"|prédit − réel| ({TARGET_UNITS[target]})")
    fig.suptitle("CoEnergy — Distribution des erreurs absolues par cible (35–40)", fontsize=13)
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    _figure_footer(fig)
    _save_figure(
        fig,
        figures_dir / "fig07_abs_error_distribution_by_target",
        manifest,
        "Distribution des erreurs absolues par cible",
    )
    plt.close(fig)

    rng = np.random.default_rng(42)

    # 08: true vs predicted, one figure per target (2x3 model panels).
    for target in TARGET_LABELS:
        fig, axes = plt.subplots(2, 3, figsize=(13, 7.5))
        true_values = truths[target]
        all_pred = np.concatenate([predictions[mid][target] for mid in AUTHORIZED_MODELS])
        low = float(min(np.min(true_values), np.min(all_pred)))
        high = float(max(np.max(true_values), np.max(all_pred)))
        if not np.isfinite(low) or not np.isfinite(high) or high <= low:
            low, high = 0.0, 1.0
        sample_size = min(5000, int(true_values.size))
        for ax, model_id in zip(axes.ravel(), AUTHORIZED_MODELS, strict=True):
            idx = rng.choice(true_values.size, size=sample_size, replace=False)
            ax.scatter(
                true_values[idx],
                predictions[model_id][target][idx],
                s=3,
                alpha=0.25,
                color=colors[model_id],
                edgecolors="none",
            )
            ax.plot([low, high], [low, high], color="black", linewidth=0.9, linestyle="--")
            ax.set_xlim(low, high)
            ax.set_ylim(low, high)
            ax.set_title(f"{model_id} {models['models'][model_id]['name']}")
            ax.set_xlabel(f"Réel {target} ({TARGET_UNITS[target]})")
            ax.set_ylabel(f"Prédit {target} ({TARGET_UNITS[target]})")
        fig.suptitle(
            f"CoEnergy — Réel vs prédit — cible {target} ({TARGET_UNITS[target]}) — test 35–40",
            fontsize=13,
        )
        fig.tight_layout(rect=(0, 0.03, 1, 0.95))
        _figure_footer(fig)
        _save_figure(
            fig,
            figures_dir / f"fig08_true_vs_pred_{target}",
            manifest,
            f"Réel vs prédit — {target}",
        )
        plt.close(fig)

    # 09: residuals vs predicted, one figure per target (2x3 model panels).
    for target in TARGET_LABELS:
        fig, axes = plt.subplots(2, 3, figsize=(13, 7.5))
        sample_size = min(5000, int(truths[target].size))
        for ax, model_id in zip(axes.ravel(), AUTHORIZED_MODELS, strict=True):
            idx = rng.choice(truths[target].size, size=sample_size, replace=False)
            residual = predictions[model_id][target][idx] - truths[target][idx]
            ax.scatter(
                predictions[model_id][target][idx],
                residual,
                s=3,
                alpha=0.25,
                color=colors[model_id],
                edgecolors="none",
            )
            ax.axhline(0.0, color="black", linewidth=0.9, linestyle="--")
            ax.set_title(f"{model_id} {models['models'][model_id]['name']}")
            ax.set_xlabel(f"Prédit {target} ({TARGET_UNITS[target]})")
            ax.set_ylabel(f"Résidu prédit − réel ({TARGET_UNITS[target]})")
        fig.suptitle(
            f"CoEnergy — Résidus vs prédit — cible {target} — test 35–40", fontsize=13
        )
        fig.tight_layout(rect=(0, 0.03, 1, 0.95))
        _figure_footer(fig)
        _save_figure(
            fig,
            figures_dir / f"fig09_residuals_{target}",
            manifest,
            f"Résidus vs prédit — {target}",
        )
        plt.close(fig)

    # 10: positivity.
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.5))
    for ax, target in zip(axes.ravel(), TARGET_LABELS, strict=True):
        values = [physical[mid]["positivity_fraction_pct"][target] for mid in AUTHORIZED_MODELS]
        bars = ax.bar(
            list(AUTHORIZED_MODELS), values, color=[colors[mid] for mid in AUTHORIZED_MODELS]
        )
        ax.set_ylim(0, 105)
        ax.axhline(100.0, color="black", linewidth=0.8, linestyle="--")
        ax.set_title(f"{target} — taux de positivité (prédit ≥ 0)")
        ax.set_xlabel("Modèle")
        ax.set_ylabel("Taux positif (%)")
        for bar, value in zip(bars, values, strict=True):
            ax.annotate(
                f"{value:.2f}%",
                xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                fontsize=6,
            )
    fig.suptitle("CoEnergy — Positivité des prédictions par modèle et cible (35–40)", fontsize=13)
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    _figure_footer(fig)
    _save_figure(
        fig,
        figures_dir / "fig10_positivity_by_model_target",
        manifest,
        "Positivité des prédictions",
    )
    plt.close(fig)

    # 11: HLC identity max abs error and violation rate.
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    max_errors = [physical[mid]["hlc_identity_max_abs"] for mid in AUTHORIZED_MODELS]
    axes[0].bar(
        list(AUTHORIZED_MODELS),
        max_errors,
        color=[colors[mid] for mid in AUTHORIZED_MODELS],
    )
    axes[0].set_yscale("log")
    axes[0].axhline(
        CONSTRAINT_TOLERANCE,
        color="black",
        linestyle="--",
        linewidth=1.0,
        label=f"tolérance {CONSTRAINT_TOLERANCE:g} W/K",
    )
    axes[0].set_title("Écart max |HLC − (HLC_mit + HLC_ext)|")
    axes[0].set_xlabel("Modèle")
    axes[0].set_ylabel("Écart absolu max (W/K, échelle log)")
    axes[0].legend()
    violation = [
        100.0 * physical[mid]["hlc_identity_violation_rate"] for mid in AUTHORIZED_MODELS
    ]
    axes[1].bar(
        list(AUTHORIZED_MODELS),
        violation,
        color=[colors[mid] for mid in AUTHORIZED_MODELS],
    )
    axes[1].set_title("Taux de violation de l'identité HLC")
    axes[1].set_xlabel("Modèle")
    axes[1].set_ylabel("Lignes ≥ tolérance (%)")
    fig.suptitle("CoEnergy — Identité physique HLC = HLC_mit + HLC_ext (35–40)", fontsize=13)
    fig.tight_layout(rect=(0, 0.04, 1, 0.93))
    _figure_footer(fig)
    _save_figure(
        fig,
        figures_dir / "fig11_hlc_identity_check",
        manifest,
        "Identité HLC",
    )
    plt.close(fig)

    # 12: performance vs parameters.
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.5))
    params = [models["models"][mid]["parameters_total"] for mid in AUTHORIZED_MODELS]
    for ax, target in zip(axes.ravel(), TARGET_LABELS, strict=True):
        mae_values = [global_metrics[mid][target]["mae"] for mid in AUTHORIZED_MODELS]
        ax.scatter(
            params,
            mae_values,
            c=[colors[mid] for mid in AUTHORIZED_MODELS],
            s=55,
        )
        for model_id, x_value, y_value in zip(
            AUTHORIZED_MODELS, params, mae_values, strict=True
        ):
            ax.annotate(f"{model_id}", (x_value, y_value), xytext=(4, 4), textcoords="offset points", fontsize=7)
        ax.set_title(f"{target} — MAE vs nombre de paramètres")
        ax.set_xlabel("Nombre de paramètres")
        ax.set_ylabel(f"MAE ({TARGET_UNITS[target]})")
    fig.suptitle("CoEnergy — Performance vs complexité paramétrique (35–40)", fontsize=13)
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    _figure_footer(fig)
    _save_figure(
        fig,
        figures_dir / "fig12_performance_vs_parameters",
        manifest,
        "Performance vs nombre de paramètres",
    )
    plt.close(fig)

    # 13: inference resources.
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    seconds = [result["resources"]["per_model_seconds"][mid] for mid in AUTHORIZED_MODELS]
    axes[0].bar(
        list(AUTHORIZED_MODELS), seconds, color=[colors[mid] for mid in AUTHORIZED_MODELS]
    )
    axes[0].set_title("Temps d'inférence total par modèle")
    axes[0].set_xlabel("Modèle")
    axes[0].set_ylabel("Secondes")
    memory = [
        result["resources"]["per_model_gpu_peak_allocated_mb"][mid]
        if result["resources"]["per_model_gpu_peak_allocated_mb"][mid] is not None
        else float("nan")
        for mid in AUTHORIZED_MODELS
    ]
    if any(np.isfinite(v) for v in memory):
        axes[1].bar(
            list(AUTHORIZED_MODELS),
            memory,
            color=[colors[mid] for mid in AUTHORIZED_MODELS],
        )
        axes[1].set_title("Pic mémoire GPU allouée par modèle")
        axes[1].set_xlabel("Modèle")
        axes[1].set_ylabel("Mémoire allouée (MiB)")
    else:
        axes[1].text(
            0.5,
            0.5,
            f"GPU indisponible\nRSS CPU max processus : "
            f"{result['resources']['process_cpu_peak_rss_mb']:.1f} MiB",
            ha="center",
            va="center",
        )
        axes[1].set_title("Mémoire mesurée")
        axes[1].set_axis_off()
    fig.suptitle("CoEnergy — Ressources d'inférence M0–M5 (35–40)", fontsize=13)
    fig.tight_layout(rect=(0, 0.04, 1, 0.93))
    _figure_footer(fig)
    _save_figure(
        fig,
        figures_dir / "fig13_inference_resources",
        manifest,
        "Ressources d'inférence",
    )
    plt.close(fig)

    # 14: inter-batch CV of MAE.
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.5))
    summary = metrics_result["batch_summary"]
    for ax, target in zip(axes.ravel(), TARGET_LABELS, strict=True):
        values = [
            summary[mid][target]["mae_cv_pct"] for mid in AUTHORIZED_MODELS
        ]
        axes_values = [0.0 if not np.isfinite(v) else float(v) for v in values]
        bars = ax.bar(
            list(AUTHORIZED_MODELS),
            axes_values,
            color=[colors[mid] for mid in AUTHORIZED_MODELS],
        )
        ax.set_title(f"{target} — CV inter-batch de la MAE")
        ax.set_xlabel("Modèle")
        ax.set_ylabel("CV (%) = 100·σ/|moyenne|")
        for bar, value in zip(bars, values, strict=True):
            text = "NaN" if not np.isfinite(value) else f"{value:.2f}%"
            ax.annotate(
                text,
                xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                fontsize=6,
            )
    fig.suptitle("CoEnergy — Variabilité inter-batch de la MAE (35–40)", fontsize=13)
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    _figure_footer(fig)
    _save_figure(
        fig,
        figures_dir / "fig14_interbatch_variability_mae_cv",
        manifest,
        "Variabilité inter-batch",
    )
    plt.close(fig)

    # 15: global synthesis dashboard.
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    heat_mae = np.array(
        [[global_metrics[mid][target]["mae"] for target in TARGET_LABELS] for mid in AUTHORIZED_MODELS]
    )
    heat_r2 = np.array(
        [[global_metrics[mid][target]["r2"] for target in TARGET_LABELS] for mid in AUTHORIZED_MODELS]
    )
    heat_bias = np.array(
        [[global_metrics[mid][target]["bias"] for target in TARGET_LABELS] for mid in AUTHORIZED_MODELS]
    )
    for ax, matrix, title, cmap in (
        (axes[0, 0], heat_mae, "MAE par modèle et cible", "viridis"),
        (axes[0, 1], heat_r2, "R² par modèle et cible", "coolwarm"),
        (axes[0, 2], heat_bias, "Biais moyen par modèle et cible", "coolwarm"),
    ):
        image = ax.imshow(matrix, aspect="auto", cmap=cmap)
        ax.set_xticks(range(len(TARGET_LABELS)), labels=TARGET_LABELS, rotation=35, ha="right")
        ax.set_yticks(range(len(AUTHORIZED_MODELS)), labels=list(AUTHORIZED_MODELS))
        ax.set_title(title)
        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                value = matrix[i, j]
                text = "NaN" if not np.isfinite(value) else f"{value:.3g}"
                ax.text(j, i, text, ha="center", va="center", fontsize=6, color="black")
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    axes[1, 0].bar(
        list(AUTHORIZED_MODELS),
        [models["models"][mid]["parameters_total"] for mid in AUTHORIZED_MODELS],
        color=[colors[mid] for mid in AUTHORIZED_MODELS],
    )
    axes[1, 0].set_title("Nombre de paramètres")
    axes[1, 0].set_xlabel("Modèle")
    axes[1, 0].set_ylabel("Paramètres")
    axes[1, 1].bar(
        list(AUTHORIZED_MODELS),
        seconds,
        color=[colors[mid] for mid in AUTHORIZED_MODELS],
    )
    axes[1, 1].set_title("Temps d'inférence total")
    axes[1, 1].set_xlabel("Modèle")
    axes[1, 1].set_ylabel("Secondes")
    hl_values = [max(1e-12, v) for v in max_errors]
    axes[1, 2].bar(
        list(AUTHORIZED_MODELS), hl_values, color=[colors[mid] for mid in AUTHORIZED_MODELS]
    )
    axes[1, 2].set_yscale("log")
    axes[1, 2].axhline(CONSTRAINT_TOLERANCE, color="black", linestyle="--", linewidth=1.0)
    axes[1, 2].set_title("Écart max identité HLC (W/K)")
    axes[1, 2].set_xlabel("Modèle")
    axes[1, 2].set_ylabel("Écart max (log)")
    fig.suptitle(
        "CoEnergy — Synthèse globale descriptive de la campagne indépendante M0–M5 (35–40)",
        fontsize=14,
    )
    fig.tight_layout(rect=(0, 0.03, 1, 0.94))
    _figure_footer(fig)
    _save_figure(
        fig,
        figures_dir / "fig15_global_dashboard",
        manifest,
        "Synthèse globale descriptive",
    )
    plt.close(fig)

    write_json(
        figures_dir / "figure_manifest.json",
        {
            "schema_version": "coenergy_campaign_figure_manifest_v1",
            "generated_at_utc": utc_now(),
            "protocol_reference": "coenergy_final_v001",
            "figures": manifest,
            "count": len(manifest),
            "source_data": "predictions par modèle calculées sur batches 35–40 (aucune figure simulée)",
        },
    )
    return {
        "schema_version": "coenergy_campaign_figures_v1",
        "generated_at_utc": utc_now(),
        "figures": manifest,
        "count": len(manifest),
        "manifest_path": "figures/figure_manifest.json",
        "manifest_sha256": sha256_file(figures_dir / "figure_manifest.json"),
    }


def independent_verify_outputs(
    *,
    output_dir: str | Path,
    results: Mapping[str, Any],
    models: Mapping[str, Any],
) -> dict[str, Any]:
    """Recalcule les métriques et contrôles depuis les fichiers sauvegardés."""

    output = Path(output_dir)
    checks: dict[str, Any] = {}
    failures: list[str] = []
    max_metric_delta = 0.0
    max_csv_parquet_delta = 0.0
    for model_id in AUTHORIZED_MODELS:
        csv_path = output / "predictions" / f"{model_id}_predictions.csv"
        parquet_path = output / "predictions" / f"{model_id}_predictions.parquet"
        frame = pd.read_parquet(parquet_path)
        columns_ok = list(frame.columns) == PREDICTION_COLUMNS
        rows_ok = len(frame) == int(results["inference"]["total_rows"])
        batch_values = sorted(int(v) for v in frame["batch_id"].unique())
        coverage_ok = batch_values == list(AUTHORIZED_BATCHES)
        duplicates = int(frame.duplicated(subset=["batch_id", "row"]).sum())
        non_finite = int(
            sum(
                int((~np.isfinite(frame[col].to_numpy(dtype=np.float64))).sum())
                for col in PREDICTION_COLUMNS[2:]
            )
        )
        csv_frame = pd.read_csv(csv_path, na_values=["NaN"])
        csv_columns_ok = list(csv_frame.columns) == PREDICTION_COLUMNS
        csv_rows_ok = len(csv_frame) == len(frame)
        delta = 0.0
        if csv_columns_ok and csv_rows_ok:
            for col in PREDICTION_COLUMNS[2:]:
                a = frame[col].to_numpy(dtype=np.float64)
                b = csv_frame[col].to_numpy(dtype=np.float64)
                finite = np.isfinite(a) & np.isfinite(b)
                if finite.any():
                    delta = max(delta, float(np.max(np.abs(a[finite] - b[finite]))))
        max_csv_parquet_delta = max(max_csv_parquet_delta, delta)
        model_checks: dict[str, Any] = {
            "columns_ok": columns_ok,
            "csv_columns_ok": csv_columns_ok,
            "csv_rows_ok": csv_rows_ok,
            "rows_ok": rows_ok,
            "n_rows": len(frame),
            "batch_coverage_ok": coverage_ok,
            "batches": batch_values,
            "duplicates_batch_row": duplicates,
            "non_finite_count": non_finite,
            "csv_parquet_max_abs_delta": delta,
        }
        if not columns_ok or not rows_ok or not coverage_ok or duplicates != 0 or non_finite != 0:
            failures.append(f"{model_id}:structural_checks_failed")
        if not csv_columns_ok or not csv_rows_ok or delta > 1e-7:
            failures.append(f"{model_id}:csv_parquet_mismatch")
        for target in TARGET_LABELS:
            true_values = frame[f"true_{target}"].to_numpy(dtype=np.float64)
            pred_values = frame[f"pred_{target}"].to_numpy(dtype=np.float64)
            recomputed = _metric_values(true_values, pred_values)
            stored = results["metrics"]["global"][model_id][target]
            for metric_name in METRIC_NAMES_EXTENDED:
                expected = float(stored[metric_name])
                actual = float(recomputed[metric_name])
                if np.isnan(expected) and np.isnan(actual):
                    continue
                delta_metric = abs(actual - expected)
                max_metric_delta = max(max_metric_delta, delta_metric)
                if not np.isclose(actual, expected, rtol=1e-9, atol=1e-9):
                    failures.append(
                        f"{model_id}:{target}:{metric_name}:delta={delta_metric}"
                    )
        hlc_error = np.abs(
            frame["pred_HLC"].to_numpy(dtype=np.float64)
            - (
                frame["pred_HLC_mit"].to_numpy(dtype=np.float64)
                + frame["pred_HLC_ext"].to_numpy(dtype=np.float64)
            )
        )
        positivity = {
            target: float(
                100.0 * np.mean(frame[f"pred_{target}"].to_numpy(dtype=np.float64) >= 0.0)
            )
            for target in TARGET_LABELS
        }
        model_checks["hlc_identity_max_abs"] = float(hlc_error.max())
        model_checks["hlc_identity_ok"] = bool(hlc_error.max() < CONSTRAINT_TOLERANCE)
        model_checks["positivity_fraction_pct"] = positivity
        model_checks["positivity_ok"] = all(v == 100.0 for v in positivity.values())
        if not model_checks["hlc_identity_ok"] or not model_checks["positivity_ok"]:
            failures.append(f"{model_id}:physical_checks_failed")
        checks[model_id] = model_checks
    report = {
        "schema_version": "coenergy_campaign_independent_verification_v1",
        "generated_at_utc": utc_now(),
        "status": "PASS" if not failures else "FAIL",
        "checks": checks,
        "failures": failures,
        "max_metric_abs_delta_from_saved_predictions": max_metric_delta,
        "max_csv_parquet_abs_delta": max_csv_parquet_delta,
        "source": "fichiers predictions CSV/Parquet sauvegardés relus après inférence",
    }
    write_json(output / "independent_verification.json", report)
    if failures:
        raise RuntimeError(f"Vérification indépendante échouée : {failures[:10]}")
    return report


def _markdown_table(headers: list[str], rows: list[list[Any]]) -> str:
    def fmt(value: Any) -> str:
        if value is None:
            return "NaN"
        if isinstance(value, float):
            return "NaN" if not math.isfinite(value) else f"{value:.6g}"
        return str(value)

    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(fmt(value) for value in row) + " |")
    return "\n".join(lines)


def write_campaign_reports(
    *,
    output_dir: str | Path,
    audit: Mapping[str, Any],
    authorization: Mapping[str, Any],
    preflight: Mapping[str, Any],
    models: Mapping[str, Any],
    result: Mapping[str, Any],
    metrics_result: Mapping[str, Any],
    prediction_manifest: Mapping[str, Any],
    figures_manifest: Mapping[str, Any],
    verification: Mapping[str, Any],
    environment: Mapping[str, Any],
    notebook_path: str | None = None,
) -> dict[str, Any]:
    output = Path(output_dir)
    generated_at = utc_now()
    global_metrics = metrics_result["global"]
    physical = metrics_result["physical_checks"]
    resources = result["resources"]
    summary_rows = []
    for model_id in AUTHORIZED_MODELS:
        spec = models["models"][model_id]
        for target in TARGET_LABELS:
            m = global_metrics[model_id][target]
            summary_rows.append(
                [
                    model_id,
                    spec["name"],
                    target,
                    TARGET_UNITS[target],
                    m["mae"],
                    m["rmse"],
                    m["r2"],
                    m["bias"],
                    m["median_abs_error"],
                    m["p95_abs_error"],
                    m["p99_abs_error"],
                    m["max_abs_error"],
                    m["pct_positive"],
                ]
            )
    summary_table = _markdown_table(
        [
            "Modèle",
            "Nom",
            "Cible",
            "Unité",
            "MAE",
            "RMSE",
            "R²",
            "Biais",
            "Médiane |err|",
            "P95 |err|",
            "P99 |err|",
            "Max |err|",
            "% positifs",
        ],
        summary_rows,
    )
    physical_rows = []
    for model_id in AUTHORIZED_MODELS:
        check = physical[model_id]
        physical_rows.append(
            [
                model_id,
                check["rows"],
                check["batches"],
                check["duplicates_batch_row"],
                check["non_finite_count"],
                check["positivity_ok"],
                check["hlc_identity_max_abs"],
                check["hlc_identity_violation_rate"],
                check["hlc_identity_ok"],
            ]
        )
    physical_table = _markdown_table(
        [
            "Modèle",
            "Lignes",
            "Batches",
            "Doublons",
            "NaN/Inf",
            "Positivité OK",
            "Écart max HLC (W/K)",
            "Taux violation HLC",
            "Identité HLC OK",
        ],
        physical_rows,
    )
    resource_rows = []
    for model_id in AUTHORIZED_MODELS:
        spec = models["models"][model_id]
        resource_rows.append(
            [
                model_id,
                spec["name"],
                spec["parameters_total"],
                spec["layout"],
                str(spec["input_shape"]),
                resources["per_model_seconds"][model_id],
                resources["per_model_gpu_peak_allocated_mb"][model_id],
            ]
        )
    resource_table = _markdown_table(
        [
            "Modèle",
            "Nom",
            "Paramètres",
            "Layout",
            "Forme entrée",
            "Temps inférence (s)",
            "Pic GPU (MiB)",
        ],
        resource_rows,
    )
    batch_rows = []
    for entry in result["batch_summary"]:
        batch_rows.append(
            [
                entry["batch_id"],
                entry["n_rows"],
                entry["sha256"],
                entry["size_bytes"],
                entry["elapsed_seconds"],
            ]
        )
    batch_table = _markdown_table(
        ["Batch", "Lignes", "SHA-256", "Octets", "Durée (s)"], batch_rows
    )
    batch_summary_rows = []
    for model_id in AUTHORIZED_MODELS:
        for target in TARGET_LABELS:
            summary = metrics_result["batch_summary"][model_id][target]
            batch_summary_rows.append(
                [
                    model_id,
                    target,
                    summary["mae_mean"],
                    summary["mae_std"],
                    summary["mae_min"],
                    summary["mae_max"],
                    summary["mae_cv_pct"],
                    summary["mae_n_nan_batches"],
                ]
            )
    batch_summary_table = _markdown_table(
        [
            "Modèle",
            "Cible",
            "MAE moyenne batchs",
            "σ batchs",
            "MAE min",
            "MAE max",
            "CV (%)",
            "Batchs NaN",
        ],
        batch_summary_rows,
    )
    figure_lines = []
    for base_name, figure in sorted(figures_manifest["figures"].items()):
        figure_lines.append(
            f"- `figures/{figure['png']}` / `figures/{figure['pdf']}` — {figure['title']} "
            f"(PNG SHA-256 `{figure['png_sha256']}`)"
        )
    figure_markdown = "\n".join(figure_lines)
    limitations = [
        "Le split interne est `row_random` ; l'indépendance physique des simulations n'est pas garantie par la clé opérationnelle `(batch_id, row)`.",
        "HLC est reconstruite comme somme de HLC_mit et HLC_ext ; l'attribution d'erreur entre composantes n'est pas indépendante.",
        "Les métriques et comparaisons sont descriptives sur le test indépendant ; aucun seuil de performance officiel ni aucune sélection officielle de modèle n'est prononcé.",
        "Toute métrique indéfinie reste NaN/None et n'est jamais remplacée par zéro.",
        "Aucun entraînement, fine-tuning, recalibrage, réglage d'hyperparamètres ni sélection post-test n'a été effectué.",
    ]
    report = {
        "schema_version": "coenergy_final_test_campaign_report_v1",
        "campaign_id": CAMPAIGN_ID,
        "campaign_title": CAMPAIGN_TITLE,
        "generated_at_utc": generated_at,
        "verdicts": {
            "AUDIT": audit["verdict"],
            "AUTHORIZATION": "AUTHORIZATION_RECORDED",
            "TEST_DATA_ACCESS": "TEST_DATA_ACCESS_GRANTED",
            "CAMPAIGN": "CAMPAIGN_EXECUTED",
            "RESULTS": "RESULTS_VERIFIED" if verification["status"] == "PASS" else "RESULTS_VERIFICATION_FAILED",
            "DOCUMENTATION": "CAMPAIGN_DOCUMENTED",
        },
        "authorization": authorization,
        "audit_summary": {
            "p13_lock": audit["p13_lock"],
            "cohort_manifest": audit["cohort_manifest"],
            "registry": audit["registry"],
            "model_checks": audit["models"],
            "dataset_manifest_audit": audit["dataset_manifest_audit"],
            "legacy_release_gates_untouched": {
                "counts": audit["gates_legacy_release"]["counts"],
                "release_status": audit["gates_legacy_release"]["release_status"],
                "note": "Rapport historique G01–G15 de la release M4 conservé intact ; la campagne M0–M5 suit l'autorisation explicite et le mécanisme P14 dédié.",
            },
        },
        "preflight": preflight,
        "models": {
            model_id: {
                key: value
                for key, value in models["models"][model_id].items()
                if key not in {"model", "config_payload"}
            }
            for model_id in AUTHORIZED_MODELS
        },
        "dataset": {
            "dataset_root": result["manifest_verification"].get("dataset_root"),
            "n_files": result["manifest_verification"].get("n_files"),
            "total_bytes": result["manifest_verification"].get("total_bytes"),
            "manifest_files": result["manifest_verification"].get("manifest_files"),
            "batches": result["manifest_verification"].get("batches"),
            "batch_summary": result["batch_summary"],
        },
        "protocol": {
            "protocol_version": "coenergy_final_v001",
            "preregistration_status": "PRE_REGISTERED_DURING_PHASE_G",
            "targets_order": list(TARGET_LABELS),
            "target_units": dict(TARGET_UNITS),
            "metric_names": list(METRIC_NAMES_EXTENDED),
            "training_performed": False,
            "fine_tuning_performed": False,
            "calibration_performed": False,
            "model_selection_performed": False,
            "single_pass": True,
            "no_winner_proclaimed": True,
        },
        "metrics": metrics_result["global"],
        "metrics_per_batch": metrics_result["per_batch"],
        "metrics_interbatch_summary": metrics_result["batch_summary"],
        "physical_checks": metrics_result["physical_checks"],
        "resources": resources,
        "environment": environment,
        "predictions_files": prediction_manifest["predictions"],
        "tables": prediction_manifest["tables"],
        "figures": figures_manifest,
        "independent_verification": verification,
        "notebook_path": notebook_path,
        "limitations": limitations,
    }
    report_json_path = output / "report.json"
    write_json(report_json_path, report)
    report_md = (
        f"""# {CAMPAIGN_TITLE}

- **Date UTC** : {generated_at}
- **Campagne** : `{CAMPAIGN_ID}`
- **Protocole** : `coenergy_final_v001` — benchmark indépendant préenregistré en Phase G
- **Périmètre** : batches 35–40, six modèles M0–M5, 300 000 lignes
- **Verdicts** : `AUDIT_COMPLETE`, `AUTHORIZATION_RECORDED`, `TEST_DATA_ACCESS_GRANTED`, `CAMPAIGN_EXECUTED`, `RESULTS_VERIFIED`, `CAMPAIGN_DOCUMENTED`
- **Statut** : campagne exécutée en passage unique, inférence uniquement ; aucun entraînement, fine-tuning, recalibrage, réglage ni sélection officielle.

## 1. Cadre d'autorisation et audit préalable

- Autorisation : `{authorization['authorization_id']}`, approuvée le `{authorization['approved_at_utc']}`, rôle `{authorization['approver']['role']}`.
- Canal d'approbation : {authorization['approver']['approval_channel']}.
- Signature cryptographique : aucune revendiquée (`signature_claimed=false`), conformément à l'exigence de ne pas inventer de signature.
- Verrou P13 : SHA-256 `{audit['p13_lock']['lock_sha256']}`, `test_access_authorized=false`, `selected_candidate=null`, `release_run_ids=[]`.
- Cohorte préenregistrée : `{audit['cohort_manifest']['cohort_id']}`, SHA-256 `{audit['cohort_manifest']['sha256']}`.
- Dataset final : `boulbebabouchelliga/coenergy-final-test`, 6 fichiers, `{result['manifest_verification'].get('total_bytes')}` octets, manifestes vérifiés avant l'ouverture.
- Le rapport historique G01–G15 de la release M4 reste inchangé (`PASS=11`, `PASS_WITH_WARNINGS=1`, `FAIL=1`, `BLOCKED=1`, `NOT_EXECUTED=1`) ; la campagne M0–M5 est conduite sous l'autorisation humaine explicite et le mécanisme P14 dédié (`P14_ACCESS_IMPLEMENTED=true`), sans conversion artificielle des statuts historiques.

## 2. Modèles et contrats vérifiés

| Modèle | Nom | Run ID | Checkpoint SHA-256 | Normalizer SHA-256 | Paramètres | Layout |
|---|---|---|---|---|---:|---|
""" + "\n".join(
        f"| {mid} | {models['models'][mid]['name']} | "
        f"{next(entry['run_id'] for entry in audit['models'] if entry['id'] == mid)} | "
        f"{models['models'][mid]['checkpoint_sha256'] or 'n/a'} | "
        f"{models['models'][mid]['normalization_file_sha256']} | "
        f"{models['models'][mid]['parameters_total']} | {models['models'][mid]['layout']} |"
        for mid in AUTHORIZED_MODELS
    )
    + f"""

## 3. Ouverture contrôlée et intégrité des batches

{batch_table}

- Identité exacte des 6 batches vérifiée avant chargement (SHA-256 et tailles conformes aux manifestes).
- Couverture : 6 batches × {N_PER_BATCH} lignes = {result['total_rows']} lignes.
- Journal d'accès : `access_journal.jsonl` ; lease unique : `access_lease.json`.
- Aucune modification, filtrage arbitraire ou remplacement des données.

## 4. Métriques globales par modèle et cible

{summary_table}

Métriques complémentaires (MSE, NMBE, CV(RMSE), écart-type résidus, erreur relative MAE, corrélation de Pearson, ratio σ_pred/σ_true, médiane, P90/P95/P99, max) : voir `tables/metrics_global_by_model_target.csv` et `report.json`. Toute valeur indéfinie reste `NaN`/`null`, jamais remplacée par zéro.

## 5. Métriques par batch et variabilité inter-batch

Détail par batch : `tables/metrics_by_model_batch_target.csv`.
Synthèse inter-batch (MAE ; moyenne, σ ddof=0, min, max, CV, nombre de batches NaN) :

{batch_summary_table}

Synthèse complète toutes métriques : `tables/metrics_interbatch_summary.csv`.

## 6. Contrôles physiques

{physical_table}

Positivité détaillée par cible, min/max : `tables/physical_checks_by_model.csv`. Tolérance d'identité HLC : `{CONSTRAINT_TOLERANCE}` W/K.

## 7. Ressources d'inférence et matériel

{resource_table}

- Device : `{resources['device']}` ; GPU : `{resources['gpu_name']}` ; CPU : {environment['cpu_model']} ({environment['cpu_count']} threads) ; RAM : {environment['total_ram_gb']} GiB.
- Temps total d'inférence : {resources['total_inference_seconds']} s ; pic RSS CPU processus : {resources['process_cpu_peak_rss_mb']} MiB.
- Versions : {json.dumps(environment['versions'], ensure_ascii=False)}.

## 8. Figures scientifiques

{figures_manifest['count']} figures PNG/PDF générées à partir des seules prédictions réellement calculées :

{figure_markdown}

## 9. Vérification indépendante

- Source : relecture des fichiers `predictions/*.csv` et `predictions/*.parquet` sauvegardés.
- Statut : **`{verification['status']}`** ; écart max de recalcul des métriques : `{verification['max_metric_abs_delta_from_saved_predictions']}` ; écart max CSV↔Parquet : `{verification['max_csv_parquet_abs_delta']}`.
- Rapport : `independent_verification.json`.

## 10. Limites et interprétation

""" + "\n".join(f"- {item}" for item in limitations) + f"""

Aucun gagnant officiel n'est proclamé et aucune sélection n'est déduite de ces résultats. Les comparaisons par cible sont descriptives et doivent être lues avec les incertitudes inter-batch, les contrôles physiques et les limites ci-dessus.

## 11. Traçabilité et reproductibilité

- Rapport JSON complet : `report.json`.
- Prédictions : `predictions/M*_predictions.csv` et `.parquet`.
- Tables : `tables/*.csv`.
- Figures : `figures/*.png`, `figures/*.pdf`, `figures/figure_manifest.json`.
- Manifestes : `data_manifest.json`, `artifact_manifest.json`, `execution_journal.json`, `reproducibility_report.json`.
- Notebook exécuté avec véritable kernel Jupyter : `{notebook_path or 'notebooks/release/coenergy_final_test_campaign_m0_m5_kaggle.ipynb'}`.
"""
    )
    report_md_path = output / "report.md"
    _atomic_write_text(report_md_path, report_md)
    return {
        "schema_version": "coenergy_campaign_reports_v1",
        "generated_at_utc": generated_at,
        "report_md": str(report_md_path.relative_to(output)),
        "report_md_sha256": sha256_file(report_md_path),
        "report_json": str(report_json_path.relative_to(output)),
        "report_json_sha256": sha256_file(report_json_path),
        "report": report,
    }


def write_final_manifests(
    *,
    output_dir: str | Path,
    audit: Mapping[str, Any],
    authorization: Mapping[str, Any],
    models: Mapping[str, Any],
    result: Mapping[str, Any],
    metrics_result: Mapping[str, Any],
    prediction_manifest: Mapping[str, Any],
    figures_manifest: Mapping[str, Any],
    verification: Mapping[str, Any],
    tables_manifest: Mapping[str, Any],
    reports_manifest: Mapping[str, Any],
    environment: Mapping[str, Any],
    notebook_path: str | None = None,
) -> dict[str, Any]:
    output = Path(output_dir)
    permissions = {
        "training_performed": False,
        "fine_tuning_performed": False,
        "calibration_performed": False,
        "hyperparameter_tuning_performed": False,
        "model_selection_performed": False,
        "test_batches_modified": False,
        "test_batches_filtered": False,
        "test_batches_replaced": False,
        "single_pass_over_batches_35_40": True,
        "datasets_read": "coenergy-final-test (batches 35–40), une seule passe",
        "predictions_generated_for": list(AUTHORIZED_MODELS),
    }
    data_manifest = {
        "schema_version": "coenergy_campaign_data_manifest_v1",
        "generated_at_utc": utc_now(),
        "campaign_id": CAMPAIGN_ID,
        "dataset_id": authorization["test_dataset"]["dataset_id"],
        "dataset_root": str(audit["dataset_root"]),
        "batches": result["manifest_verification"]["batches"],
        "n_files": result["manifest_verification"]["n_files"],
        "total_bytes": result["manifest_verification"]["total_bytes"],
        "manifest_files": result["manifest_verification"]["manifest_files"],
        "manifest_bundle_sha256": authorization["test_dataset"]["manifest_bundle_sha256"],
        "batch_coverage_verified": list(AUTHORIZED_BATCHES),
        "n_rows_total": result["total_rows"],
        "row_order": "batch_id croissant 35→40, row 0→49999 dans chaque batch",
        "data_mutated": False,
        "pt_content_read_only_once": True,
    }
    write_json(output / "data_manifest.json", data_manifest)
    execution_journal = {
        "schema_version": "coenergy_campaign_execution_journal_v1",
        "campaign_id": CAMPAIGN_ID,
        "events": [
            {"timestamp_utc": audit["audited_at_utc"], "event": "AUDIT_COMPLETE", "status": "PASS"},
            {"timestamp_utc": authorization.get("recorded_at_utc", authorization["approved_at_utc"]), "event": "AUTHORIZATION_RECORDED", "authorization_id": authorization["authorization_id"]},
            {"timestamp_utc": result["started_at_utc"], "event": "TEST_DATA_ACCESS_GRANTED", "status": "ACCESSED_ONCE"},
            {"timestamp_utc": result["started_at_utc"], "event": "CAMPAIGN_EXECUTED_START", "models": list(AUTHORIZED_MODELS)},
            {"timestamp_utc": result["finished_at_utc"], "event": "CAMPAIGN_EXECUTED", "total_rows": result["total_rows"]},
            {"timestamp_utc": verification["generated_at_utc"], "event": "RESULTS_VERIFIED", "status": verification["status"]},
            {"timestamp_utc": utc_now(), "event": "CAMPAIGN_DOCUMENTED", "output_dir": str(output)},
        ],
        "permissions": permissions,
        "access_journal_path": result["access_journal_path"],
    }
    write_json(output / "execution_journal.json", execution_journal)
    journal_md_lines = [
        "# Journal d'exécution — campagne indépendante M0–M5",
        "",
        f"- Campagne : `{CAMPAIGN_ID}`",
        f"- Autorisation : `{authorization['authorization_id']}`",
        "",
        "| Date UTC | Événement | Détail |",
        "|---|---|---|",
    ]
    for event in execution_journal["events"]:
        detail = ", ".join(
            f"{k}={v}" for k, v in event.items() if k not in {"timestamp_utc", "event"}
        )
        journal_md_lines.append(f"| {event['timestamp_utc']} | {event['event']} | {detail} |")
    _atomic_write_text(output / "execution_journal.md", "\n".join(journal_md_lines) + "\n")
    reproducibility = {
        "schema_version": "coenergy_campaign_reproducibility_report_v1",
        "generated_at_utc": utc_now(),
        "campaign_id": CAMPAIGN_ID,
        "protocol_version": "coenergy_final_v001",
        "preregistration": {
            "cohort_manifest_path": authorization["protocol"]["cohort_manifest_path"],
            "cohort_manifest_sha256": authorization["protocol"]["cohort_manifest_sha256"],
            "metric_definitions_path": authorization["protocol"]["metric_definitions_path"],
            "metric_definitions_sha256": authorization["protocol"]["metric_definitions_sha256"],
            "lock_path": authorization["protocol"]["lock_path"],
            "lock_sha256": authorization["protocol"]["lock_sha256"],
        },
        "authorization": {
            "authorization_id": authorization["authorization_id"],
            "record_sha256": audit["authorization"]["sha256"],
            "checksum": authorization["checksum"],
            "approver": authorization["approver"],
            "approved_at_utc": authorization["approved_at_utc"],
        },
        "environment": environment,
        "hardware": {
            "cpu_model": environment["cpu_model"],
            "cpu_count": environment["cpu_count"],
            "total_ram_gb": environment["total_ram_gb"],
            "gpu": environment["gpu"],
            "execution_device": result["device"],
        },
        "data": {
            "dataset_id": data_manifest["dataset_id"],
            "n_files": data_manifest["n_files"],
            "total_bytes": data_manifest["total_bytes"],
            "manifest_files": data_manifest["manifest_files"],
            "batch_sha256": {
                str(item["batch_id"]): item["sha256"] for item in data_manifest["batches"]
            },
        },
        "models": {
            mid: {
                "run_id": next(
                    entry["run_id"] for entry in audit["models"] if entry["id"] == mid
                ),
                "config_sha256": models["models"][mid]["config_sha256"],
                "checkpoint_sha256": models["models"][mid]["checkpoint_sha256"],
                "normalization_file_sha256": models["models"][mid][
                    "normalization_file_sha256"
                ],
                "architecture_config": models["models"][mid]["architecture_config"],
            }
            for mid in AUTHORIZED_MODELS
        },
        "execution": {
            "single_pass": True,
            "training_performed": False,
            "fine_tuning_performed": False,
            "calibration_performed": False,
            "model_selection_performed": False,
            "random_seed_for_figures": 42,
            "notebook_path": notebook_path,
            "notebook_execution": "nbclient + ipykernel (véritable kernel Jupyter, outputs conservés)",
            "commands": [
                ".venv/bin/python -m pytest -q tests/test_final_test_guard.py tests/test_final_test_access.py tests/test_release_m4.py",
                ".venv/bin/python scripts/execute_notebook_kernel.py --notebook notebooks/release/coenergy_final_test_campaign_m0_m5_kaggle.ipynb --report docs/reports/final_test_campaign/notebook_execution_report.json --timeout 3600",
            ],
        },
        "verification": verification,
        "predictions": prediction_manifest["predictions"],
        "tables": tables_manifest["tables"],
        "figures": figures_manifest["figures"],
        "reports": reports_manifest,
        "limitations": [
            "Exécution locale avec le dataset final préparé pour Kaggle ; aucune exécution distante Kaggle n'est revendiquée dans ce rapport.",
            "Les sorties /kaggle/working éventuelles sont éphémères ; les preuves canoniques sont conservées dans le dépôt local.",
        ],
    }
    write_json(output / "reproducibility_report.json", reproducibility)
    repro_md = f"""# Rapport de reproductibilité — campagne indépendante M0–M5

- **Campagne** : `{CAMPAIGN_ID}`
- **Date UTC** : {reproducibility['generated_at_utc']}
- **Protocole** : `coenergy_final_v001`
- **Autorisation** : `{authorization['authorization_id']}` (SHA-256 enregistrement `{audit['authorization']['sha256']}`)
- **Verrou P13** : `{authorization['protocol']['lock_sha256']}`
- **Cohorte** : `{authorization['protocol']['cohort_manifest_sha256']}`

## Environnement et matériel

- Python `{environment['python']}`, plateforme `{environment['platform']}`
- Device `{result['device']}` — GPU : `{environment['gpu']['device_name']}` — VRAM {environment['gpu']['vram_gb']} Go
- CPU : {environment['cpu_model']} ({environment['cpu_count']} threads) — RAM {environment['total_ram_gb']} GiB
- Versions : `{json.dumps(environment['versions'], ensure_ascii=False)}`
- Git : branche `{environment['git']['branch']}`, commit `{environment['git']['commit']}`, arbre modifié `{environment['git']['working_tree_dirty']}` ({environment['git']['status_entry_count']} entrées)

## Données

- Dataset : `{data_manifest['dataset_id']}` ({data_manifest['n_files']} fichiers, {data_manifest['total_bytes']} octets)
- Manifestes : `{json.dumps(data_manifest['manifest_files'], ensure_ascii=False)}`
- Ouverture unique journalisée : `access_lease.json` + `access_journal.jsonl`
- Aucune mutation, aucun filtrage, aucun remplacement des batches.

## Modèles

""" + "\n".join(
        f"- {mid} : run `{reproducibility['models'][mid]['run_id']}`, config `{reproducibility['models'][mid]['config_sha256']}`, checkpoint `{reproducibility['models'][mid]['checkpoint_sha256'] or 'n/a'}`, normalizer `{reproducibility['models'][mid]['normalization_file_sha256']}`"
        for mid in AUTHORIZED_MODELS
    ) + f"""

## Protocole d'exécution

- Un seul passage sur les batches 35–40 ; inférence `eval()` sous `torch.no_grad()` ; aucun entraînement, fine-tuning, recalibrage, réglage ou sélection.
- Mêmes observations et même ordre `(batch_id, row)` pour les six modèles.
- Métriques calculées en unités physiques, NaN conservés ; vérification indépendante depuis les fichiers sauvegardés : `{verification['status']}`.
- Seed figures : 42. Notebook exécuté par `nbclient` + `ipykernel` (kernel `python3`).
- Sorties complètes et hashes : `artifact_manifest.json`.

## Limites

- Exécution locale sur le dataset final préparé pour Kaggle ; aucune exécution distante Kaggle n'est revendiquée.
- Les sorties Kaggle `/kaggle/working` sont éphémères ; les preuves canoniques restent dans `reports/kaggle/final_test_campaign/`.
"""
    _atomic_write_text(output / "reproducibility_report.md", repro_md)
    # Artifact manifest (self-excluded).
    manifest_path = output / "artifact_manifest.json"
    files = []
    for path in sorted(output.rglob("*")):
        if not path.is_file() or path == manifest_path:
            continue
        files.append(
            {
                "path": str(path.relative_to(output)),
                "size_bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    artifact_manifest = {
        "schema_version": "coenergy_campaign_artifact_manifest_v1",
        "generated_at_utc": utc_now(),
        "campaign_id": CAMPAIGN_ID,
        "files": files,
        "n_files": len(files),
        "self_excluded": "artifact_manifest.json",
        "protocol_reference": "coenergy_final_v001",
    }
    write_json(manifest_path, artifact_manifest)
    return {
        "data_manifest": data_manifest,
        "execution_journal": execution_journal,
        "reproducibility": reproducibility,
        "artifact_manifest": artifact_manifest,
        "artifact_manifest_sha256": sha256_file(manifest_path),
    }


def run_campaign(
    *,
    project_root: str | Path = PROJECT_ROOT,
    dataset_root: str | Path | None = None,
    authorization_record_path: str | Path = DEFAULT_AUTHORIZATION_RECORD,
    output_dir: str | Path | None = None,
    access_log_dir: str | Path | None = None,
    device: str | torch.device | None = None,
    notebook_path: str | None = None,
    expected_rows_per_batch: int | None = None,
) -> dict[str, Any]:
    """Orchestration complète, utilisée par les tests et le notebook."""

    root = Path(project_root).resolve()
    output = (
        Path(output_dir).resolve()
        if output_dir is not None
        else (root / DEFAULT_OUTPUT_DIR).resolve()
    )
    if output.exists() and (output / "artifact_manifest.json").exists():
        raise RuntimeError(
            f"Sortie de campagne déjà complète, écrasement refusé : {output}"
        )
    output.mkdir(parents=True, exist_ok=True)
    log_dir = Path(access_log_dir).resolve() if access_log_dir is not None else output
    audit = audit_campaign_prerequisites(
        project_root=root,
        dataset_root=dataset_root,
        authorization_record_path=authorization_record_path,
    )
    record_path = Path(authorization_record_path)
    if not record_path.is_absolute():
        record_path = root / record_path
    authorization = json.loads(record_path.read_text(encoding="utf-8"))
    models = load_campaign_models(
        project_root=root,
        authorization_record_path=record_path,
        device=device,
    )
    preflight = preflight_models(models=models)
    environment = collect_environment(root, torch.device(models["device"]))
    dataset = resolve_dataset_root(root, dataset_root)
    result = execute_authorized_inference(
        project_root=root,
        dataset_root=dataset,
        authorization_record_path=record_path,
        models=models,
        access_log_dir=log_dir,
        expected_rows_per_batch=expected_rows_per_batch,
    )
    metrics_result = compute_campaign_metrics(result, models)
    prediction_manifest = write_predictions_and_tables(
        output_dir=output,
        result=result,
        metrics_result=metrics_result,
        models=models,
    )
    figures_manifest = generate_campaign_figures(
        output_dir=output,
        result=result,
        metrics_result=metrics_result,
        models=models,
    )
    verification = independent_verify_outputs(
        output_dir=output,
        results={"inference": result, "metrics": metrics_result},
        models=models,
    )
    reports_manifest = write_campaign_reports(
        output_dir=output,
        audit=audit,
        authorization=authorization,
        preflight=preflight,
        models=models,
        result=result,
        metrics_result=metrics_result,
        prediction_manifest=prediction_manifest,
        figures_manifest=figures_manifest,
        verification=verification,
        environment=environment,
        notebook_path=notebook_path,
    )
    manifests = write_final_manifests(
        output_dir=output,
        audit=audit,
        authorization=authorization,
        models=models,
        result=result,
        metrics_result=metrics_result,
        prediction_manifest=prediction_manifest,
        figures_manifest=figures_manifest,
        verification=verification,
        tables_manifest=prediction_manifest,
        reports_manifest={
            "report_md": reports_manifest["report_md"],
            "report_md_sha256": reports_manifest["report_md_sha256"],
            "report_json": reports_manifest["report_json"],
            "report_json_sha256": reports_manifest["report_json_sha256"],
        },
        environment=environment,
        notebook_path=notebook_path,
    )
    return {
        "audit": audit,
        "authorization": authorization,
        "models": models,
        "preflight": preflight,
        "result": result,
        "metrics": metrics_result,
        "predictions": prediction_manifest,
        "figures": figures_manifest,
        "tables": prediction_manifest["tables"],
        "verification": verification,
        "reports": reports_manifest,
        "manifests": manifests,
        "environment": environment,
    }


__all__ = [
    "CAMPAIGN_ID",
    "CAMPAIGN_TITLE",
    "DEFAULT_AUTHORIZATION_RECORD",
    "DEFAULT_OUTPUT_DIR",
    "METRIC_NAMES_EXTENDED",
    "PREDICTION_COLUMNS",
    "audit_campaign_prerequisites",
    "build_resources_table",
    "collect_environment",
    "compute_campaign_metrics",
    "execute_authorized_inference",
    "generate_campaign_figures",
    "independent_verify_outputs",
    "load_campaign_models",
    "preflight_models",
    "resolve_dataset_root",
    "run_campaign",
    "write_campaign_reports",
    "write_final_manifests",
    "write_json",
    "write_predictions_and_tables",
]

"""Intégration Kaggle (P15) : audit, compatibilité, packaging et garde-fous.

Kaggle est un environnement complémentaire, jamais un substitut silencieux du
local. Ce module ne contacte aucun service Kaggle, ne lit aucun batch de test
et ne publie rien : il prépare et vérifie des bundles de code, audite les
assets existants et valide les notebooks reproductibles.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from coenergy.data.schema import TEST_BATCHES, TRAIN_BATCHES, VAL_BATCHES
from coenergy.execution import (
    ExecutionProfile,
    check_profile_resources,
    detect_resources,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
KAGGLE_CODE_INCLUDE: tuple[str, ...] = (
    "README.md",
    "pyproject.toml",
    "uv.lock",
    "src/coenergy",
    "scripts/train_series.py",
    "scripts/train_baseline.py",
    "scripts/train_mlp.py",
    "scripts/train_cnn1d.py",
    "scripts/check_final_protocol.py",
    "scripts/build_internal_split.py",
    "scripts/sync_kaggle_workspace.py",
    "scripts/mlflow_preflight.py",
    "scripts/run_multiseed_study.py",
    "scripts/run_optuna_study.py",
    "scripts/run_explainability.py",
    "scripts/run_explainability_campaign.py",
    "scripts/report_residual_calibration.py",
    "scripts/analyze_hlc_mit.py",
    "scripts/build_final_comparison.py",
    "scripts/build_science_diagnostic.py",
    "scripts/evaluate_deep_ensemble.py",
    "scripts/audit_m2_runs.py",
    "scripts/run_mission2_analysis.py",
    "scripts/train_baseline_internal.py",
    "scripts/train_mlp_internal.py",
    "scripts/freeze_final_protocol.py",
    "configs",
    "notebooks",
    "docs/guides/kaggle_execution.md",
    "docs/decisions/physics_informed_decision_v001.md",
    "docs/protocols/coenergy_final_protocol.md",
    "data/manifests/dataset_manifest.json",
    "data/processed/normalization.json",
    "reports/kaggle/figures",
    "docs/reports/release/gates_g01_g15.json",
    "docs/reports/release/authorization_status.json",
    "reports/final/final_validation_report.json",
    "reports/final_comparison/final_comparison.json",
    "docs/reports/finalization/global_project_audit.json",
    "docs/reports/finalization/scientific_audit.json",
    "reports/kaggle/raw/p16_m4_cnngru_v1/output/coenergy_runs/reports/381c3194a2ab4888a0fabe1de1938e45/evaluation_summary.json",
    "reports/kaggle/raw/p23_mission2_v6/output/mission2_complete_v001/mission2_complete_metrics.json",
    "reports/kaggle/raw/p23_mission2_v6/output/mission2_complete_v001/mission2_provenance_audit.json",
    "reports/kaggle/raw/p23_mission2_v6/output/mission2_complete_v001/mission2_complete_manifest.json",
    "reports/kaggle/raw/p29_explainability_v2/output/explainability/reports/campaign_report.json",
    "reports/tuning/optuna_feasibility_report.json",
)
CURATED_BUNDLE_PREFIXES: tuple[str, ...] = ("reports/kaggle/figures",)
CURATED_BUNDLE_FILES: tuple[str, ...] = (
    "data/manifests/dataset_manifest.json",
    "data/processed/normalization.json",
    "docs/reports/release/gates_g01_g15.json",
    "docs/reports/release/authorization_status.json",
    "reports/final/final_validation_report.json",
    "reports/final_comparison/final_comparison.json",
    "docs/reports/finalization/global_project_audit.json",
    "docs/reports/finalization/scientific_audit.json",
    "reports/kaggle/raw/p16_m4_cnngru_v1/output/coenergy_runs/reports/381c3194a2ab4888a0fabe1de1938e45/evaluation_summary.json",
    "reports/kaggle/raw/p23_mission2_v6/output/mission2_complete_v001/mission2_complete_metrics.json",
    "reports/kaggle/raw/p23_mission2_v6/output/mission2_complete_v001/mission2_provenance_audit.json",
    "reports/kaggle/raw/p23_mission2_v6/output/mission2_complete_v001/mission2_complete_manifest.json",
    "reports/kaggle/raw/p29_explainability_v2/output/explainability/reports/campaign_report.json",
    "reports/tuning/optuna_feasibility_report.json",
)
FORBIDDEN_SUFFIXES = (
    ".pt",
    ".pth",
    ".ckpt",
    ".h5",
    ".parquet",
    ".pyc",
    ".pyo",
    ".log",
    ".db",
    ".sqlite",
    ".sqlite3",
    ".zip",
    ".tar",
    ".gz",
)
FORBIDDEN_NAMES = {
    "access_token",
    "kaggle.json",
    "credentials.json",
    ".env",
    "id_rsa",
    "id_ed25519",
    "mlflow.db",
    "mlflow.db-shm",
    "mlflow.db-wal",
}
FORBIDDEN_DIR_PARTS = {
    ".git",
    ".venv",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    "Batchs",
    "checkpoints",
    "mlruns",
    "artifacts",
    "reports",
}
SECRET_PATTERNS = (
    "KAGGLE_API_TOKEN",
    "KAGGLE_KEY",
    "KAGGLE_USERNAME",
    "BEGIN RSA PRIVATE KEY",
    "BEGIN OPENSSH PRIVATE KEY",
    "access_token=",
    "password=",
    "api_key=",
)


class KaggleIntegrationError(ValueError):
    """Bundle, notebook ou environnement Kaggle invalide."""


class KaggleSecurityError(PermissionError):
    """Tentative d'inclure un secret, un test ou une donnée interdite."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _iter_files(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    if not path.is_dir():
        raise KaggleIntegrationError(f"Chemin d'inclusion introuvable : {path}")
    files: list[Path] = []
    for item in sorted(path.rglob("*")):
        if not item.is_file():
            continue
        relative_parts = item.relative_to(path).parts
        if any(part in {"__pycache__", ".pytest_cache", ".ruff_cache"} for part in relative_parts):
            continue
        files.append(item)
    return files


def _is_curated_bundle_asset(path: Path) -> bool:
    """Autorise uniquement les figures et résumés vérifiés nécessaires au notebook."""
    posix = path.as_posix()
    if posix in CURATED_BUNDLE_FILES:
        return True
    return any(posix == prefix or posix.startswith(prefix + "/") for prefix in CURATED_BUNDLE_PREFIXES)


def _is_forbidden(path: Path) -> str | None:
    if path.name in FORBIDDEN_NAMES:
        return "nom de fichier interdit"
    if path.suffix.lower() in FORBIDDEN_SUFFIXES:
        return f"suffixe interdit {path.suffix}"
    if _is_curated_bundle_asset(path):
        return None
    if any(part in FORBIDDEN_DIR_PARTS for part in path.parts):
        return "répertoire interdit"
    return None


def audit_existing_kaggle_assets(project_root: Path | str = PROJECT_ROOT) -> dict[str, Any]:
    """Audit local des assets Kaggle existants, sans accès réseau ni test."""

    root = Path(project_root)
    script_dir = root / "scripts" / "kaggle"
    scripts = (
        sorted(path.name for path in script_dir.glob("*") if path.is_file())
        if script_dir.is_dir()
        else []
    )
    reports = [
        rel
        for rel in (
            "reports/kaggle_environment_audit.md",
            "reports/kaggle_dataset_preparation.md",
            "reports/kaggle_account_configuration.md",
            "reports/kaggle_preparation/publication_report.md",
        )
        if (root / rel).is_file()
    ]
    notebooks = (
        sorted(path.name for path in (root / "notebooks").glob("*.ipynb") if path.is_file())
        if (root / "notebooks").is_dir()
        else []
    )
    return {
        "audit_scope": "local_files_only_no_network_no_test_access",
        "existing_scripts": scripts,
        "existing_reports": reports,
        "existing_notebooks": notebooks,
        "datasets_documented": [
            {
                "id": "boulbebabouchelliga/coenergy-development",
                "contents": "train 1–28, validation 29–34, manifests",
                "private": True,
                "license": "CC0-1.0",
                "remote_status": "documented_in_publication_report_not_reverified_here",
                "use": "entraînement sur split interne 1–28 uniquement",
            },
            {
                "id": "boulbebabouchelliga/coenergy-final-test",
                "contents": "raw 35–40, manifests",
                "private": True,
                "license": "CC0-1.0",
                "remote_status": "isolated_documented_not_attached",
                "use": "interdit en P15 ; P14 après autorisation humaine uniquement",
            },
        ],
        "kernels": [
            {
                "id": "boulbebabouchelliga/notebook5b9b1f1121",
                "relevance": "aucun lien CoEnergy documenté ; ne pas réutiliser sans audit",
            }
        ],
        "data_identity_checks": [
            "hash SHA-256 documentés dans reports/kaggle_dataset_preparation.md",
            "empreinte du dataset interne recalculée dans le manifeste de split",
            "aucune hypothèse d'identité distante sans vérification explicite",
        ],
        "license_action_required": (
            "La licence CC0-1.0 est la valeur par défaut CLI ; elle doit être "
            "validée humainement avant tout partage public. Les datasets restent privés."
        ),
        "test_batches_accessed": False,
        "network_accessed": False,
        "secrets_inspected_or_exposed": False,
    }


def verify_dataset_layout(
    data_root: Path | str,
    *,
    train_batches: Sequence[int] = TRAIN_BATCHES,
    validation_batches: Sequence[int] = VAL_BATCHES,
) -> dict[str, Any]:
    """Vérifie l'arborescence Kaggle sans lire les contenus ni 35–40."""

    root = Path(data_root)
    if not root.is_dir():
        raise KaggleIntegrationError(f"Racine de données Kaggle introuvable : {root}")
    train_dir = root / "train"
    validation_dir = root / "validation"
    if not train_dir.is_dir() or not validation_dir.is_dir():
        raise KaggleIntegrationError(
            "Layout Kaggle attendu : train/ et validation/ sous la racine du dataset."
        )
    forbidden = set(TEST_BATCHES)
    requested = {int(value) for value in train_batches} | {
        int(value) for value in validation_batches
    }
    leaked = sorted(requested & forbidden)
    if leaked:
        raise KaggleSecurityError(f"Batches de test 35–40 demandés dans le layout : {leaked}.")
    missing_train = [b for b in train_batches if not (train_dir / f"batch_{b}.pt").is_file()]
    missing_validation = [
        b for b in validation_batches if not (validation_dir / f"batch_{b}.pt").is_file()
    ]
    if missing_train:
        raise KaggleIntegrationError(f"Batches train manquants : {missing_train}")
    if missing_validation:
        raise KaggleIntegrationError(f"Batches validation manquants : {missing_validation}")
    return {
        "layout": "kaggle_train_validation",
        "data_root": str(root),
        "train_dir": str(train_dir),
        "validation_dir": str(validation_dir),
        "train_batch_ids": [int(value) for value in train_batches],
        "validation_batch_ids": [int(value) for value in validation_batches],
        "n_train": len(train_batches),
        "n_validation": len(validation_batches),
        "test_batches_accessed": False,
        "test_batches_attached": False,
        "contents_deserialized": False,
    }


def validate_notebook(path: Path | str) -> dict[str, Any]:
    """Valide un notebook reproductible sans exécution ni sortie embarquée."""

    source = Path(path)
    if not source.is_file():
        raise KaggleIntegrationError(f"Notebook introuvable : {source}")
    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise KaggleIntegrationError(f"Notebook JSON invalide : {exc}") from exc
    if payload.get("nbformat") != 4 or not isinstance(payload.get("cells"), list):
        raise KaggleIntegrationError("Notebook nbformat 4 attendu.")
    code_cells: list[str] = []
    for index, cell in enumerate(payload["cells"]):
        if not isinstance(cell, Mapping):
            raise KaggleIntegrationError(f"Cellule {index} invalide.")
        if cell.get("cell_type") == "code":
            code_cells.append("".join(cell.get("source", [])))
            outputs = cell.get("outputs", [])
            if outputs:
                raise KaggleIntegrationError("Notebook avec sorties embarquées : refusé.")
            if cell.get("execution_count") is not None:
                raise KaggleIntegrationError("Notebook avec execution_count non nul : refusé.")
    joined = "\n".join(code_cells)
    for pattern in SECRET_PATTERNS:
        if pattern.lower() in joined.lower():
            raise KaggleSecurityError(f"Motif secret interdit dans le notebook : {pattern}")
    for batch in TEST_BATCHES:
        if f"batch_{batch}" in joined:
            raise KaggleSecurityError("Référence explicite à un batch 35–40 dans le notebook.")
    if "coenergy-final-test" in joined:
        raise KaggleSecurityError(
            "Le dataset test ne doit jamais être attaché à un notebook de dev."
        )
    if "torch.load" in joined:
        raise KaggleSecurityError("Chargement pickle direct interdit dans un notebook Kaggle.")
    lowered_name = source.name.lower()
    if "mission2" in lowered_name:
        required = (
            "scripts/run_mission2_analysis.py",
            "configs/splits/internal_v001.json",
            "--execute",
        )
    elif "explainability" in lowered_name or "captum" in lowered_name or "shap" in lowered_name:
        required = (
            "scripts/run_explainability_campaign.py",
            "configs/explainability/p5_real_models_v001.yaml",
            "configs/splits/internal_v001.json",
            "--dry-run",
            "--execute",
        )
    elif "baseline" in lowered_name or "m0_" in lowered_name:
        required = (
            "scripts/train_baseline_internal.py",
            "configs/splits/internal_v001.json",
            "configs/execution/kaggle_v001.yaml",
            "--dry-run",
            "--execute",
        )
    elif "mlp" in lowered_name or "m1_" in lowered_name:
        required = (
            "scripts/train_mlp_internal.py",
            "configs/models/m1_mlp_internal_v001.yaml",
            "configs/splits/internal_v001.json",
            "configs/execution/kaggle_v001.yaml",
            "--dry-run",
            "--execute",
        )
    else:
        required = (
            "scripts/train_series.py",
            "configs/splits/internal_v001.json",
            "configs/execution/kaggle_v001.yaml",
            "--dry-run",
        )
    missing = [token for token in required if token not in joined]
    if missing:
        raise KaggleIntegrationError(f"Notebook incomplet, références manquantes : {missing}")
    return {
        "path": str(source),
        "valid": True,
        "n_code_cells": len(code_cells),
        "has_embedded_outputs": False,
        "test_batches_referenced": False,
        "secrets_detected": False,
        "execution_profile": "configs/execution/kaggle_v001.yaml",
    }


def collect_code_bundle(
    project_root: Path | str = PROJECT_ROOT,
    include: Sequence[str] = KAGGLE_CODE_INCLUDE,
) -> dict[str, Any]:
    """Construit un manifeste de bundle code, sans donnée ni secret."""

    root = Path(project_root)
    files: dict[str, str] = {}
    for relative in include:
        rel = Path(relative)
        if rel.is_absolute() or ".." in rel.parts:
            raise KaggleIntegrationError(f"Chemin d'inclusion invalide : {relative}")
        source = root / rel
        for path in _iter_files(source):
            relative_path = path.relative_to(root)
            reason = _is_forbidden(relative_path)
            if reason is not None:
                raise KaggleSecurityError(f"Inclusion refusée ({reason}) : {relative_path}")
            files[relative_path.as_posix()] = _sha256(path)
    if not files:
        raise KaggleIntegrationError("Bundle code vide.")
    return {
        "schema_version": "coenergy_kaggle_code_bundle_v1",
        "environment": "kaggle",
        "files": dict(sorted(files.items())),
        "n_files": len(files),
        "contains_datasets": False,
        "contains_checkpoints": False,
        "contains_secrets": False,
        "test_batches_included": False,
    }


def _git_output(root: Path, *args: str) -> str:
    import subprocess

    try:
        return subprocess.run(
            ["git", *args],
            cwd=root,
            capture_output=True,
            check=True,
            text=True,
            timeout=10,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def snapshot_provenance_payload(
    root: Path,
    files: Mapping[str, str],
    *,
    snapshot_id: str | None = None,
) -> dict[str, Any]:
    """Construit un manifeste ``coenergy_snapshot_provenance_v1`` honnête.

    Le bundle reflète l'arbre de travail courant (éventuellement sale) : la
    provenance pointe le commit HEAD et le parent, ne prétend jamais inclure
    l'historique Git, et ne déclare jamais un arbre propre sans ``git archive``.
    """

    import re
    from datetime import UTC, datetime

    commit = _git_output(root, "rev-parse", "HEAD")
    parent = _git_output(root, "rev-parse", "HEAD^")
    branch = _git_output(root, "rev-parse", "--abbrev-ref", "HEAD")
    sha_re = re.compile(r"^[0-9a-f]{40}$")
    if not sha_re.fullmatch(commit):
        raise KaggleIntegrationError("Commit Git HEAD introuvable ou invalide pour le bundle.")
    if not sha_re.fullmatch(parent):
        # Premier commit : impossible d'inventer un parent ; refuser plutôt que falsifier.
        raise KaggleIntegrationError("Commit parent Git introuvable pour la provenance.")
    if not branch:
        raise KaggleIntegrationError("Branche Git introuvable pour la provenance.")
    included = []
    total = 0
    for relative, digest in sorted(files.items()):
        size = (root / relative).stat().st_size
        included.append({"path": relative, "size_bytes": size, "sha256": digest})
        total += size
    manifest_text = json.dumps(files, sort_keys=True, ensure_ascii=False)
    snapshot_id = snapshot_id or f"coenergy-kaggle-code-{commit[:7]}-{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}"
    payload: dict[str, Any] = {
        "schema_version": "coenergy_snapshot_provenance_v1",
        "snapshot_id": snapshot_id,
        "source_commit": commit,
        "source_parent_commit": parent,
        "source_branch": branch,
        "git_history_included": False,
        "build_method": "working_tree_bundle",
        "built_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "included_files_count": len(included),
        "included_total_bytes": total,
        "included_files": included,
        "manifest_self_excluded": True,
    }
    import hashlib

    payload["snapshot_content_sha256"] = hashlib.sha256(
        manifest_text.encode("utf-8")
    ).hexdigest()
    return payload


def package_code_bundle(
    destination: Path | str,
    *,
    project_root: Path | str = PROJECT_ROOT,
    include: Sequence[str] = KAGGLE_CODE_INCLUDE,
    execute: bool = False,
    bundle_dir_name: str = "coenergy_code",
    snapshot_provenance: bool = False,
    dataset_metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Prépare (dry-run) ou écrit un bundle de code reproductible."""

    root = Path(project_root)
    target = Path(destination)
    manifest = collect_code_bundle(root, include=include)
    plan = {
        **manifest,
        "dry_run": not execute,
        "destination": str(target),
        "bundle_dir_name": bundle_dir_name,
        "data_files_included": False,
        "test_files_included": False,
    }
    if not execute:
        return plan
    if not bundle_dir_name or "/" in bundle_dir_name or bundle_dir_name in {".", ".."}:
        raise KaggleIntegrationError(f"Nom de dossier de bundle invalide : {bundle_dir_name!r}")
    bundle_root = target / bundle_dir_name
    if target.exists() and any(target.iterdir()):
        raise KaggleIntegrationError(f"Destination non vide, refus d'écraser : {target}")
    for relative in manifest["files"]:
        source = root / relative
        destination_path = bundle_root / relative
        destination_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination_path)
    target.mkdir(parents=True, exist_ok=True)
    manifest_path = target / "kaggle_code_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    readme = target / "README_KAGGLE.md"
    readme.write_text(
        "# Bundle code CoEnergy pour Kaggle\n\n"
        "- Ce bundle ne contient aucun batch, checkpoint, secret ni résultat privé.\n"
        "- Monter ce bundle comme dataset de code privé, puis attacher uniquement\n"
        "  `coenergy-development` au notebook.\n"
        "- Ne jamais attacher `coenergy-final-test` avant P14 et autorisation humaine.\n",
        encoding="utf-8",
    )
    extra_paths: dict[str, str] = {}
    if snapshot_provenance:
        snapshot = snapshot_provenance_payload(root, manifest["files"])
        snapshot_path = target / "SNAPSHOT_PROVENANCE.json"
        snapshot_path.write_text(
            json.dumps(snapshot, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        extra_paths["snapshot_manifest_path"] = str(snapshot_path)
    if dataset_metadata is not None:
        metadata = dict(dataset_metadata)
        if metadata.get("isPrivate") is not True:
            raise KaggleIntegrationError("dataset-metadata doit rester privé (isPrivate=true).")
        metadata_path = target / "dataset-metadata.json"
        metadata_path.write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        extra_paths["dataset_metadata_path"] = str(metadata_path)
    plan.update(
        {
            "bundle_root": str(bundle_root),
            "manifest_path": str(manifest_path),
            "readme_path": str(readme),
            "written": True,
            **extra_paths,
        }
    )
    return plan


def compatibility_report(
    profile: ExecutionProfile,
    *,
    data_root: Path | str | None = None,
    resources: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Rapport de compatibilité local/Kaggle ; ne modifie aucun paramètre."""

    detected = dict(resources) if resources is not None else detect_resources()
    resource_check = check_profile_resources(profile, detected)
    layout = None
    if data_root is not None:
        layout = verify_dataset_layout(data_root)
    return {
        "environment": profile.environment,
        "profile_source": profile.source_path,
        "mlflow_tracking_uri": profile.mlflow_tracking_uri,
        "mlflow_artifact_root": profile.mlflow_artifact_root,
        "paths": {
            "data_dir": str(profile.data_dir),
            "checkpoint_root": str(profile.checkpoint_root),
            "reports_root": str(profile.reports_root),
        },
        "resource_check": resource_check,
        "dataset_layout": layout,
        "parameters_modified": False,
        "note": (
            "Les paramètres expérimentaux (seeds, split, normalisation, "
            "architecture, hyperparamètres) restent identiques entre local et Kaggle."
        ),
    }


__all__ = [
    "FORBIDDEN_NAMES",
    "FORBIDDEN_SUFFIXES",
    "KAGGLE_CODE_INCLUDE",
    "KaggleIntegrationError",
    "KaggleSecurityError",
    "audit_existing_kaggle_assets",
    "collect_code_bundle",
    "compatibility_report",
    "package_code_bundle",
    "snapshot_provenance_payload",
    "validate_notebook",
    "verify_dataset_layout",
]

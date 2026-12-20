"""Profils d'exécution centralisés local / Kaggle et détection ressources (P15).

Un profil fixe uniquement l'environnement, les chemins et des exigences
matérielles minimales. Il ne modifie jamais silencieusement les
hyperparamètres, le split, les seeds, la normalisation ou l'architecture : si
les ressources sont insuffisantes, une ``ExecutionResourceError`` est levée.
"""

from __future__ import annotations

import dataclasses
import os
import platform
import shutil
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LOCAL_PROFILE = PROJECT_ROOT / "configs" / "execution" / "local_v001.yaml"
DEFAULT_KAGGLE_PROFILE = PROJECT_ROOT / "configs" / "execution" / "kaggle_v001.yaml"
SUPPORTED_ENVIRONMENTS = ("local", "kaggle")


class ExecutionError(ValueError):
    """Profil d'exécution invalide ou incohérent."""


class ExecutionResourceError(RuntimeError):
    """Ressources insuffisantes : refus explicite sans changer les paramètres."""


@dataclass(frozen=True)
class ExecutionProfile:
    environment: str
    data_dir: Path
    checkpoint_root: Path
    reports_root: Path
    mlflow_tracking_uri: str
    mlflow_artifact_root: str | None
    require_cuda: bool
    min_ram_gb: float
    check_only_no_parameter_change: bool
    source_path: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "environment": self.environment,
            "data_dir": str(self.data_dir),
            "checkpoint_root": str(self.checkpoint_root),
            "reports_root": str(self.reports_root),
            "mlflow_tracking_uri": self.mlflow_tracking_uri,
            "mlflow_artifact_root": self.mlflow_artifact_root,
            "require_cuda": self.require_cuda,
            "min_ram_gb": self.min_ram_gb,
            "check_only_no_parameter_change": self.check_only_no_parameter_change,
            "source_path": self.source_path,
        }


def _resolve_path(value: Any, *, root: Path) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ExecutionError("Chemin de profil vide ou non textuel.")
    candidate = Path(value)
    return candidate if candidate.is_absolute() else root / candidate


def _resolve_tracking_uri(value: Any, *, root: Path) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ExecutionError("mlflow_tracking_uri ne peut pas être vide.")
    if value.startswith("sqlite:///"):
        raw_path = value[len("sqlite:///"):]
        path = Path(raw_path).expanduser()
        resolved = path if path.is_absolute() else root / path
        resolved = resolved.resolve()
        return f"sqlite:///{resolved.as_posix()}"
    if "://" in value:
        return value
    path = Path(value)
    resolved = path if path.is_absolute() else root / path
    return resolved.as_uri()


def _resolve_artifact_root(value: Any, *, root: Path) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ExecutionError("mlflow_artifact_root doit être un chemin non vide.")
    if "://" in value:
        return value
    path = Path(value).expanduser()
    resolved = path if path.is_absolute() else root / path
    return resolved.resolve().as_uri()


def load_execution_profile(path: str | Path) -> ExecutionProfile:
    source = Path(path)
    if not source.is_file():
        raise ExecutionError(f"Profil d'exécution introuvable : {source}")
    try:
        raw = yaml.safe_load(source.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise ExecutionError(f"Profil d'exécution illisible : {exc}") from exc
    if not isinstance(raw, Mapping):
        raise ExecutionError("Le profil d'exécution doit être un mapping YAML.")
    if raw.get("schema_version") != "coenergy_execution_profile_v1":
        raise ExecutionError("schema_version de profil d'exécution invalide.")
    environment = str(raw.get("environment", "")).lower()
    if environment not in SUPPORTED_ENVIRONMENTS:
        raise ExecutionError(
            f"execution.environment doit valoir 'local' ou 'kaggle' (reçu {environment!r})."
        )
    paths = raw.get("paths")
    if not isinstance(paths, Mapping):
        raise ExecutionError("Le profil doit contenir un bloc paths.")
    for key in ("data_dir", "checkpoint_root", "reports_root", "mlflow_tracking_uri"):
        if key not in paths:
            raise ExecutionError(f"paths.{key} manquant dans le profil.")
    resources = raw.get("resources", {})
    if not isinstance(resources, Mapping):
        raise ExecutionError("resources doit être un mapping.")
    if resources.get("check_only_no_parameter_change") is not True:
        raise ExecutionError(
            "resources.check_only_no_parameter_change doit valoir true : "
            "aucune altération silencieuse des paramètres n'est autorisée."
        )
    require_cuda = resources.get("require_cuda", False)
    if not isinstance(require_cuda, bool):
        raise ExecutionError("resources.require_cuda doit être booléen.")
    min_ram_gb = float(resources.get("min_ram_gb", 0))
    if min_ram_gb < 0:
        raise ExecutionError("resources.min_ram_gb doit être >= 0.")
    root = PROJECT_ROOT
    return ExecutionProfile(
        environment=environment,
        data_dir=_resolve_path(paths["data_dir"], root=root),
        checkpoint_root=_resolve_path(paths["checkpoint_root"], root=root),
        reports_root=_resolve_path(paths["reports_root"], root=root),
        mlflow_tracking_uri=_resolve_tracking_uri(paths["mlflow_tracking_uri"], root=root),
        mlflow_artifact_root=_resolve_artifact_root(paths.get("mlflow_artifact_root"), root=root),
        require_cuda=require_cuda,
        min_ram_gb=min_ram_gb,
        check_only_no_parameter_change=True,
        source_path=str(source),
    )


def detect_resources() -> dict[str, Any]:
    """Détection lecture seule des ressources (aucune modification de config)."""

    total_ram, available_ram = None, None
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        values: dict[str, int] = {}
        for line in meminfo.read_text(encoding="utf-8").splitlines():
            key, raw = line.split(":", 1)
            values[key] = int(raw.strip().split()[0]) * 1024
        total_ram = values.get("MemTotal")
        available_ram = values.get("MemAvailable")
    cpu_count = os.cpu_count()
    disk_free = None
    try:
        disk_free = int(shutil.disk_usage(PROJECT_ROOT).free)
    except OSError:
        disk_free = None
    cuda_available = False
    gpu_name = None
    gpu_vram_bytes = None
    try:
        import torch

        cuda_available = bool(torch.cuda.is_available())
        if cuda_available:
            gpu_name = str(torch.cuda.get_device_name(0))
            gpu_vram_bytes = int(torch.cuda.get_device_properties(0).total_memory)
    except Exception:  # noqa: BLE001, S110
        pass
    return {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "cpu_count": cpu_count,
        "ram_total_bytes": total_ram,
        "ram_available_bytes": available_ram,
        "ram_total_gb": (total_ram / (1024**3)) if total_ram else None,
        "disk_free_bytes": disk_free,
        "cuda_available": cuda_available,
        "gpu_name": gpu_name,
        "gpu_vram_bytes": gpu_vram_bytes,
        "detected_environment": "kaggle" if Path("/kaggle/working").is_dir() else "local",
    }


def check_profile_resources(
    profile: ExecutionProfile, resources: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """Vérifie les exigences minimales ; lève sans modifier aucun paramètre."""

    detected = dict(resources) if resources is not None else detect_resources()
    problems: list[str] = []
    if profile.require_cuda and not detected.get("cuda_available"):
        problems.append("CUDA requis par le profil mais indisponible.")
    total_ram = detected.get("ram_total_bytes")
    if profile.min_ram_gb > 0:
        if total_ram is None:
            problems.append("RAM totale indéterminée : minimum requis non vérifiable.")
        else:
            total_gb = float(total_ram) / (1024**3)
            if total_gb < profile.min_ram_gb:
                problems.append(
                    f"RAM totale {total_gb:.2f} GiB < minimum {profile.min_ram_gb:.2f} GiB."
                )
    if problems:
        raise ExecutionResourceError(
            "Ressources insuffisantes pour le profil sans modifier les paramètres "
            f"expérimentaux : {' '.join(problems)}"
        )
    return {
        "profile_checked": True,
        "requirements": {
            "require_cuda": profile.require_cuda,
            "min_ram_gb": profile.min_ram_gb,
        },
        "resources": detected,
        "parameters_modified": False,
    }


def apply_execution_profile(config: Any, profile: ExecutionProfile) -> Any:
    """Applique uniquement l'environnement et les chemins ; valide le reste."""

    if profile.environment not in SUPPORTED_ENVIRONMENTS:
        raise ExecutionError(f"Environnement de profil invalide : {profile.environment}")
    # Refuse un modèle/split qui pointerait vers autre chose que le split interne.
    data = getattr(config, "data", None)
    if data is None or getattr(data, "split_manifest", None) is None:
        raise ExecutionError("Configuration sans manifeste de split interne.")
    policy = dict(getattr(config, "resource_policy", {}) or {})
    policy.update(
        {
            "profile_source": profile.source_path,
            "profile_environment": profile.environment,
            "require_cuda": profile.require_cuda,
            "min_ram_gb": profile.min_ram_gb,
            "parameters_modified": False,
        }
    )
    return dataclasses.replace(
        config,
        execution_environment=profile.environment,
        checkpoint_root=profile.checkpoint_root,
        resource_policy=policy,
    )


def profile_path_for_environment(environment: str) -> Path:
    key = str(environment).lower()
    if key == "local":
        return DEFAULT_LOCAL_PROFILE
    if key == "kaggle":
        return DEFAULT_KAGGLE_PROFILE
    raise ExecutionError("environment doit valoir 'local' ou 'kaggle'.")


__all__ = [
    "DEFAULT_KAGGLE_PROFILE",
    "DEFAULT_LOCAL_PROFILE",
    "SUPPORTED_ENVIRONMENTS",
    "ExecutionError",
    "ExecutionProfile",
    "ExecutionResourceError",
    "apply_execution_profile",
    "check_profile_resources",
    "detect_resources",
    "load_execution_profile",
    "profile_path_for_environment",
]

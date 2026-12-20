"""Contrats communs d'explicabilité (P2).

L'explicabilité mesure la sensibilité d'un modèle à ses entrées : elle ne
démontre jamais une causalité physique. Les six cibles sont couvertes, avec une
note explicite pour ``HLC`` qui est reconstruite comme ``Hb[:, 0] + Hb[:, 1]``.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from coenergy.data.schema import TARGET_LABELS, TARGET_UNITS

SUPPORTED_LAYOUTS = ("NCT", "NTC")
SUPPORTED_METHODS = (
    "input_gradients",
    "integrated_gradients",
    "occlusion",
    "feature_ablation",
    "permutation",
    "shap_deep",
    "shap_gradient",
    "shap_permutation",
    "shap_kernel",
)
SHAP_METHODS = ("shap_deep", "shap_gradient", "shap_permutation", "shap_kernel")
CAPTUM_METHODS = ("integrated_gradients", "occlusion", "feature_ablation", "permutation")
TARGET_DERIVATION_NOTES: dict[str, str] = {
    "HLC": "HLC est reconstruite par somme Hb[:,0] + Hb[:,1] ; attribution dérivée, non indépendante.",
    "HLC_mit": "Composante Hb[:,0].",
    "HLC_ext": "Composante Hb[:,1].",
    "tau_b": "Composante CDT[:,0] (heures).",
    "tau_n": "Composante CDT[:,1] (heures).",
    "tau_inf": "Composante CDT[:,2] (heures).",
}


class ExplanationContractError(ValueError):
    """Requête, contexte ou résultat d'explication non conforme."""


class OptionalDependencyError(ImportError):
    """Extra optionnel absent (captum, shap, optuna)."""


def _validate_sha256(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or len(value) != 64 or any(
        character not in "0123456789abcdef" for character in value
    ):
        raise ExplanationContractError(f"{field_name} doit être un SHA-256 hexadécimal (64 caractères).")
    return value


def _validate_batch_keys(keys: Sequence[Any]) -> list[dict[str, int]]:
    normalized: list[dict[str, int]] = []
    for item in keys:
        if isinstance(item, Mapping):
            batch_id = item.get("batch_id")
            row = item.get("row")
        elif isinstance(item, (tuple, list)) and len(item) == 2:
            batch_id, row = item
        else:
            raise ExplanationContractError(f"Clé d'échantillon invalide : {item!r}.")
        if not isinstance(batch_id, int) or isinstance(batch_id, bool):
            raise ExplanationContractError("batch_id doit être un entier.")
        if not isinstance(row, int) or isinstance(row, bool) or row < 0:
            raise ExplanationContractError("row doit être un entier >= 0.")
        if batch_id in range(35, 41):
            raise ExplanationContractError(
                f"Batch de test {batch_id} interdit dans un échantillon d'explication."
            )
        if batch_id not in range(1, 29):
            raise ExplanationContractError(
                f"Batch {batch_id} hors du split interne 1–28 pour l'explicabilité."
            )
        normalized.append({"batch_id": batch_id, "row": row})
    if len({(item["batch_id"], item["row"]) for item in normalized}) != len(normalized):
        raise ExplanationContractError("Clés d'échantillon dupliquées.")
    return normalized


@dataclass(frozen=True)
class ExplanationRequest:
    """Demande d'explication entièrement traçable."""

    run_id: str
    model_key: str
    method: str
    baseline: str = "zeros"
    params: dict[str, Any] = field(default_factory=dict)
    targets: tuple[str, ...] = tuple(TARGET_LABELS)
    seed: int = 42
    split_manifest_hash: str | None = None
    dataset_fingerprint: str | None = None
    normalization_hash: str | None = None
    git_commit: str | None = None
    checkpoint_sha256: str | None = None
    sample_keys: list[dict[str, int]] | None = None
    sample_size: int | None = None
    split_version: str | None = None
    versions: dict[str, str] = field(default_factory=dict)
    created_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat(timespec="seconds"))

    def validate(self) -> dict[str, Any]:
        if not isinstance(self.run_id, str) or not self.run_id.strip():
            raise ExplanationContractError("run_id manquant.")
        if not isinstance(self.model_key, str) or not self.model_key.strip():
            raise ExplanationContractError("model_key manquant.")
        if self.method not in SUPPORTED_METHODS:
            raise ExplanationContractError(
                f"Méthode inconnue : {self.method!r}. Supportées : {SUPPORTED_METHODS}."
            )
        if not isinstance(self.baseline, str) or not self.baseline:
            raise ExplanationContractError("baseline manquante.")
        if not isinstance(self.seed, int) or isinstance(self.seed, bool) or self.seed < 0:
            raise ExplanationContractError("seed invalide.")
        if not isinstance(self.params, Mapping):
            raise ExplanationContractError("params doit être un mapping.")
        if self.method == "shap_kernel":
            sample_size = int(self.params.get("background_size", self.params.get("eval_samples", 0)))
            if sample_size > 50:
                raise ExplanationContractError(
                    "shap_kernel est limité à un très petit échantillon (<= 50)."
                )
        if not self.targets or any(target not in TARGET_LABELS for target in self.targets):
            raise ExplanationContractError(f"targets invalides : {self.targets}.")
        if len(set(self.targets)) != len(self.targets):
            raise ExplanationContractError("targets contient des doublons.")
        if self.targets and set(self.targets) & set(TARGET_LABELS):
            pass
        if self.split_manifest_hash is not None:
            _validate_sha256(self.split_manifest_hash, "split_manifest_hash")
        if self.dataset_fingerprint is not None:
            _validate_sha256(self.dataset_fingerprint, "dataset_fingerprint")
        if self.normalization_hash is not None:
            _validate_sha256(self.normalization_hash, "normalization_hash")
        if self.checkpoint_sha256 is not None:
            _validate_sha256(self.checkpoint_sha256, "checkpoint_sha256")
        keys = _validate_batch_keys(self.sample_keys or [])
        if self.sample_keys is not None and self.sample_size is not None and len(keys) != self.sample_size:
            raise ExplanationContractError("sample_size incohérent avec sample_keys.")
        if self.sample_size is not None and (not isinstance(self.sample_size, int) or self.sample_size <= 0):
            raise ExplanationContractError("sample_size doit être un entier > 0.")
        return self.as_dict()

    def as_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "model_key": self.model_key,
            "method": self.method,
            "baseline": self.baseline,
            "params": {str(k): v for k, v in self.params.items()},
            "targets": list(self.targets),
            "target_derivation_notes": {
                target: TARGET_DERIVATION_NOTES[target] for target in self.targets
            },
            "seed": int(self.seed),
            "split_manifest_hash": self.split_manifest_hash,
            "dataset_fingerprint": self.dataset_fingerprint,
            "normalization_hash": self.normalization_hash,
            "git_commit": self.git_commit,
            "checkpoint_sha256": self.checkpoint_sha256,
            "sample_keys": list(self.sample_keys or []),
            "sample_size": self.sample_size,
            "split_version": self.split_version,
            "versions": {str(k): str(v) for k, v in self.versions.items()},
            "created_at": self.created_at,
            "causal_claim": False,
        }


@dataclass
class ExplanationContext:
    """Contexte résolu : modèle chargé, architecture, empreintes et métadonnées."""

    request: ExplanationRequest
    model: Any
    architecture: dict[str, Any]
    layout: str
    checkpoint_path: Path | None = None
    checkpoint_sha256: str | None = None
    config: dict[str, Any] = field(default_factory=dict)
    normalization: dict[str, Any] = field(default_factory=dict)
    extra_metadata: dict[str, Any] = field(default_factory=dict)

    def metadata(self) -> dict[str, Any]:
        return {
            "request": self.request.as_dict(),
            "architecture": dict(self.architecture),
            "layout": self.layout,
            "checkpoint_path": str(self.checkpoint_path) if self.checkpoint_path else None,
            "checkpoint_sha256": self.checkpoint_sha256,
            "config": dict(self.config),
            "normalization": {
                key: value
                for key, value in self.normalization.items()
                if key in {"hash", "metadata"}
            },
            "targets_metadata": {
                target: {
                    "unit": TARGET_UNITS[target],
                    "derivation": TARGET_DERIVATION_NOTES[target],
                }
                for target in self.request.targets
            },
            "extra": dict(self.extra_metadata),
            "causal_claim": False,
        }


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


__all__ = [
    "CAPTUM_METHODS",
    "SHAP_METHODS",
    "SUPPORTED_LAYOUTS",
    "SUPPORTED_METHODS",
    "TARGET_DERIVATION_NOTES",
    "ExplanationContext",
    "ExplanationContractError",
    "ExplanationRequest",
    "OptionalDependencyError",
    "file_sha256",
]

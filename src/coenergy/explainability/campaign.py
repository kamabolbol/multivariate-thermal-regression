"""Protocole de campagne d'explicabilité P5/P8 (parité et traçabilité)."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from coenergy.data.schema import TARGET_LABELS
from coenergy.explainability.contracts import (
    CAPTUM_METHODS,
    SHAP_METHODS,
    SUPPORTED_METHODS,
    ExplanationContractError,
)

REQUIRED_PROTOCOL_FIELDS = (
    "protocol_version",
    "split_manifest",
    "sample_size",
    "sample_seed",
    "targets",
    "baseline",
    "methods",
    "params",
)


def _canonical(payload: Mapping[str, Any]) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def validate_protocol(protocol: Any, *, base_dir: Path | None = None) -> dict[str, Any]:
    """Valide un bloc ``protocol`` de campagne (P5 ou P8)."""

    if not isinstance(protocol, Mapping):
        raise ExplanationContractError("protocol doit être un mapping.")
    missing = [key for key in REQUIRED_PROTOCOL_FIELDS if key not in protocol]
    if missing:
        raise ExplanationContractError(f"Champs protocol manquants : {missing}.")
    version = protocol["protocol_version"]
    if not isinstance(version, str) or not version.strip():
        raise ExplanationContractError("protocol_version doit être une chaîne non vide.")
    sample_size = protocol["sample_size"]
    if not isinstance(sample_size, int) or isinstance(sample_size, bool) or sample_size <= 0:
        raise ExplanationContractError("protocol.sample_size doit être un entier > 0.")
    if sample_size > 1000:
        raise ExplanationContractError(
            "protocol.sample_size > 1000 : extension seulement après critères de stabilité fixés."
        )
    seed = protocol["sample_seed"]
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise ExplanationContractError("protocol.sample_seed doit être un entier >= 0.")
    targets = protocol["targets"]
    if (
        not isinstance(targets, (list, tuple))
        or any(target not in TARGET_LABELS for target in targets)
        or len(set(targets)) != len(targets)
        or set(targets) != set(TARGET_LABELS)
    ):
        raise ExplanationContractError(
            f"protocol.targets doit couvrir exactement les six cibles {list(TARGET_LABELS)}."
        )
    baseline = protocol["baseline"]
    if not isinstance(baseline, str) or not baseline.strip():
        raise ExplanationContractError("protocol.baseline doit être une chaîne non vide.")
    methods = protocol["methods"]
    if not isinstance(methods, (list, tuple)) or not methods:
        raise ExplanationContractError("protocol.methods doit être une liste non vide.")
    if len(set(methods)) != len(methods) or any(m not in SUPPORTED_METHODS for m in methods):
        raise ExplanationContractError(
            f"protocol.methods doit contenir uniquement {SUPPORTED_METHODS} sans doublon."
        )
    params = protocol["params"]
    if not isinstance(params, Mapping):
        raise ExplanationContractError("protocol.params doit être un mapping.")
    for method, values in params.items():
        if method not in SUPPORTED_METHODS:
            raise ExplanationContractError(f"protocol.params méthode inconnue : {method!r}.")
        if not isinstance(values, Mapping):
            raise ExplanationContractError(
                f"protocol.params[{method!r}] doit être un mapping."
            )
        if method == "shap_kernel":
            size = int(values.get("background_size", values.get("eval_samples", 0)))
            if size > 50:
                raise ExplanationContractError("shap_kernel limité à <= 50 (background_size).")
    if "shap_kernel" in methods and "shap_kernel" not in params:
        raise ExplanationContractError("shap_kernel exige des params explicites (limite <= 50).")
    split_manifest = protocol["split_manifest"]
    if not isinstance(split_manifest, str) or not split_manifest.strip():
        raise ExplanationContractError("protocol.split_manifest doit être un chemin.")
    manifest_path = Path(split_manifest)
    if not manifest_path.is_absolute():
        root = Path(__file__).resolve().parents[3] if base_dir is None else base_dir
        manifest_path = root / manifest_path
    if not manifest_path.is_file():
        raise ExplanationContractError(f"protocol.split_manifest introuvable : {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("test_batches_accessed") is not False:
        raise ExplanationContractError("Le manifeste de split doit déclarer test_batches_accessed=false.")
    if any(int(value) not in range(1, 29) for value in manifest.get("source_batches", [])):
        raise ExplanationContractError("protocol.split_manifest doit être strictement inclus dans 1–28.")
    normalized = {
        "protocol_version": str(version),
        "split_manifest": str(protocol["split_manifest"]),
        "split_manifest_hash": str(manifest.get("hash", "")),
        "sample_size": int(sample_size),
        "sample_seed": int(seed),
        "targets": [str(target) for target in targets],
        "baseline": str(baseline),
        "methods": [str(method) for method in methods],
        "params": {
            str(method): {str(k): v for k, v in dict(values).items()}
            for method, values in params.items()
        },
    }
    return normalized


def protocol_fingerprint(protocol: Any, *, base_dir: Path | None = None) -> str:
    """Hash canonique d'un protocole (hors chemins de sortie/checkpoint)."""

    normalized = validate_protocol(protocol, base_dir=base_dir)
    return hashlib.sha256(_canonical(normalized).encode("utf-8")).hexdigest()


def assert_protocol_parity(
    protocol_a: Any,
    protocol_b: Any,
    *,
    base_dir: Path | None = None,
) -> dict[str, Any]:
    """Vérifie que deux campagnes partagent exactement le même protocole."""

    norm_a = validate_protocol(protocol_a, base_dir=base_dir)
    norm_b = validate_protocol(protocol_b, base_dir=base_dir)
    hash_a = hashlib.sha256(_canonical(norm_a).encode("utf-8")).hexdigest()
    hash_b = hashlib.sha256(_canonical(norm_b).encode("utf-8")).hexdigest()
    if norm_a != norm_b:
        differing = sorted(
            key
            for key in set(norm_a) | set(norm_b)
            if norm_a.get(key) != norm_b.get(key)
        )
        raise ExplanationContractError(
            "Parité de protocole rompue entre les campagnes ; champs divergents : "
            f"{differing}."
        )
    return {
        "fingerprint": hash_a,
        "fingerprint_b": hash_b,
        "fields": norm_a,
        "methods_supported": {
            "captum": list(CAPTUM_METHODS),
            "shap": list(SHAP_METHODS),
        },
    }


def load_campaign_config(path: str | Path) -> dict[str, Any]:
    """Charge un YAML de campagne, valide le bloc protocol et retourne le mapping."""

    import yaml

    source = Path(path)
    if not source.is_file():
        raise ExplanationContractError(f"Configuration de campagne introuvable : {source}")
    payload = yaml.safe_load(source.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ExplanationContractError("Configuration de campagne : mapping YAML attendu.")
    result = dict(payload)
    if "protocol" not in result:
        raise ExplanationContractError("Configuration de campagne sans bloc 'protocol'.")
    result["protocol_normalized"] = validate_protocol(result["protocol"], base_dir=None)
    result["protocol_fingerprint"] = protocol_fingerprint(result["protocol"], base_dir=None)
    return result


__all__ = [
    "REQUIRED_PROTOCOL_FIELDS",
    "assert_protocol_parity",
    "load_campaign_config",
    "protocol_fingerprint",
    "validate_protocol",
]

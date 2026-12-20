"""Espaces de recherche et garde-fous Optuna (P7)."""

from __future__ import annotations

import importlib.util
from collections.abc import Mapping
from typing import Any

from coenergy.data.schema import TARGET_LABELS


class TuningError(ValueError):
    """Configuration ou espace de recherche Optuna invalide."""


class TuningDependencyError(ImportError):
    """Extra Optuna absent ou incompatible."""


# Paramètres autorisés par modèle. Les clés d'architecture interdites
# (input_layout, output_dim, activation de sortie, reconstruction HLC...) ne
# sont jamais modifiables par l'optimisation.
MODEL_SPACES: dict[str, dict[str, dict[str, Any]]] = {
    "gru": {
        "hidden_size": {"type": "int", "low": 32, "high": 128, "step": 16},
        "num_layers": {"type": "int", "low": 1, "high": 2},
        "dropout": {"type": "float", "low": 0.0, "high": 0.3, "step": 0.05},
        "lr": {"type": "float", "low": 1.0e-4, "high": 5.0e-3, "log": True},
        "weight_decay": {"type": "float", "low": 1.0e-6, "high": 1.0e-2, "log": True},
    },
    "cnn_gru": {
        "conv_channels": {"type": "categorical", "choices": [[16], [32], [64]]},
        "hidden_size": {"type": "int", "low": 32, "high": 128, "step": 16},
        "num_layers": {"type": "int", "low": 1, "high": 2},
        "dropout": {"type": "float", "low": 0.0, "high": 0.3, "step": 0.05},
        "lr": {"type": "float", "low": 1.0e-4, "high": 5.0e-3, "log": True},
        "weight_decay": {"type": "float", "low": 1.0e-6, "high": 1.0e-2, "log": True},
    },
}
OPTIMIZER_KEYS = {"lr", "weight_decay"}
MODEL_KEYS = {
    "gru": {"hidden_size", "num_layers", "dropout"},
    "cnn_gru": {"conv_channels", "hidden_size", "num_layers", "dropout"},
}


def validate_search_space(model_key: str, space: Any) -> dict[str, dict[str, Any]]:
    """Valide un espace de recherche sans importer Optuna."""

    if model_key not in MODEL_SPACES:
        raise TuningError(f"Modèle non pris en charge pour Optuna : {model_key!r}.")
    if not isinstance(space, Mapping) or not space:
        raise TuningError("search_space doit être un mapping non vide.")
    allowed = MODEL_KEYS[model_key] | OPTIMIZER_KEYS
    unknown = sorted(set(space) - allowed)
    if unknown:
        raise TuningError(f"Paramètres non autorisés dans search_space : {unknown}.")
    normalized: dict[str, dict[str, Any]] = {}
    for name, spec in space.items():
        if not isinstance(spec, Mapping):
            raise TuningError(f"Spécification invalide pour {name}.")
        kind = str(spec.get("type", ""))
        if kind == "int":
            low, high = int(spec["low"]), int(spec["high"])
            step = int(spec.get("step", 1))
            if low > high or step <= 0:
                raise TuningError(f"Bornes/pas invalides pour {name}.")
            if name == "num_layers" and (low < 1 or high > 3):
                raise TuningError("num_layers doit rester dans [1, 3].")
            if name == "hidden_size" and (low < 8 or high > 256):
                raise TuningError("hidden_size doit rester dans [8, 256].")
            normalized[name] = {"type": "int", "low": low, "high": high, "step": step}
        elif kind == "float":
            low, high = float(spec["low"]), float(spec["high"])
            if low > high or low < 0:
                raise TuningError(f"Bornes invalides pour {name}.")
            entry: dict[str, Any] = {"type": "float", "low": low, "high": high}
            if spec.get("log"):
                if low <= 0:
                    raise TuningError(f"Échelle log impossible pour {name} avec low <= 0.")
                entry["log"] = True
            elif "step" in spec:
                step = float(spec["step"])
                if step <= 0:
                    raise TuningError(f"Pas invalide pour {name}.")
                entry["step"] = step
            if name == "dropout" and high >= 1.0:
                raise TuningError("dropout doit rester strictement < 1.")
            normalized[name] = entry
        elif kind == "categorical":
            choices = spec.get("choices")
            if not isinstance(choices, list) or not choices:
                raise TuningError(f"choices invalide pour {name}.")
            if name == "conv_channels":
                for choice in choices:
                    if (
                        not isinstance(choice, list)
                        or not choice
                        or any(not isinstance(v, int) or v <= 0 for v in choice)
                    ):
                        raise TuningError("conv_channels doit être une liste de canaux > 0.")
            normalized[name] = {"type": "categorical", "choices": list(choices)}
        else:
            raise TuningError(f"Type de paramètre inconnu pour {name} : {kind!r}.")
    return normalized


def suggest_parameters(trial: Any, space: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """Échantillonne les paramètres via une interface compatible Optuna Trial.

    ``trial`` doit exposer ``suggest_int``, ``suggest_float`` et
    ``suggest_categorical`` ; aucun import Optuna n'est requis ici.
    """

    params: dict[str, Any] = {}
    for name, spec in space.items():
        kind = spec["type"]
        if kind == "int":
            params[name] = int(
                trial.suggest_int(name, int(spec["low"]), int(spec["high"]), step=int(spec["step"]))
            )
        elif kind == "float":
            if spec.get("log"):
                params[name] = float(
                    trial.suggest_float(name, float(spec["low"]), float(spec["high"]), log=True)
                )
            elif "step" in spec:
                params[name] = float(
                    trial.suggest_float(
                        name, float(spec["low"]), float(spec["high"]), step=float(spec["step"])
                    )
                )
            else:
                params[name] = float(
                    trial.suggest_float(name, float(spec["low"]), float(spec["high"]))
                )
        else:
            params[name] = trial.suggest_categorical(name, list(spec["choices"]))
    return params


def require_optuna() -> Any:
    """Importe Optuna uniquement à l'exécution réelle d'une étude."""

    if importlib.util.find_spec("optuna") is None:
        raise TuningDependencyError(
            "Optuna n'est pas installé. Installer l'extra épinglé "
            "(optuna==4.2.0) avant --execute ; le dry-run reste disponible sans lui."
        )
    try:
        import optuna  # type: ignore[import-not-found]
    except Exception as exc:
        raise TuningDependencyError(f"Import Optuna impossible : {exc}") from exc
    return optuna


def validate_targets(targets: Any) -> list[str]:
    if not isinstance(targets, (list, tuple)) or not targets:
        raise TuningError("targets doit être une liste non vide.")
    normalized = [str(value) for value in targets]
    if len(set(normalized)) != len(normalized):
        raise TuningError("targets contient des doublons.")
    if set(normalized) != set(TARGET_LABELS):
        raise TuningError(f"L'étude doit couvrir les six cibles par cible : {list(TARGET_LABELS)}.")
    return normalized


__all__ = [
    "MODEL_KEYS",
    "MODEL_SPACES",
    "OPTIMIZER_KEYS",
    "TuningDependencyError",
    "TuningError",
    "require_optuna",
    "suggest_parameters",
    "validate_search_space",
    "validate_targets",
]

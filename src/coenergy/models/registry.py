"""Registre déclaratif des modèles (``configs/model_registry.toml``).

Le registre est l'unique source de vérité pour :

- l'identifiant et le nom MLflow d'un modèle ;
- son module et sa classe d'implémentation ;
- son architecture et sa version.

Les modèles déclarés sans ``module``/``class`` sont considérés comme **non
implémentés** : la factory lève alors une erreur explicite au lieu de deviner.
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from coenergy.config import CONFIG_DIR

REGISTRY_PATH = CONFIG_DIR / "model_registry.toml"


class RegistryError(ValueError):
    """Registre absent, vide ou incohérent."""


@dataclass(frozen=True)
class ModelRecord:
    key: str
    model_id: str
    name: str
    family: str
    version: str
    description: str
    architecture: str
    module: str | None
    class_name: str | None
    default_config: dict[str, Any]

    @property
    def implemented(self) -> bool:
        return bool(self.module and self.class_name)


def load_registry(path: str | Path = REGISTRY_PATH) -> dict[str, ModelRecord]:
    """Charge et valide le registre. Les ID et noms doivent être uniques."""

    source = Path(path)
    if not source.is_file():
        raise RegistryError(f"Registre introuvable : {source}")

    with source.open("rb") as handle:
        payload = tomllib.load(handle)

    models = payload.get("models")
    if not isinstance(models, dict) or not models:
        raise RegistryError("Le registre ne contient aucun modèle.")

    used_ids: set[str] = set()
    used_names: set[str] = set()
    records: dict[str, ModelRecord] = {}
    for key, raw in models.items():
        for field in ("id", "name", "family", "version"):
            if not raw.get(field):
                raise RegistryError(f"Champ '{field}' manquant pour '{key}'.")
        if raw["id"] in used_ids:
            raise RegistryError(f"ID dupliqué : {raw['id']}.")
        if raw["name"] in used_names:
            raise RegistryError(f"Nom dupliqué : {raw['name']}.")
        used_ids.add(raw["id"])
        used_names.add(raw["name"])

        module = raw.get("module")
        class_name = raw.get("class")
        if bool(module) != bool(class_name):
            raise RegistryError(
                f"'{key}' doit déclarer 'module' et 'class' ensemble, ou aucun des deux."
            )
        records[key] = ModelRecord(
            key=key,
            model_id=str(raw["id"]),
            name=str(raw["name"]),
            family=str(raw["family"]),
            version=str(raw["version"]),
            description=str(raw.get("description", "")),
            architecture=str(raw.get("architecture", raw["family"])),
            module=str(module) if module else None,
            class_name=str(class_name) if class_name else None,
            default_config=dict(raw.get("default_config", {})),
        )
    return records


def get_model_record(model_key: str, path: str | Path = REGISTRY_PATH) -> ModelRecord:
    registry = load_registry(path)
    try:
        return registry[model_key]
    except KeyError as exc:
        available = ", ".join(sorted(registry))
        raise RegistryError(f"Modèle inconnu : '{model_key}'. Disponibles : {available}.") from exc


__all__ = [
    "REGISTRY_PATH",
    "ModelRecord",
    "RegistryError",
    "get_model_record",
    "load_registry",
]

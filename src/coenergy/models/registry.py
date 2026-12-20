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
# Extensions non verrouillées du registre (ex. M5 ajouté après le gel du
# protocole sans modifier configs/model_registry.toml ni le verrou).
REGISTRY_EXTENSIONS_DIR = CONFIG_DIR / "model_registry_extensions"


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


def _read_registry_payload(source: Path) -> dict[str, Any]:
    if not source.is_file():
        raise RegistryError(f"Registre introuvable : {source}")
    try:
        with source.open("rb") as handle:
            payload = tomllib.load(handle)
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise RegistryError(f"Registre illisible ({source}) : {exc}") from exc
    models = payload.get("models")
    if not isinstance(models, dict) or not models:
        raise RegistryError(f"Le registre ne contient aucun modèle : {source}")
    return dict(models)


def _merge_registry_models(source: Path) -> dict[str, dict[str, Any]]:
    """Lit le registre principal et, pour le chemin par défaut, ses extensions."""

    merged = _read_registry_payload(source)
    if source.resolve() == REGISTRY_PATH.resolve():
        extension_dir = REGISTRY_EXTENSIONS_DIR
        if extension_dir.is_dir():
            for extension in sorted(extension_dir.glob("*.toml")):
                extra = _read_registry_payload(extension)
                duplicates = sorted(set(merged) & set(extra))
                if duplicates:
                    raise RegistryError(
                        f"Clés de modèle dupliquées entre registre et extension : {duplicates}"
                    )
                merged.update(extra)
    return merged


def load_registry(path: str | Path = REGISTRY_PATH) -> dict[str, ModelRecord]:
    """Charge et valide le registre. Les ID et noms doivent être uniques."""

    source = Path(path)
    models = _merge_registry_models(source)

    used_ids: set[str] = set()
    used_names: set[str] = set()
    records: dict[str, ModelRecord] = {}
    for key, raw in models.items():
        if not isinstance(raw, dict):
            raise RegistryError(f"Entrée de registre invalide pour '{key}'.")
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
    "REGISTRY_EXTENSIONS_DIR",
    "REGISTRY_PATH",
    "ModelRecord",
    "RegistryError",
    "get_model_record",
    "load_registry",
]

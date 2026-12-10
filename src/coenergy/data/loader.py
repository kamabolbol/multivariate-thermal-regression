"""Chargement des batchs de simulations thermiques.

Les fichiers ``.pt`` fournis avec le challenge ont été sérialisés avec
``pickle`` et référencent la classe
``thermal_dynamics_sim.utils.data_to_save.ToSaveSimul``. Ce package n'est pas
fourni ; le loader enregistre donc un module de compatibilité minimal avant
d'appeler ``torch.load``.

Sécurité
--------
``torch.load(..., weights_only=False)`` exécute la désérialisation pickle.
Il ne doit être utilisé que sur les fichiers de données de confiance fournis
avec le challenge. Ne jamais charger un ``.pt`` provenant d'une source
inconnue avec ce loader.
"""

from __future__ import annotations

import re
import sys
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType

import torch

from coenergy.data.schema import BATCH_DIR, TEST_BATCHES

datatype = torch.float32

_REQUIRED_ATTRIBUTES = (
    "HLC",
    "Hb",
    "CDT",
    "indoor_temperature",
    "indoor_U",
    "solicitation",
    "solicitation_field_names",
    "Hb_labels",
)

_BATCH_FILENAME_RE = re.compile(r"^batch_(\d+)\.pt$")


@dataclass
class ToSaveSimul:
    """Structure des objets sérialisés dans les fichiers ``batch_*.pt``."""

    HLC: torch.Tensor = field(default_factory=lambda: torch.empty(0, dtype=datatype))
    CDT: torch.Tensor = field(default_factory=lambda: torch.empty(0, dtype=datatype))
    indoor_temperature: torch.Tensor = field(default_factory=lambda: torch.empty(0, dtype=datatype))
    indoor_U: torch.Tensor = field(default_factory=lambda: torch.empty(0, dtype=datatype))
    solicitation: torch.Tensor = field(default_factory=lambda: torch.empty(0, dtype=datatype))
    solicitation_field_names: list[str] = field(default_factory=list)
    Hb: torch.Tensor = field(default_factory=lambda: torch.empty(0, dtype=datatype))
    Hb_labels: list[str] = field(default_factory=list)


def _ensure_pickle_compatibility() -> None:
    """Enregistre les modules attendus par le pickle, sans écraser l'existant."""

    package = sys.modules.get("thermal_dynamics_sim")
    if package is None:
        package = ModuleType("thermal_dynamics_sim")
        package.__package__ = "thermal_dynamics_sim"
        package.__path__ = []  # type: ignore[attr-defined]
        sys.modules["thermal_dynamics_sim"] = package

    utils = sys.modules.get("thermal_dynamics_sim.utils")
    if utils is None:
        utils = ModuleType("thermal_dynamics_sim.utils")
        utils.__package__ = "thermal_dynamics_sim.utils"
        utils.__path__ = []  # type: ignore[attr-defined]
        sys.modules["thermal_dynamics_sim.utils"] = utils

    data_to_save = sys.modules.get("thermal_dynamics_sim.utils.data_to_save")
    if data_to_save is None:
        data_to_save = ModuleType("thermal_dynamics_sim.utils.data_to_save")
        data_to_save.__package__ = "thermal_dynamics_sim.utils"
        data_to_save.__path__ = []  # type: ignore[attr-defined]
        sys.modules["thermal_dynamics_sim.utils.data_to_save"] = data_to_save

    # Attributs de package nécessaires à certains imports relatifs.
    if not hasattr(package, "utils"):
        package.utils = utils  # type: ignore[attr-defined]
    if not hasattr(utils, "data_to_save"):
        utils.data_to_save = data_to_save  # type: ignore[attr-defined]

    # La classe doit être disponible sous le chemin exact utilisé au pickle.
    if not hasattr(data_to_save, "ToSaveSimul"):
        data_to_save.ToSaveSimul = ToSaveSimul  # type: ignore[attr-defined]


def _is_simulation_object(obj: object) -> bool:
    return all(hasattr(obj, attribute) for attribute in _REQUIRED_ATTRIBUTES)


def list_batches(batch_dir: str | Path = BATCH_DIR) -> list[Path]:
    """Retourne les batchs triés numériquement (1, 2, …, 10, …, 40).

    Les fichiers dont le nom ne correspond pas exactement à ``batch_<entier>.pt``
    sont ignorés (par exemple les copies ``batch_1 (copier 1).pt``).
    """

    directory = Path(batch_dir)
    if not directory.is_dir():
        raise FileNotFoundError(f"Répertoire de batchs introuvable : {directory}")

    indexed: list[tuple[int, Path]] = []
    for path in directory.iterdir():
        match = _BATCH_FILENAME_RE.fullmatch(path.name)
        if match is not None and path.is_file():
            indexed.append((int(match.group(1)), path))

    if not indexed:
        raise FileNotFoundError(f"Aucun fichier batch_*.pt dans {directory}")

    indexed.sort(key=lambda item: item[0])
    return [path for _, path in indexed]


def list_batch_ids(batch_dir: str | Path = BATCH_DIR) -> list[int]:
    """Retourne les identifiants numériques des batchs disponibles."""

    return [
        int(_BATCH_FILENAME_RE.fullmatch(path.name).group(1)) for path in list_batches(batch_dir)
    ]


def batch_path(batch_id: int, batch_dir: str | Path = BATCH_DIR) -> Path:
    """Construit et vérifie le chemin d'un batch donné."""

    if not isinstance(batch_id, int) or batch_id <= 0:
        raise ValueError(f"Identifiant de batch invalide : {batch_id!r}")

    path = Path(batch_dir) / f"batch_{batch_id}.pt"
    if not path.is_file():
        raise FileNotFoundError(f"Batch {batch_id} introuvable : {path}")
    return path


def load_batch(
    batch_id: int,
    batch_dir: str | Path = BATCH_DIR,
    *,
    map_location: str | torch.device = "cpu",
    allow_test: bool = False,
) -> ToSaveSimul:
    """Charge un seul batch en mémoire.

    Parameters
    ----------
    batch_id:
        Identifiant entier du batch (1 à 40).
    batch_dir:
        Répertoire contenant les fichiers ``batch_*.pt``.
    map_location:
        Emplacement de chargement des tenseurs (CPU par défaut pour maîtriser
        la RAM).
    allow_test:
        Autorise explicitement le chargement des batchs de test (35–40).
        Faux par défaut : le jeu de test reste inaccessible pendant les
        Sprints 1 et 2.

    Raises
    ------
    PermissionError
        Si ``batch_id`` appartient au jeu de test et que ``allow_test`` est faux.
    FileNotFoundError
        Si le fichier n'existe pas.
    RuntimeError
        Si la désérialisation échoue.
    TypeError
        Si l'objet chargé ne possède pas l'interface attendue.
    """

    if batch_id in TEST_BATCHES and not allow_test:
        raise PermissionError(
            f"Batch {batch_id} appartient au jeu de test {TEST_BATCHES} : "
            "accès interdit pendant les Sprints 1 et 2. "
            "Passer allow_test=True uniquement pour l'évaluation finale."
        )

    path = batch_path(batch_id, batch_dir)
    _ensure_pickle_compatibility()

    try:
        data = torch.load(path, map_location=map_location, weights_only=False)
    except Exception as exc:  # pragma: no cover - message dépendant de torch
        raise RuntimeError(f"Échec du chargement de {path} : {exc}") from exc

    if not _is_simulation_object(data):
        raise TypeError(
            f"Objet inattendu dans {path} : {type(data)!r}. "
            f"Attributs requis : {', '.join(_REQUIRED_ATTRIBUTES)}"
        )
    return data  # type: ignore[return-value]


def iter_batches(
    batch_ids: Sequence[int],
    batch_dir: str | Path = BATCH_DIR,
    *,
    allow_test: bool = False,
) -> Iterable[tuple[int, ToSaveSimul]]:
    """Itère sur des batchs en ne gardant qu'un seul batch en mémoire.

    Le batch précédent est libéré à chaque itération. Cette fonction est
    destinée aux calculs incrémentaux (normalisation, audit).
    """

    for batch_id in batch_ids:
        yield batch_id, load_batch(batch_id, batch_dir, allow_test=allow_test)


__all__ = [
    "ToSaveSimul",
    "batch_path",
    "iter_batches",
    "list_batch_ids",
    "list_batches",
    "load_batch",
]

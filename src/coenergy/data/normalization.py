"""Normalisation batch-par-batch, **ajustée sur le train uniquement**.

Choix : ``StandardScaler`` avec ``partial_fit`` (accumulation exacte de la
moyenne et de la variance), plutôt que ``RobustScaler`` qui exige des
quantiles exacts et ne permet pas d'apprentissage incrémental sur 1,4 M de
lignes sans charger tout le train en mémoire.

Les cibles ne sont pas normalisées : décision scientifique reportée au
Sprint 4 (stabilité d'entraînement), documentée dans le rapport de sprint.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn
from sklearn.preprocessing import StandardScaler

from coenergy.config import PROJECT_ROOT
from coenergy.data.dataset import iter_partitions

SCALER_VERSION = "standard_v001"
DEFAULT_SCALER_PATH = (
    PROJECT_ROOT / "data" / "processed" / "normalization" / f"{SCALER_VERSION}.json"
)
FIT_CHUNK_ROWS = 100_000


def _utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def fit_standard_scaler(
    root: str | Path,
    batch_ids: Sequence[int],
    columns: Sequence[str],
    *,
    layer: str = "raw",
    chunk_rows: int = FIT_CHUNK_ROWS,
) -> tuple[StandardScaler, dict[str, Any]]:
    """Ajuste un ``StandardScaler`` en streaming sur les partitions fournies.

    L'appelant doit passer **uniquement** des batchs de train : cette fonction
    n'a aucun moyen de le vérifier seule, le contrôle est assuré par
    ``scripts/finalize_dataset.py`` et par les tests anti-fuite.
    """

    if not batch_ids:
        raise ValueError("Aucun batch fourni pour l'ajustement du scaler.")

    scaler = StandardScaler()
    n_rows = 0
    for _batch_id, frame in iter_partitions(
        root, list(batch_ids), columns=list(columns), layer=layer
    ):
        values = frame[list(columns)].to_numpy(dtype=np.float32)
        for start in range(0, len(values), chunk_rows):
            scaler.partial_fit(values[start : start + chunk_rows])
        n_rows += len(values)

    meta = {
        "scaler_version": SCALER_VERSION,
        "method": "standard",
        "with_mean": True,
        "with_std": True,
        "columns": list(columns),
        "n_rows_fit": int(n_rows),
        "n_samples_seen": int(scaler.n_samples_seen_),
        "train_batch_ids": [int(batch_id) for batch_id in batch_ids],
        "fitted_at": _utc_now(),
        "sklearn_version": sklearn.__version__,
        "numpy_version": np.__version__,
        "targets_normalized": False,
    }
    return scaler, meta


def save_scaler(
    scaler: StandardScaler,
    meta: dict[str, Any],
    path: str | Path = DEFAULT_SCALER_PATH,
) -> Path:
    """Écrit les paramètres du scaler en JSON (auditable, sans pickle)."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        **meta,
        "mean": np.asarray(scaler.mean_, dtype=np.float64).tolist(),
        "scale": np.asarray(scaler.scale_, dtype=np.float64).tolist(),
        "var": np.asarray(scaler.var_, dtype=np.float64).tolist(),
    }
    destination.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return destination


def load_scaler(path: str | Path = DEFAULT_SCALER_PATH) -> tuple[StandardScaler, dict[str, Any]]:
    """Reconstruit un ``StandardScaler`` depuis un JSON sauvegardé."""

    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Scaler introuvable : {source}")
    payload = json.loads(source.read_text(encoding="utf-8"))
    required = ("columns", "mean", "scale", "var", "n_samples_seen")
    missing = [key for key in required if key not in payload]
    if missing:
        raise ValueError(f"Scaler incomplet ({source}) : clés manquantes {missing}")

    scaler = StandardScaler()
    scaler.mean_ = np.asarray(payload["mean"], dtype=np.float64)
    scaler.scale_ = np.asarray(payload["scale"], dtype=np.float64)
    scaler.var_ = np.asarray(payload["var"], dtype=np.float64)
    scaler.n_samples_seen_ = np.int64(payload["n_samples_seen"])
    scaler.n_features_in_ = len(payload["columns"])
    scaler.with_mean = True
    scaler.with_std = True
    return scaler, payload


def transform_frame(
    frame: pd.DataFrame,
    scaler: StandardScaler,
    columns: Sequence[str],
) -> pd.DataFrame:
    """Applique le scaler ; ne modifie jamais le DataFrame d'entrée."""

    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise KeyError(f"Colonnes absentes : {missing}")
    transformed = frame.copy()
    values = frame[list(columns)].to_numpy(dtype=np.float32)
    transformed[list(columns)] = scaler.transform(values).astype(np.float32)
    return transformed


__all__ = [
    "DEFAULT_SCALER_PATH",
    "FIT_CHUNK_ROWS",
    "SCALER_VERSION",
    "fit_standard_scaler",
    "load_scaler",
    "save_scaler",
    "transform_frame",
]

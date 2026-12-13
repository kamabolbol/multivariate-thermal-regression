"""Canonicalisation des prédictions (formats long et large).

Cette couche est indépendante de CQAF et de l'entraînement : elle transforme
un DataFrame ou un fichier en table canonique
``(simulation_id, target, y_true, y_pred)``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from coenergy.data.schema import TARGET_LABELS


class PredictionFormatError(ValueError):
    """Format de prédictions non reconnu."""


def read_frame(value: pd.DataFrame | str | Path) -> pd.DataFrame:
    if isinstance(value, pd.DataFrame):
        return value.copy()
    path = Path(value)
    if not path.is_file():
        raise FileNotFoundError(f"Fichier introuvable : {path}")
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    if path.suffix.lower() in {".csv", ".txt"}:
        return pd.read_csv(path)
    raise PredictionFormatError(f"Format non supporté : {path.suffix}")


def canonical_predictions(predictions: pd.DataFrame | str | Path) -> pd.DataFrame:
    """Retourne ``(simulation_id, target, y_true, y_pred)``."""

    frame = read_frame(predictions)
    columns = set(frame.columns)
    if {"target", "y_true", "y_pred"} <= columns:
        canonical = frame.copy()
    elif {"target", "true", "pred"} <= columns:
        canonical = frame.rename(columns={"true": "y_true", "pred": "y_pred"})
    else:
        rows = []
        for target in TARGET_LABELS:
            true_column = f"{target}_true"
            pred_column = f"{target}_pred"
            if true_column not in columns or pred_column not in columns:
                continue
            subset = frame[[true_column, pred_column]].copy()
            if "simulation_id" in frame.columns:
                subset.insert(0, "simulation_id", frame["simulation_id"])
            subset = subset.rename(columns={true_column: "y_true", pred_column: "y_pred"})
            subset["target"] = target
            rows.append(subset)
        if not rows:
            raise PredictionFormatError(
                "Format attendu : long (target,y_true,y_pred) "
                "ou large (<target>_true,<target>_pred)."
            )
        canonical = pd.concat(rows, ignore_index=True)
    canonical["target"] = canonical["target"].astype(str)
    canonical["y_true"] = canonical["y_true"].astype(float)
    canonical["y_pred"] = canonical["y_pred"].astype(float)
    if "simulation_id" not in canonical.columns:
        canonical["simulation_id"] = np.arange(len(canonical))
    return canonical.reset_index(drop=True)


def pivot_predictions(canonical: pd.DataFrame, column: str) -> pd.DataFrame:
    return canonical.pivot_table(
        index="simulation_id", columns="target", values=column, aggfunc="first"
    )


__all__ = [
    "PredictionFormatError",
    "canonical_predictions",
    "pivot_predictions",
    "read_frame",
]

"""Chemins canoniques du projet et primitives de nommage des partitions.

Ce module est une **feuille** du graphe de dépendances : il ne doit importer
aucun autre module de ``coenergy``. Il centralise les chemins partagés afin
qu'une seule constante fasse autorité (normalisation, manifestes, features,
partitions Parquet).

Les couches supérieures (``schema``, ``dataset``, ``manifest``,
``torch_dataset``) importent ces constantes ; aucune ne doit les redéfinir.
"""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]

# ---------------------------------------------------------------------------
# Données
# ---------------------------------------------------------------------------
BATCH_DIR = PROJECT_ROOT / "Batchs"
DATA_DIR = PROJECT_ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"
RAW_DIR = DATA_DIR / "raw"
MANIFESTS_DIR = DATA_DIR / "manifests"

NORMALIZATION_PATH = PROCESSED_DIR / "normalization.json"
DATASET_MANIFEST_PATH = MANIFESTS_DIR / "dataset_manifest.json"
SPLIT_MANIFEST_PATH = PROCESSED_DIR / "splits" / "split_42_v001.json"
SPLITS_PATH = PROCESSED_DIR / "splits.json"

# La version de features est un contrat scientifique ; elle est dupliquée dans
# ``configs/features.yaml`` et vérifiée par un test de cohérence.
FEATURE_VERSION = "features_30_v002"
FEATURES_DIR = PROCESSED_DIR / "features" / FEATURE_VERSION
FEATURE_ROOT = FEATURES_DIR
FEATURE_SCHEMA_PATH = FEATURES_DIR / "quality" / "feature_schema.json"

# ---------------------------------------------------------------------------
# Sorties d'exécution
# ---------------------------------------------------------------------------
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"
REPORTS_DIR = PROJECT_ROOT / "reports"

# ---------------------------------------------------------------------------
# Partitions Parquet
# ---------------------------------------------------------------------------
PARTITION_PREFIX = "part-batch_"


def partition_name(batch_id: int) -> str:
    """Nom canonique d'une partition Parquet."""
    return f"{PARTITION_PREFIX}{batch_id:02d}.parquet"


def partition_path(root: str | Path, batch_id: int, *, layer: str = "raw") -> Path:
    """Chemin d'une partition pour une couche (``raw`` ou ``normalized``)."""
    return Path(root) / layer / partition_name(batch_id)


def marker_path(root: str | Path, batch_id: int, *, layer: str = "raw") -> Path:
    """Chemin du marqueur ``_SUCCESS`` associé à une partition."""
    return Path(root) / "_SUCCESS" / f"{layer}-part-batch_{batch_id:02d}.json"


__all__ = [
    "ARTIFACTS_DIR",
    "BATCH_DIR",
    "CHECKPOINTS_DIR",
    "DATASET_MANIFEST_PATH",
    "DATA_DIR",
    "FEATURES_DIR",
    "FEATURE_ROOT",
    "FEATURE_SCHEMA_PATH",
    "FEATURE_VERSION",
    "MANIFESTS_DIR",
    "NORMALIZATION_PATH",
    "PARTITION_PREFIX",
    "PROCESSED_DIR",
    "PROJECT_ROOT",
    "RAW_DIR",
    "REPORTS_DIR",
    "SPLITS_PATH",
    "SPLIT_MANIFEST_PATH",
    "marker_path",
    "partition_name",
    "partition_path",
]

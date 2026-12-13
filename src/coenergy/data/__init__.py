"""Chargement, validation, split, normalisation et dataset PyTorch.

Les exports du dataset PyTorch sont chargés paresseusement afin de ne pas
importer pandas/torch lors d'un simple ``import coenergy.data.schema``.
"""

from __future__ import annotations

from typing import Any

__all__ = [
    "DEFAULT_FEATURE_ROOT",
    "DEFAULT_NORMALIZATION",
    "DatasetError",
    "ThermalSimulationDataset",
    "load_normalization",
]


def __getattr__(name: str) -> Any:
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    if name == "load_normalization":
        from coenergy.data import normalization

        return normalization.load_normalization
    from coenergy.data import torch_dataset

    return getattr(torch_dataset, name)

"""M0 — baseline de moyenne, compatible avec le contrat commun des modèles.

Le modèle prédit, pour chaque cible, la moyenne observée sur le train
(batchs 1–28) et reconstruit ``HLC = HLC_mit + HLC_ext``. Il ne possède aucun
paramètre entraînable : les moyennes sont des buffers persistants.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from coenergy.models.base import OUTPUT_KEYS


class MeanBaseline(nn.Module):
    """Prédicteur constant conforme au contrat ``HLC/Hb/CDT``."""

    def __init__(
        self,
        *,
        hlc_mit_mean: float,
        hlc_ext_mean: float,
        tau_b_mean: float,
        tau_n_mean: float,
        tau_inf_mean: float,
    ) -> None:
        super().__init__()
        values = (hlc_mit_mean, hlc_ext_mean, tau_b_mean, tau_n_mean, tau_inf_mean)
        if any(float(value) < 0 for value in values):
            raise ValueError("Les moyennes physiques doivent être positives.")
        self.register_buffer("hb_means", torch.tensor([hlc_mit_mean, hlc_ext_mean]))
        self.register_buffer("cdt_means", torch.tensor([tau_b_mean, tau_n_mean, tau_inf_mean]))

    def forward(self, features: torch.Tensor) -> dict[str, torch.Tensor]:
        if features.ndim != 2:
            raise ValueError(f"Entrée attendue (N, F), reçu {tuple(features.shape)}")
        batch_size = int(features.shape[0])
        hb = self.hb_means.expand(batch_size, 2)
        cdt = self.cdt_means.expand(batch_size, 3)
        hlc = hb.sum(dim=1, keepdim=True)
        return {"HLC": hlc, "Hb": hb, "CDT": cdt}

    def architecture_config(self) -> dict[str, Any]:
        return {
            "family": "baseline",
            "prediction": "mean_train_per_target",
            "hlc_reconstruction": "HLC = HLC_mit + HLC_ext",
            "outputs": list(OUTPUT_KEYS),
        }


__all__ = ["MeanBaseline"]

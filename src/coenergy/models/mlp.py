"""M1 — MLP multi-sorties sur les 30 features v002.

Architecture ::

    Input (30) -> Linear(64) + ReLU -> Linear(32) + ReLU
        -> tête Hb  (2) + Softplus -> HLC_mit, HLC_ext
        -> tête CDT (3) + Softplus -> tau_b, tau_n, tau_inf
        -> HLC = HLC_mit + HLC_ext

Les sorties sont exprimées en **unités physiques**. La positivité est assurée
par Softplus avec un plancher numérique. La reconstruction de HLC est exacte
par construction (somme des composantes).
"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

SOFTPLUS_FLOOR = 1e-6


def inverse_softplus(value: float) -> float:
    """Retourne ``x`` tel que ``softplus(x) ≈ value`` (value > 0).

    Formule stable : ``softplus(x) = x + log1p(exp(-x))``. Pour ``x`` grand,
    ``x ≈ value - exp(-value)`` évite l'overflow de ``expm1``.
    """

    if value <= 0:
        raise ValueError("inverse_softplus exige une valeur strictement positive.")
    if value > 20.0:
        return value - math.exp(-value)
    return math.log(math.expm1(value))


class MLPEncoder(nn.Module):
    """Encodeur 30 -> 64 -> 32."""

    def __init__(
        self,
        input_dim: int = 30,
        hidden_dims: tuple[int, ...] = (64, 32),
    ) -> None:
        super().__init__()
        if input_dim <= 0 or not hidden_dims or any(dim <= 0 for dim in hidden_dims):
            raise ValueError("Dimensions d'encodeur invalides.")
        layers: list[nn.Module] = []
        previous = input_dim
        for hidden in hidden_dims:
            layers.extend([nn.Linear(previous, hidden), nn.ReLU()])
            previous = hidden
        self.layers = nn.Sequential(*layers)
        self.input_dim = int(input_dim)
        self.hidden_dims = tuple(int(dim) for dim in hidden_dims)
        self.output_dim = previous

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.layers(features)


class ThermalModel(nn.Module):
    """Modèle multi-sorties avec contraintes physiques."""

    def __init__(
        self,
        encoder: MLPEncoder | None = None,
        *,
        input_dim: int = 30,
        hidden_dims: tuple[int, ...] = (64, 32),
        hb_dim: int = 2,
        cdt_dim: int = 3,
        hb_means: tuple[float, float] | None = None,
        cdt_means: tuple[float, float, float] | None = None,
    ) -> None:
        super().__init__()
        self.encoder = encoder or MLPEncoder(input_dim=input_dim, hidden_dims=hidden_dims)
        self.hb_head = nn.Linear(self.encoder.output_dim, hb_dim)
        self.cdt_head = nn.Linear(self.encoder.output_dim, cdt_dim)
        self.hb_dim = int(hb_dim)
        self.cdt_dim = int(cdt_dim)
        self._initialize_head(self.hb_head, hb_means)
        self._initialize_head(self.cdt_head, cdt_means)

    @staticmethod
    def _initialize_head(head: nn.Linear, means: tuple[float, ...] | None) -> None:
        nn.init.xavier_uniform_(head.weight)
        if means is None:
            nn.init.zeros_(head.bias)
            return
        if len(means) != head.out_features:
            raise ValueError("Nombre de moyennes incompatible avec la tête.")
        with torch.no_grad():
            head.bias.copy_(
                torch.tensor(
                    [inverse_softplus(float(mean)) for mean in means],
                    dtype=head.bias.dtype,
                    device=head.bias.device,
                )
            )

    def forward(self, features: torch.Tensor) -> dict[str, torch.Tensor]:
        if features.ndim != 2 or features.shape[1] != self.encoder.input_dim:
            raise ValueError(
                f"Entrée attendue (N, {self.encoder.input_dim}), reçu {tuple(features.shape)}"
            )
        representation = self.encoder(features)
        hb = F.softplus(self.hb_head(representation)).clamp_min(SOFTPLUS_FLOOR)
        cdt = F.softplus(self.cdt_head(representation)).clamp_min(SOFTPLUS_FLOOR)
        hlc = hb.sum(dim=1, keepdim=True)
        return {"HLC": hlc, "Hb": hb, "CDT": cdt}

    def architecture_config(self) -> dict:
        return {
            "input_dim": self.encoder.input_dim,
            "hidden_dims": list(self.encoder.hidden_dims),
            "output_dim": self.encoder.output_dim,
            "hb_dim": self.hb_dim,
            "cdt_dim": self.cdt_dim,
            "activations": {"encoder": "relu", "hb": "softplus", "cdt": "softplus"},
            "hlc_reconstruction": "HLC = HLC_mit + HLC_ext",
        }


__all__ = ["SOFTPLUS_FLOOR", "MLPEncoder", "ThermalModel", "inverse_softplus"]

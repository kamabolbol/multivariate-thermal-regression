"""M2 — CNN 1D multi-sorties sur les séries temporelles brutes.

Architecture par défaut ::

    Input (B, 2, 240)
        -> Conv1d(2 -> 32, k=7, p=3) + BatchNorm + ReLU + MaxPool(2)
        -> Conv1d(32 -> 64, k=5, p=2) + BatchNorm + ReLU + MaxPool(2)
        -> Conv1d(64 -> 128, k=3, p=1) + BatchNorm + ReLU + AdaptiveAvgPool(1)
        -> vecteur (B, 128)
        -> tête Hb  (2) + Softplus -> HLC_mit, HLC_ext
        -> tête CDT (3) + Softplus -> tau_b, tau_n, tau_inf
        -> HLC = HLC_mit + HLC_ext

Les sorties sont exprimées en **unités physiques**, comme pour M1. La
positivité est assurée par Softplus avec un plancher numérique et la
reconstruction de HLC est exacte par construction (somme des composantes).
Ce module est entièrement configurable et sérialisable via
``architecture_config()``.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from coenergy.models.mlp import SOFTPLUS_FLOOR, inverse_softplus

DEFAULT_CONV_CHANNELS: tuple[int, ...] = (32, 64, 128)
DEFAULT_KERNELS: tuple[int, ...] = (7, 5, 3)
DEFAULT_PADDINGS: tuple[int, ...] = (3, 2, 1)
#: ``None`` = ``AdaptiveAvgPool1d(1)`` (dernier bloc, sortie de longueur 1).
DEFAULT_POOL_SIZES: tuple[int | None, ...] = (2, 2, None)


def _activation(name: str) -> nn.Module:
    normalized = str(name).lower()
    if normalized == "relu":
        return nn.ReLU()
    if normalized == "gelu":
        return nn.GELU()
    if normalized == "elu":
        return nn.ELU()
    raise ValueError(f"Activation non prise en charge : {name!r} (relu, gelu, elu).")


class CNN1DEncoder(nn.Module):
    """Encodeur convolutif 1D ``(B, C, T) -> (B, D)``.

    Chaque bloc enchaîne ``Conv1d -> BatchNorm1d -> activation -> pooling``.
    Un ``pool_size`` ``None`` remplace le ``MaxPool1d`` par un
    ``AdaptiveAvgPool1d(1)`` (pooling global sur la longueur restante).
    """

    def __init__(
        self,
        input_channels: int = 2,
        sequence_length: int = 240,
        conv_channels: tuple[int, ...] | list[int] = DEFAULT_CONV_CHANNELS,
        kernels: tuple[int, ...] | list[int] = DEFAULT_KERNELS,
        paddings: tuple[int, ...] | list[int] = DEFAULT_PADDINGS,
        pool_sizes: tuple[int | None, ...] | list[int | None] = DEFAULT_POOL_SIZES,
        activation: str = "relu",
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        channels = tuple(int(value) for value in conv_channels)
        kernel_sizes = tuple(int(value) for value in kernels)
        pad_sizes = tuple(int(value) for value in paddings)
        pools = tuple(None if value is None else int(value) for value in pool_sizes)

        if input_channels <= 0 or sequence_length <= 0:
            raise ValueError("input_channels et sequence_length doivent être > 0.")
        if not channels or any(value <= 0 for value in channels):
            raise ValueError("conv_channels doit être une séquence de dimensions > 0.")
        if not (len(channels) == len(kernel_sizes) == len(pad_sizes) == len(pools)):
            raise ValueError(
                "conv_channels, kernels, paddings et pool_sizes doivent avoir la même longueur."
            )
        if any(value <= 0 or value % 2 == 0 for value in kernel_sizes):
            raise ValueError("Les tailles de noyau doivent être des entiers positifs impairs.")
        if any(value < 0 for value in pad_sizes):
            raise ValueError("Les paddings doivent être >= 0.")
        if any(value is not None and value <= 0 for value in pools):
            raise ValueError("Les tailles de pooling doivent être > 0 ou None.")
        if not 0.0 <= float(dropout) < 1.0:
            raise ValueError("dropout doit appartenir à [0, 1[.")

        blocks: list[nn.Module] = []
        previous = int(input_channels)
        in_length = int(sequence_length)
        for index, (out_channels, kernel, padding, pool) in enumerate(
            zip(channels, kernel_sizes, pad_sizes, pools, strict=True)
        ):
            layers: list[nn.Module] = [
                nn.Conv1d(previous, out_channels, kernel_size=kernel, padding=padding),
                nn.BatchNorm1d(out_channels),
                _activation(activation),
            ]
            if dropout > 0.0:
                layers.append(nn.Dropout(float(dropout)))
            if pool is None:
                layers.append(nn.AdaptiveAvgPool1d(1))
                in_length = 1
            else:
                layers.append(nn.MaxPool1d(pool))
                in_length = in_length // pool
                if in_length <= 0:
                    raise ValueError(
                        f"Longueur de séquence épuisée après le bloc {index + 1} (pooling {pool})."
                    )
            blocks.append(nn.Sequential(*layers))
            previous = out_channels

        self.blocks = nn.ModuleList(blocks)
        self.input_channels = int(input_channels)
        self.sequence_length = int(sequence_length)
        self.conv_channels = channels
        self.kernels = kernel_sizes
        self.paddings = pad_sizes
        self.pool_sizes = pools
        self.activation_name = str(activation)
        self.dropout = float(dropout)
        self.output_dim = previous

    def forward(self, series: torch.Tensor) -> torch.Tensor:
        if series.ndim != 3:
            raise ValueError(
                "Entrée attendue de forme (B, C, T), reçu "
                f"{tuple(series.shape)} (3 dimensions requises)."
            )
        if series.shape[1] != self.input_channels:
            raise ValueError(
                f"Nombre de canaux attendu {self.input_channels}, reçu {tuple(series.shape)}."
            )
        if series.shape[2] != self.sequence_length:
            raise ValueError(
                f"Longueur de séquence attendue {self.sequence_length}, reçu {tuple(series.shape)}."
            )
        hidden = series
        for block in self.blocks:
            hidden = block(hidden)
        return hidden.flatten(start_dim=1)

    def architecture_config(self) -> dict:
        return {
            "input_channels": self.input_channels,
            "sequence_length": self.sequence_length,
            "conv_channels": list(self.conv_channels),
            "kernels": list(self.kernels),
            "paddings": list(self.paddings),
            "pool_sizes": list(self.pool_sizes),
            "activation": self.activation_name,
            "dropout": self.dropout,
            "output_dim": self.output_dim,
        }


class ThermalCNN1D(nn.Module):
    """Modèle M2 complet : encodeur CNN1D + têtes ``Hb`` et ``CDT``.

    Sorties au format contrat : ``{"HLC": (B, 1), "Hb": (B, 2), "CDT": (B, 3)}``
    en unités physiques, positives, avec ``HLC = Hb[:, 0] + Hb[:, 1]``.
    """

    def __init__(
        self,
        encoder: CNN1DEncoder | None = None,
        *,
        input_channels: int = 2,
        sequence_length: int = 240,
        conv_channels: tuple[int, ...] | list[int] = DEFAULT_CONV_CHANNELS,
        kernels: tuple[int, ...] | list[int] = DEFAULT_KERNELS,
        paddings: tuple[int, ...] | list[int] = DEFAULT_PADDINGS,
        pool_sizes: tuple[int | None, ...] | list[int | None] = DEFAULT_POOL_SIZES,
        activation: str = "relu",
        dropout: float = 0.0,
        hb_dim: int = 2,
        cdt_dim: int = 3,
        hb_means: tuple[float, float] | None = None,
        cdt_means: tuple[float, float, float] | None = None,
    ) -> None:
        super().__init__()
        self.encoder = encoder or CNN1DEncoder(
            input_channels=input_channels,
            sequence_length=sequence_length,
            conv_channels=conv_channels,
            kernels=kernels,
            paddings=paddings,
            pool_sizes=pool_sizes,
            activation=activation,
            dropout=dropout,
        )
        if hb_dim <= 0 or cdt_dim <= 0:
            raise ValueError("hb_dim et cdt_dim doivent être > 0.")
        self.hb_head = nn.Linear(self.encoder.output_dim, int(hb_dim))
        self.cdt_head = nn.Linear(self.encoder.output_dim, int(cdt_dim))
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

    def forward(self, series: torch.Tensor) -> dict[str, torch.Tensor]:
        representation = self.encoder(series)
        hb = F.softplus(self.hb_head(representation)).clamp_min(SOFTPLUS_FLOOR)
        cdt = F.softplus(self.cdt_head(representation)).clamp_min(SOFTPLUS_FLOOR)
        hlc = hb.sum(dim=1, keepdim=True)
        return {"HLC": hlc, "Hb": hb, "CDT": cdt}

    def architecture_config(self) -> dict:
        return {
            **self.encoder.architecture_config(),
            "output_dim": self.hb_dim + self.cdt_dim + 1,
            "hb_dim": self.hb_dim,
            "cdt_dim": self.cdt_dim,
            "activations": {
                "encoder": self.encoder.activation_name,
                "hb": "softplus",
                "cdt": "softplus",
            },
            "hlc_reconstruction": "HLC = HLC_mit + HLC_ext",
        }


__all__ = [
    "DEFAULT_CONV_CHANNELS",
    "DEFAULT_KERNELS",
    "DEFAULT_PADDINGS",
    "DEFAULT_POOL_SIZES",
    "SOFTPLUS_FLOOR",
    "CNN1DEncoder",
    "ThermalCNN1D",
]

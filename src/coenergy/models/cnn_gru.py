"""M4 — hybride CNN 1D + GRU sur séries brutes ``(B, 2, 240)``.

Architecture :

    Input (B, 2, 240)
      -> Conv1d temporelle (pas de pooling global) + BatchNorm + activation
      -> éventuel pooling temporel léger (1 = identité)
      -> transposition explicite (B, F, T) -> (B, T, F)
      -> GRU (batch_first=True)
      -> dropout explicite après le GRU
      -> têtes Hb (2) et CDT (3) + Softplus
      -> HLC = Hb[:, 0] + Hb[:, 1]

Aucun pooling global n'est appliqué avant le GRU : la dimension temporelle est
conservée et vérifiée.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from coenergy.data.schema import N_INPUT_CHANNELS, T
from coenergy.models.mlp import SOFTPLUS_FLOOR, inverse_softplus

DEFAULT_CONV_CHANNELS: tuple[int, ...] = (32,)
DEFAULT_KERNELS: tuple[int, ...] = (5,)
DEFAULT_PADDINGS: tuple[int, ...] = (2,)
DEFAULT_POOL_SIZES: tuple[int, ...] = (1,)
DEFAULT_HIDDEN_SIZE = 64


def _activation(name: str) -> nn.Module:
    normalized = str(name).lower()
    if normalized == "relu":
        return nn.ReLU()
    if normalized == "gelu":
        return nn.GELU()
    if normalized == "elu":
        return nn.ELU()
    raise ValueError(f"Activation non prise en charge : {name!r} (relu, gelu, elu).")


class TemporalCNNEncoder(nn.Module):
    """Encodeur convolutif conservant l'axe temporel ``(B, C, T) -> (B, F, T')``."""

    def __init__(
        self,
        input_channels: int = N_INPUT_CHANNELS,
        sequence_length: int = T,
        conv_channels: tuple[int, ...] | list[int] = DEFAULT_CONV_CHANNELS,
        kernels: tuple[int, ...] | list[int] = DEFAULT_KERNELS,
        paddings: tuple[int, ...] | list[int] = DEFAULT_PADDINGS,
        pool_sizes: tuple[int, ...] | list[int] = DEFAULT_POOL_SIZES,
        activation: str = "relu",
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        channels = tuple(int(value) for value in conv_channels)
        kernel_sizes = tuple(int(value) for value in kernels)
        pad_sizes = tuple(int(value) for value in paddings)
        pools = tuple(int(value) for value in pool_sizes)
        if int(input_channels) != N_INPUT_CHANNELS:
            raise ValueError(f"input_channels doit valoir {N_INPUT_CHANNELS}.")
        if int(sequence_length) != T:
            raise ValueError(f"sequence_length doit valoir {T}.")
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
        if any(value <= 0 for value in pools):
            raise ValueError("Les pooling temporels doivent être > 0 (1 = identité).")
        if not 0.0 <= float(dropout) < 1.0:
            raise ValueError("dropout doit appartenir à [0, 1[.")

        blocks: list[nn.Module] = []
        previous = int(input_channels)
        in_length = int(sequence_length)
        for out_channels, kernel, padding, pool in zip(
            channels, kernel_sizes, pad_sizes, pools, strict=True
        ):
            layers: list[nn.Module] = [
                nn.Conv1d(previous, out_channels, kernel_size=kernel, padding=padding),
                nn.BatchNorm1d(out_channels),
                _activation(activation),
            ]
            if dropout > 0.0:
                layers.append(nn.Dropout(float(dropout)))
            if pool > 1:
                layers.append(nn.MaxPool1d(pool))
                in_length = in_length // pool
                if in_length <= 0:
                    raise ValueError("Longueur temporelle épuisée par le pooling.")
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
        self.output_channels = previous
        self.output_length = int(in_length)

    def forward(self, series: torch.Tensor) -> torch.Tensor:
        if series.ndim != 3:
            raise ValueError(f"Entrée CNN attendue (B,C,T), reçu {tuple(series.shape)}.")
        if series.shape[1] != self.input_channels or series.shape[2] != self.sequence_length:
            raise ValueError(
                f"Entrée CNN attendue (B,{self.input_channels},{self.sequence_length}), "
                f"reçu {tuple(series.shape)}."
            )
        hidden = series
        for block in self.blocks:
            hidden = block(hidden)
        if hidden.shape[1] != self.output_channels or hidden.shape[2] != self.output_length:
            raise RuntimeError(
                "Dimension temporelle inattendue après convolution : "
                f"{tuple(hidden.shape)}."
            )
        return hidden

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
            "output_channels": self.output_channels,
            "output_length": self.output_length,
            "global_pooling_before_gru": False,
        }


class ThermalCNNGru(nn.Module):
    """Hybride CNN1D-GRU : entrée canonique ``(B, 2, 240)``."""

    def __init__(
        self,
        *,
        input_channels: int = N_INPUT_CHANNELS,
        sequence_length: int = T,
        conv_channels: tuple[int, ...] | list[int] = DEFAULT_CONV_CHANNELS,
        kernels: tuple[int, ...] | list[int] = DEFAULT_KERNELS,
        paddings: tuple[int, ...] | list[int] = DEFAULT_PADDINGS,
        pool_sizes: tuple[int, ...] | list[int] = DEFAULT_POOL_SIZES,
        activation: str = "relu",
        dropout: float = 0.0,
        hidden_size: int = DEFAULT_HIDDEN_SIZE,
        num_layers: int = 1,
        hb_dim: int = 2,
        cdt_dim: int = 3,
        hb_means: tuple[float, float] | None = None,
        cdt_means: tuple[float, float, float] | None = None,
    ) -> None:
        super().__init__()
        if int(hidden_size) <= 0 or int(num_layers) <= 0:
            raise ValueError("hidden_size et num_layers doivent être > 0.")
        if not 0.0 <= float(dropout) < 1.0:
            raise ValueError("dropout doit appartenir à [0, 1[.")
        if int(hb_dim) != 2 or int(cdt_dim) != 3:
            raise ValueError("hb_dim=2 et cdt_dim=3 requis par le contrat physique.")
        self.encoder = TemporalCNNEncoder(
            input_channels=input_channels,
            sequence_length=sequence_length,
            conv_channels=conv_channels,
            kernels=kernels,
            paddings=paddings,
            pool_sizes=pool_sizes,
            activation=activation,
            dropout=0.0,
        )
        self.hidden_size = int(hidden_size)
        self.num_layers = int(num_layers)
        self.dropout = float(dropout)
        self.gru = nn.GRU(
            input_size=self.encoder.output_channels,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            batch_first=True,
            dropout=0.0,
        )
        self.dropout_layer = nn.Dropout(self.dropout) if self.dropout > 0.0 else nn.Identity()
        self.hb_head = nn.Linear(self.hidden_size, int(hb_dim))
        self.cdt_head = nn.Linear(self.hidden_size, int(cdt_dim))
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
        if series.ndim != 3 or series.shape[1] != N_INPUT_CHANNELS or series.shape[2] != T:
            raise ValueError(
                f"Entrée CNN-GRU attendue (B,{N_INPUT_CHANNELS},{T}), "
                f"reçu {tuple(series.shape)}."
            )
        features = self.encoder(series)
        # Transposition explicite : (B, F, T) -> (B, T, F). Aucun pooling global.
        sequence = features.transpose(1, 2).contiguous()
        outputs, _ = self.gru(sequence)
        representation = self.dropout_layer(outputs[:, -1, :])
        hb = F.softplus(self.hb_head(representation)).clamp_min(SOFTPLUS_FLOOR)
        cdt = F.softplus(self.cdt_head(representation)).clamp_min(SOFTPLUS_FLOOR)
        hlc = hb.sum(dim=1, keepdim=True)
        return {"HLC": hlc, "Hb": hb, "CDT": cdt}

    def architecture_config(self) -> dict:
        return {
            "input_layout": "NCT",
            "input_channels": self.encoder.input_channels,
            "sequence_length": self.encoder.sequence_length,
            "encoder": self.encoder.architecture_config(),
            "temporal_transposition": "(B,F,T)->(B,T,F)",
            "hidden_size": self.hidden_size,
            "num_layers": self.num_layers,
            "dropout": self.dropout,
            "dropout_placement": "after_gru_before_heads",
            "gru_dropout": 0.0,
            "hb_dim": self.hb_dim,
            "cdt_dim": self.cdt_dim,
            "activations": {"hb": "softplus", "cdt": "softplus"},
            "hlc_reconstruction": "HLC = HLC_mit + HLC_ext",
        }


__all__ = [
    "DEFAULT_CONV_CHANNELS",
    "DEFAULT_HIDDEN_SIZE",
    "DEFAULT_KERNELS",
    "DEFAULT_PADDINGS",
    "DEFAULT_POOL_SIZES",
    "TemporalCNNEncoder",
    "ThermalCNNGru",
]

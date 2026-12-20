"""M5 — LSTM sur séries temporelles brutes ``(B, 240, 2)``.

Le layout public du modèle est **NTC** : ``(batch, temps, canaux)``. Le dataset
canonique reste ``(B, 2, 240)`` ; l'adaptation est faite explicitement par le
moteur d'expérience via ``prepare_model_input(series, layout="NTC")``.

Architecture simple et configurable :

- LSTM (``hidden_size``, ``num_layers``, ``dropout`` explicite après le LSTM,
  option ``bidirectional``) ;
- tête ``Hb`` (2 sorties) et tête ``CDT`` (3 sorties), activation Softplus
  avec plancher de positivité ;
- reconstruction physique structurelle ``HLC = HLC_mit + HLC_ext``.

Comme pour M3, le dropout interne du LSTM multi-couches est laissé à 0.0 et un
dropout explicite est appliqué après la représentation finale, avant les têtes.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from coenergy.data.schema import N_INPUT_CHANNELS, T
from coenergy.models.mlp import SOFTPLUS_FLOOR, inverse_softplus

DEFAULT_HIDDEN_SIZE = 64
DEFAULT_NUM_LAYERS = 1


class ThermalLSTM(nn.Module):
    """LSTM multi-sorties : ``{"HLC": (B,1), "Hb": (B,2), "CDT": (B,3)}``.

    ``forward(series)`` attend strictement ``(B, T, C)`` avec ``C=2`` et
    ``T=240``. Aucune transposition cachée n'est effectuée ici.
    """

    def __init__(
        self,
        *,
        input_channels: int = N_INPUT_CHANNELS,
        sequence_length: int = T,
        hidden_size: int = DEFAULT_HIDDEN_SIZE,
        num_layers: int = DEFAULT_NUM_LAYERS,
        dropout: float = 0.0,
        bidirectional: bool = False,
        hb_dim: int = 2,
        cdt_dim: int = 3,
        hb_means: tuple[float, float] | None = None,
        cdt_means: tuple[float, float, float] | None = None,
    ) -> None:
        super().__init__()
        if int(input_channels) != N_INPUT_CHANNELS:
            raise ValueError(f"input_channels doit valoir {N_INPUT_CHANNELS}.")
        if int(sequence_length) != T:
            raise ValueError(f"sequence_length doit valoir {T}.")
        if int(hidden_size) <= 0:
            raise ValueError("hidden_size doit être > 0.")
        if int(num_layers) <= 0:
            raise ValueError("num_layers doit être > 0.")
        if not 0.0 <= float(dropout) < 1.0:
            raise ValueError("dropout doit appartenir à [0, 1[.")
        if int(hb_dim) != 2 or int(cdt_dim) != 3:
            raise ValueError("hb_dim=2 et cdt_dim=3 requis par le contrat physique.")

        self.input_channels = int(input_channels)
        self.sequence_length = int(sequence_length)
        self.hidden_size = int(hidden_size)
        self.num_layers = int(num_layers)
        self.dropout = float(dropout)
        self.bidirectional = bool(bidirectional)
        self.hidden_dim = self.hidden_size * (2 if self.bidirectional else 1)
        # ``dropout`` interne du LSTM laissé à 0.0 : un dropout explicite est
        # appliqué après la représentation finale pour être visible/testable.
        self.lstm = nn.LSTM(
            input_size=self.input_channels,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            batch_first=True,
            dropout=0.0,
            bidirectional=self.bidirectional,
        )
        self.dropout_layer = nn.Dropout(self.dropout) if self.dropout > 0.0 else nn.Identity()
        self.hb_head = nn.Linear(self.hidden_dim, int(hb_dim))
        self.cdt_head = nn.Linear(self.hidden_dim, int(cdt_dim))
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
        if series.ndim != 3:
            raise ValueError(
                "Entrée LSTM attendue (B, T, C), reçu "
                f"{tuple(series.shape)} (3 dimensions requises)."
            )
        if series.shape[1] != self.sequence_length or series.shape[2] != self.input_channels:
            raise ValueError(
                f"Entrée LSTM attendue (B, {self.sequence_length}, {self.input_channels}), "
                f"reçu {tuple(series.shape)}."
            )
        outputs, _ = self.lstm(series)
        representation = outputs[:, -1, :]
        representation = self.dropout_layer(representation)
        hb = F.softplus(self.hb_head(representation)).clamp_min(SOFTPLUS_FLOOR)
        cdt = F.softplus(self.cdt_head(representation)).clamp_min(SOFTPLUS_FLOOR)
        hlc = hb.sum(dim=1, keepdim=True)
        return {"HLC": hlc, "Hb": hb, "CDT": cdt}

    def architecture_config(self) -> dict:
        return {
            "input_layout": "NTC",
            "input_channels": self.input_channels,
            "sequence_length": self.sequence_length,
            "hidden_size": self.hidden_size,
            "hidden_dim": self.hidden_dim,
            "num_layers": self.num_layers,
            "dropout": self.dropout,
            "dropout_placement": "after_lstm_before_heads",
            "lstm_dropout": 0.0,
            "bidirectional": self.bidirectional,
            "timestep_used": "last_timestep",
            "hb_dim": self.hb_dim,
            "cdt_dim": self.cdt_dim,
            "activations": {"hb": "softplus", "cdt": "softplus"},
            "hlc_reconstruction": "HLC = HLC_mit + HLC_ext",
        }


__all__ = ["DEFAULT_HIDDEN_SIZE", "DEFAULT_NUM_LAYERS", "ThermalLSTM"]

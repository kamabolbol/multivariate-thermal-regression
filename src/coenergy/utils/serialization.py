"""Sérialisation JSON déterministe et normalisation des nombres non finis."""

from __future__ import annotations

import json
import math
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch


def utc_now() -> str:
    """Horodatage UTC ISO-8601 à la seconde."""

    return datetime.now(UTC).isoformat(timespec="seconds")


def json_number(value: float) -> float | None:
    """Convertit NaN/Inf en ``None`` (JSON strict)."""

    number = float(value)
    return number if math.isfinite(number) else None


def jsonable(payload: Any) -> Any:
    """Convertit tensors et scalaires numpy/torch en types JSON natifs."""

    if isinstance(payload, dict):
        return {key: jsonable(value) for key, value in payload.items()}
    if isinstance(payload, (list, tuple)):
        return [jsonable(value) for value in payload]
    if isinstance(payload, torch.Tensor):
        return payload.detach().cpu().tolist()
    if hasattr(payload, "item") and not isinstance(payload, (str, bytes)):
        return payload.item()
    return payload


def write_json(payload: Any, path: str | Path) -> Path:
    """Écrit un JSON UTF-8 stable, avec remplacement atomique."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(
        json.dumps(jsonable(payload), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, destination)
    return destination


__all__ = ["json_number", "jsonable", "utc_now", "write_json"]

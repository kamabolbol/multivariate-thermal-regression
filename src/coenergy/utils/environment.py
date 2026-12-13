"""Collecte de l'environnement d'exécution pour la reproductibilité.

Le format produit est celui historiquement écrit dans ``environment.json`` :
versions, matériel, RAM et tags Git. Il est identique pour M0 et M1.
"""

from __future__ import annotations

import os
import platform
from pathlib import Path
from typing import Any

import torch

from coenergy.utils.serialization import utc_now


def ram_bytes() -> tuple[int | None, int | None]:
    """Retourne ``(total, disponible)`` en octets, ou ``(None, None)``."""

    meminfo = Path("/proc/meminfo")
    if not meminfo.is_file():
        return None, None
    values: dict[str, int] = {}
    for line in meminfo.read_text(encoding="utf-8").splitlines():
        key, raw = line.split(":", 1)
        values[key] = int(raw.strip().split()[0]) * 1024
    return values.get("MemTotal"), values.get("MemAvailable")


def collect_environment(*, tags: dict[str, Any] | None = None) -> dict[str, Any]:
    """Collecte l'environnement ; ``tags`` évite un appel Git redondant."""

    import mlflow

    if tags is None:
        from coenergy.tracking import get_env_tags

        tags = get_env_tags()

    total_ram, available_ram = ram_bytes()
    cuda = bool(torch.cuda.is_available())
    return {
        "generated_at": utc_now(),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "mlflow_version": mlflow.__version__,
        "cuda_available": cuda,
        "device": "cuda" if cuda else "cpu",
        "gpu_name": torch.cuda.get_device_name(0) if cuda else None,
        "cudnn_version": torch.backends.cudnn.version(),
        "cpu_count": os.cpu_count(),
        "ram_total_bytes": total_ram,
        "ram_available_bytes": available_ram,
        "tags": tags,
    }


__all__ = ["collect_environment", "ram_bytes"]

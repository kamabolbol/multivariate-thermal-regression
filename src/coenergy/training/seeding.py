"""Reproductibilité : seeds Python/NumPy/PyTorch et déterminisme CUDA."""

from __future__ import annotations

import os

import numpy as np
import torch


def seed_everything(seed: int, *, device: str | torch.device = "auto") -> torch.device:
    """Fixe tous les générateurs et retourne le périphérique d'exécution.

    ``CUBLAS_WORKSPACE_CONFIG`` doit être défini avant la première opération
    cuBLAS pour rendre les matmuls déterministes sur CUDA >= 10.2.
    """

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.environ["PYTHONHASHSEED"] = str(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    torch.cuda.manual_seed_all(int(seed))
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except RuntimeError:
        pass

    requested = torch.device(device) if isinstance(device, torch.device) else str(device)
    if requested == "cpu":
        return torch.device("cpu")
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA demandé mais indisponible.")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


__all__ = ["seed_everything"]

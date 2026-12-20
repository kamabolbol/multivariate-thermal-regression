"""Reproductibilité : seeds Python/NumPy/PyTorch et déterminisme CUDA."""

from __future__ import annotations

import os
import random

import numpy as np
import torch


def seed_everything(
    seed: int,
    *,
    device: str | torch.device = "auto",
    deterministic: bool = True,
) -> torch.device:
    """Fixe les générateurs Python/NumPy/PyTorch et retourne le périphérique.

    ``CUBLAS_WORKSPACE_CONFIG`` doit être défini avant la première opération
    cuBLAS pour rendre les matmuls déterministes sur CUDA >= 10.2.

    ``PYTHONHASHSEED`` n'affecte que les interpréteurs Python enfants : sa
    définition ici ne modifie pas le hachage du processus déjà démarré.

    Quand ``deterministic`` vaut ``True``, les algorithmes déterministes sont
    activés avec ``warn_only=True`` : les opérations sans noyau déterministe
    émettent un avertissement au lieu de lever une erreur. Ce n'est donc pas
    une garantie stricte bit-à-bit sur tous les GPU.
    """

    seed = int(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except RuntimeError:
            pass
    else:
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(False)

    requested = torch.device(device) if isinstance(device, torch.device) else str(device)
    if requested == "cpu":
        return torch.device("cpu")
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA demandé mais indisponible.")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


__all__ = ["seed_everything"]

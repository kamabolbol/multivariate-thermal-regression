"""Fixtures partagées pour les tests du Sprint 1."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from coenergy.data.loader import ToSaveSimul, load_batch
from coenergy.data.schema import SOLICITATION_FIELD_NAMES

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def batch_1() -> ToSaveSimul:
    """Charge le batch 1 une seule fois pour toute la session de tests.

    Aucun batch de test (35–40) n'est chargé. En l'absence du jeu de données
    (CI légère), les tests dépendants sont explicitement ignorés : ils ne sont
    ni supprimés ni faussement verts.
    """

    if not (PROJECT_ROOT / "Batchs" / "batch_1.pt").is_file():
        pytest.skip("jeu de données local absent (Batchs/batch_1.pt)")
    return load_batch(1)


@pytest.fixture()
def synthetic_batch() -> ToSaveSimul:
    """Petit batch valide, sans accès disque."""

    n_simulations = 4
    n_timesteps = 5
    hb = torch.tensor(
        [
            [100.0, 50.0],
            [80.0, 40.0],
            [60.0, 30.0],
            [40.0, 20.0],
        ],
        dtype=torch.float32,
    )
    HLC = hb.sum(dim=1)
    CDT = torch.tensor(
        [
            [100.0, 40.0, 90.0],
            [120.0, 45.0, 110.0],
            [90.0, 35.0, 80.0],
            [150.0, 55.0, 140.0],
        ],
        dtype=torch.float32,
    )
    T_int = torch.linspace(4.0, 6.0, n_timesteps).repeat(n_simulations, 1)
    U = torch.full((n_simulations, n_timesteps), 5000.0, dtype=torch.float32)
    solicitation = torch.zeros((n_simulations, len(SOLICITATION_FIELD_NAMES)), dtype=torch.float32)
    solicitation[:, 0] = 6000.0  # max_power_wat
    solicitation[:, 8] = 1.0  # prbs_min_duration_hours
    solicitation[:, 9] = 2.0  # prbs_max_duration_hours
    solicitation[:, 10] = 0.7  # prbs_probability_on
    solicitation[:, 11] = 80.0  # prbs_seed

    return ToSaveSimul(
        HLC=HLC,
        Hb=hb,
        CDT=CDT,
        indoor_temperature=T_int,
        indoor_U=U,
        solicitation=solicitation,
        solicitation_field_names=list(SOLICITATION_FIELD_NAMES),
        Hb_labels=["HLC_mit", "HLC_ext"],
    )

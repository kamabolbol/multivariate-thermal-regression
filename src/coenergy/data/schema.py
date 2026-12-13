"""Schéma central du projet Co-energy.

Ce module est le contrat de données du projet. Il ne doit contenir aucune
logique de chargement : uniquement des constantes, des labels et des chemins.
"""

from __future__ import annotations

from coenergy.data.paths import (
    ARTIFACTS_DIR,
    BATCH_DIR,
    CHECKPOINTS_DIR,
    DATA_DIR,
    NORMALIZATION_PATH,
    PROCESSED_DIR,
    PROJECT_ROOT,
    REPORTS_DIR,
    SPLITS_PATH,
)

# ---------------------------------------------------------------------------
# Dimensions
# ---------------------------------------------------------------------------
N_PER_BATCH = 50_000
T = 240
DT_SECONDS = 120
N_BATCHES = 40
N_SIMULATIONS_TOTAL = N_PER_BATCH * N_BATCHES

# Nombre de canaux d'entrée : T_int et U
N_INPUT_CHANNELS = 2

# ---------------------------------------------------------------------------
# Labels — l'ordre est un contrat non négociable
# ---------------------------------------------------------------------------
HB_LABELS = ["HLC_mit", "HLC_ext"]
IDX_HLC_MIT = 0
IDX_HLC_EXT = 1
CDT_LABELS = ["tau_b", "tau_n", "tau_inf"]

TARGET_LABELS = [
    "HLC",
    "HLC_mit",
    "HLC_ext",
    "tau_b",
    "tau_n",
    "tau_inf",
]

INPUT_LABELS = ["T_int", "U"]

TARGET_UNITS = {
    "HLC": "W/K",
    "HLC_mit": "W/K",
    "HLC_ext": "W/K",
    "tau_b": "h",
    "tau_n": "h",
    "tau_inf": "h",
}

# Indices utiles pour reconstruire HLC = Hb[:, 0] + Hb[:, 1]
HB_INDEX = {label: index for index, label in enumerate(HB_LABELS)}
TARGET_INDEX = {label: index for index, label in enumerate(TARGET_LABELS)}

#: Mapping canonique cible physique → (clé de sortie modèle, colonne éventuelle).
#: HLC est reconstruit comme la somme des deux composantes ; Hb et CDT sont
#: les têtes brutes du modèle.
OUTPUT_SLICES: dict[str, tuple[str, int | None]] = {
    "HLC": ("HLC", None),
    "HLC_mit": ("Hb", 0),
    "HLC_ext": ("Hb", 1),
    "tau_b": ("CDT", 0),
    "tau_n": ("CDT", 1),
    "tau_inf": ("CDT", 2),
}

# ---------------------------------------------------------------------------
# Sollicitation
# ---------------------------------------------------------------------------
# Ordre réel observé dans les fichiers fournis. Les 4 premiers paramètres
# listés ci-dessous sont ceux qui varient dans le dataset ; les autres sont
# constants et servent uniquement à la traçabilité.
SOLICITATION_FIELD_NAMES = [
    "max_power_wat",
    "start_amplitude_wat",
    "end_amplitude_wat",
    "start_period_hours",
    "end_period_hours",
    "transition_speed",
    "phase_shift",
    "average_fluctuation_wat",
    "prbs_min_duration_hours",
    "prbs_max_duration_hours",
    "prbs_probability_on",
    "prbs_seed",
]

ACTIVE_SOLICITATION = [
    "max_power_wat",
    "prbs_min_duration_hours",
    "prbs_max_duration_hours",
    "prbs_probability_on",
]

# ---------------------------------------------------------------------------
# Splits — définis une fois pour tout le sprint
# ---------------------------------------------------------------------------
TRAIN_BATCHES = list(range(1, 29))
VAL_BATCHES = list(range(29, 35))
TEST_BATCHES = list(range(35, 41))

SPLIT_NAMES = ("train", "validation", "test")

# ---------------------------------------------------------------------------
# Chemins
# ---------------------------------------------------------------------------
# Les chemins canoniques vivent dans ``coenergy.data.paths``. Ils sont
# réexportés ici pour la compatibilité des imports historiques.

# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
CONSTRAINT_TOLERANCE = 1e-3
DEFAULT_SEED = 42

__all__ = [
    "ACTIVE_SOLICITATION",
    "ARTIFACTS_DIR",
    "BATCH_DIR",
    "CDT_LABELS",
    "CHECKPOINTS_DIR",
    "CONSTRAINT_TOLERANCE",
    "DATA_DIR",
    "DEFAULT_SEED",
    "DT_SECONDS",
    "HB_INDEX",
    "HB_LABELS",
    "IDX_HLC_EXT",
    "IDX_HLC_MIT",
    "INPUT_LABELS",
    "NORMALIZATION_PATH",
    "N_BATCHES",
    "N_INPUT_CHANNELS",
    "N_PER_BATCH",
    "N_SIMULATIONS_TOTAL",
    "OUTPUT_SLICES",
    "PROCESSED_DIR",
    "PROJECT_ROOT",
    "REPORTS_DIR",
    "SOLICITATION_FIELD_NAMES",
    "SPLITS_PATH",
    "SPLIT_NAMES",
    "TARGET_INDEX",
    "TARGET_LABELS",
    "TARGET_UNITS",
    "TEST_BATCHES",
    "TRAIN_BATCHES",
    "VAL_BATCHES",
    "T",
]

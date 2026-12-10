"""Contrat exécutable des 30 features — `features_30_v002`.

Source de vérité *scientifique* : chaque feature porte sa formule, son unité,
son interprétation et sa politique de cas limite.

La source de vérité *déclarative* reste ``configs/features.yaml`` ; un test
vérifie que les deux listes sont identiques (nom et ordre).
"""

from __future__ import annotations

from dataclasses import dataclass

FEATURE_VERSION = "features_30_v002"


@dataclass(frozen=True)
class FeatureSpec:
    name: str
    family: str
    channel: str
    unit: str
    formula: str
    description: str
    edge_case: str


_STAT_FEATURES = (
    (
        "mean",
        "°C | W",
        "mean(x) = (1/T) * Σ x_t",
        "Niveau moyen du signal sur la fenêtre.",
        "définie pour toute série",
    ),
    (
        "std",
        "°C | W",
        "std(x) = sqrt((1/T) * Σ (x_t - mean)²), ddof=0",
        "Dispersion autour de la moyenne ; capte l'amplitude dynamique.",
        "série constante -> 0",
    ),
    (
        "min",
        "°C | W",
        "min_t x_t",
        "Borne basse observée (température plancher / puissance nulle).",
        "définie pour toute série",
    ),
    (
        "max",
        "°C | W",
        "max_t x_t",
        "Borne haute observée (pic de température / de puissance).",
        "définie pour toute série",
    ),
    (
        "median",
        "°C | W",
        "quantile(x, 0.5), interpolation linéaire",
        "Niveau central robuste aux excursions.",
        "définie pour toute série",
    ),
    (
        "q25",
        "°C | W",
        "quantile(x, 0.25), interpolation linéaire",
        "Premier quartile ; décrit le régime bas.",
        "définie pour toute série",
    ),
    (
        "q75",
        "°C | W",
        "quantile(x, 0.75), interpolation linéaire",
        "Troisième quartile ; décrit le régime haut.",
        "définie pour toute série",
    ),
    (
        "iqr",
        "°C | W",
        "q75 - q25",
        "Étendue interquartile ; dispersion robuste.",
        "série constante -> 0",
    ),
)

_TEMPORAL_FEATURES = (
    (
        "final",
        "°C | W",
        "x_{T-1}",
        "État atteint en fin de fenêtre ; capte la dérive lente.",
        "définie pour toute série",
    ),
    (
        "slope_per_hour",
        "°C/h | W/h",
        "pente OLS de x_t vs t, multipliée par 3600/dt",
        "Tendance moyenne ; proxy de la vitesse de réponse thermique.",
        "série constante -> 0",
    ),
    (
        "diff_std_per_hour",
        "°C/h | W/h",
        "std(x_{t+1} - x_t) * 3600/dt, ddof=0",
        "Variabilité pas-à-pas ; distingue signal lisse / bruité.",
        "série constante -> 0 ; T<2 -> 0",
    ),
    (
        "peak_position_hour",
        "h",
        "argmax_t(x_t) * dt / 3600",
        "Instant du maximum ; situe le pic thermique ou de puissance.",
        "série constante -> 0",
    ),
)

_HEATING_FEATURES = (
    (
        "activation_rate",
        "-",
        "frac(U_t > 0)",
        "Fraction du temps où le chauffage est actif.",
        "aucune activation -> 0",
    ),
    (
        "n_starts",
        "nombre",
        "card{t : U_t > 0 et U_{t-1} <= 0}, U_{-1} = 0",
        "Nombre de démarrages ; mesure le morcellement de la sollicitation.",
        "aucune activation -> 0",
    ),
    (
        "mean_on_duration",
        "pas (x 2 min)",
        "longueur moyenne des séquences ON consécutives",
        "Durée typique d'un cycle de chauffe.",
        "aucune activation -> 0",
    ),
    (
        "max_off_duration_hour",
        "h",
        "plus longue séquence consécutive avec U_t = 0, × dt / 3600",
        "Interruption maximale du chauffage ; révèle les phases de relâche.",
        "aucune interruption -> 0",
    ),
)

_PHYSICAL_FEATURES = (
    (
        "corr_TU",
        "-",
        "Pearson(T_int, U)",
        "Couplage linéaire chauffage/température (corrélation, pas causalité).",
        "std(T)=0 ou std(U)=0 -> 0,0",
    ),
    (
        "temp_amp_per_kwh",
        "°C/kWh",
        "(max T - min T) / max(energy_kwh, eps)",
        "Amplitude thermique par kWh injecté ; proxy d'inertie/efficacité.",
        "energy_kwh < eps -> 0,0",
    ),
)


def _build_specs() -> list[FeatureSpec]:
    specs: list[FeatureSpec] = []
    for family, channels, features in (
        ("statistical", ("T_int", "U"), _STAT_FEATURES),
        ("temporal", ("T_int", "U"), _TEMPORAL_FEATURES),
        ("heating", ("U",), _HEATING_FEATURES),
        ("physical", ("phys",), _PHYSICAL_FEATURES),
    ):
        for channel in channels:
            for name, unit, formula, description, edge_case in features:
                specs.append(
                    FeatureSpec(
                        name=f"{channel}__{name}",
                        family=family,
                        channel=channel,
                        unit=unit,
                        formula=formula,
                        description=description,
                        edge_case=edge_case,
                    )
                )
    return specs


FEATURE_SPECS: tuple[FeatureSpec, ...] = tuple(_build_specs())
FEATURE_NAMES: tuple[str, ...] = tuple(spec.name for spec in FEATURE_SPECS)
FEATURE_COUNT = len(FEATURE_SPECS)

FAMILY_ORDER = ("statistical", "temporal", "heating", "physical")

if FEATURE_COUNT != 30:  # pragma: no cover - garde-fou de développement
    raise RuntimeError(f"Contrat attendu : 30 features, obtenu {FEATURE_COUNT}")


def specs_by_family() -> dict[str, tuple[FeatureSpec, ...]]:
    return {
        family: tuple(spec for spec in FEATURE_SPECS if spec.family == family)
        for family in FAMILY_ORDER
    }


def feature_schema_dict() -> dict:
    """Représentation sérialisable (artefact MLflow ``feature_schema.json``)."""

    return {
        "feature_version": FEATURE_VERSION,
        "feature_count": FEATURE_COUNT,
        "features": [
            {
                "name": spec.name,
                "family": spec.family,
                "channel": spec.channel,
                "unit": spec.unit,
                "formula": spec.formula,
                "description": spec.description,
                "edge_case": spec.edge_case,
            }
            for spec in FEATURE_SPECS
        ],
    }


__all__ = [
    "FAMILY_ORDER",
    "FEATURE_COUNT",
    "FEATURE_NAMES",
    "FEATURE_SPECS",
    "FEATURE_VERSION",
    "FeatureSpec",
    "feature_schema_dict",
    "specs_by_family",
]

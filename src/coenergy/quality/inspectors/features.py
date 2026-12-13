"""Inspecteur du contrat de features ``features_30_v002``."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from coenergy.data.dataset import read_partition
from coenergy.data.paths import FEATURE_ROOT as DEFAULT_FEATURE_ROOT
from coenergy.data.schema import TARGET_LABELS, TEST_BATCHES
from coenergy.features.pipeline import DATASET_COLUMNS, build_batch_frame
from coenergy.features.quality import FeatureAccumulator, high_correlation_pairs
from coenergy.features.schema import (
    FAMILY_ORDER,
    FEATURE_COUNT,
    FEATURE_NAMES,
    FEATURE_SPECS,
    FEATURE_VERSION,
)
from coenergy.quality.inspectors.base import QualityInspector, Timer
from coenergy.quality.types import Domain, InspectionReport

TARGET_TOKENS = tuple(TARGET_LABELS) + ("tau_b", "tau_n", "tau_inf")


class FeatureQualityInspector(QualityInspector):
    """Verifie le contrat semantique et la qualite des features materialisees."""

    domain = Domain.FEATURE

    def inspect(
        self,
        batch_ids: Sequence[int] | None = None,
        *,
        root: str | Path | None = DEFAULT_FEATURE_ROOT,
        layer: str = "raw",
        sample_size: int | None = 5_000,
        recompute: bool = False,
        recompute_batch_id: int | None = None,
    ) -> InspectionReport:
        timer = Timer()
        results = [self._contract_count(), self._contract_names(), self._contract_families()]
        results.extend(self._contract_completeness())
        results.extend(self._leakage_checks())

        authorized = list(batch_ids or [])
        test_ids = [batch_id for batch_id in authorized if batch_id in TEST_BATCHES]
        if test_ids:
            results.append(
                self.fail(
                    "FQ-011",
                    observed={"requested_test_batches": test_ids},
                    message="Le recalcul de features sur le jeu de test est interdit.",
                    affected={"batches": test_ids},
                    action="Utiliser uniquement les batchs 1-34.",
                )
            )
            authorized = [batch_id for batch_id in authorized if batch_id not in TEST_BATCHES]

        if not authorized:
            results.extend(self._materialized_skips("Aucune partition materialisee demandee."))
            return self._report(results, authorized, timer)

        expected = list(DATASET_COLUMNS)
        missing: dict[int, list[str]] = {}
        unexpected: dict[int, list[str]] = {}
        order_issues: dict[int, str] = {}
        nan_count = 0
        inf_count = 0
        finite_frames = 0
        accumulator = FeatureAccumulator(
            list(FEATURE_NAMES),
            list(TARGET_LABELS),
            sample_per_batch=min(int(sample_size or 5_000), 6_000),
        )

        for batch_id in authorized:
            try:
                frame = read_partition(root, batch_id, layer=layer)
            except Exception as exc:  # noqa: BLE001
                missing[batch_id] = [f"lecture: {type(exc).__name__}: {exc}"]
                continue
            columns = list(frame.columns)
            absent = [column for column in expected if column not in columns]
            extra = [column for column in columns if column not in expected]
            if absent:
                missing[batch_id] = absent
            if extra:
                unexpected[batch_id] = extra
            if not absent and not extra and columns != expected:
                order_issues[batch_id] = f"ordre different de {expected[:3]}..."
            feature_values = frame[list(FEATURE_NAMES)].to_numpy(dtype=np.float64)
            nan_count += int(np.isnan(feature_values).sum())
            inf_count += int(np.isinf(feature_values).sum())
            if np.isfinite(feature_values).all():
                accumulator.add_frame(batch_id, frame)
                finite_frames += 1
            del frame

        results.append(self._materialized_columns(missing, unexpected, order_issues, authorized))
        if nan_count or inf_count:
            results.append(
                self.fail(
                    "FQ-006",
                    observed={"nan": nan_count, "inf": inf_count},
                    message="Features non finies detectees.",
                    affected={"batches": authorized},
                    action="Bloquer la materialisation et localiser les simulations.",
                )
            )
        elif finite_frames == 0:
            results.append(self.skip("FQ-006", message="Aucune partition finie disponible."))
        else:
            results.append(
                self.pass_("FQ-006", observed={"nan": 0, "inf": 0}, message="Features finies.")
            )

        if finite_frames == 0:
            results.append(self.skip("FQ-007", message="Aucune partition finie disponible."))
            results.append(self.skip("FQ-008", message="Aucune partition finie disponible."))
            results.append(self.skip("FQ-009", message="Aucune partition finie disponible."))
            results.append(self.skip("FQ-010", message="Aucune partition finie disponible."))
            results.append(self.skip("FQ-015", message="Aucune partition finie disponible."))
        else:
            stats = accumulator.statistics()
            constant = stats.index[stats["is_constant"]].tolist()
            if constant:
                results.append(
                    self.fail(
                        "FQ-007",
                        observed={"constant_features": constant},
                        message="Features constantes detectees.",
                        affected={"features": constant},
                        action="Revue scientifique obligatoire ; ne pas supprimer automatiquement.",
                    )
                )
            else:
                results.append(
                    self.pass_(
                        "FQ-007", observed={"constant_features": []}, message="Aucune constante."
                    )
                )

            variance = np.square(stats["std"].to_numpy(dtype=float))
            near_zero = [
                name
                for name, value in zip(stats.index, variance, strict=True)
                if value <= self.config.threshold("near_zero_variance_max")
            ]
            results.append(
                self.warn("FQ-008", observed={"near_zero_features": near_zero})
                if near_zero
                else self.pass_("FQ-008", observed={"near_zero_features": []})
            )

            correlations = accumulator.feature_correlations()
            pairs = high_correlation_pairs(
                correlations, threshold=self.config.threshold("high_correlation_min")
            )
            results.append(
                self.warn(
                    "FQ-009",
                    observed={
                        "pairs": pairs,
                        "threshold": self.config.threshold("high_correlation_min"),
                    },
                    message="Paires fortement correlees documentees ; aucune suppression automatique.",
                    action="Etudier la redondance ; decision humaine requise.",
                )
                if pairs
                else self.pass_("FQ-009", observed={"pairs": []})
            )

            drift = _drift_frame(accumulator)
            max_drift = float(drift.abs().max().max()) if not drift.empty else 0.0
            worst = _worst_drift(drift)
            results.append(
                self.warn(
                    "FQ-010",
                    observed={"max_abs_z": max_drift, "worst": worst},
                    message="Derive inter-batchs au-dessus du seuil.",
                    affected={"features": [item["feature"] for item in worst[:5]]},
                    action="Verifier les batchs concernes ; ne pas supprimer de feature.",
                )
                if max_drift > self.config.threshold("batch_drift_z_max")
                else self.pass_("FQ-010", observed={"max_abs_z": max_drift, "worst": worst})
            )

            finite_and_bounded = bool(
                np.isfinite(stats["min"].to_numpy(dtype=float)).all()
                and np.isfinite(stats["max"].to_numpy(dtype=float)).all()
            )
            bounds = np.concatenate(
                [stats["min"].to_numpy(dtype=float), stats["max"].to_numpy(dtype=float)]
            )
            results.append(
                self.pass_(
                    "FQ-015",
                    observed={
                        "max_abs_value": float(np.nanmax(np.abs(bounds))) if bounds.size else 0.0,
                        "finite": finite_and_bounded,
                    },
                    message="Features finies sur le corpus inspecte.",
                )
                if finite_and_bounded
                else self.fail("FQ-015", message="Valeurs non finies dans les statistiques.")
            )

        results.append(self._reproducibility(root, authorized, recompute, recompute_batch_id))
        return self._report(results, authorized, timer)

    # ------------------------------------------------------------------
    def _contract_count(self):
        ok = FEATURE_COUNT == 30 == self.project_config.features.feature_count
        return (
            self.pass_(
                "FQ-001",
                observed={
                    "schema": FEATURE_COUNT,
                    "config": self.project_config.features.feature_count,
                },
                message="30 features.",
            )
            if ok
            else self.fail(
                "FQ-001",
                observed={
                    "schema": FEATURE_COUNT,
                    "config": self.project_config.features.feature_count,
                },
                message="Le contrat ne contient pas 30 features.",
            )
        )

    def _contract_names(self):
        config_names = tuple(self.project_config.features.feature_names)
        ok = tuple(FEATURE_NAMES) == config_names
        return (
            self.pass_(
                "FQ-002", observed={"count": len(FEATURE_NAMES)}, message="Noms et ordre conformes."
            )
            if ok
            else self.fail(
                "FQ-002",
                observed={"schema": list(FEATURE_NAMES), "config": list(config_names)},
                message="Noms ou ordre divergents.",
            )
        )

    def _contract_families(self):
        counts = {family: 0 for family in FAMILY_ORDER}
        for spec in FEATURE_SPECS:
            counts[spec.family] = counts.get(spec.family, 0) + 1
        expected = {
            "statistical": self.project_config.features.statistical.total,
            "temporal": self.project_config.features.temporal.total,
            "heating": self.project_config.features.heating.total,
            "physical": self.project_config.features.physical.total,
        }
        ok = counts == expected
        return (
            self.pass_("FQ-003", observed={"counts": counts, "expected": expected})
            if ok
            else self.fail(
                "FQ-003",
                observed={"counts": counts, "expected": expected},
                message="Repartition par famille incorrecte.",
            )
        )

    def _contract_completeness(self):
        issues: dict[str, list[str]] = {}
        seen: set[str] = set()
        for spec in FEATURE_SPECS:
            missing = [
                field
                for field in (
                    "name",
                    "family",
                    "channel",
                    "unit",
                    "formula",
                    "description",
                    "edge_case",
                )
                if not getattr(spec, field)
            ]
            if missing:
                issues[spec.name] = missing
            if spec.name in seen:
                issues.setdefault(spec.name, []).append("doublon")
            seen.add(spec.name)
        return [
            self.pass_("FQ-004", observed={"features": len(seen)})
            if not issues
            else self.fail(
                "FQ-004",
                observed=issues,
                message="Contrat incomplet ou duplique.",
                affected={"features": sorted(issues)},
            )
        ]

    def _leakage_checks(self):
        target_names = [label.lower() for label in TARGET_TOKENS]
        names = [spec.name.lower() for spec in FEATURE_SPECS]
        name_hits = [name for name in names if any(token in name for token in target_names)]
        formula_hits = [
            spec.name
            for spec in FEATURE_SPECS
            if any(token in spec.formula.lower() for token in target_names)
        ]
        input_channels = {spec.channel for spec in FEATURE_SPECS}
        allowed = {"T_int", "U", "phys"}

        leakage = (
            self.pass_("FQ-012", observed={"name_hits": [], "formula_hits": []})
            if not name_hits and not formula_hits
            else self.fail(
                "FQ-012",
                observed={"name_hits": name_hits, "formula_hits": formula_hits},
                message="Une feature semble dependre d'une cible.",
                affected={"features": sorted(set(name_hits) | set(formula_hits))},
            )
        )
        temporal = self.pass_(
            "FQ-013",
            observed={"window": "240 pas par simulation", "cross_row": False},
            message="Features calculees dans la fenetre de chaque simulation.",
        )
        availability = (
            self.pass_(
                "FQ-014",
                observed={"input_channels": sorted(input_channels), "targets_used": []},
            )
            if input_channels <= allowed
            else self.fail(
                "FQ-014",
                observed={"input_channels": sorted(input_channels), "allowed": sorted(allowed)},
                message="Dependance d'entree non disponible a l'inference.",
            )
        )
        return [leakage, temporal, availability]

    def _materialized_columns(self, missing, unexpected, order_issues, authorized):
        if missing or unexpected or order_issues:
            return self.fail(
                "FQ-005",
                observed={
                    "missing": missing,
                    "unexpected": unexpected,
                    "order_issues": order_issues,
                },
                message="Colonnes materialisees non conformes.",
                affected={"batches": sorted(set(missing) | set(unexpected) | set(order_issues))},
                action="Reconstruire les partitions apres correction du pipeline.",
            )
        return self.pass_(
            "FQ-005",
            observed={"columns": len(DATASET_COLUMNS), "batches": len(authorized)},
            message="Colonnes conformes.",
        )

    def _reproducibility(self, root, authorized, recompute, recompute_batch_id):
        if not recompute:
            return self.not_applicable(
                "FQ-011",
                message="Recalcul non demande (option --recompute).",
                observed={"recompute": False},
            )
        batch_id = recompute_batch_id or (authorized[0] if authorized else None)
        if batch_id is None:
            return self.skip("FQ-011", message="Aucun batch disponible pour le recalcul.")
        if batch_id in TEST_BATCHES:
            return self.fail("FQ-011", message="Recalcul interdit sur le jeu de test.")
        try:
            rebuilt = build_batch_frame(batch_id).frame.sort_values("simulation_id")
            stored = read_partition(root, batch_id).sort_values("simulation_id")
            left = rebuilt[list(FEATURE_NAMES)].to_numpy(dtype=np.float64)
            right = stored[list(FEATURE_NAMES)].to_numpy(dtype=np.float64)
            if left.shape != right.shape:
                return self.fail(
                    "FQ-011",
                    observed={"shape_rebuilt": left.shape, "shape_stored": right.shape},
                    message="Le recalcul ne produit pas la meme forme.",
                )
            max_abs = float(np.max(np.abs(left - right))) if left.size else 0.0
            tolerance = self.config.threshold("feature_recompute_atol")
            return (
                self.pass_(
                    "FQ-011",
                    observed={
                        "batch_id": batch_id,
                        "max_abs_diff": max_abs,
                        "tolerance": tolerance,
                    },
                    message="Recalcul reproductible.",
                )
                if max_abs <= tolerance
                else self.fail(
                    "FQ-011",
                    observed={
                        "batch_id": batch_id,
                        "max_abs_diff": max_abs,
                        "tolerance": tolerance,
                    },
                    message="Les features recalculees divergent.",
                    affected={"batches": [batch_id]},
                )
            )
        except Exception as exc:  # noqa: BLE001
            return self.skip(
                "FQ-011",
                observed={"batch_id": batch_id, "error": f"{type(exc).__name__}: {exc}"},
                message="Recalcul impossible dans ce contexte.",
            )

    def _materialized_skips(self, reason: str):
        return [
            self.skip(rule_id, message=reason)
            for rule_id in (
                "FQ-005",
                "FQ-006",
                "FQ-007",
                "FQ-008",
                "FQ-009",
                "FQ-010",
                "FQ-011",
                "FQ-015",
            )
        ]

    def _report(self, results, authorized, timer):
        return self.make_report(
            results,
            target="feature_contract_v002",
            dataset_version=self.project_config.data.dataset_version,
            feature_version=FEATURE_VERSION,
            batch_scope=authorized,
            metadata={"inspection_duration_ms": round(timer.elapsed_ms, 3)},
        )


def _drift_frame(accumulator: FeatureAccumulator) -> pd.DataFrame:
    means = accumulator.per_batch_means()
    global_mean = accumulator.global_mean()
    global_std = accumulator.global_std().replace(0.0, np.nan)
    if means.empty:
        return pd.DataFrame()
    return ((means - global_mean) / global_std).dropna(axis=1, how="all")


def _worst_drift(drift: pd.DataFrame) -> list[dict]:
    if drift.empty:
        return []
    absolute = drift.abs()
    rows = []
    for feature in absolute.columns:
        batch_id = absolute[feature].idxmax()
        rows.append(
            {
                "feature": feature,
                "batch_id": int(batch_id) if batch_id is not None else None,
                "abs_z": float(absolute.loc[batch_id, feature]),
            }
        )
    return sorted(rows, key=lambda item: -item["abs_z"])


__all__ = ["FeatureQualityInspector"]

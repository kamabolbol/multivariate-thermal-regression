"""Inspecteur de qualite des modeles, des metriques et de la physique."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from coenergy.data.schema import CONSTRAINT_TOLERANCE, TARGET_LABELS
from coenergy.evaluation.comparison import PHYSICAL_TARGETS, compare_models
from coenergy.evaluation.metrics import METRIC_NAMES, evaluate_all
from coenergy.evaluation.predictions import canonical_predictions as _canonical_predictions
from coenergy.evaluation.predictions import read_frame as _read_frame
from coenergy.quality.inspectors.base import QualityInspector, Timer
from coenergy.quality.types import Domain, InspectionReport


class ModelQualityInspector(QualityInspector):
    """Valide les predictions, les metriques, la physique et la generalisation."""

    domain = Domain.MODEL

    def inspect(
        self,
        predictions: pd.DataFrame | str | Path | None = None,
        *,
        metrics: dict | str | Path | None = None,
        history: pd.DataFrame | str | Path | None = None,
        checkpoint: str | Path | None = None,
        comparison: dict[str, pd.DataFrame | str | Path] | None = None,
        require_release: bool = False,
        sample_rows: int | None = None,
    ) -> InspectionReport:
        timer = Timer()
        results = []
        checkpoint_result = self._checkpoint(checkpoint, require_release)
        results.append(checkpoint_result)

        history_frame = _read_frame(history) if history is not None else None
        results.extend(self._training_results(history_frame))

        canonical = None
        if predictions is not None:
            try:
                canonical = _canonical_predictions(predictions)
                if sample_rows and len(canonical) > sample_rows:
                    canonical = canonical.sample(n=sample_rows, random_state=42).reset_index(
                        drop=True
                    )
            except Exception as exc:  # noqa: BLE001
                results.append(
                    self.fail(
                        "ML-005",
                        observed={"error": f"{type(exc).__name__}: {exc}"},
                        message="Predictions illisibles ou schema non conforme.",
                    )
                )
        results.extend(self._prediction_results(canonical, metrics))

        results.append(self._comparison_result(comparison))
        return self.make_report(
            results,
            target="model_predictions",
            dataset_version=self.project_config.data.dataset_version,
            feature_version=self.project_config.features.feature_version,
            metadata={
                "predictions": len(canonical) if canonical is not None else 0,
                "inspection_duration_ms": round(timer.elapsed_ms, 3),
            },
        )

    # ------------------------------------------------------------------
    def _checkpoint(self, checkpoint, require_release: bool):
        if checkpoint is None:
            return (
                self.fail(
                    "ML-001",
                    observed={"checkpoint": None},
                    message="Aucun checkpoint fourni pour la release.",
                    action="Produire un checkpoint avant toute demande de release.",
                )
                if require_release
                else self.skip(
                    "ML-001",
                    observed={"checkpoint": None},
                    message="Aucun checkpoint fourni ; inspection limitee aux predictions.",
                )
            )
        path = Path(checkpoint)
        files = (
            [path]
            if path.is_file()
            else sorted(
                item
                for item in path.rglob("*")
                if item.is_file() and item.suffix.lower() in {".pt", ".pth", ".ckpt"}
            )
            if path.is_dir()
            else []
        )
        if not files:
            return (
                self.fail(
                    "ML-001", observed={"checkpoint": str(path)}, message="Checkpoint introuvable."
                )
                if require_release
                else self.skip(
                    "ML-001", observed={"checkpoint": str(path)}, message="Checkpoint introuvable."
                )
            )
        return self.pass_(
            "ML-001",
            observed={"checkpoint": str(path), "files": [item.name for item in files[:10]]},
            message="Checkpoint disponible.",
        )

    def _training_results(self, history: pd.DataFrame | None):
        if history is None:
            return [
                self.skip("ML-002", message="Aucun historique d'entrainement fourni."),
                self.skip("ML-003", message="Aucun historique d'entrainement fourni."),
                self.skip("ML-004", message="Aucun historique d'entrainement fourni."),
            ]
        required = {"epoch", "train_loss", "val_loss"}
        missing = sorted(required - set(history.columns))
        if missing:
            return [
                self.fail(
                    "ML-002",
                    observed={"missing_columns": missing},
                    message="Historique d'entrainement incomplet.",
                ),
                self.skip("ML-003", message="Historique incomplet."),
                self.skip("ML-004", message="Historique incomplet."),
            ]
        frame = history.sort_values("epoch")
        train = frame["train_loss"].to_numpy(dtype=float)
        val = frame["val_loss"].to_numpy(dtype=float)
        if not (np.isfinite(train).all() and np.isfinite(val).all()):
            history_result = self.fail(
                "ML-002",
                observed={"epochs": len(frame)},
                message="Pertes non finies dans l'historique.",
            )
        else:
            history_result = self.pass_(
                "ML-002",
                observed={
                    "epochs": len(frame),
                    "first_train": float(train[0]),
                    "last_train": float(train[-1]),
                    "first_val": float(val[0]),
                    "last_val": float(val[-1]),
                    "best_val": float(val.min()),
                },
                message="Historique d'entrainement complet.",
            )

        if len(val) < 2 or not np.isfinite(val).all():
            convergence = self.skip("ML-003", message="Historique insuffisant.")
        else:
            ratio = float(val[-1] / val[0]) if val[0] > 0 else float("inf")
            convergence = (
                self.pass_(
                    "ML-003",
                    observed={"last_over_first": ratio},
                    message="Pas de divergence finale.",
                )
                if ratio <= self.config.threshold("convergence_ratio_max")
                else self.warn(
                    "ML-003",
                    observed={"last_over_first": ratio},
                    message="La perte de validation se degrade en fin d'entrainement.",
                    action="Verifier le scheduler, l'early stopping et le surapprentissage.",
                )
            )

        if len(train) < 1 or len(val) < 1:
            overfit = self.skip("ML-004", message="Historique insuffisant.")
        else:
            gap = float(val[-1] - train[-1])
            relative = gap / max(abs(float(train[-1])), 1.0e-12)
            overfit = (
                self.pass_(
                    "ML-004",
                    observed={"gap": gap, "relative": relative},
                    message="Ecart train/validation maitrise.",
                )
                if relative <= self.config.threshold("max_train_val_mae_ratio")
                else self.warn(
                    "ML-004",
                    observed={"gap": gap, "relative": relative},
                    message="Ecart train/validation eleve : surapprentissage probable.",
                )
            )
        return [history_result, convergence, overfit]

    def _prediction_results(self, canonical: pd.DataFrame | None, metrics):
        if canonical is None:
            results = [
                self.skip("ML-005", message="Aucune prediction fournie."),
                self.skip("ML-007", message="Aucune prediction fournie."),
                self.skip("ML-008", message="Aucune prediction fournie."),
                self.skip("ML-009", message="Aucune prediction fournie."),
                self.skip("ML-010", message="Aucune prediction fournie."),
                self.skip("ML-011", message="Aucune prediction fournie."),
                self.skip("ML-012", message="Aucune prediction fournie."),
                self.skip("ML-013", message="Aucune prediction fournie."),
            ]
            if metrics is not None:
                results.append(self._metrics_only(metrics))
            else:
                results.append(self.skip("ML-006", message="Aucune metrique fournie."))
            return results

        available = set(canonical["target"].unique())
        missing = sorted(set(TARGET_LABELS) - available)
        schema_ok = not missing and {"y_true", "y_pred"} <= set(canonical.columns)
        results = [
            self.pass_(
                "ML-005",
                observed={"targets": sorted(available), "rows": len(canonical)},
                message="Six cibles presentes.",
            )
            if schema_ok
            else self.fail(
                "ML-005",
                observed={"missing_targets": missing, "columns": list(canonical.columns)},
                message="Predictions incompletes.",
            )
        ]

        if not schema_ok:
            results.extend(
                [
                    self.skip("ML-006", message="Schema de predictions incomplet."),
                    self.skip("ML-007", message="Schema de predictions incomplet."),
                    self.skip("ML-008", message="Schema de predictions incomplet."),
                    self.skip("ML-009", message="Schema de predictions incomplet."),
                    self.skip("ML-010", message="Schema de predictions incomplet."),
                    self.skip("ML-011", message="Schema de predictions incomplet."),
                    self.skip("ML-012", message="Schema de predictions incomplet."),
                    self.skip("ML-013", message="Schema de predictions incomplet."),
                ]
            )
            return results

        finite = bool(
            np.isfinite(canonical["y_true"].to_numpy(dtype=float)).all()
            and np.isfinite(canonical["y_pred"].to_numpy(dtype=float)).all()
        )
        results.append(
            self.pass_("ML-010", observed={"rows": len(canonical)}, message="Predictions finies.")
            if finite
            else self.fail("ML-010", message="Predictions NaN ou infinies.")
        )

        metrics = _prediction_metrics(canonical)
        r2_values = [metrics[f"r2_{target}"] for target in TARGET_LABELS]
        metrics_complete = len(metrics) == len(METRIC_NAMES) * len(TARGET_LABELS)
        results.append(
            self.pass_(
                "ML-006",
                observed={
                    "metrics": _observed(metrics),
                    "n_metrics": len(metrics),
                    "source": "coenergy.training.metrics.evaluate_all",
                },
                message="Metriques par cible calculees depuis la source canonique.",
            )
            if metrics_complete and all(np.isfinite(value) for value in r2_values)
            else self.fail(
                "ML-006",
                observed={"metrics": _observed(metrics), "n_metrics": len(metrics)},
                message="Metriques incompletes (cible absente ou variance nulle).",
            )
        )

        negative = canonical[canonical["y_pred"] <= 0]
        results.append(
            self.pass_("ML-007", observed={"non_positive": 0}, message="Predictions positives.")
            if negative.empty
            else self.fail(
                "ML-007",
                observed={
                    "non_positive": len(negative),
                    "targets": negative["target"].value_counts().to_dict(),
                },
                message="Predictions non positives.",
            )
        )

        predictions = _pivot(canonical, "y_pred")
        physical_result, violation_result = self._physical_results(predictions)
        results.extend([physical_result, violation_result])
        results.append(self._bias_result(metrics, canonical))
        results.append(self._batch_result(canonical))
        results.append(self._generalization_result(canonical))
        return results

    def _physical_results(self, predictions: pd.DataFrame):
        if not set(PHYSICAL_TARGETS) <= set(predictions.columns):
            return (
                self.not_applicable(
                    "ML-008",
                    message="HLC, HLC_mit et HLC_ext ne sont pas tous presents.",
                ),
                self.not_applicable(
                    "ML-009",
                    message="HLC, HLC_mit et HLC_ext ne sont pas tous presents.",
                ),
            )
        values = predictions[list(PHYSICAL_TARGETS)]
        error = (values["HLC"] - values["HLC_mit"] - values["HLC_ext"]).abs()
        violations = error >= CONSTRAINT_TOLERANCE
        rate = float(violations.mean()) if len(error) else 0.0
        maximum = float(error.max()) if len(error) else 0.0
        physical = (
            self.pass_(
                "ML-008",
                observed={"max_abs_error": maximum, "tolerance": CONSTRAINT_TOLERANCE},
                message="Contrainte HLC respectee.",
            )
            if maximum < CONSTRAINT_TOLERANCE
            else self.fail(
                "ML-008",
                observed={"max_abs_error": maximum, "tolerance": CONSTRAINT_TOLERANCE},
                message="HLC_pred != HLC_mit_pred + HLC_ext_pred.",
            )
        )
        rate_max = self.config.threshold("physical_violation_rate_max")
        magnitude_max = self.config.threshold("physical_violation_magnitude_max")
        violation = (
            self.pass_(
                "ML-009",
                observed={"violation_rate": rate, "max_abs_error": maximum},
                message="Violations physiques sous les seuils.",
            )
            if rate <= rate_max and maximum <= magnitude_max
            else self.fail(
                "ML-009",
                observed={
                    "violation_rate": rate,
                    "max_abs_error": maximum,
                    "rate_max": rate_max,
                    "magnitude_max": magnitude_max,
                },
                message="Taux ou magnitude de violations physiques au-dessus des seuils.",
            )
        )
        return physical, violation

    def _bias_result(self, metrics, canonical):
        """ML-011 : biais relatif, dispersion des residus et plafonds P99.

        Les valeurs proviennent exclusivement des 66 metriques canoniques ;
        seuls les ratios et les plafonds configures sont adaptes ici.
        """

        bias_max = self.config.threshold("max_residual_bias_ratio")
        ratios = {}
        problems = {}
        for target in TARGET_LABELS:
            value = metrics[f"bias_{target}"]
            if not np.isfinite(value):
                continue
            subset = canonical[canonical["target"] == target]
            scale = max(float(np.mean(np.abs(subset["y_true"].to_numpy(dtype=float)))), 1.0e-12)
            ratio = float(value) / scale
            ratios[target] = ratio
            if abs(ratio) > bias_max:
                problems[target] = ratio

        caps = {}
        for target in TARGET_LABELS:
            for metric, prefix in (
                ("p99_abs_error", "max_p99"),
                ("residual_std", "max_residual_std"),
            ):
                key = f"{prefix}_{target}"
                if key not in self.config.thresholds:
                    continue
                value = metrics[f"{metric}_{target}"]
                cap = self.config.threshold(key)
                if np.isfinite(value) and float(value) > cap:
                    caps[f"{metric}_{target}"] = {"value": float(value), "max": cap}

        if problems or caps:
            return self.warn(
                "ML-011",
                observed={
                    "problematic_bias_ratio": problems,
                    "max_abs_bias_ratio": max((abs(v) for v in ratios.values()), default=0.0),
                    "metric_caps_exceeded": caps,
                },
                message="Biais, dispersion des residus ou P99 au-dessus des seuils.",
                action="Examiner les cibles en ecart et recalibrer les seuils si necessaire.",
            )
        return self.pass_(
            "ML-011",
            observed={
                "max_abs_bias_ratio": max((abs(v) for v in ratios.values()), default=0.0),
                "metric_caps_exceeded": {},
            },
            message="Biais residuel maitrise.",
        )

    def _batch_result(self, canonical):
        if "batch_id" not in canonical.columns or canonical["batch_id"].isna().all():
            return self.not_applicable("ML-012", message="Aucun batch_id dans les predictions.")
        rows = []
        for batch_id, group in canonical.groupby("batch_id"):
            for target in TARGET_LABELS:
                subset = group[group["target"] == target]
                if subset.empty:
                    continue
                error = np.abs(
                    subset["y_pred"].to_numpy(dtype=float) - subset["y_true"].to_numpy(dtype=float)
                )
                rows.append(
                    {"batch_id": int(batch_id), "target": target, "mae": float(error.mean())}
                )
        frame = pd.DataFrame(rows)
        worst = (
            frame.sort_values("mae", ascending=False).head(10).to_dict(orient="records")
            if not frame.empty
            else []
        )
        return self.pass_(
            "ML-012",
            observed={
                "n_batches": int(frame["batch_id"].nunique()) if not frame.empty else 0,
                "worst": worst,
            },
            message="Erreurs par batch calculees.",
        )

    def _generalization_result(self, canonical):
        if "split" not in canonical.columns:
            return self.not_applicable("ML-013", message="Aucun split dans les predictions.")
        rows = []
        for split, group in canonical.groupby("split"):
            errors = []
            for target in TARGET_LABELS:
                subset = group[group["target"] == target]
                if subset.empty:
                    continue
                errors.append(
                    float(
                        np.abs(
                            subset["y_pred"].to_numpy(dtype=float)
                            - subset["y_true"].to_numpy(dtype=float)
                        ).mean()
                    )
                )
            if errors:
                rows.append({"split": str(split), "mae": float(np.mean(errors))})
        frame = pd.DataFrame(rows)
        if not {"train", "validation"} <= set(frame["split"]):
            return self.not_applicable("ML-013", message="Split train/validation absent.")
        train = float(frame.loc[frame["split"] == "train", "mae"].iloc[0])
        validation = float(frame.loc[frame["split"] == "validation", "mae"].iloc[0])
        ratio = validation / max(train, 1.0e-12)
        return (
            self.pass_(
                "ML-013",
                observed={"train_mae": train, "validation_mae": validation, "ratio": ratio},
            )
            if ratio <= self.config.threshold("max_train_val_mae_ratio")
            else self.warn(
                "ML-013",
                observed={"train_mae": train, "validation_mae": validation, "ratio": ratio},
                message="Ecart de generalisation eleve.",
            )
        )

    def _metrics_only(self, metrics):
        payload = _read_json(metrics)
        if not isinstance(payload, dict):
            return self.skip("ML-006", message="Metriques illisibles.")
        expected = {f"{metric}_{target}" for metric in METRIC_NAMES for target in TARGET_LABELS}
        present = expected & set(payload)
        if not present:
            return self.fail(
                "ML-006",
                observed={"expected_example": sorted(expected)[:3], "found": sorted(payload)[:5]},
                message="Aucune metrique canonique reconnue dans le fichier.",
            )
        missing = sorted(expected - present)
        if missing:
            return self.warn(
                "ML-006",
                observed={"n_metrics": len(present), "missing_metrics": missing},
                message="Fichier de metriques partiel (format anterieur aux 66 valeurs).",
                action="Regenerer l'evaluation avec coenergy.training.metrics.evaluate_all.",
            )
        return self.pass_(
            "ML-006",
            observed={"n_metrics": len(present)},
            message="66 metriques canoniques presentes.",
        )

    def _comparison_result(self, comparison):
        if not comparison:
            return self.not_applicable(
                "ML-014",
                message="Aucune comparaison M0/M1 fournie.",
            )
        if len(comparison) < 2:
            return self.warn(
                "ML-014",
                observed={"models": list(comparison)},
                message="Une seule modelisation fournie ; comparaison impossible.",
            )
        try:
            payload = compare_models(comparison)
            return self.pass_(
                "ML-014",
                observed=payload,
                message="Comparaison multi-criteres calculee.",
            )
        except Exception as exc:  # noqa: BLE001
            return self.fail(
                "ML-014",
                observed={"error": f"{type(exc).__name__}: {exc}"},
                message="Comparaison de modeles impossible.",
            )


def _read_json(value: dict | str | Path) -> dict:
    if isinstance(value, dict):
        return value
    path = Path(value)
    if not path.is_file():
        raise FileNotFoundError(f"Fichier introuvable : {path}")
    return json.loads(path.read_text(encoding="utf-8"))


__all__ = ["ModelQualityInspector", "compare_models"]


def _pivot(canonical: pd.DataFrame, column: str) -> pd.DataFrame:
    return canonical.pivot_table(
        index="simulation_id", columns="target", values=column, aggfunc="first"
    )


def _prediction_metrics(canonical: pd.DataFrame) -> dict[str, float]:
    """Adapte le format long vers ``evaluate_all`` (source unique des métriques)."""

    y_true: dict[str, np.ndarray] = {}
    y_pred: dict[str, np.ndarray] = {}
    for target in TARGET_LABELS:
        subset = canonical[canonical["target"] == target]
        if subset.empty:
            y_true[target] = np.empty(0, dtype=float)
            y_pred[target] = np.empty(0, dtype=float)
        else:
            y_true[target] = subset["y_true"].to_numpy(dtype=float)
            y_pred[target] = subset["y_pred"].to_numpy(dtype=float)
    return evaluate_all(y_true, y_pred)


def _observed(metrics: dict[str, float]) -> dict[str, float | None]:
    return {name: float(value) if np.isfinite(value) else None for name, value in metrics.items()}

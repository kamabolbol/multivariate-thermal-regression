"""Mission 2 — modèle d'erreur et analyse de sollicitation (split interne 1–28).

Le module construit une table analytique traçable à clé composite
``(batch_id, row)``, décrit les erreurs par cible, puis compare des modèles
d'erreur simples (référence moyenne, Ridge interprétable) et non linéaires
(HistGradientBoosting) sur une séparation par batches internes.

Aucune donnée de test (batches 35–40) n'est lue ou acceptée. Les batches
29–34 ne sont pas utilisés par ce module : seuls les batches 1–28 issus du
manifeste ``internal_v001`` sont admis. Les attributions et corrélations sont
des associations descriptives, jamais des conclusions causales.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from coenergy.data.schema import (
    ACTIVE_SOLICITATION,
    INPUT_LABELS,
    SOLICITATION_FIELD_NAMES,
    TARGET_LABELS,
    TEST_BATCHES,
)

JOIN_KEY = ("batch_id", "row")
FORBIDDEN_BATCH_IDS = frozenset(TEST_BATCHES)
SERIES_FEATURE_NAMES = (
    "T_int_mean",
    "T_int_std",
    "T_int_min",
    "T_int_max",
    "T_int_last",
    "T_int_range",
    "T_int_mean_abs_diff",
    "U_mean",
    "U_std",
    "U_min",
    "U_max",
    "U_last",
    "U_range",
    "U_mean_abs_diff",
)
SOLICITATION_FEATURES = tuple(ACTIVE_SOLICITATION)
FEATURE_NAMES = (*SERIES_FEATURE_NAMES, *SOLICITATION_FEATURES)


class Mission2Error(ValueError):
    """Table analytique ou configuration Mission 2 invalide."""


def validate_predictions_table(frame: pd.DataFrame) -> pd.DataFrame:
    """Valide la clé composite, les colonnes et la cohérence des prédictions.

    La table doit contenir ``batch_id``, ``row``, les six cibles réelles
    (``true_<cible>``) et prédites (``pred_<cible>``). Aucun doublon sur
    ``(batch_id, row)``, aucune valeur non finie, aucun batch interdit.
    """

    if not isinstance(frame, pd.DataFrame):
        raise Mission2Error("La table de prédictions doit être un DataFrame pandas.")
    required = ["batch_id", "row"]
    for target in TARGET_LABELS:
        required.extend([f"true_{target}", f"pred_{target}"])
    missing = [name for name in required if name not in frame.columns]
    if missing:
        raise Mission2Error(f"Colonnes requises manquantes : {missing}.")
    if frame.empty:
        raise Mission2Error("La table de prédictions est vide.")
    table = frame.copy()
    for key in JOIN_KEY:
        values = table[key]
        if values.isna().any():
            raise Mission2Error(f"Valeur manquante dans la clé {key}.")
        if not np.issubdtype(values.dtype, np.integer):
            numeric = pd.to_numeric(values, errors="raise")
            if not np.all(numeric == numeric.astype(np.int64)):
                raise Mission2Error(f"La clé {key} doit contenir des entiers.")
            table[key] = numeric.astype(np.int64)
    if table.duplicated(subset=list(JOIN_KEY)).any():
        raise Mission2Error("Doublons détectés sur la clé composite (batch_id, row).")
    forbidden = sorted({int(v) for v in table["batch_id"].unique()} & FORBIDDEN_BATCH_IDS)
    if forbidden:
        raise PermissionError(f"Batches de test interdits dans la table : {forbidden}.")
    if bool((table["row"] < 0).any()):
        raise Mission2Error("La clé row doit être non négative.")
    numeric_cols = [name for name in required if name not in JOIN_KEY]
    for column in numeric_cols:
        values = pd.to_numeric(table[column], errors="coerce")
        if not np.isfinite(values.to_numpy(dtype=np.float64)).all():
            raise Mission2Error(f"Valeurs non finies dans la colonne {column}.")
        table[column] = values.astype(np.float64)
    return table.reset_index(drop=True)


def add_error_columns(
    table: pd.DataFrame,
    *,
    tolerance: float = 1e-3,
) -> pd.DataFrame:
    """Ajoute résidus signés, erreurs absolues et contrôle ``HLC = Hb``."""

    validated = validate_predictions_table(table)
    result = validated.copy()
    for target in TARGET_LABELS:
        residual = result[f"pred_{target}"] - result[f"true_{target}"]
        result[f"residual_{target}"] = residual
        result[f"abs_error_{target}"] = residual.abs()
    reconstructed = result["pred_HLC_mit"] + result["pred_HLC_ext"]
    mismatch = (result["pred_HLC"] - reconstructed).abs()
    max_error = float(mismatch.max()) if len(mismatch) else 0.0
    if max_error >= tolerance:
        raise Mission2Error(
            f"Incohérence physique HLC = HLC_mit + HLC_ext : erreur max {max_error}."
        )
    result.attrs["hlc_consistency_max_abs_error"] = max_error
    return result


def series_row_features(series: np.ndarray) -> dict[str, np.ndarray]:
    """Résume les séries brutes ``(N, 2, T)`` en caractéristiques par ligne.

    Le canal 0 correspond à ``T_int`` et le canal 1 à ``U``. Les statistiques
    sont calculées sur l'axe temporel, indépendamment pour chaque ligne.
    """

    values = np.asarray(series, dtype=np.float64)
    if values.ndim != 3 or values.shape[1] != len(INPUT_LABELS):
        raise Mission2Error(
            f"Forme de séries attendue (N, {len(INPUT_LABELS)}, T), reçue {values.shape}."
        )
    if not np.isfinite(values).all():
        raise Mission2Error("Les séries contiennent des valeurs non finies.")
    result: dict[str, np.ndarray] = {}
    for channel, label in enumerate(("T_int", "U")):
        channel_values = values[:, channel, :]
        diffs = np.diff(channel_values, axis=1) if channel_values.shape[1] > 1 else np.zeros((channel_values.shape[0], 0))
        result[f"{label}_mean"] = channel_values.mean(axis=1)
        result[f"{label}_std"] = channel_values.std(axis=1)
        result[f"{label}_min"] = channel_values.min(axis=1)
        result[f"{label}_max"] = channel_values.max(axis=1)
        result[f"{label}_last"] = channel_values[:, -1]
        result[f"{label}_range"] = result[f"{label}_max"] - result[f"{label}_min"]
        result[f"{label}_mean_abs_diff"] = (
            np.abs(diffs).mean(axis=1) if diffs.size else np.zeros(channel_values.shape[0])
        )
    return result


def solicitation_row_features(
    solicitation: np.ndarray,
    field_names: Sequence[str],
) -> dict[str, np.ndarray]:
    """Extrait les champs de sollicitation actifs par ligne."""

    values = np.asarray(solicitation, dtype=np.float64)
    if values.ndim != 2:
        raise Mission2Error(
            f"Matrice de sollicitation attendue (N, F), reçue {values.shape}."
        )
    names = [str(name) for name in field_names]
    if values.shape[1] != len(names):
        raise Mission2Error("Dimensions de sollicitation incohérentes avec field_names.")
    if not np.isfinite(values).all():
        raise Mission2Error("La sollicitation contient des valeurs non finies.")
    missing = [name for name in SOLICITATION_FEATURES if name not in names]
    if missing:
        raise Mission2Error(f"Champs de sollicitation manquants : {missing}.")
    return {
        name: values[:, names.index(name)].copy()
        for name in SOLICITATION_FEATURES
    }


def assemble_analytic_table(
    predictions: pd.DataFrame,
    feature_frames: Iterable[pd.DataFrame],
    *,
    tolerance: float = 1e-3,
) -> pd.DataFrame:
    """Joint prédictions et caractéristiques par clé ``(batch_id, row)``.

    Chaque ``feature_frame`` doit contenir ``batch_id``, ``row`` et les
    caractéristiques attendues. La jointure est validée des deux côtés
    (unicité, couverture complète, aucune ligne orpheline).
    """

    errors = add_error_columns(predictions, tolerance=tolerance)
    feature_frames = list(feature_frames)
    if not feature_frames:
        raise Mission2Error("Aucune table de caractéristiques fournie.")
    features = pd.concat(feature_frames, ignore_index=True)
    if features.duplicated(subset=list(JOIN_KEY)).any():
        raise Mission2Error("Doublons de clé (batch_id, row) dans les caractéristiques.")
    forbidden = sorted({int(v) for v in features["batch_id"].unique()} & FORBIDDEN_BATCH_IDS)
    if forbidden:
        raise PermissionError(f"Batches de test interdits dans les caractéristiques : {forbidden}.")
    missing_features = [name for name in FEATURE_NAMES if name not in features.columns]
    if missing_features:
        raise Mission2Error(f"Caractéristiques manquantes : {missing_features}.")
    merged = errors.merge(
        features[["batch_id", "row", *FEATURE_NAMES]],
        on=list(JOIN_KEY),
        how="left",
        validate="one_to_one",
        indicator=True,
    )
    if (merged["_merge"] != "both").any():
        missing = int((merged["_merge"] != "both").sum())
        raise Mission2Error(
            f"{missing} lignes de prédiction sans caractéristiques jointes sur (batch_id, row)."
        )
    merged = merged.drop(columns=["_merge"])
    for name in FEATURE_NAMES:
        if not np.isfinite(merged[name].to_numpy(dtype=np.float64)).all():
            raise Mission2Error(f"Caractéristique non finie après jointure : {name}.")
    merged.attrs["hlc_consistency_max_abs_error"] = errors.attrs.get(
        "hlc_consistency_max_abs_error", 0.0
    )
    return merged


def split_internal_batches(
    table: pd.DataFrame,
    *,
    fit_batch_max: int = 22,
    eval_batch_min: int = 23,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Sépare les lignes internes par batches, sans jamais inclure 29–40."""

    if not 1 <= fit_batch_max < eval_batch_min <= 28:
        raise Mission2Error("Bornes de séparation par batches invalides (attendu 1 <= fit < eval <= 28).")
    batch_ids = {int(v) for v in table["batch_id"].unique()}
    if batch_ids & FORBIDDEN_BATCH_IDS:
        raise PermissionError("Batches de test interdits dans la table.")
    if batch_ids - set(range(1, 29)):
        raise Mission2Error("Seuls les batches internes 1–28 sont admis.")
    fit = table.loc[table["batch_id"] <= fit_batch_max].reset_index(drop=True)
    evaluation = table.loc[table["batch_id"] >= eval_batch_min].reset_index(drop=True)
    if fit.empty or evaluation.empty:
        raise Mission2Error("Séparation par batches vide.")
    return fit, evaluation


def _ridge_regression(
    fit_x: np.ndarray,
    fit_y: np.ndarray,
    eval_x: np.ndarray,
    *,
    alpha: float = 1.0,
) -> tuple[np.ndarray, list[float]]:
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler()
    scaled_fit = scaler.fit_transform(fit_x)
    scaled_eval = scaler.transform(eval_x)
    model = Ridge(alpha=alpha)
    model.fit(scaled_fit, fit_y)
    predicted = model.predict(scaled_eval)
    coefficients = [float(value) for value in model.coef_]
    return predicted, coefficients


def _hist_gradient_boosting(
    fit_x: np.ndarray,
    fit_y: np.ndarray,
    eval_x: np.ndarray,
    *,
    seed: int = 42,
) -> np.ndarray:
    from sklearn.ensemble import HistGradientBoostingRegressor

    model = HistGradientBoostingRegressor(
        max_iter=80,
        learning_rate=0.06,
        max_leaf_nodes=31,
        random_state=seed,
        early_stopping=False,
    )
    model.fit(fit_x, fit_y)
    return model.predict(eval_x)


def regression_metrics(truth: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    """MAE, RMSE et R² (R² = 0 si variance nulle pour rester fini)."""

    truth = np.asarray(truth, dtype=np.float64)
    predicted = np.asarray(predicted, dtype=np.float64)
    if truth.shape != predicted.shape or truth.size == 0:
        raise Mission2Error("Vecteurs de métriques incompatibles ou vides.")
    diff = predicted - truth
    mae = float(np.mean(np.abs(diff)))
    rmse = float(np.sqrt(np.mean(diff**2)))
    variance = float(np.sum((truth - truth.mean()) ** 2))
    r2 = float(1.0 - np.sum(diff**2) / variance) if variance > 0 else float(
        "nan" if np.any(diff != 0) else 1.0
    )
    if np.isnan(r2):
        r2 = 0.0
    return {"mae": mae, "rmse": rmse, "r2": r2}


def _baseline_metrics(truth: np.ndarray, *, train_mean: float) -> dict[str, float]:
    return regression_metrics(truth, np.full_like(truth, train_mean))


def build_error_models(
    table: pd.DataFrame,
    *,
    fit_batch_max: int = 22,
    eval_batch_min: int = 23,
    seed: int = 42,
    include_hist_gradient: bool = True,
) -> dict[str, Any]:
    """Ajuste et évalue les modèles d'erreur par cible sur split par batches.

    Pour chaque cible, deux cibles d'erreur sont modélisées séparément :
    l'erreur absolue (magnitude) et le résidu signé (biais directionnel).
    Les modèles sont évalués sur des batches internes tenus à l'écart de
    l'ajustement ; aucune donnée de test n'est utilisée.
    """

    fit, evaluation = split_internal_batches(
        table, fit_batch_max=fit_batch_max, eval_batch_min=eval_batch_min
    )
    fit_x = fit[list(FEATURE_NAMES)].to_numpy(dtype=np.float64)
    eval_x = evaluation[list(FEATURE_NAMES)].to_numpy(dtype=np.float64)
    results: dict[str, Any] = {}
    for target in TARGET_LABELS:
        target_results: dict[str, Any] = {}
        for kind, column in (("abs_error", f"abs_error_{target}"), ("signed_residual", f"residual_{target}")):
            fit_y = fit[column].to_numpy(dtype=np.float64)
            eval_y = evaluation[column].to_numpy(dtype=np.float64)
            mean_baseline = _baseline_metrics(eval_y, train_mean=float(fit_y.mean()))
            ridge_pred, coefficients = _ridge_regression(fit_x, fit_y, eval_x)
            ridge_metrics = regression_metrics(eval_y, ridge_pred)
            models = {
                "mean_baseline": mean_baseline,
                "ridge": {**ridge_metrics, "coefficients": dict(zip(FEATURE_NAMES, coefficients, strict=True))},
            }
            if include_hist_gradient:
                hgb_pred = _hist_gradient_boosting(fit_x, fit_y, eval_x, seed=seed)
                models["hist_gradient_boosting"] = regression_metrics(eval_y, hgb_pred)
            target_results[kind] = models
        results[target] = target_results
    return {
        "fit_batches": [int(v) for v in sorted(fit["batch_id"].unique())],
        "eval_batches": [int(v) for v in sorted(evaluation["batch_id"].unique())],
        "n_fit_rows": len(fit),
        "n_eval_rows": len(evaluation),
        "models": results,
    }


def descriptive_error_summary(table: pd.DataFrame) -> dict[str, Any]:
    """Associations descriptives (corrélations, quantiles, erreurs par plage)."""

    summary: dict[str, Any] = {
        "n_rows": len(table),
        "feature_quantiles": {},
        "correlations": {},
        "error_by_T_int_quintile": {},
        "error_by_U_quintile": {},
        "per_batch_abs_error_mean": {},
    }
    for feature in ("T_int_mean", "U_mean"):
        values = table[feature].to_numpy(dtype=np.float64)
        summary["feature_quantiles"][feature] = {
            str(q): float(np.quantile(values, q)) for q in (0.0, 0.25, 0.5, 0.75, 1.0)
        }
        for target in TARGET_LABELS:
            errors = table[f"abs_error_{target}"].to_numpy(dtype=np.float64)
            if np.std(values) > 0 and np.std(errors) > 0:
                corr = float(np.corrcoef(values, errors)[0, 1])
            else:
                corr = 0.0
            summary["correlations"][f"{feature}__abs_error_{target}"] = corr
            bins = pd.qcut(table[feature], q=5, labels=False, duplicates="drop")
            grouped = table.groupby(bins, observed=True)[f"abs_error_{target}"].mean()
            summary["error_by_T_int_quintile" if feature == "T_int_mean" else "error_by_U_quintile"][target] = {
                str(int(index)): float(value) for index, value in grouped.items()
            }
    by_batch = table.groupby("batch_id", observed=True)[
        [f"abs_error_{target}" for target in TARGET_LABELS]
    ].mean()
    for batch_id, row in by_batch.iterrows():
        summary["per_batch_abs_error_mean"][str(int(batch_id))] = {
            target: float(row[f"abs_error_{target}"]) for target in TARGET_LABELS
        }
    summary["feature_names"] = list(FEATURE_NAMES)
    summary["solicitation_feature_names"] = list(SOLICITATION_FEATURES)
    summary["all_solicitation_fields"] = list(SOLICITATION_FIELD_NAMES)
    summary["causal_claim"] = False
    return summary


def render_mission2_markdown(report: Mapping[str, Any]) -> str:
    lines = [
        "# Mission 2 — Modèle d'erreur et analyse de sollicitation",
        "",
        f"- Statut d'exécution : `{report.get('execution_status')}`",
        "- Split : validation interne `internal_v001` (batches 1–28 uniquement).",
        "- Batches 29–34 exclus de l'ajustement et de l'évaluation ; batches 35–40 jamais accédés.",
        "- Les corrélations et importances sont descriptives, sans conclusion causale.",
        "",
        "## Table analytique",
        "",
        f"- Lignes : `{report.get('n_rows')}` ; clé composite `(batch_id, row)` validée sans doublon.",
        f"- Erreur max de cohérence HLC : `{report.get('hlc_consistency_max_abs_error')}`.",
        f"- Caractéristiques : `{', '.join(report.get('feature_names', []))}`.",
        "",
        "## Modèles d'erreur (séparation par batches)",
        "",
    ]
    models = report.get("error_models", {})
    lines.append(
        f"- Ajustement : batches {models.get('fit_batches')} ({models.get('n_fit_rows')} lignes) ; "
        f"évaluation : batches {models.get('eval_batches')} ({models.get('n_eval_rows')} lignes)."
    )
    lines += ["", "| Cible | Type | Modèle | MAE | RMSE | R² |", "|---|---|---|---:|---:|---:|"]
    for target, kinds in (models.get("models") or {}).items():
        for kind, model_results in kinds.items():
            for model_name, metrics in model_results.items():
                lines.append(
                    f"| {target} | {kind} | {model_name} | {metrics['mae']:.6g} | "
                    f"{metrics['rmse']:.6g} | {metrics['r2']:.6g} |"
                )
    lines += ["", "## Limites", ""]
    for limit in report.get("limits", []):
        lines.append(f"- {limit}")
    lines.append("")
    return "\n".join(lines)


__all__ = [
    "FEATURE_NAMES",
    "FORBIDDEN_BATCH_IDS",
    "JOIN_KEY",
    "SERIES_FEATURE_NAMES",
    "SOLICITATION_FEATURES",
    "Mission2Error",
    "add_error_columns",
    "assemble_analytic_table",
    "build_error_models",
    "descriptive_error_summary",
    "regression_metrics",
    "render_mission2_markdown",
    "series_row_features",
    "solicitation_row_features",
    "split_internal_batches",
    "validate_predictions_table",
]

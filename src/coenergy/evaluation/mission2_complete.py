"""Mission 2 complète — analyses descriptives A–J et audit de provenance.

Ce module complète ``coenergy.evaluation.mission2`` sans réentraîner de modèle.
Il consomme uniquement la table analytique interne ``140000 × 44`` (batches
1–28, validation ``internal_v001``) et les métadonnées de provenance associées
au run M3 GRU ``6a1a98273fd647479506680ffdc408e9``.

Conventions et unités
---------------------
- Cibles : ``HLC``, ``HLC_mit``, ``HLC_ext`` en W/K ; ``tau_b``, ``tau_n``,
  ``tau_inf`` en h.
- Résidu signé : ``residual = pred - true`` ; erreur absolue :
  ``abs_error = |residual|``.
- Les batches 29–34 ne sont jamais utilisés et les batches 35–40 ne sont
  jamais lus, listés ni acceptés.
- Toutes les associations (Pearson, Spearman, corrélation par rangs, ratios de
  variance, prédictibilité linéaire de caractéristiques) sont descriptives et
  ne constituent pas des preuves causales ni d'identifiabilité physique.

Analyses produites
------------------
A. Corrélations Pearson/Spearman (n, IC95 %, p, correction BH).
B. Relations non linéaires (eta² sur 10 bins, gain quadratique, information
   mutuelle discrétisée en bits).
C. Matrices 6×6 de corrélations des résidus et des erreurs absolues, plus
   décomposition de variance de ``HLC``.
D. Compromis inter-cibles (discordance par ligne, conflits par batch,
   annulation de composantes ``HLC``).
E. Quintiles de ``T_int_mean`` (et ``U_mean`` en contexte).
F. Familles physiques ``HLC`` / ``Hb`` / ``CDT``.
G. Fronts de Pareto multiobjectifs (batches et cellules de quintiles).
H. Robustesse par batch (dispersion, CV, pentes temporelles internes).
I. Identifiabilité physique descriptive (sous-dispersion, pente OLS,
   prédictibilité linéaire des cibles, colinéarité des caractéristiques).
J. Recommandations séparant constats soutenus et hypothèses non démontrées.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from coenergy.data.internal_splits import (
    manifest_hash,
    row_selection_from_manifest,
    validate_internal_split,
)
from coenergy.data.schema import TARGET_LABELS, TARGET_UNITS
from coenergy.evaluation.mission2 import FEATURE_NAMES, Mission2Error

TARGETS = list(TARGET_LABELS)
FAMILIES: dict[str, list[str]] = {
    "HLC": ["HLC"],
    "Hb": ["HLC_mit", "HLC_ext"],
    "CDT": ["tau_b", "tau_n", "tau_inf"],
}
QUINTILE_LABELS = ("Q1", "Q2", "Q3", "Q4", "Q5")

#: Empreintes attendues du run M3 GRU réel (provenance p23 v6 / p15 v4).
EXPECTED_PROVENANCE: dict[str, str] = {
    "run_id": "6a1a98273fd647479506680ffdc408e9",
    "model_id": "M3",
    "model_name": "M3_GRU",
    "predictions_sha256": "276ddfd95d49fb2402bef3ce6cf7e4174dbdca8c2d33c52ecb799d0a95450564",
    "checkpoint_sha256": "c59f0cead5b6d981ff5ebe5e3659f9ae5424230a8acfedc2f60d7c41d65d47e8",
    "analytic_table_sha256": "82ee3bffd49c9e5256f7b9d3d4d1d4ff49c276f2ede657e36f384dac9b9a7926",
    "analytic_table_rows": "140000",
    "analytic_table_columns": "44",
    "split_manifest_file_sha256": "f25df013927bc9c9c5ec0b36ffa5da87a68cef980b8a4d00ae9a2e45af7a88b6",
    "split_manifest_hash": "c3f6d56e56a6097e111efbd448ff3dbf609b809164ed37fc122db706a7d72db5",
    "normalization_hash": "db16ab5c5777e1dc02c403a8a17aa44854d0461c663f9217329c125e8306dd28",
    "dataset_fingerprint": "577b8fa13e9610a11b148447fb1e9eb4f85746ba21dde7daaea374ff0941c917",
    "git_commit": "5c13eaaa83340767e27a3540ea0ca04d2742a0e4",
}


def sha256_file(path: str | Path) -> str:
    """SHA-256 hexadécimal d'un fichier lu par blocs de 1 MiB."""

    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _as_float_array(values: Any) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if not np.isfinite(array).all():
        raise Mission2Error("Valeurs non finies rencontrées dans une analyse.")
    return array


def _pearson(x: np.ndarray, y: np.ndarray) -> float:
    x = _as_float_array(x)
    y = _as_float_array(y)
    x_centered = x - x.mean()
    y_centered = y - y.mean()
    denominator = np.sqrt(np.dot(x_centered, x_centered) * np.dot(y_centered, y_centered))
    if denominator == 0.0:
        return 0.0
    return float(np.clip(np.dot(x_centered, y_centered) / denominator, -1.0, 1.0))


def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    x = _as_float_array(x)
    y = _as_float_array(y)
    return _pearson(stats.rankdata(x, method="average"), stats.rankdata(y, method="average"))


def _correlation_p_value(r: float, n: int) -> float:
    if n < 3:
        return 1.0
    if abs(r) >= 1.0:
        return 0.0
    t_stat = abs(r) * np.sqrt((n - 2) / max(1e-300, 1.0 - r * r))
    return float(2.0 * stats.t.sf(t_stat, df=n - 2))


def _fisher_ci(r: float, n: int, *, z: float = 1.959963984540054) -> tuple[float, float]:
    """IC95 % asymptotique de Fisher (approx. sur corrélation de rangs incluse)."""

    if n <= 3:
        return (float("nan"), float("nan"))
    clipped = float(np.clip(r, -1.0 + 1e-12, 1.0 - 1e-12))
    transformed = np.arctanh(clipped)
    half_width = z / np.sqrt(n - 3)
    return (
        float(np.tanh(transformed - half_width)),
        float(np.tanh(transformed + half_width)),
    )


def benjamini_hochberg(p_values: Sequence[float] | np.ndarray) -> np.ndarray:
    """Correction BH (FDR) sur un vecteur de p-values ; NaN traités comme 1."""

    p = np.asarray(p_values, dtype=np.float64)
    cleaned = np.where(np.isfinite(p), p, 1.0)
    n = cleaned.size
    if n == 0:
        return cleaned
    order = np.argsort(cleaned, kind="mergesort")
    ranked = cleaned[order] * n / np.arange(1, n + 1, dtype=np.float64)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    q = np.empty(n, dtype=np.float64)
    q[order] = np.clip(ranked, 0.0, 1.0)
    return q


def _response_series(table: pd.DataFrame, response_type: str, target: str) -> np.ndarray:
    if response_type == "true_target":
        column = f"true_{target}"
    elif response_type == "abs_error":
        column = f"abs_error_{target}"
    elif response_type == "signed_residual":
        column = f"residual_{target}"
    else:
        raise Mission2Error(f"Type de réponse inconnu : {response_type!r}.")
    return _as_float_array(table[column])


def compute_correlations(table: pd.DataFrame) -> pd.DataFrame:
    """Analyse A — corrélations Pearson/Spearman avec n, IC95 %, p et BH.

    Les tests BH sont appliqués séparément pour chaque famille
    ``(méthode, type de réponse, cible)`` sur les 18 caractéristiques.
    """

    n = len(table)
    features = {
        name: _as_float_array(table[name]) for name in FEATURE_NAMES
    }
    feature_ranks = {
        name: stats.rankdata(values, method="average") for name, values in features.items()
    }
    records: list[dict[str, Any]] = []
    for response_type in ("true_target", "abs_error", "signed_residual"):
        for target in TARGETS:
            y = _response_series(table, response_type, target)
            y_rank = stats.rankdata(y, method="average")
            block: list[dict[str, Any]] = []
            for method in ("pearson", "spearman"):
                for feature in FEATURE_NAMES:
                    if method == "pearson":
                        r = _pearson(features[feature], y)
                    else:
                        r = _pearson(feature_ranks[feature], y_rank)
                    p_value = _correlation_p_value(r, n)
                    ci_low, ci_high = _fisher_ci(r, n)
                    block.append({
                        "method": method,
                        "response_type": response_type,
                        "target": target,
                        "unit": TARGET_UNITS[target],
                        "feature": feature,
                        "n": n,
                        "correlation": r,
                        "ci95_low": ci_low,
                        "ci95_high": ci_high,
                        "p_value": p_value,
                    })
            q_values = benjamini_hochberg([row["p_value"] for row in block])
            for row, q_value in zip(block, q_values, strict=True):
                row["p_bh"] = float(q_value)
                row["significant_bh_0_05"] = bool(q_value < 0.05)
            records.extend(block)
    result = pd.DataFrame(records)
    order = {
        value: index
        for index, value in enumerate(("true_target", "abs_error", "signed_residual"))
    }
    result["_response_order"] = result["response_type"].map(order)
    result["_feature_order"] = result["feature"].map(
        {name: index for index, name in enumerate(FEATURE_NAMES)}
    )
    result = result.sort_values(
        ["_response_order", "target", "method", "_feature_order"], kind="mergesort"
    ).drop(columns=["_response_order", "_feature_order"])
    return result.reset_index(drop=True)


def _quantile_bin_indices(values: np.ndarray, n_bins: int = 10) -> tuple[np.ndarray, int]:
    edges = np.unique(np.quantile(values, np.linspace(0.0, 1.0, n_bins + 1)))
    if edges.size <= 1:
        return np.zeros(values.size, dtype=np.int64), 1
    if edges.size <= 2:
        return np.zeros(values.size, dtype=np.int64), 1
    inner = edges[1:-1]
    indices = np.searchsorted(inner, values, side="right").astype(np.int64)
    return indices, edges.size - 1


def _eta_squared_binned(x: np.ndarray, y: np.ndarray, n_bins: int = 10) -> dict[str, float]:
    bin_idx, n_eff = _quantile_bin_indices(x, n_bins)
    y_mean = float(y.mean())
    ss_total = float(np.sum((y - y_mean) ** 2))
    if n_eff <= 1 or ss_total <= 0.0:
        return {
            "n_bins_x": int(n_eff),
            "eta2_bins10": 0.0,
            "f_eta": 0.0,
            "p_eta": 1.0,
        }
    ss_between = 0.0
    for index in range(n_eff):
        mask = bin_idx == index
        count = int(mask.sum())
        if count:
            group_mean = float(y[mask].mean())
            ss_between += count * (group_mean - y_mean) ** 2
    ss_within = max(0.0, ss_total - ss_between)
    eta2 = float(np.clip(ss_between / ss_total, 0.0, 1.0))
    df_between = n_eff - 1
    df_within = max(1, y.size - n_eff)
    if ss_within <= 0.0:
        f_stat = float("inf") if ss_between > 0.0 else 0.0
        p_value = 0.0 if ss_between > 0.0 else 1.0
    else:
        f_stat = float((ss_between / df_between) / (ss_within / df_within))
        p_value = float(stats.f.sf(f_stat, df_between, df_within))
    return {
        "n_bins_x": int(n_eff),
        "eta2_bins10": eta2,
        "f_eta": f_stat,
        "p_eta": p_value,
    }


def _quadratic_gain(x: np.ndarray, y: np.ndarray) -> dict[str, float]:
    x_std = float(x.std())
    if x_std == 0.0:
        return {"quadratic_gain_r2": 0.0, "p_quadratic": 1.0}
    z = (x - x.mean()) / x_std
    n = y.size
    ss_total = float(np.sum((y - y.mean()) ** 2))
    if ss_total <= 0.0:
        return {"quadratic_gain_r2": 0.0, "p_quadratic": 1.0}
    design_linear = np.column_stack([np.ones(n), z])
    design_quadratic = np.column_stack([np.ones(n), z, z * z])
    coef_linear, *_ = np.linalg.lstsq(design_linear, y, rcond=None)
    coef_quadratic, *_ = np.linalg.lstsq(design_quadratic, y, rcond=None)
    sse_linear = float(np.sum((y - design_linear @ coef_linear) ** 2))
    sse_quadratic = float(np.sum((y - design_quadratic @ coef_quadratic) ** 2))
    gain = float(max(0.0, (sse_linear - sse_quadratic) / ss_total))
    if sse_quadratic <= 0.0:
        p_value = 0.0 if gain > 0.0 else 1.0
    else:
        f_stat = ((sse_linear - sse_quadratic) / 1.0) / (sse_quadratic / max(1, n - 3))
        p_value = float(stats.f.sf(max(0.0, f_stat), 1, max(1, n - 3)))
    return {"quadratic_gain_r2": gain, "p_quadratic": p_value}


def _binned_mutual_information_bits(x: np.ndarray, y: np.ndarray, n_bins: int = 10) -> dict[str, float]:
    x_bin, kx = _quantile_bin_indices(x, n_bins)
    y_bin, ky = _quantile_bin_indices(y, n_bins)
    counts = np.bincount(
        x_bin * ky + y_bin, minlength=kx * ky
    ).reshape(kx, ky).astype(np.float64)
    total = counts.sum()
    if total <= 0.0:
        return {"mi_bits": 0.0, "n_bins_y": int(ky)}
    pxy = counts / total
    px = pxy.sum(axis=1, keepdims=True)
    py = pxy.sum(axis=0, keepdims=True)
    nonzero = pxy > 0.0
    mi = float(np.sum(pxy[nonzero] * np.log2(pxy[nonzero] / (px @ py)[nonzero])))
    return {"mi_bits": mi, "n_bins_y": int(ky)}


def compute_nonlinear(table: pd.DataFrame) -> pd.DataFrame:
    """Analyse B — relations non linéaires erreurs ↔ caractéristiques.

    Trois mesures descriptives : eta² de groupes (10 quantiles de la
    caractéristique), gain de R² d'un terme quadratique et information mutuelle
    discrétisée (10×10 bins, en bits, biais d'estimation non corrigé).
    """

    n = len(table)
    records: list[dict[str, Any]] = []
    for response_type in ("abs_error", "signed_residual"):
        for target in TARGETS:
            y = _response_series(table, response_type, target)
            block: list[dict[str, Any]] = []
            for feature in FEATURE_NAMES:
                x = _as_float_array(table[feature])
                eta = _eta_squared_binned(x, y, 10)
                quad = _quadratic_gain(x, y)
                mi = _binned_mutual_information_bits(x, y, 10)
                block.append({
                    "response_type": response_type,
                    "target": target,
                    "feature": feature,
                    "n": n,
                    "spearman_rho": _spearman(x, y),
                    **eta,
                    **quad,
                    "mi_bits": mi["mi_bits"],
                    "n_bins_y": int(mi["n_bins_y"]),
                })
            eta_q = benjamini_hochberg([row["p_eta"] for row in block])
            quad_q = benjamini_hochberg([row["p_quadratic"] for row in block])
            for row, q_eta, q_quad in zip(block, eta_q, quad_q, strict=True):
                row["p_eta_bh"] = float(q_eta)
                row["p_quadratic_bh"] = float(q_quad)
            records.extend(block)
    result = pd.DataFrame(records)
    result["_response_order"] = result["response_type"].map(
        {"abs_error": 1, "signed_residual": 0}
    )
    result["_feature_order"] = result["feature"].map(
        {name: index for index, name in enumerate(FEATURE_NAMES)}
    )
    result = result.sort_values(
        ["_response_order", "target", "_feature_order"], kind="mergesort"
    ).drop(columns=["_response_order", "_feature_order"])
    return result.reset_index(drop=True)


def compute_error_matrices(table: pd.DataFrame) -> dict[str, Any]:
    """Analyse C — matrices 6×6 (résidus, erreurs absolues) et variance HLC."""

    n = len(table)
    long_records: list[dict[str, Any]] = []
    matrices: dict[str, pd.DataFrame] = {}
    for error_type, column_template in (
        ("signed_residual", "residual_{target}"),
        ("abs_error", "abs_error_{target}"),
    ):
        values = {
            target: _as_float_array(table[column_template.format(target=target)])
            for target in TARGETS
        }
        ranks = {
            target: stats.rankdata(values[target], method="average") for target in TARGETS
        }
        for method in ("pearson", "spearman"):
            matrix = pd.DataFrame(index=TARGETS, columns=TARGETS, dtype=np.float64)
            block_rows: list[dict[str, Any]] = []
            for i, target_a in enumerate(TARGETS):
                for j, target_b in enumerate(TARGETS):
                    if method == "pearson":
                        r = _pearson(values[target_a], values[target_b])
                    else:
                        r = _pearson(ranks[target_a], ranks[target_b])
                    matrix.loc[target_a, target_b] = r
                    if j >= i:
                        p_value = _correlation_p_value(r, n)
                        block_rows.append({
                            "error_type": error_type,
                            "method": method,
                            "target_a": target_a,
                            "target_b": target_b,
                            "n": n,
                            "correlation": r,
                            "ci95_low": _fisher_ci(r, n)[0],
                            "ci95_high": _fisher_ci(r, n)[1],
                            "p_value": p_value,
                            "is_diagonal": bool(i == j),
                        })
            off_diag = [row for row in block_rows if not row["is_diagonal"]]
            q_values = benjamini_hochberg([row["p_value"] for row in off_diag])
            q_iter = iter(q_values)
            for row in block_rows:
                row["p_bh"] = 0.0 if row["is_diagonal"] else float(next(q_iter))
                row["significant_bh_0_05"] = bool(row["p_bh"] < 0.05)
            long_records.extend(block_rows)
            matrices[f"{error_type}_{method}"] = matrix

    true_matrix = pd.DataFrame(index=TARGETS, columns=TARGETS, dtype=np.float64)
    for target_a in TARGETS:
        for target_b in TARGETS:
            true_matrix.loc[target_a, target_b] = _pearson(
                _as_float_array(table[f"true_{target_a}"]),
                _as_float_array(table[f"true_{target_b}"]),
            )

    residual_hlc = _as_float_array(table["residual_HLC"])
    residual_mit = _as_float_array(table["residual_HLC_mit"])
    residual_ext = _as_float_array(table["residual_HLC_ext"])
    var_hlc = float(np.var(residual_hlc, ddof=0))
    var_mit = float(np.var(residual_mit, ddof=0))
    var_ext = float(np.var(residual_ext, ddof=0))
    cov_mit_ext = float(
        np.mean((residual_mit - residual_mit.mean()) * (residual_ext - residual_ext.mean()))
    )
    two_cov = 2.0 * cov_mit_ext
    decomposition = {
        "n": n,
        "identity_residual_max_abs": float(
            np.max(np.abs(residual_hlc - (residual_mit + residual_ext)))
        ),
        "identity_true_HLC_max_abs": float(
            np.max(
                np.abs(
                    _as_float_array(table["true_HLC"])
                    - _as_float_array(table["true_HLC_mit"])
                    - _as_float_array(table["true_HLC_ext"])
                )
            )
        ),
        "identity_pred_HLC_max_abs": float(
            np.max(
                np.abs(
                    _as_float_array(table["pred_HLC"])
                    - _as_float_array(table["pred_HLC_mit"])
                    - _as_float_array(table["pred_HLC_ext"])
                )
            )
        ),
        "var_residual_HLC": var_hlc,
        "var_residual_HLC_mit": var_mit,
        "var_residual_HLC_ext": var_ext,
        "cov_residual_HLC_mit_HLC_ext": cov_mit_ext,
        "two_cov": two_cov,
        "share_var_HLC_mit": var_mit / var_hlc if var_hlc else float("nan"),
        "share_var_HLC_ext": var_ext / var_hlc if var_hlc else float("nan"),
        "share_var_2cov": two_cov / var_hlc if var_hlc else float("nan"),
        "corr_residual_HLC_mit_HLC_ext": _pearson(residual_mit, residual_ext),
    }
    return {
        "long": pd.DataFrame(long_records),
        "matrices": matrices,
        "true_target_pearson": true_matrix,
        "hlc_decomposition": decomposition,
    }


def compute_intertarget_tradeoffs(table: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Analyse D — compromis inter-cibles par ligne et par batch."""

    n = len(table)
    abs_errors = {
        target: _as_float_array(table[f"abs_error_{target}"]) for target in TARGETS
    }
    residuals = {
        target: _as_float_array(table[f"residual_{target}"]) for target in TARGETS
    }
    global_mae = {target: float(abs_errors[target].mean()) for target in TARGETS}
    normalized = {
        target: abs_errors[target] / global_mae[target] for target in TARGETS
    }
    batch_mae = {
        target: table.groupby("batch_id", observed=True)[f"abs_error_{target}"].mean()
        for target in TARGETS
    }
    batch_rel = {
        target: (batch_mae[target] / global_mae[target]).sort_index()
        for target in TARGETS
    }
    batch_ids = sorted(int(v) for v in table["batch_id"].unique())
    records: list[dict[str, Any]] = []
    for i, target_a in enumerate(TARGETS):
        for target_b in TARGETS[i + 1:]:
            rel_a, rel_b = normalized[target_a], normalized[target_b]
            q25_a, q75_a = np.quantile(rel_a, [0.25, 0.75])
            q25_b, q75_b = np.quantile(rel_b, [0.25, 0.75])
            discordant = (
                ((rel_a <= q25_a) & (rel_b >= q75_b))
                | ((rel_a >= q75_a) & (rel_b <= q25_b))
            )
            co_high = (rel_a >= q75_a) & (rel_b >= q75_b)
            rel_batch_a = batch_rel[target_a].reindex(batch_ids).to_numpy(dtype=np.float64)
            rel_batch_b = batch_rel[target_b].reindex(batch_ids).to_numpy(dtype=np.float64)
            conflicting = (rel_batch_a > 1.0) != (rel_batch_b > 1.0)
            records.append({
                "target_a": target_a,
                "target_b": target_b,
                "n_rows": n,
                "global_mae_a": global_mae[target_a],
                "global_mae_b": global_mae[target_b],
                "row_spearman_abs_error": _spearman(rel_a, rel_b),
                "row_pearson_abs_error": _pearson(rel_a, rel_b),
                "discordant_q1_q5_fraction": float(discordant.mean()),
                "co_high_q5_fraction": float(co_high.mean()),
                "residual_pearson": _pearson(residuals[target_a], residuals[target_b]),
                "n_batches": len(batch_ids),
                "batch_pearson_rel_mae": _pearson(rel_batch_a, rel_batch_b),
                "batch_spearman_rel_mae": _spearman(rel_batch_a, rel_batch_b),
                "conflicting_batches_count": int(conflicting.sum()),
                "conflicting_batches_fraction": float(conflicting.mean()),
            })

    r_hlc = residuals["HLC"]
    r_mit = residuals["HLC_mit"]
    r_ext = residuals["HLC_ext"]
    opposite = (r_mit * r_ext) < 0.0
    text = {
        "n_rows": n,
        "hlc_component_opposite_sign_fraction": float(opposite.mean()),
        "hlc_abs_error_below_max_component_fraction": float(
            (np.abs(r_hlc) < np.maximum(np.abs(r_mit), np.abs(r_ext))).mean()
        ),
        "hlc_abs_error_below_sum_component_fraction": float(
            (np.abs(r_hlc) < (np.abs(r_mit) + np.abs(r_ext))).mean()
        ),
        "corr_residual_HLC_mit_HLC_ext": _pearson(r_mit, r_ext),
        "note": (
            "Les fractions d'annulation décrivent l'arithmétique HLC=HLC_mit+HLC_ext "
            "et non une compensation causale entre composantes."
        ),
    }
    return pd.DataFrame(records), text


def compute_quintiles(table: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Analyse E — erreurs par quintiles de ``T_int_mean`` (et ``U_mean``)."""

    rows: list[dict[str, Any]] = []
    contrasts: list[dict[str, Any]] = []
    metadata: dict[str, Any] = {"n_rows": len(table), "features": {}}
    for feature in ("T_int_mean", "U_mean"):
        values = pd.Series(_as_float_array(table[feature]), name=feature)
        labels = pd.qcut(values, q=5, labels=list(QUINTILE_LABELS), duplicates="raise")
        metadata["features"][feature] = {
            "n_rows": len(table),
            "edges": [
                float(np.quantile(values.to_numpy(), q))
                for q in np.linspace(0.0, 1.0, 6)
            ],
            "counts": {
                label: int((labels.astype(str) == label).sum())
                for label in QUINTILE_LABELS
            },
            "range_by_quintile": {
                label: {
                    "min": float(values[labels.astype(str) == label].min()),
                    "max": float(values[labels.astype(str) == label].max()),
                }
                for label in QUINTILE_LABELS
            },
        }
        for target in TARGETS:
            abs_error = _as_float_array(table[f"abs_error_{target}"])
            residual = _as_float_array(table[f"residual_{target}"])
            true = _as_float_array(table[f"true_{target}"])
            block_rows: list[dict[str, Any]] = []
            for label in QUINTILE_LABELS:
                mask = labels.astype(str).to_numpy() == label
                subset_abs = abs_error[mask]
                subset_res = residual[mask]
                subset_feat = values.to_numpy()[mask]
                count = int(mask.sum())
                mean_abs = float(subset_abs.mean())
                std_abs = float(subset_abs.std(ddof=1)) if count > 1 else 0.0
                half_width = (
                    1.959963984540054 * std_abs / np.sqrt(count) if count > 1 else 0.0
                )
                row = {
                    "feature": feature,
                    "unit_target": TARGET_UNITS[target],
                    "target": target,
                    "quintile": label,
                    "n": count,
                    "feature_min": float(subset_feat.min()),
                    "feature_max": float(subset_feat.max()),
                    "feature_mean": float(subset_feat.mean()),
                    "mae": mean_abs,
                    "median_abs_error": float(np.median(subset_abs)),
                    "rmse": float(np.sqrt(np.mean(subset_res**2))),
                    "bias": float(subset_res.mean()),
                    "p90_abs_error": float(np.quantile(subset_abs, 0.90)),
                    "mae_ci95_low_normal": mean_abs - half_width,
                    "mae_ci95_high_normal": mean_abs + half_width,
                    "nmb": float(-100.0 * subset_res.mean() / true.mean())
                    if abs(true.mean()) > 0
                    else float("nan"),
                }
                block_rows.append(row)
                rows.append(row)
            q1 = next(row for row in block_rows if row["quintile"] == "Q1")
            q5 = next(row for row in block_rows if row["quintile"] == "Q5")
            mask_q1 = labels.astype(str).to_numpy() == "Q1"
            mask_q5 = labels.astype(str).to_numpy() == "Q5"
            var_q1 = float(abs_error[mask_q1].var(ddof=1))
            var_q5 = float(abs_error[mask_q5].var(ddof=1))
            n_q1, n_q5 = int(mask_q1.sum()), int(mask_q5.sum())
            diff = q5["mae"] - q1["mae"]
            se = float(np.sqrt(var_q5 / n_q5 + var_q1 / n_q1))
            if se > 0:
                t_stat = diff / se
                df_welch = (var_q5 / n_q5 + var_q1 / n_q1) ** 2 / (
                    (var_q5 / n_q5) ** 2 / max(1, n_q5 - 1)
                    + (var_q1 / n_q1) ** 2 / max(1, n_q1 - 1)
                )
                p_value = float(2.0 * stats.t.sf(abs(t_stat), df=df_welch))
                critical = float(stats.t.ppf(0.975, df=df_welch))
            else:
                t_stat, p_value, critical = 0.0, 1.0, 1.959963984540054
                df_welch = float(n_q1 + n_q5 - 2)
            contrasts.append({
                "feature": feature,
                "target": target,
                "contrast": "Q5_minus_Q1",
                "mae_q1": q1["mae"],
                "mae_q5": q5["mae"],
                "diff_mae": diff,
                "se_diff": se,
                "ci95_low": diff - critical * se,
                "ci95_high": diff + critical * se,
                "t_stat": t_stat,
                "df_welch": df_welch,
                "p_value": p_value,
            })
    contrast_frame = pd.DataFrame(contrasts)
    contrast_frame["p_bh"] = np.nan
    for feature, indices in contrast_frame.groupby("feature", sort=False).groups.items():
        q_values = benjamini_hochberg(
            contrast_frame.loc[indices, "p_value"].to_numpy(dtype=np.float64)
        )
        contrast_frame.loc[indices, "p_bh"] = q_values
    return pd.DataFrame(rows), contrast_frame, metadata


def compute_families(table: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Analyse F — synthèse par familles physiques HLC, Hb et CDT."""

    per_target_rows: list[dict[str, Any]] = []
    family_to_targets = {target: [] for target in TARGETS}
    for family, targets in FAMILIES.items():
        for target in targets:
            family_to_targets[target].append(family)
    total_abs_error = float(
        sum(_as_float_array(table[f"abs_error_{target}"]).sum() for target in TARGETS)
    )
    total_sq_error = float(
        sum((_as_float_array(table[f"residual_{target}"]) ** 2).sum() for target in TARGETS)
    )
    for target in TARGETS:
        family = next(f for f in FAMILIES if target in FAMILIES[f])
        true = _as_float_array(table[f"true_{target}"])
        predicted = _as_float_array(table[f"pred_{target}"])
        residual = _as_float_array(table[f"residual_{target}"])
        abs_error = _as_float_array(table[f"abs_error_{target}"])
        sum_sq_true = float(np.sum((true - true.mean()) ** 2))
        r2 = float(1.0 - np.sum(residual**2) / sum_sq_true) if sum_sq_true > 0 else 0.0
        per_target_rows.append({
            "family": family,
            "target": target,
            "unit": TARGET_UNITS[target],
            "n": len(table),
            "mae": float(abs_error.mean()),
            "rmse": float(np.sqrt(np.mean(residual**2))),
            "bias": float(residual.mean()),
            "r2": r2,
            "nmb": float(-100.0 * residual.mean() / true.mean())
            if abs(true.mean()) > 0
            else float("nan"),
            "pct_positive_pred": float(np.mean(predicted > 0.0) * 100.0),
            "sum_abs_error": float(abs_error.sum()),
            "sum_sq_error": float(np.sum(residual**2)),
            "share_abs_error_total": float(abs_error.sum() / total_abs_error),
            "share_sq_error_total": float(np.sum(residual**2) / total_sq_error),
        })
    per_target = pd.DataFrame(per_target_rows)
    summary_rows: list[dict[str, Any]] = []
    for family, targets in FAMILIES.items():
        subset = per_target.loc[per_target["family"] == family]
        summary_rows.append({
            "family": family,
            "targets": ",".join(targets),
            "n_targets": len(targets),
            "mean_mae_across_targets": float(subset["mae"].mean()),
            "mean_rmse_across_targets": float(subset["rmse"].mean()),
            "min_mae_target": str(subset.loc[subset["mae"].idxmin(), "target"]),
            "max_mae_target": str(subset.loc[subset["mae"].idxmax(), "target"]),
            "mean_r2_across_targets": float(subset["r2"].mean()),
            "share_abs_error_total": float(subset["share_abs_error_total"].sum()),
            "share_sq_error_total": float(subset["share_sq_error_total"].sum()),
            "unit_note": "MAE/RMSE moyens inter-cibles ; unités hétérogènes (W/K et h).",
        })
    summary = pd.DataFrame(summary_rows)
    physical = {
        "pct_positive_pred": {
            target: float(
                np.mean(_as_float_array(table[f"pred_{target}"]) > 0.0) * 100.0
            )
            for target in TARGETS
        },
        "true_HLC_identity_max_abs": float(
            np.max(
                np.abs(
                    _as_float_array(table["true_HLC"])
                    - _as_float_array(table["true_HLC_mit"])
                    - _as_float_array(table["true_HLC_ext"])
                )
            )
        ),
        "pred_HLC_identity_max_abs": float(
            np.max(
                np.abs(
                    _as_float_array(table["pred_HLC"])
                    - _as_float_array(table["pred_HLC_mit"])
                    - _as_float_array(table["pred_HLC_ext"])
                )
            )
        ),
        "note": (
            "HLC est reconstruite exactement comme HLC_mit + HLC_ext ; "
            "les parts d'erreur HLC et Hb ne sont donc pas des budgets indépendants."
        ),
    }
    return per_target, summary, physical


def _pareto_dominance(objectives: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = objectives.shape[0]
    n_dominators = np.zeros(n, dtype=np.int64)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if np.all(objectives[j] <= objectives[i] + 1e-12) and np.any(
                objectives[j] < objectives[i] - 1e-12
            ):
                n_dominators[i] += 1
    return n_dominators, n_dominators == 0


def compute_pareto(table: pd.DataFrame) -> dict[str, Any]:
    """Analyse G — fronts de Pareto multiobjectifs sur batches et cellules."""

    global_mae = {
        target: float(_as_float_array(table[f"abs_error_{target}"]).mean())
        for target in TARGETS
    }
    batch_rows: list[dict[str, Any]] = []
    for batch_id, group in table.groupby("batch_id", observed=True, sort=True):
        row: dict[str, Any] = {"batch_id": int(batch_id), "n": len(group)}
        for target in TARGETS:
            mae = float(group[f"abs_error_{target}"].mean())
            row[f"mae_{target}"] = mae
            row[f"norm_mae_{target}"] = mae / global_mae[target]
        batch_rows.append(row)
    batches = pd.DataFrame(batch_rows).sort_values("batch_id").reset_index(drop=True)
    objective_cols = [f"norm_mae_{target}" for target in TARGETS]
    objectives = batches[objective_cols].to_numpy(dtype=np.float64)
    n_dom, front = _pareto_dominance(objectives)
    batches["n_dominators"] = n_dom
    batches["pareto_front"] = front
    batches["compromise_mean_norm_mae"] = objectives.mean(axis=1)
    batches["worst_norm_mae"] = objectives.max(axis=1)

    t_labels = pd.qcut(
        _as_float_array(table["T_int_mean"]), q=5, labels=list(QUINTILE_LABELS), duplicates="raise"
    ).astype(str)
    u_labels = pd.qcut(
        _as_float_array(table["U_mean"]), q=5, labels=list(QUINTILE_LABELS), duplicates="raise"
    ).astype(str)
    work = table.copy()
    work["_tq"] = t_labels.to_numpy()
    work["_uq"] = u_labels.to_numpy()
    cell_rows: list[dict[str, Any]] = []
    for tq in QUINTILE_LABELS:
        for uq in QUINTILE_LABELS:
            mask = (work["_tq"] == tq) & (work["_uq"] == uq)
            subset = work.loc[mask]
            row = {
                "cell_id": f"{tq}_{uq}",
                "T_int_quintile": tq,
                "U_quintile": uq,
                "n": int(mask.sum()),
            }
            for target in TARGETS:
                mae = float(subset[f"abs_error_{target}"].mean())
                row[f"mae_{target}"] = mae
                row[f"norm_mae_{target}"] = mae / global_mae[target]
            cell_rows.append(row)
    cells = pd.DataFrame(cell_rows)
    cell_objectives = cells[objective_cols].to_numpy(dtype=np.float64)
    n_dom_cells, front_cells = _pareto_dominance(cell_objectives)
    cells["n_dominators"] = n_dom_cells
    cells["pareto_front"] = front_cells
    cells["compromise_mean_norm_mae"] = cell_objectives.mean(axis=1)
    cells["worst_norm_mae"] = cell_objectives.max(axis=1)

    def _summary(frame: pd.DataFrame, id_column: str) -> dict[str, Any]:
        front_frame = frame.loc[frame["pareto_front"]]
        best_compromise = frame.loc[frame["compromise_mean_norm_mae"].idxmin()]
        best_worst = frame.loc[frame["worst_norm_mae"].idxmin()]
        return {
            "n_candidates": len(frame),
            "n_front": int(frame["pareto_front"].sum()),
            "front_ids": [str(v) for v in front_frame[id_column].tolist()],
            "best_compromise_id": str(best_compromise[id_column]),
            "best_compromise_mean_norm_mae": float(
                best_compromise["compromise_mean_norm_mae"]
            ),
            "best_worst_id": str(best_worst[id_column]),
            "best_worst_norm_mae": float(best_worst["worst_norm_mae"]),
            "objective_definition": (
                "minimisation simultanée des MAE normalisées par cible "
                "(MAE_cellule / MAE_globale) ; aucun score global unique n'est utilisé "
                "pour sélectionner un modèle."
            ),
        }

    return {
        "batches": batches,
        "cells": cells,
        "summary": {
            "global_mae": global_mae,
            "batches": _summary(batches, "batch_id"),
            "cells": _summary(cells, "cell_id"),
            "note": (
                "Pareto descriptif utilisé pour cartographier des compromis internes ; "
                "ne constitue pas une sélection de modèle ni une généralisation au test."
            ),
        },
    }


def compute_batch_robustness(table: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Analyse H — métriques par batch et synthèse de robustesse interne."""

    global_mae = {
        target: float(_as_float_array(table[f"abs_error_{target}"]).mean())
        for target in TARGETS
    }
    rows: list[dict[str, Any]] = []
    for batch_id, group in table.groupby("batch_id", observed=True, sort=True):
        for target in TARGETS:
            abs_error = _as_float_array(group[f"abs_error_{target}"])
            residual = _as_float_array(group[f"residual_{target}"])
            true = _as_float_array(group[f"true_{target}"])
            mae = float(abs_error.mean())
            rows.append({
                "batch_id": int(batch_id),
                "target": target,
                "unit": TARGET_UNITS[target],
                "n": len(group),
                "mae": mae,
                "rmse": float(np.sqrt(np.mean(residual**2))),
                "bias": float(residual.mean()),
                "nmb": float(-100.0 * residual.mean() / true.mean())
                if abs(true.mean()) > 0
                else float("nan"),
                "p90_abs_error": float(np.quantile(abs_error, 0.90)),
                "max_abs_error": float(abs_error.max()),
                "rel_mae_to_global": mae / global_mae[target],
            })
    per_batch = pd.DataFrame(rows)
    summary_rows: list[dict[str, Any]] = []
    for target in TARGETS:
        subset = per_batch.loc[per_batch["target"] == target].sort_values("batch_id")
        mae_values = subset["mae"].to_numpy(dtype=np.float64)
        batch_values = subset["batch_id"].to_numpy(dtype=np.float64)
        mean_mae = float(mae_values.mean())
        std_mae = float(mae_values.std(ddof=1))
        rho = _spearman(batch_values, mae_values)
        p_rho = _correlation_p_value(rho, len(mae_values))
        front_subset = subset.loc[subset["batch_id"] <= 22]
        back_subset = subset.loc[subset["batch_id"] >= 23]
        min_row = subset.loc[subset["mae"].idxmin()]
        max_row = subset.loc[subset["mae"].idxmax()]
        summary_rows.append({
            "target": target,
            "n_batches": len(subset),
            "mean_batch_mae": mean_mae,
            "std_batch_mae": std_mae,
            "cv_batch_mae": std_mae / mean_mae if mean_mae else float("nan"),
            "min_batch_mae": float(min_row["mae"]),
            "min_batch_id": int(min_row["batch_id"]),
            "max_batch_mae": float(max_row["mae"]),
            "max_batch_id": int(max_row["batch_id"]),
            "max_min_ratio": float(max_row["mae"] / min_row["mae"])
            if float(min_row["mae"]) > 0
            else float("nan"),
            "fit_1_22_mean_mae": float(front_subset["mae"].mean()),
            "eval_23_28_mean_mae": float(back_subset["mae"].mean()),
            "eval_minus_fit_mae": float(back_subset["mae"].mean() - front_subset["mae"].mean()),
            "spearman_batch_id_mae": rho,
            "p_spearman_batch_id_mae": p_rho,
            "global_row_mae": global_mae[target],
        })
    summary = pd.DataFrame(summary_rows)
    summary["p_spearman_bh"] = benjamini_hochberg(
        summary["p_spearman_batch_id_mae"].to_numpy(dtype=np.float64)
    )
    return per_batch, summary


def compute_identifiability(
    table: pd.DataFrame,
    *,
    fit_batch_max: int = 22,
    eval_batch_min: int = 23,
    alpha: float = 1.0,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Analyse I — identifiabilité physique descriptive (sans conclusion causale).

    Calcule la sous-dispersion des prédictions, la régression OLS prédit~réel,
    la prédictibilité linéaire évaluée sur des batches disjoints (fit ≤ 22,
    évaluation ≥ 23) et la colinéarité des caractéristiques.
    """

    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler

    if not 1 <= fit_batch_max < eval_batch_min <= 28:
        raise Mission2Error("Bornes de séparation batches invalides pour l'analyse I.")
    fit = table.loc[table["batch_id"] <= fit_batch_max].reset_index(drop=True)
    evaluation = table.loc[table["batch_id"] >= eval_batch_min].reset_index(drop=True)
    if fit.empty or evaluation.empty:
        raise Mission2Error("Séparation vide dans l'analyse I.")
    fit_x = fit[list(FEATURE_NAMES)].to_numpy(dtype=np.float64)
    eval_x = evaluation[list(FEATURE_NAMES)].to_numpy(dtype=np.float64)
    scaler = StandardScaler()
    fit_scaled = scaler.fit_transform(fit_x)
    eval_scaled = scaler.transform(eval_x)

    feature_matrix = table[list(FEATURE_NAMES)].to_numpy(dtype=np.float64)
    standardized_features = (feature_matrix - feature_matrix.mean(axis=0)) / np.where(
        feature_matrix.std(axis=0) > 0, feature_matrix.std(axis=0), 1.0
    )
    singular_values = np.linalg.svd(standardized_features, compute_uv=False)
    rank = int(np.sum(singular_values > max(1e-12, singular_values[0] * 1e-10)))
    condition_number = (
        float(singular_values[0] / singular_values[-1]) if singular_values[-1] > 0 else float("inf")
    )
    corr_features = pd.DataFrame(
        feature_matrix, columns=list(FEATURE_NAMES)
    ).corr()
    pairs: list[dict[str, Any]] = []
    for i, name_a in enumerate(FEATURE_NAMES):
        for name_b in FEATURE_NAMES[i + 1:]:
            pairs.append({
                "feature_a": name_a,
                "feature_b": name_b,
                "pearson": float(corr_features.loc[name_a, name_b]),
            })
    pairs_sorted = sorted(pairs, key=lambda row: abs(row["pearson"]), reverse=True)
    duplicate_pairs = [
        row for row in pairs_sorted if abs(row["pearson"]) >= 0.999999
    ]
    exact_pairs = []
    for i, name_a in enumerate(FEATURE_NAMES):
        for name_b in FEATURE_NAMES[i + 1:]:
            if np.allclose(
                table[name_a].to_numpy(dtype=np.float64),
                table[name_b].to_numpy(dtype=np.float64),
                rtol=0.0,
                atol=1e-12,
            ):
                exact_pairs.append({"feature_a": name_a, "feature_b": name_b})

    rows: list[dict[str, Any]] = []
    for target in TARGETS:
        true = _as_float_array(table[f"true_{target}"])
        predicted = _as_float_array(table[f"pred_{target}"])
        residual = _as_float_array(table[f"residual_{target}"])
        true_centered = true - true.mean()
        pred_centered = predicted - predicted.mean()
        ols_slope = float(
            np.dot(true_centered, pred_centered)
            / np.dot(true_centered, true_centered)
        ) if np.dot(true_centered, true_centered) > 0 else float("nan")
        ols_intercept = float(predicted.mean() - ols_slope * true.mean())
        r2_pred = float(
            1.0 - np.sum((predicted - true) ** 2)
            / np.sum((true - true.mean()) ** 2)
        ) if np.sum((true - true.mean()) ** 2) > 0 else 0.0

        fit_y = fit[f"true_{target}"].to_numpy(dtype=np.float64)
        eval_y = evaluation[f"true_{target}"].to_numpy(dtype=np.float64)
        model = Ridge(alpha=alpha, random_state=42)
        model.fit(fit_scaled, fit_y)
        ridge_pred = model.predict(eval_scaled)
        sse = float(np.sum((eval_y - ridge_pred) ** 2))
        sst = float(np.sum((eval_y - eval_y.mean()) ** 2))
        ridge_r2 = float(1.0 - sse / sst) if sst > 0 else 0.0
        ridge_mae = float(np.mean(np.abs(eval_y - ridge_pred)))
        rows.append({
            "target": target,
            "unit": TARGET_UNITS[target],
            "n": len(table),
            "true_mean": float(true.mean()),
            "true_std": float(true.std(ddof=0)),
            "pred_mean": float(predicted.mean()),
            "pred_std": float(predicted.std(ddof=0)),
            "pred_std_ratio": float(predicted.std(ddof=0) / true.std(ddof=0))
            if true.std(ddof=0) > 0
            else float("nan"),
            "pred_true_pearson": _pearson(predicted, true),
            "residual_true_pearson": _pearson(residual, true),
            "ols_slope_pred_on_true": ols_slope,
            "ols_intercept_pred_on_true": ols_intercept,
            "r2_prediction": r2_pred,
            "ridge_linear_predictability_r2_eval": ridge_r2,
            "ridge_linear_predictability_mae_eval": ridge_mae,
            "n_fit_rows": len(fit),
            "n_eval_rows": len(evaluation),
        })
    result = pd.DataFrame(rows)
    metadata = {
        "feature_collinearity": {
            "n_features": len(FEATURE_NAMES),
            "rank_standardized_matrix": rank,
            "condition_number": condition_number,
            "max_abs_offdiag_pearson": max(
                (abs(row["pearson"]) for row in pairs), default=0.0
            ),
            "top_pairs": pairs_sorted[:12],
            "duplicate_pairs_corr_ge_0_999999": duplicate_pairs,
            "exact_duplicate_pairs": exact_pairs,
            "note": (
                "Colinéarité descriptive des caractéristiques d'entrée ; "
                "elle limite l'attribution individualisée de certains paramètres "
                "mais ne démontre pas une non-identifiabilité physique intrinsèque."
            ),
        },
        "split": {
            "fit_batches": [int(v) for v in sorted(fit["batch_id"].unique())],
            "eval_batches": [int(v) for v in sorted(evaluation["batch_id"].unique())],
            "fit_batch_max": fit_batch_max,
            "eval_batch_min": eval_batch_min,
            "ridge_alpha": alpha,
        },
    }
    return result, metadata


def build_recommendations(
    analyses: Mapping[str, Any], *, model_label: str = "M3 GRU"
) -> dict[str, Any]:
    """Analyse J — recommandations séparant faits soutenus et hypothèses."""

    correlations: pd.DataFrame = analyses["correlations"]
    abs_corr = correlations.loc[
        (correlations["response_type"] == "abs_error")
        & (correlations["method"] == "spearman")
        & correlations["significant_bh_0_05"]
    ].copy()
    abs_corr["abs_r"] = abs_corr["correlation"].abs()
    top_associations = (
        abs_corr.sort_values("abs_r", ascending=False)
        .head(8)[
            [
                "feature",
                "target",
                "correlation",
                "p_bh",
                "n",
            ]
        ]
        .to_dict(orient="records")
    )
    contrasts: pd.DataFrame = analyses["quintile_contrasts"]
    contrast_t = contrasts.loc[contrasts["feature"] == "T_int_mean"]
    batch_summary: pd.DataFrame = analyses["batch_summary"]
    identifiability: pd.DataFrame = analyses["identifiability"]
    collinearity = analyses["identifiability_metadata"]["feature_collinearity"]
    hlc_decomp = analyses["error_matrices"]["hlc_decomposition"]
    families_summary: pd.DataFrame = analyses["family_summary"]

    target_metrics: pd.DataFrame = analyses["target_metrics"]
    mit_row = identifiability.loc[identifiability["target"] == "HLC_mit"].iloc[0]
    mit_mae = float(target_metrics.loc[target_metrics["target"] == "HLC_mit", "mae"].iloc[0])
    ext_row = identifiability.loc[identifiability["target"] == "HLC_ext"].iloc[0]
    worst_cv = batch_summary.sort_values("cv_batch_mae", ascending=False).iloc[0]
    strongest_contrast = contrast_t.reindex(
        contrast_t["diff_mae"].abs().sort_values(ascending=False).index
    ).iloc[0]

    supported = [
        {
            "id": "S1_HLC_mit_faiblement_reconstruit",
            "statement": (
                f"HLC_mit est la cible la moins bien reconstruite (R²={mit_row['r2_prediction']:.4f}, "
                f"MAE={mit_mae:.4f} W/K, "
                f"ratio σ_prédit/σ_réel={mit_row['pred_std_ratio']:.3f}) tandis que "
                f"HLC_ext atteint R²={ext_row['r2_prediction']:.4f}."
            ),
            "status": "supported_descriptive",
            "evidence": "analysis_I_identifiability.csv ; analysis_F_families_per_target.csv",
            "limit": "Mesure sur split interne 1–28 uniquement ; ne prouve pas une non-identifiabilité physique.",
        },
        {
            "id": "S2_decomposition_HLC",
            "statement": (
                f"La variance du résidu HLC se répartit en {hlc_decomp['share_var_HLC_mit']*100:.1f} % "
                f"pour HLC_mit, {hlc_decomp['share_var_HLC_ext']*100:.1f} % pour HLC_ext et "
                f"{hlc_decomp['share_var_2cov']*100:.1f} % de terme croisé."
            ),
            "status": "supported_descriptive",
            "evidence": "analysis_C_error_matrices.json",
            "limit": "Identité algébrique conditionnée par HLC=HLC_mit+HLC_ext.",
        },
        {
            "id": "S3_gradient_quintiles_T_int_mean",
            "statement": (
                f"Le contraste Q5−Q1 de MAE pour HLC selon T_int_mean vaut "
                f"{float(contrast_t.loc[contrast_t['target']=='HLC','diff_mae'].iloc[0]):.3f} W/K "
                f"(IC95 % [{float(contrast_t.loc[contrast_t['target']=='HLC','ci95_low'].iloc[0]):.3f}, "
                f"{float(contrast_t.loc[contrast_t['target']=='HLC','ci95_high'].iloc[0]):.3f}])."
            ),
            "status": "supported_descriptive",
            "evidence": "analysis_E_quintiles.csv ; analysis_E_quintile_contrasts.csv",
            "limit": "Contraste descriptif, pas une relation causale.",
        },
        {
            "id": "S4_variabilite_inter_batch",
            "statement": (
                f"La dispersion inter-batch de la MAE est contrôlée sur 1–28 ; le CV le plus élevé "
                f"est {float(worst_cv['cv_batch_mae']):.4f} pour {worst_cv['target']} "
                f"(MAE min/max ratio {float(worst_cv['max_min_ratio']):.3f})."
            ),
            "status": "supported_descriptive",
            "evidence": "analysis_H_batch_summary.csv",
            "limit": "Ne couvre que les batches internes 1–28 ; aucun batch 29–40.",
        },
        {
            "id": "S5_colinearite_caracteristiques",
            "statement": (
                f"{len(collinearity['duplicate_pairs_corr_ge_0_999999'])} paires de caractéristiques "
                f"ont |r|≥0,999999, dont {len(collinearity['exact_duplicate_pairs'])} paire(s) exactement "
                f"identique(s) ; rang={collinearity['rank_standardized_matrix']}/{collinearity['n_features']}, "
                f"conditionnement={collinearity['condition_number']:.1f}."
            ),
            "status": "supported_descriptive",
            "evidence": "analysis_I_identifiability.json",
            "limit": "Une colinéarité d'entrées n'établit pas l'identifiabilité intrinsèque des cibles.",
        },
    ]
    hypotheses = [
        {
            "id": "H1_sous_entrainement_ou_architecture",
            "statement": (
                "Le faible R² de HLC_mit pourrait refléter le budget d'entraînement, "
                "l'architecture récurrente, la pondération de perte ou la normalisation."
            ),
            "status": "hypothesis_not_tested",
            "test_proposal": (
                "Ablations contrôlées pré-enregistrées sur split interne 1–28 avec "
                "plusieurs seeds, sans accès test."
            ),
        },
        {
            "id": "H2_regimes_sollicitation_causal",
            "statement": (
                "Les associations entre T_int_mean/U_mean et erreurs pourraient refléter "
                "des régimes de sollicitation ou des extrêmes thermiques."
            ),
            "status": "hypothesis_not_tested",
            "test_proposal": (
                "Analyse stratifiée par cellules de sollicitation et tests de non-linéarité "
                "pré-enregistrés, sans interprétation causale."
            ),
        },
        {
            "id": "H3_non_identifiabilite_intrinseque",
            "statement": (
                "HLC_mit pourrait être intrinsèquement peu identifiable à partir des entrées "
                "T_int/U sur 240 pas."
            ),
            "status": "hypothesis_not_demonstrated",
            "test_proposal": (
                "Comparer la prédictibilité multi-modèles et des diagnostics d'information "
                "conditionnelle ; ne pas conclure à partir du seul R² du modèle "
                f"{model_label}."
            ),
        },
        {
            "id": "H4_generalisation_externe",
            "statement": (
                "Les conclusions descriptives internes pourraient ou non se généraliser "
                "aux régimes des batches 29–34 (historiques) et 35–40 (test final)."
            ),
            "status": "not_tested_blocked",
            "test_proposal": (
                "Aucune expérience avant levée humaine explicite du verrou et autorisation "
                "distincte d'accès test."
            ),
        },
    ]
    recommendations = [
        {
            "id": "R1",
            "priority": "haute",
            "action": (
                "Documenter HLC_mit comme principal contributeur à l'erreur HLC et "
                "considérer toute amélioration future dans un protocole interne séparé."
            ),
            "requires": "Décision humaine ; aucun réentraînement automatique.",
            "forbidden_interpretation": "Conclure à une non-identifiabilité physique ou causale.",
        },
        {
            "id": "R2",
            "priority": "haute",
            "action": (
                "Traiter la colinéarité U_max=max_power_wat et prbs_max≈2×prbs_min dans "
                "toute analyse d'attribution ou de sélection de variables."
            ),
            "requires": "Documentation ; pas de suppression de colonnes dans les bruts.",
            "forbidden_interpretation": "Interpréter séparément des coefficients de variables colinéaires.",
        },
        {
            "id": "R3",
            "priority": "moyenne",
            "action": (
                "Pré-enregistrer des analyses de robustesse inter-batches et de compromis "
                "multiobjectifs si un nouveau cycle expérimental est autorisé."
            ),
            "requires": "Nouveau protocole gelé et validation humaine.",
            "forbidden_interpretation": "Utiliser le front de Pareto interne comme sélection officielle.",
        },
        {
            "id": "R4",
            "priority": "bloquante",
            "action": (
                "Maintenir l'absence d'accès aux batches 29–40 et au test final tant que "
                "le verrou humain reste fermé."
            ),
            "requires": "Verrou P13/P14 et autorisation humaine nominative.",
            "forbidden_interpretation": "Présenter les métriques internes 1–28 comme test final.",
        },
    ]
    return {
        "schema_version": "coenergy_mission2_recommendations_v1",
        "causal_claim": False,
        "test_batches_accessed": False,
        "historical_29_34_used_for_selection": False,
        "supported_findings": supported,
        "top_spearman_associations_abs_error": top_associations,
        "strongest_T_int_quintile_contrast": {
            "target": str(strongest_contrast["target"]),
            "diff_mae_Q5_minus_Q1": float(strongest_contrast["diff_mae"]),
            "ci95_low": float(strongest_contrast["ci95_low"]),
            "ci95_high": float(strongest_contrast["ci95_high"]),
            "p_bh": float(strongest_contrast["p_bh"]),
        },
        "supported_facts_count": len(supported),
        "hypotheses": hypotheses,
        "recommendations": recommendations,
        "family_context": families_summary.to_dict(orient="records"),
        "scope_note": (
            "Recommandations documentaires issues d'analyses descriptives sur validation "
            f"interne 1–28 ({model_label}). Aucune hypothèse causale n'est validée."
        ),
    }


def render_recommendations_markdown(recommendations: Mapping[str, Any]) -> str:
    """Rendu Markdown de l'analyse J."""

    lines = [
        "# Mission 2 complète — Analyse J : recommandations et hypothèses",
        "",
        ("- Périmètre : split interne `internal_v001` (batches 1–28), `n=140000` lignes ; "
        "`test_batches_accessed=false`, `historical_29_34_used_for_selection=false`."),
        f"- Conclusion causale : `causal_claim={recommendations.get('causal_claim', False)}`.",
        "",
        "## Constats soutenus (descriptifs)",
        "",
    ]
    for item in recommendations.get("supported_findings", []):
        lines += [
            f"### {item['id']} — `{item['status']}`",
            "",
            f"- **Constat** : {item['statement']}",
            f"- **Preuve** : `{item['evidence']}`",
            f"- **Limite** : {item['limit']}",
            "",
        ]
    lines += ["## Hypothèses non démontrées", ""]
    for item in recommendations.get("hypotheses", []):
        lines += [
            f"### {item['id']} — `{item['status']}`",
            "",
            f"- **Hypothèse** : {item['statement']}",
            f"- **Test proposé** : {item['test_proposal']}",
            "",
        ]
    lines += ["## Recommandations", ""]
    for item in recommendations.get("recommendations", []):
        lines += [
            (f"- **{item['id']} ({item['priority']})** : {item['action']} "
            f"Prérequis : {item['requires']} Interprétation interdite : "
            f"{item['forbidden_interpretation']}"),
        ]
    lines += ["", f"> {recommendations.get('scope_note', '')}", ""]
    return "\n".join(lines)


def run_analyses(
    table: pd.DataFrame,
    *,
    seed_alpha: float = 1.0,
    fit_batch_max: int = 22,
    eval_batch_min: int = 23,
    model_label: str = "M3 GRU",
) -> dict[str, Any]:
    """Exécute A–J sur une table analytique validée et retourne tous les résultats."""

    if not isinstance(table, pd.DataFrame) or table.empty:
        raise Mission2Error("Table analytique vide ou invalide.")
    batch_ids = {int(v) for v in table["batch_id"].unique()}
    forbidden = batch_ids - set(range(1, 29))
    if forbidden:
        if forbidden & set(range(35, 41)):
            raise PermissionError(f"Batches de test interdits : {sorted(forbidden)}.")
        raise Mission2Error(f"Batches hors 1–28 interdits : {sorted(forbidden)}.")
    if table.duplicated(subset=["batch_id", "row"]).any():
        raise Mission2Error("Doublons sur la clé (batch_id, row).")
    n_rows = len(table)
    correlations = compute_correlations(table)
    nonlinear = compute_nonlinear(table)
    error_matrices = compute_error_matrices(table)
    tradeoffs, tradeoff_summary = compute_intertarget_tradeoffs(table)
    quintiles, quintile_contrasts, quintile_metadata = compute_quintiles(table)
    families, family_summary, family_physical = compute_families(table)
    pareto = compute_pareto(table)
    batch_metrics, batch_summary = compute_batch_robustness(table)
    identifiability, identifiability_metadata = compute_identifiability(
        table,
        fit_batch_max=fit_batch_max,
        eval_batch_min=eval_batch_min,
        alpha=seed_alpha,
    )
    target_metrics = pd.DataFrame([
        {
            "target": target,
            "unit": TARGET_UNITS[target],
            "n": n_rows,
            "mae": float(_as_float_array(table[f"abs_error_{target}"]).mean()),
            "rmse": float(
                np.sqrt(
                    np.mean(_as_float_array(table[f"residual_{target}"]) ** 2)
                )
            ),
            "bias": float(_as_float_array(table[f"residual_{target}"]).mean()),
            "r2": float(
                1.0
                - np.sum(_as_float_array(table[f"residual_{target}"]) ** 2)
                / np.sum(
                    (
                        _as_float_array(table[f"true_{target}"])
                        - _as_float_array(table[f"true_{target}"]).mean()
                    )
                    ** 2
                )
            ),
        }
        for target in TARGETS
    ])
    analyses: dict[str, Any] = {
        "n_rows": n_rows,
        "n_batches": len(batch_ids),
        "batch_ids": sorted(batch_ids),
        "targets": TARGETS,
        "units": {target: TARGET_UNITS[target] for target in TARGETS},
        "feature_names": list(FEATURE_NAMES),
        "target_metrics": target_metrics,
        "correlations": correlations,
        "nonlinear": nonlinear,
        "error_matrices": error_matrices,
        "tradeoffs": tradeoffs,
        "tradeoff_summary": tradeoff_summary,
        "quintiles": quintiles,
        "quintile_contrasts": quintile_contrasts,
        "quintile_metadata": quintile_metadata,
        "families": families,
        "family_summary": family_summary,
        "family_physical": family_physical,
        "pareto": pareto,
        "batch_metrics": batch_metrics,
        "batch_summary": batch_summary,
        "identifiability": identifiability,
        "identifiability_metadata": identifiability_metadata,
    }
    analyses["recommendations"] = build_recommendations(analyses, model_label=model_label)
    return analyses


def compact_metrics_json(analyses: Mapping[str, Any]) -> dict[str, Any]:
    """Extrait les résultats clés sérialisables (sans matrices complètes)."""

    def _records(frame: pd.DataFrame, columns: Sequence[str]) -> list[dict[str, Any]]:
        return frame.loc[:, list(columns)].to_dict(orient="records")

    correlations: pd.DataFrame = analyses["correlations"]
    abs_spearman = correlations.loc[
        (correlations["response_type"] == "abs_error")
        & (correlations["method"] == "spearman")
    ]
    strong = abs_spearman.loc[abs_spearman["significant_bh_0_05"]].copy()
    strong["abs_r"] = strong["correlation"].abs()
    top_strong = strong.sort_values("abs_r", ascending=False).head(20).drop(columns=["abs_r"])
    nonlinear: pd.DataFrame = analyses["nonlinear"]
    top_nonlinear = nonlinear.sort_values("eta2_bins10", ascending=False).head(20)
    pareto_summary = analyses["pareto"]["summary"]
    return {
        "schema_version": "coenergy_mission2_complete_metrics_v1",
        "n_rows": analyses["n_rows"],
        "n_batches": analyses["n_batches"],
        "batch_ids": analyses["batch_ids"],
        "targets": analyses["targets"],
        "feature_names": analyses["feature_names"],
        "causal_claim": False,
        "test_batches_accessed": False,
        "historical_29_34_used_for_selection": False,
        "target_metrics": _records(
            analyses["target_metrics"],
            ["target", "unit", "n", "mae", "rmse", "bias", "r2"],
        ),
        "analysis_A": {
            "n_correlation_tests": len(correlations),
            "n_significant_bh_abs_error_spearman": len(strong),
            "top_significant_abs_error_spearman": _records(
                top_strong,
                [
                    "feature",
                    "target",
                    "n",
                    "correlation",
                    "ci95_low",
                    "ci95_high",
                    "p_value",
                    "p_bh",
                ],
            ),
        },
        "analysis_B": {
            "n_tests": len(nonlinear),
            "top_eta2_bins10": _records(
                top_nonlinear,
                [
                    "response_type",
                    "target",
                    "feature",
                    "eta2_bins10",
                    "p_eta_bh",
                    "quadratic_gain_r2",
                    "p_quadratic_bh",
                    "mi_bits",
                    "spearman_rho",
                ],
            ),
        },
        "analysis_C": {
            "hlc_decomposition": analyses["error_matrices"]["hlc_decomposition"],
            "residual_pearson": analyses["error_matrices"]["matrices"][
                "signed_residual_pearson"
            ].to_dict(),
            "abs_error_spearman": analyses["error_matrices"]["matrices"][
                "abs_error_spearman"
            ].to_dict(),
        },
        "analysis_D": {
            "summary": analyses["tradeoff_summary"],
            "top_pairs": _records(
                analyses["tradeoffs"].sort_values(
                    "row_spearman_abs_error", ascending=True
                ).head(10),
                [
                    "target_a",
                    "target_b",
                    "row_spearman_abs_error",
                    "discordant_q1_q5_fraction",
                    "batch_spearman_rel_mae",
                    "conflicting_batches_count",
                ],
            ),
        },
        "analysis_E": {
            "metadata": analyses["quintile_metadata"],
            "T_int_mean_by_target": _records(
                analyses["quintiles"].loc[analyses["quintiles"]["feature"] == "T_int_mean"],
                [
                    "target",
                    "quintile",
                    "n",
                    "feature_min",
                    "feature_max",
                    "mae",
                    "rmse",
                    "bias",
                    "mae_ci95_low_normal",
                    "mae_ci95_high_normal",
                ],
            ),
            "contrasts": _records(
                analyses["quintile_contrasts"],
                [
                    "feature",
                    "target",
                    "mae_q1",
                    "mae_q5",
                    "diff_mae",
                    "ci95_low",
                    "ci95_high",
                    "p_value",
                    "p_bh",
                ],
            ),
        },
        "analysis_F": {
            "family_summary": _records(
                analyses["family_summary"],
                [
                    "family",
                    "targets",
                    "mean_mae_across_targets",
                    "mean_rmse_across_targets",
                    "mean_r2_across_targets",
                    "share_abs_error_total",
                    "share_sq_error_total",
                ],
            ),
            "physical": analyses["family_physical"],
        },
        "analysis_G": pareto_summary,
        "analysis_H": {
            "summary": _records(
                analyses["batch_summary"],
                [
                    "target",
                    "n_batches",
                    "mean_batch_mae",
                    "std_batch_mae",
                    "cv_batch_mae",
                    "min_batch_id",
                    "min_batch_mae",
                    "max_batch_id",
                    "max_batch_mae",
                    "max_min_ratio",
                    "fit_1_22_mean_mae",
                    "eval_23_28_mean_mae",
                    "eval_minus_fit_mae",
                    "spearman_batch_id_mae",
                    "p_spearman_bh",
                ],
            )
        },
        "analysis_I": {
            "targets": _records(
                analyses["identifiability"],
                [
                    "target",
                    "true_std",
                    "pred_std",
                    "pred_std_ratio",
                    "pred_true_pearson",
                    "residual_true_pearson",
                    "ols_slope_pred_on_true",
                    "r2_prediction",
                    "ridge_linear_predictability_r2_eval",
                    "ridge_linear_predictability_mae_eval",
                ],
            ),
            "feature_collinearity": analyses["identifiability_metadata"][
                "feature_collinearity"
            ],
            "split": analyses["identifiability_metadata"]["split"],
        },
        "analysis_J": analyses["recommendations"],
    }


def render_complete_report(
    metrics: Mapping[str, Any],
    provenance: Mapping[str, Any] | None = None,
    *,
    model_label: str = "M3 GRU",
    source_path: str | None = None,
) -> str:
    """Rapport Markdown synthétique Mission 2 complète."""

    table_source = source_path or (
        "reports/kaggle/raw/p23_mission2_v6/output/mission2/"
        "mission2_analytic_table.parquet"
    )
    lines = [
        f"# Mission 2 complète — analyses A–J sur validation interne 1–28 ({model_label})",
        "",
        ("- **Statut d'exécution** : `EXECUTED_REAL_INTERNAL_SPLIT` (analyse réelle sur "
        f"`{table_source}`)."),
        (f"- **Périmètre** : {metrics['n_rows']} lignes, batches {metrics['batch_ids'][0]}–"
        f"{metrics['batch_ids'][-1]} (`internal_v001`), 0 accès aux batches 29–40."),
        ("- **Convention** : `residual = pred - true`, `abs_error = |residual|` ; "
        "cibles W/K (`HLC`, `HLC_mit`, `HLC_ext`) et h (`tau_b`, `tau_n`, `tau_inf`)."),
        ("- **Limite** : associations descriptives, `causal_claim=false` ; aucune "
        "généralisation au test final ni sélection de modèle."),
        "",
        "## Métriques globales par cible",
        "",
        "| Cible | Unité | n | MAE | RMSE | Biais | R² |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in metrics["target_metrics"]:
        lines.append(
            f"| {row['target']} | {row['unit']} | {row['n']} | {row['mae']:.4f} | "
            f"{row['rmse']:.4f} | {row['bias']:.4f} | {row['r2']:.4f} |"
        )
    lines += [
        "",
        "## Analyse A — corrélations Pearson/Spearman (n, IC95 %, p, BH)",
        "",
        (f"- {metrics['analysis_A']['n_correlation_tests']} associations testées "
        f"(3 types de réponse × 6 cibles × 18 caractéristiques × 2 méthodes)."),
        (f"- {metrics['analysis_A']['n_significant_bh_abs_error_spearman']} associations "
        "Spearman erreur absolue significatives après BH (FDR 5 %)."),
        "",
        "| Caractéristique | Cible | n | ρ Spearman | IC95 % | p | p_BH |",
        "|---|---|---:|---:|---|---:|---:|",
    ]
    for row in metrics["analysis_A"]["top_significant_abs_error_spearman"][:12]:
        lines.append(
            f"| {row['feature']} | {row['target']} | {row['n']} | "
            f"{row['correlation']:.4f} | [{row['ci95_low']:.4f}, {row['ci95_high']:.4f}] | "
            f"{row['p_value']:.3g} | {row['p_bh']:.3g} |"
        )
    lines += [
        "",
        "## Analyse B — relations non linéaires",
        "",
        ("Mesures : eta² sur 10 bins de quantiles, gain de R² quadratique, information mutuelle "
        "discrétisée 10×10 (bits, biais non corrigé), Spearman descriptif ; BH par cible/type."),
        "",
        "| Réponse | Cible | Caractéristique | eta² | p_BH eta | gain quad. R² | p_BH quad. | MI (bits) | ρ Spearman |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in metrics["analysis_B"]["top_eta2_bins10"][:12]:
        lines.append(
            f"| {row['response_type']} | {row['target']} | {row['feature']} | "
            f"{row['eta2_bins10']:.5f} | {row['p_eta_bh']:.3g} | "
            f"{row['quadratic_gain_r2']:.5f} | {row['p_quadratic_bh']:.3g} | "
            f"{row['mi_bits']:.4f} | {row['spearman_rho']:.4f} |"
        )
    decomp = metrics["analysis_C"]["hlc_decomposition"]
    lines += [
        "",
        "## Analyse C — matrices 6×6 d'erreurs et décomposition HLC",
        "",
        (f"- Identité HLC résiduelle max : `{decomp['identity_residual_max_abs']:.3e}` ; "
        f"prédiction max : `{decomp['identity_pred_HLC_max_abs']:.3e}` ; "
        f"vérité max : `{decomp['identity_true_HLC_max_abs']:.3e}`."),
        (f"- Variance résidu HLC : part HLC_mit `{decomp['share_var_HLC_mit']:.4f}`, "
        f"part HLC_ext `{decomp['share_var_HLC_ext']:.4f}`, terme croisé `{decomp['share_var_2cov']:.4f}` ; "
        f"corr(r_mit, r_ext) = `{decomp['corr_residual_HLC_mit_HLC_ext']:.4f}`."),
        ("- Matrices complètes : `analysis_C_*_pearson.csv`, `analysis_C_*_spearman.csv` "
        "et table longue `analysis_C_error_matrix_long.csv`."),
        "",
        "## Analyse D — compromis inter-cibles",
        "",
    ]
    d_summary = metrics["analysis_D"]["summary"]
    lines += [
        (f"- Fraction de lignes où les résidus HLC_mit et HLC_ext ont des signes opposés : "
        f"`{d_summary['hlc_component_opposite_sign_fraction']:.4f}`."),
        (f"- Fraction de lignes où |r_HLC| < max(|r_mit|, |r_ext|) : "
        f"`{d_summary['hlc_abs_error_below_max_component_fraction']:.4f}`."),
        f"- {d_summary['note']}",
        "",
        "| Cible A | Cible B | ρ rangs erreurs | discordance Q1/Q5 | ρ batch MAE rel. | batches conflictuels |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in metrics["analysis_D"]["top_pairs"]:
        lines.append(
            f"| {row['target_a']} | {row['target_b']} | "
            f"{row['row_spearman_abs_error']:.4f} | {row['discordant_q1_q5_fraction']:.4f} | "
            f"{row['batch_spearman_rel_mae']:.4f} | {row['conflicting_batches_count']} / 28 |"
        )
    lines += [
        "",
        "## Analyse E — quintiles `T_int_mean`",
        "",
        "| Cible | Quintile | n | MAE | RMSE | Biais | IC95 MAE (normal) |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for row in metrics["analysis_E"]["T_int_mean_by_target"]:
        lines.append(
            f"| {row['target']} | {row['quintile']} | {row['n']} | {row['mae']:.4f} | "
            f"{row['rmse']:.4f} | {row['bias']:.4f} | "
            f"[{row['mae_ci95_low_normal']:.4f}, {row['mae_ci95_high_normal']:.4f}] |"
        )
    lines += [
        "",
        "Contrastes Q5−Q1 (Welch, IC95 %, BH par cible pour chaque caractéristique) :",
        "",
        "| Caractéristique | Cible | MAE Q1 | MAE Q5 | Diff Q5−Q1 | IC95 | p_BH |",
        "|---|---|---:|---:|---:|---|---:|",
    ]
    for row in metrics["analysis_E"]["contrasts"]:
        lines.append(
            f"| {row['feature']} | {row['target']} | {row['mae_q1']:.4f} | "
            f"{row['mae_q5']:.4f} | {row['diff_mae']:.4f} | "
            f"[{row['ci95_low']:.4f}, {row['ci95_high']:.4f}] | {row['p_bh']:.3g} |"
        )
    lines += [
        "",
        "## Analyse F — familles HLC / Hb / CDT",
        "",
        "| Famille | Cibles | MAE moyenne | RMSE moyen | R² moyen | Part erreur abs. | Part erreur quad. |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in metrics["analysis_F"]["family_summary"]:
        lines.append(
            f"| {row['family']} | {row['targets']} | {row['mean_mae_across_targets']:.4f} | "
            f"{row['mean_rmse_across_targets']:.4f} | {row['mean_r2_across_targets']:.4f} | "
            f"{row['share_abs_error_total']:.4f} | {row['share_sq_error_total']:.4f} |"
        )
    physical = metrics["analysis_F"]["physical"]
    lines += [
        "",
        (f"- Positivité prédictions : `{physical['pct_positive_pred']}` (%) ; "
        f"identité HLC prédite max `{physical['pred_HLC_identity_max_abs']:.3e}`."),
        f"- {physical['note']}",
        "",
        "## Analyse G — Pareto multiobjectif (interne)",
        "",
        (f"- Batches : front de {metrics['analysis_G']['batches']['n_front']} / "
        f"{metrics['analysis_G']['batches']['n_candidates']} ; "
        f"ids `{metrics['analysis_G']['batches']['front_ids']}` ; "
        f"meilleur compromis moyen `{metrics['analysis_G']['batches']['best_compromise_id']}` "
        f"({metrics['analysis_G']['batches']['best_compromise_mean_norm_mae']:.4f})."),
        (f"- Cellules quintiles T×U : front de {metrics['analysis_G']['cells']['n_front']} / "
        f"{metrics['analysis_G']['cells']['n_candidates']} ; "
        f"ids `{metrics['analysis_G']['cells']['front_ids']}`."),
        f"- {metrics['analysis_G']['note']}",
        "",
        "## Analyse H — robustesse par batch",
        "",
        "| Cible | MAE moy. batch | écart-type | CV | pire batch | ratio max/min | MAE 1–22 | MAE 23–28 | Δ | ρ batch/MAE | p_BH |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in metrics["analysis_H"]["summary"]:
        lines.append(
            f"| {row['target']} | {row['mean_batch_mae']:.4f} | {row['std_batch_mae']:.4f} | "
            f"{row['cv_batch_mae']:.4f} | {row['max_batch_id']} | {row['max_min_ratio']:.3f} | "
            f"{row['fit_1_22_mean_mae']:.4f} | {row['eval_23_28_mean_mae']:.4f} | "
            f"{row['eval_minus_fit_mae']:+.4f} | {row['spearman_batch_id_mae']:.4f} | "
            f"{row['p_spearman_bh']:.3g} |"
        )
    ident = metrics["analysis_I"]
    col = ident["feature_collinearity"]
    lines += [
        "",
        "## Analyse I — identifiabilité physique descriptive",
        "",
        "| Cible | σ réel | σ prédit | σ ratio | corr(pred,true) | corr(résidu,true) | pente OLS | R² préd. | R² linéaire Ridge (23–28) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in ident["targets"]:
        lines.append(
            f"| {row['target']} | {row['true_std']:.4f} | {row['pred_std']:.4f} | "
            f"{row['pred_std_ratio']:.4f} | {row['pred_true_pearson']:.4f} | "
            f"{row['residual_true_pearson']:.4f} | {row['ols_slope_pred_on_true']:.4f} | "
            f"{row['r2_prediction']:.4f} | {row['ridge_linear_predictability_r2_eval']:.4f} |"
        )
    lines += [
        "",
        (f"- Colinéarité des 18 caractéristiques : rang `{col['rank_standardized_matrix']}/"
        f"{col['n_features']}`, conditionnement `{col['condition_number']:.1f}`, "
        f"paires |r|≥0,999999 : `{[(p['feature_a'], p['feature_b']) for p in col['duplicate_pairs_corr_ge_0_999999']]}`."),
        f"- Paires exactement identiques : `{[(p['feature_a'], p['feature_b']) for p in col['exact_duplicate_pairs']]}`.",
        ("- La prédictibilité linéaire Ridge est évaluée sur les batches 23–28 après ajustement 1–22 ; "
        "elle mesure une information linéaire disponible dans les caractéristiques résumées, pas une identifiabilité physique."),
        "",
        "## Analyse J — recommandations (hypothèses vs soutenues)",
        "",
    ]
    for item in metrics["analysis_J"]["supported_findings"]:
        lines.append(f"- **{item['id']}** (`{item['status']}`) : {item['statement']}")
    lines += ["", "Hypothèses non démontrées :"]
    for item in metrics["analysis_J"]["hypotheses"]:
        lines.append(f"- **{item['id']}** (`{item['status']}`) : {item['statement']}")
    lines += ["", "Recommandations :"]
    for item in metrics["analysis_J"]["recommendations"]:
        lines.append(
            f"- **{item['id']}** ({item['priority']}) : {item['action']} "
            f"Prérequis : {item['requires']} Interprétation interdite : {item['forbidden_interpretation']}"
        )
    if provenance is not None:
        lines += [
            "",
            "## Provenance (audit dédié)",
            "",
            (f"- Audit : `{provenance.get('overall_status')}` "
            f"({provenance.get('counts', {}).get('PASS', 0)} PASS, "
            f"{provenance.get('counts', {}).get('WARNING', 0)} WARNING, "
            f"{provenance.get('counts', {}).get('FAIL', 0)} FAIL)."),
            (f"- Run source : `{provenance.get('source', {}).get('run_id')}` / "
            f"`{provenance.get('source', {}).get('model_name')}` ; checkpoint "
            f"`{provenance.get('source', {}).get('checkpoint_sha256')}`."),
            "- Voir `mission2_provenance_audit.json` et `.md` pour le détail des contrôles.",
        ]
    lines += [
        "",
        "## Limites",
        "",
        "- Split interne `internal_v001` (1–28) uniquement ; aucun accès aux batches 29–40.",
        "- Associations descriptives, AUCUNE inférence causale (`causal_claim=false`).",
        ("- Les features sont des résumés calculés par ligne ; la prédictibilité linéaire "
        "ne borne pas l'information non linéaire contenue dans les séries complètes."),
        ("- Les tests p et IC supposent des observations indépendantes ; l'hypothèse "
        "d'indépendance des simulations internes n'est pas vérifiable sans métadonnées de familles."),
        "",
    ]
    return "\n".join(lines)


def _append_check(
    checks: list[dict[str, Any]],
    name: str,
    status: str,
    *,
    expected: Any = None,
    actual: Any = None,
    detail: str = "",
) -> None:
    if status not in {"PASS", "WARNING", "FAIL", "INFO"}:
        raise ValueError(f"Statut de contrôle inconnu : {status!r}.")
    checks.append({
        "name": name,
        "status": status,
        "expected": expected,
        "actual": actual,
        "detail": detail,
    })


def _safe_get(mapping: Mapping[str, Any] | None, *keys: str, default: Any = None) -> Any:
    current: Any = mapping
    for key in keys:
        if not isinstance(current, Mapping) or key not in current:
            return default
        current = current[key]
    return current


def audit_mission2_provenance(
    *,
    analytic_table_path: str | Path,
    predictions_path: str | Path,
    run_dir: str | Path,
    split_manifest_path: str | Path,
    kaggle_summary_path: str | Path | None = None,
    mission2_readme_path: str | Path | None = None,
    expected: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Audit de provenance Mission 2 (M3 GRU, p23 v6 / p15 v4).

    Vérifie les empreintes SHA-256, les manifestes d'artefacts, l'absence de
    batches hors 1–28, la cohérence physique et le mapping ``row`` local via
    le manifeste de split ``internal_v001`` (sans lire aucun batch brut).
    """

    import datetime as _datetime

    exp = dict(EXPECTED_PROVENANCE)
    if expected is not None:
        exp.update({str(k): str(v) for k, v in expected.items()})
    analytic_path = Path(analytic_table_path)
    pred_path = Path(predictions_path)
    run_path = Path(run_dir)
    split_path = Path(split_manifest_path)
    checks: list[dict[str, Any]] = []

    def _check_file_sha(name: str, path: Path, expected_sha: str) -> None:
        if not path.is_file():
            _append_check(checks, name, "FAIL", expected=expected_sha, actual=None, detail=f"Fichier absent : {path}")
            return
        actual = sha256_file(path)
        _append_check(
            checks,
            name,
            "PASS" if actual == expected_sha else "FAIL",
            expected=expected_sha,
            actual=actual,
            detail=str(path),
        )

    _check_file_sha("analytic_table_sha256", analytic_path, exp["analytic_table_sha256"])
    _check_file_sha("predictions_sha256", pred_path, exp["predictions_sha256"])
    _check_file_sha("checkpoint_sha256", run_path / "best_model.pt", exp["checkpoint_sha256"])
    _check_file_sha("split_manifest_file_sha256", split_path, exp["split_manifest_file_sha256"])

    manifest = json.loads(split_path.read_text(encoding="utf-8"))
    validate_internal_split(manifest)
    actual_manifest_hash = manifest_hash(manifest)
    _append_check(
        checks,
        "split_manifest_hash",
        "PASS" if actual_manifest_hash == exp["split_manifest_hash"] else "FAIL",
        expected=exp["split_manifest_hash"],
        actual=actual_manifest_hash,
    )
    _append_check(
        checks,
        "split_source_batches_1_28",
        "PASS" if sorted(manifest.get("source_batches", [])) == list(range(1, 29)) else "FAIL",
        expected="1..28",
        actual=manifest.get("source_batches"),
    )
    _append_check(
        checks,
        "split_test_batches_accessed_false",
        "PASS" if manifest.get("test_batches_accessed") is False else "FAIL",
        expected=False,
        actual=manifest.get("test_batches_accessed"),
    )
    _append_check(
        checks,
        "split_normalization_hash",
        "PASS" if manifest.get("normalization_hash") == exp["normalization_hash"] else "FAIL",
        expected=exp["normalization_hash"],
        actual=manifest.get("normalization_hash"),
    )
    _append_check(
        checks,
        "dataset_fingerprint",
        "PASS" if manifest.get("dataset_fingerprint") == exp["dataset_fingerprint"] else "FAIL",
        expected=exp["dataset_fingerprint"],
        actual=manifest.get("dataset_fingerprint"),
    )

    table = pd.read_parquet(analytic_path)
    _append_check(
        checks,
        "analytic_table_rows",
        "PASS" if len(table) == int(exp["analytic_table_rows"]) else "FAIL",
        expected=int(exp["analytic_table_rows"]),
        actual=len(table),
    )
    _append_check(
        checks,
        "analytic_table_columns",
        "PASS" if len(table.columns) == int(exp["analytic_table_columns"]) else "FAIL",
        expected=int(exp["analytic_table_columns"]),
        actual=len(table.columns),
    )
    batch_values = sorted(int(v) for v in table["batch_id"].unique())
    _append_check(
        checks,
        "analytic_table_batches_only_1_28",
        "PASS" if batch_values == list(range(1, 29)) else "FAIL",
        expected=list(range(1, 29)),
        actual=batch_values,
        detail="Aucun batch 29–34 ni 35–40 dans la table.",
    )
    duplicates = int(table.duplicated(subset=["batch_id", "row"]).sum())
    _append_check(
        checks,
        "analytic_table_duplicates_key",
        "PASS" if duplicates == 0 else "FAIL",
        expected=0,
        actual=duplicates,
    )
    missing_values = int(table.isna().sum().sum())
    _append_check(
        checks,
        "analytic_table_missing_values",
        "PASS" if missing_values == 0 else "FAIL",
        expected=0,
        actual=missing_values,
    )
    batch_counts = table.groupby("batch_id", observed=True).size()
    counts_ok = bool((batch_counts == 5000).all() and len(batch_counts) == 28)
    _append_check(
        checks,
        "analytic_table_5000_rows_per_batch",
        "PASS" if counts_ok else "FAIL",
        expected=5000,
        actual={str(int(k)): int(v) for k, v in batch_counts.items()},
    )

    error_diffs: dict[str, float] = {}
    abs_diffs: dict[str, float] = {}
    for target in TARGETS:
        residual = table[f"pred_{target}"].to_numpy(dtype=np.float64) - table[
            f"true_{target}"
        ].to_numpy(dtype=np.float64)
        error_diffs[target] = float(
            np.max(np.abs(residual - table[f"residual_{target}"].to_numpy(dtype=np.float64)))
        )
        abs_diffs[target] = float(
            np.max(
                np.abs(
                    np.abs(residual)
                    - table[f"abs_error_{target}"].to_numpy(dtype=np.float64)
                )
            )
        )
    max_error_diff = max(max(error_diffs.values()), max(abs_diffs.values()))
    _append_check(
        checks,
        "residual_convention_pred_minus_true",
        "PASS" if max_error_diff < 1e-12 else "FAIL",
        expected="residual = pred - true ; abs_error = |residual|",
        actual=max_error_diff,
    )
    hlc_pred_max = float(
        np.max(
            np.abs(
                table["pred_HLC"].to_numpy(dtype=np.float64)
                - table["pred_HLC_mit"].to_numpy(dtype=np.float64)
                - table["pred_HLC_ext"].to_numpy(dtype=np.float64)
            )
        )
    )
    hlc_true_max = float(
        np.max(
            np.abs(
                table["true_HLC"].to_numpy(dtype=np.float64)
                - table["true_HLC_mit"].to_numpy(dtype=np.float64)
                - table["true_HLC_ext"].to_numpy(dtype=np.float64)
            )
        )
    )
    _append_check(
        checks,
        "hlc_prediction_identity_tolerance_1e_3",
        "PASS" if hlc_pred_max < 1e-3 else "FAIL",
        expected="<1e-3",
        actual=hlc_pred_max,
    )
    _append_check(
        checks,
        "hlc_true_identity_tolerance_1e_3",
        "PASS" if hlc_true_max < 1e-3 else "FAIL",
        expected="<1e-3",
        actual=hlc_true_max,
    )

    # Mapping local row -> index séquentiel global de validation via le manifeste.
    val_selection = row_selection_from_manifest(manifest, "validation")
    if val_selection is None:
        _append_check(
            checks,
            "validation_row_mapping_reconstructible",
            "FAIL",
            detail="Le split ne fournit pas de sélection de lignes de validation.",
        )
        global_index = np.zeros(0, dtype=np.int64)
    else:
        global_index = np.empty(len(table), dtype=np.int64)
        source_batches = sorted(int(v) for v in manifest.get("source_batches", []))
        offset = 0
        mapping_ok = True
        mapping_detail = ""
        batch_arr = table["batch_id"].to_numpy(dtype=np.int64)
        row_arr = table["row"].to_numpy(dtype=np.int64)
        for batch_id in source_batches:
            expected_rows = np.asarray(
                sorted(int(v) for v in val_selection.get(batch_id, [])), dtype=np.int64
            )
            mask = batch_arr == batch_id
            local_rows = row_arr[mask]
            if local_rows.size != expected_rows.size:
                mapping_ok = False
                mapping_detail = (
                    f"batch {batch_id}: {local_rows.size} lignes table ≠ "
                    f"{expected_rows.size} lignes validation"
                )
                break
            positions = np.searchsorted(expected_rows, local_rows)
            valid = positions < expected_rows.size
            if not valid.all() or not np.array_equal(
                expected_rows[positions[valid]], local_rows[valid]
            ):
                mapping_ok = False
                mapping_detail = f"batch {batch_id}: lignes locales absentes de la sélection validation"
                break
            global_index[np.flatnonzero(mask)] = offset + positions
            offset += expected_rows.size
        if mapping_ok:
            mapping_ok = bool(
                offset == len(table)
                and np.array_equal(np.sort(global_index), np.arange(len(table), dtype=np.int64))
            )
            if not mapping_ok:
                mapping_detail = "Le mapping global n'est pas une bijection sur 0..139999."
        _append_check(
            checks,
            "validation_row_mapping_bijection",
            "PASS" if mapping_ok else "FAIL",
            expected="index global 0..139999",
            actual=(
                f"min={int(global_index.min())}, max={int(global_index.max())}, "
                f"unique={len(np.unique(global_index))}"
                if global_index.size
                else None
            ),
            detail=mapping_detail
            or "row table = ligne locale du batch ; index global reconstruit via internal_v001.",
        )

    predictions = pd.read_csv(pred_path)
    _append_check(
        checks,
        "predictions_rows",
        "PASS" if len(predictions) == int(exp["analytic_table_rows"]) else "FAIL",
        expected=int(exp["analytic_table_rows"]),
        actual=len(predictions),
    )
    _append_check(
        checks,
        "predictions_columns_14",
        "PASS" if len(predictions.columns) == 14 else "FAIL",
        expected=14,
        actual=len(predictions.columns),
    )
    pred_seq_ok = bool(
        len(predictions) == len(table)
        and np.array_equal(
            predictions["row"].to_numpy(dtype=np.int64), np.arange(len(predictions))
        )
    )
    _append_check(
        checks,
        "predictions_row_is_global_validation_sequence",
        "PASS" if pred_seq_ok else "FAIL",
        expected="row = 0..139999 séquentiel",
        actual=(
            "séquentiel"
            if pred_seq_ok
            else (
                f"min={int(predictions['row'].min())}, "
                f"max={int(predictions['row'].max())}"
            )
        ),
    )
    if global_index.size == len(table):
        batch_match = bool(
            np.array_equal(
                predictions["batch_id"].to_numpy(dtype=np.int64)[global_index],
                table["batch_id"].to_numpy(dtype=np.int64),
            )
        )
        _append_check(
            checks,
            "mapping_batch_id_matches_predictions_csv",
            "PASS" if batch_match else "FAIL",
            expected="identique",
            actual=batch_match,
        )
        value_diffs: dict[str, float] = {}
        for target in TARGETS:
            for prefix in ("true", "pred"):
                column = f"{prefix}_{target}"
                diff = float(
                    np.max(
                        np.abs(
                            table[column].to_numpy(dtype=np.float64)
                            - predictions[column].to_numpy(dtype=np.float64)[global_index]
                        )
                    )
                )
                value_diffs[column] = diff
        max_value_diff = max(value_diffs.values())
        _append_check(
            checks,
            "mapping_values_match_predictions_csv",
            "PASS" if max_value_diff < 1e-6 else "FAIL",
            expected="<1e-6",
            actual=max_value_diff,
            detail="Comparaison true_*/pred_* après jointure par index global reconstruit.",
        )

    # Métadonnées du run M3.
    artifact_manifest_path = run_path / "artifact_manifest.json"
    eval_summary_path = run_path / "evaluation_summary.json"
    lineage_path = run_path / "lineage.json"
    config_path = run_path / "config.yaml"
    normalization_path = run_path / "normalization.json"
    missing_run_files = [
        str(p)
        for p in [
            artifact_manifest_path,
            eval_summary_path,
            lineage_path,
            config_path,
            normalization_path,
        ]
        if not p.is_file()
    ]
    _append_check(
        checks,
        "run_metadata_files_present",
        "PASS" if not missing_run_files else "FAIL",
        expected="5 fichiers présents",
        actual=missing_run_files,
    )
    artifact_manifest = (
        json.loads(artifact_manifest_path.read_text(encoding="utf-8"))
        if artifact_manifest_path.is_file()
        else {}
    )
    eval_summary = (
        json.loads(eval_summary_path.read_text(encoding="utf-8"))
        if eval_summary_path.is_file()
        else {}
    )
    lineage = (
        json.loads(lineage_path.read_text(encoding="utf-8"))
        if lineage_path.is_file()
        else {}
    )
    normalization = (
        json.loads(normalization_path.read_text(encoding="utf-8"))
        if normalization_path.is_file()
        else {}
    )
    config: dict[str, Any] = {}
    if config_path.is_file():
        try:
            import yaml

            loaded = yaml.safe_load(config_path.read_text(encoding="utf-8"))
            config = loaded if isinstance(loaded, dict) else {}
        except (OSError, ValueError, yaml.YAMLError) as exc:  # pragma: no cover
            _append_check(
                checks,
                "run_config_parse",
                "WARNING",
                detail=f"Lecture YAML impossible : {exc}",
            )
    artifact_entries = {
        str(item.get("path")): item
        for item in (artifact_manifest.get("artifacts") or [])
        if isinstance(item, Mapping)
    }

    _append_check(
        checks,
        "run_id_directory_and_artifact_manifest",
        "PASS"
        if artifact_manifest.get("run_id") == exp["run_id"] and run_path.name == exp["run_id"]
        else "FAIL",
        expected=exp["run_id"],
        actual={
            "artifact_manifest_run_id": artifact_manifest.get("run_id"),
            "directory_name": run_path.name,
        },
    )
    _append_check(
        checks,
        "evaluation_summary_model_M3_GRU",
        "PASS"
        if eval_summary.get("model_id") == exp["model_id"]
        and eval_summary.get("model") == exp["model_name"]
        else "FAIL",
        expected={"model_id": exp["model_id"], "model": exp["model_name"]},
        actual={
            "model_id": eval_summary.get("model_id"),
            "model": eval_summary.get("model"),
        },
    )
    _append_check(
        checks,
        "artifact_manifest_model_and_seed",
        "PASS"
        if artifact_manifest.get("contract_model_id") == exp["model_id"]
        and int(artifact_manifest.get("seed", -1)) == 42
        else "FAIL",
        expected={"contract_model_id": exp["model_id"], "seed": 42},
        actual={
            "contract_model_id": artifact_manifest.get("contract_model_id"),
            "seed": artifact_manifest.get("seed"),
        },
    )
    _append_check(
        checks,
        "evaluation_summary_split_hash",
        "PASS"
        if eval_summary.get("split_manifest_hash") == exp["split_manifest_hash"]
        else "FAIL",
        expected=exp["split_manifest_hash"],
        actual=eval_summary.get("split_manifest_hash"),
    )
    _append_check(
        checks,
        "evaluation_summary_normalization_hash",
        "PASS"
        if eval_summary.get("normalization_hash") == exp["normalization_hash"]
        else "FAIL",
        expected=exp["normalization_hash"],
        actual=eval_summary.get("normalization_hash"),
    )
    _append_check(
        checks,
        "evaluation_summary_checkpoint_sha256",
        "PASS"
        if eval_summary.get("checkpoint_sha256") == exp["checkpoint_sha256"]
        else "FAIL",
        expected=exp["checkpoint_sha256"],
        actual=eval_summary.get("checkpoint_sha256"),
    )
    _append_check(
        checks,
        "run_lineage_git_commit",
        "PASS" if lineage.get("commit") == exp["git_commit"] else "FAIL",
        expected=exp["git_commit"],
        actual=lineage.get("commit"),
    )
    _append_check(
        checks,
        "evaluation_summary_git_commit",
        "PASS" if eval_summary.get("git_commit") == exp["git_commit"] else "FAIL",
        expected=exp["git_commit"],
        actual=eval_summary.get("git_commit"),
    )
    _append_check(
        checks,
        "evaluation_summary_test_used_false",
        "PASS" if eval_summary.get("test_used") is False else "FAIL",
        expected=False,
        actual=eval_summary.get("test_used"),
    )
    _append_check(
        checks,
        "evaluation_summary_historical_not_used",
        "PASS"
        if eval_summary.get("historical_29_34_used_for_selection") is False
        else "FAIL",
        expected=False,
        actual=eval_summary.get("historical_29_34_used_for_selection"),
    )
    _append_check(
        checks,
        "artifact_manifest_test_used_false",
        "PASS" if artifact_manifest.get("test_used") is False else "FAIL",
        expected=False,
        actual=artifact_manifest.get("test_used"),
    )
    _append_check(
        checks,
        "artifact_manifest_run_split_hash",
        "PASS"
        if artifact_manifest.get("split_hash") == exp["split_manifest_hash"]
        and artifact_manifest.get("normalization_hash") == exp["normalization_hash"]
        else "FAIL",
        expected={
            "split_hash": exp["split_manifest_hash"],
            "normalization_hash": exp["normalization_hash"],
        },
        actual={
            "split_hash": artifact_manifest.get("split_hash"),
            "normalization_hash": artifact_manifest.get("normalization_hash"),
        },
    )
    for artifact_name, expected_sha in (
        ("validation_predictions.csv", exp["predictions_sha256"]),
        ("best_model.pt", exp["checkpoint_sha256"]),
        ("split_manifest.json", exp["split_manifest_file_sha256"]),
    ):
        entry = artifact_entries.get(artifact_name, {})
        _append_check(
            checks,
            f"artifact_manifest_{artifact_name}_sha256",
            "PASS" if entry.get("sha256") == expected_sha else "FAIL",
            expected=expected_sha,
            actual=entry.get("sha256"),
        )
    _append_check(
        checks,
        "config_model_M3_GRU",
        "PASS"
        if _safe_get(config, "model", "id") == exp["model_id"]
        and _safe_get(config, "model", "name") == exp["model_name"]
        else "FAIL",
        expected={"id": exp["model_id"], "name": exp["model_name"]},
        actual={
            "id": _safe_get(config, "model", "id"),
            "name": _safe_get(config, "model", "name"),
        },
    )
    config_seed = _safe_get(config, "training", "seed", default=config.get("seed"))
    _append_check(
        checks,
        "config_seed_42",
        "PASS" if config_seed == 42 else "FAIL",
        expected=42,
        actual=config_seed,
    )
    _append_check(
        checks,
        "config_split_manifest_hash",
        "PASS"
        if _safe_get(config, "data", "split_manifest_hash") == exp["split_manifest_hash"]
        else "FAIL",
        expected=exp["split_manifest_hash"],
        actual=_safe_get(config, "data", "split_manifest_hash"),
    )
    _append_check(
        checks,
        "normalization_file_hash_field",
        "PASS" if normalization.get("hash") == exp["normalization_hash"] else "FAIL",
        expected=exp["normalization_hash"],
        actual=normalization.get("hash"),
    )
    _append_check(
        checks,
        "normalization_fit_on_train_only",
        "PASS"
        if _safe_get(normalization, "metadata", "fit_on") == "train_only"
        and _safe_get(normalization, "metadata", "n_rows_fit") == 1260000
        else "FAIL",
        expected={"fit_on": "train_only", "n_rows_fit": 1260000},
        actual={
            "fit_on": _safe_get(normalization, "metadata", "fit_on"),
            "n_rows_fit": _safe_get(normalization, "metadata", "n_rows_fit"),
        },
    )

    if kaggle_summary_path is None:
        candidate = analytic_path.resolve().parent.parent / "kaggle_mission2_summary.json"
        kaggle_summary_path = candidate if candidate.is_file() else None
    if kaggle_summary_path is not None:
        summary_path = Path(kaggle_summary_path)
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        _append_check(
            checks,
            "kaggle_summary_predictions_sha256",
            "PASS"
            if summary.get("predictions_sha256") == exp["predictions_sha256"]
            else "FAIL",
            expected=exp["predictions_sha256"],
            actual=summary.get("predictions_sha256"),
        )
        _append_check(
            checks,
            "kaggle_summary_split_manifest_hash",
            "PASS"
            if summary.get("split_manifest_hash") == exp["split_manifest_hash"]
            else "FAIL",
            expected=exp["split_manifest_hash"],
            actual=summary.get("split_manifest_hash"),
        )
        constraints = summary.get("constraints") or {}
        _append_check(
            checks,
            "kaggle_summary_constraints",
            "PASS"
            if constraints.get("test_batches_accessed") is False
            and constraints.get("historical_29_34_used_for_selection") is False
            and constraints.get("causal_claim") is False
            else "FAIL",
            expected={
                "test_batches_accessed": False,
                "historical_29_34_used_for_selection": False,
                "causal_claim": False,
            },
            actual=constraints,
        )
        artifact_expected = _safe_get(summary, "artifacts", "mission2_analytic_table.parquet", "sha256")
        _append_check(
            checks,
            "kaggle_summary_analytic_table_sha256",
            "PASS"
            if artifact_expected == exp["analytic_table_sha256"]
            else "FAIL",
            expected=exp["analytic_table_sha256"],
            actual=artifact_expected,
        )
        historical_report_path = analytic_path.parent / "mission2_report.json"
        historical_markdown_path = analytic_path.parent / "mission2_report.md"
        summary_report_sha = _safe_get(summary, "artifacts", "mission2_report.json", "sha256")
        summary_markdown_sha = _safe_get(summary, "artifacts", "mission2_report.md", "sha256")
        if historical_report_path.is_file():
            actual_report_sha = sha256_file(historical_report_path)
            _append_check(
                checks,
                "kaggle_summary_historical_report_json_sha256",
                "PASS"
                if actual_report_sha == summary_report_sha
                else "FAIL",
                expected=summary_report_sha,
                actual=actual_report_sha,
                detail="Empreinte du rapport historique p23 v6 non modifié.",
            )
            historical_report = json.loads(
                historical_report_path.read_text(encoding="utf-8")
            )
            embedded_sha = _safe_get(historical_report, "outputs", "report_json", "sha256")
            if embedded_sha and embedded_sha != actual_report_sha:
                _append_check(
                    checks,
                    "historical_report_self_reference_anomaly",
                    "WARNING",
                    expected=actual_report_sha,
                    actual=embedded_sha,
                    detail=(
                        "Champ auto-référentiel outputs.report_json.sha256 incohérent "
                        "dans le JSON historique (écrit avant sa propre finalisation) ; "
                        "aucune modification du brut, anomalie documentée."
                    ),
                )
            else:
                _append_check(
                    checks,
                    "historical_report_self_reference_anomaly",
                    "PASS",
                    expected=actual_report_sha,
                    actual=embedded_sha,
                )
        if historical_markdown_path.is_file():
            actual_md_sha = sha256_file(historical_markdown_path)
            _append_check(
                checks,
                "kaggle_summary_historical_report_md_sha256",
                "PASS" if actual_md_sha == summary_markdown_sha else "FAIL",
                expected=summary_markdown_sha,
                actual=actual_md_sha,
            )
    else:
        _append_check(
            checks,
            "kaggle_summary_available",
            "INFO",
            detail="Résumé Kaggle p23 absent ou non fourni ; contrôles de synthèse non exécutés.",
        )

    if mission2_readme_path is not None:
        readme_path = Path(mission2_readme_path)
        if readme_path.is_file():
            readme_text = readme_path.read_text(encoding="utf-8")
            mentions = all(
                token in readme_text
                for token in ("M3 GRU", exp["run_id"], "Correction documentaire")
            )
            _append_check(
                checks,
                "mission2_readme_correction_M3_documented",
                "PASS" if mentions else "WARNING",
                expected="M3 GRU, run id et correction documentaire mentionnés",
                actual=str(readme_path),
            )

    counts: dict[str, int] = {}
    for item in checks:
        counts[item["status"]] = counts.get(item["status"], 0) + 1
    failures = [item for item in checks if item["status"] == "FAIL"]
    warnings = [item for item in checks if item["status"] == "WARNING"]
    overall = (
        "FAIL"
        if failures
        else ("PASS_WITH_WARNINGS" if warnings else "PASS")
    )
    return {
        "schema_version": "coenergy_mission2_provenance_audit_v1",
        "generated_at": _datetime.datetime.now(
            _datetime.UTC
        ).isoformat(timespec="seconds"),
        "scope": (
            "Audit de provenance Mission 2 complète (M3 GRU) sur validation interne "
            "1–28 ; aucun batch 29–40 ni test final accédé."
        ),
        "overall_status": overall,
        "counts": counts,
        "checks": checks,
        "failures": failures,
        "warnings": warnings,
        "known_documentation_anomalies": [
            {
                "id": "historical_report_self_reference_hash",
                "status": "WARNING",
                "description": (
                    "le champ outputs.report_json.sha256 du JSON historique p23 v6 "
                    "est auto-référentiel et diffère du SHA-256 final attesté par "
                    "kaggle_mission2_summary.json ; le brut n'est jamais modifié."
                ),
            }
        ],
        "source": {
            "run_id": exp["run_id"],
            "model_id": exp["model_id"],
            "model_name": exp["model_name"],
            "predictions_sha256": exp["predictions_sha256"],
            "checkpoint_sha256": exp["checkpoint_sha256"],
            "analytic_table_sha256": exp["analytic_table_sha256"],
            "analytic_table_path": str(analytic_path),
            "predictions_path": str(pred_path),
            "run_dir": str(run_path),
            "split_manifest_path": str(split_path),
            "split_manifest_file_sha256": exp["split_manifest_file_sha256"],
            "split_manifest_hash": exp["split_manifest_hash"],
            "normalization_hash": exp["normalization_hash"],
            "dataset_fingerprint": exp["dataset_fingerprint"],
            "git_commit": exp["git_commit"],
        },
        "analytic_table": {
            "n_rows": len(table),
            "n_columns": len(table.columns),
            "n_batches": len(batch_values),
            "batch_ids": batch_values,
            "duplicates_on_key": duplicates,
            "missing_values": missing_values,
            "hlc_pred_identity_max_abs": hlc_pred_max,
            "hlc_true_identity_max_abs": hlc_true_max,
            "residual_convention_max_abs_diff": max_error_diff,
            "row_origin": "local_row_mapped_from_validation_sequence",
        },
        "predictions_csv": {
            "n_rows": len(predictions),
            "n_columns": len(predictions.columns),
            "row_origin": "global_validation_sequence_0_139999",
        },
        "constraints": {
            "causal_claim": False,
            "test_batches_accessed": False,
            "historical_29_34_used_for_selection": False,
        },
    }


def render_provenance_markdown(audit: Mapping[str, Any]) -> str:
    """Rendu Markdown de l'audit de provenance."""

    lines = [
        "# Mission 2 — Audit de provenance (M3 GRU, validation interne 1–28)",
        "",
        f"- Généré : `{audit['generated_at']}`",
        f"- Statut global : **`{audit['overall_status']}`**",
        f"- Contrôles : `{audit['counts']}`",
        f"- Périmètre : {audit['scope']}",
        ("- Constraintes : `causal_claim=false`, `test_batches_accessed=false`, "
        "`historical_29_34_used_for_selection=false`."),
        "",
        "## Source vérifiée",
        "",
        (f"- Run : `{audit['source']['run_id']}` — `{audit['source']['model_id']}` / "
        f"`{audit['source']['model_name']}`"),
        f"- Checkpoint `best_model.pt` SHA-256 : `{audit['source']['checkpoint_sha256']}`",
        f"- Prédictions `validation_predictions.csv` SHA-256 : `{audit['source']['predictions_sha256']}`",
        f"- Table analytique SHA-256 : `{audit['source']['analytic_table_sha256']}`",
        (f"- Split `internal_v001` : fichier `{audit['source']['split_manifest_file_sha256']}` ; "
        f"manifeste `{audit['source']['split_manifest_hash']}`"),
        (f"- Normalisation : `{audit['source']['normalization_hash']}` ; "
        f"empreinte dataset `{audit['source']['dataset_fingerprint']}`"),
        f"- Commit Git : `{audit['source']['git_commit']}`",
        "",
        "## Table analytique et mapping",
        "",
        (f"- Dimensions : `{audit['analytic_table']['n_rows']} × {audit['analytic_table']['n_columns']}` ; "
        f"batches `{audit['analytic_table']['batch_ids'][0]}–{audit['analytic_table']['batch_ids'][-1]}` ; "
        f"doublons clé `{audit['analytic_table']['duplicates_on_key']}` ; "
        f"valeurs manquantes `{audit['analytic_table']['missing_values']}`."),
        (f"- Cohérence prédiction `HLC = HLC_mit + HLC_ext` max : "
        f"`{audit['analytic_table']['hlc_pred_identity_max_abs']:.3e}` ; "
        f"vérité max : `{audit['analytic_table']['hlc_true_identity_max_abs']:.3e}`."),
        (f"- Convention résidus `residual = pred - true` : écart max "
        f"`{audit['analytic_table']['residual_convention_max_abs_diff']:.3e}`."),
        (f"- Origine `row` : table analytique = ligne locale du batch "
        f"(`{audit['analytic_table']['row_origin']}`) ; CSV prédictions = index "
        f"global (`{audit['predictions_csv']['row_origin']}`)."),
        "",
        "## Contrôles",
        "",
        "| Contrôle | Statut | Attendu | Observé | Détail |",
        "|---|---|---|---|---|",
    ]
    for item in audit["checks"]:
        expected = item.get("expected")
        actual = item.get("actual")
        lines.append(
            f"| {item['name']} | {item['status']} | `{str(expected)[:160]}` | "
            f"`{str(actual)[:160]}` | {item.get('detail', '')} |"
        )
    lines += ["", "## Anomalies documentaires connues", ""]
    for item in audit.get("known_documentation_anomalies", []):
        lines.append(f"- **{item['id']}** (`{item['status']}`) : {item['description']}")
    if audit.get("failures"):
        lines += ["", "## Échecs", ""]
        for item in audit["failures"]:
            lines.append(f"- `{item['name']}` : attendu `{item.get('expected')}`, observé `{item.get('actual')}`.")
    if audit.get("warnings"):
        lines += ["", "## Avertissements", ""]
        for item in audit["warnings"]:
            lines.append(f"- `{item['name']}` : {item.get('detail', '')}")
    lines.append("")
    return "\n".join(lines)

"""Analyse de qualité du dataset de features.

Toutes les statistiques sont calculées **en streaming**, batch par batch :
le dataset complet n'est jamais matérialisé en mémoire.

- Moyennes, écarts-types, min/max, zéros et corrélations : **exacts**
  (accumulation de sommes, sommes de carrés et produits croisés en float64).
- Quantiles et taux d'abordage : estimés sur un échantillon déterministe
  (pas régulier dans chaque batch), documenté dans le rapport.

Le module ne supprime **jamais** de feature : il produit des diagnostics.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

HIGH_CORRELATION_THRESHOLD = 0.95
DEFAULT_SAMPLE_PER_BATCH = 6_000


def feature_statistics(frame: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
    """Statistiques descriptives (version en mémoire, utilisée par les tests)."""

    values = frame[list(columns)].to_numpy(dtype=np.float64)
    rows = []
    for index, name in enumerate(columns):
        column = values[:, index]
        finite = column[np.isfinite(column)]
        rows.append(
            {
                "feature": name,
                "count": int(finite.size),
                "n_nan": int(np.isnan(column).sum()),
                "n_inf": int(np.isinf(column).sum()),
                "mean": float(finite.mean()) if finite.size else float("nan"),
                "std": float(finite.std(ddof=0)) if finite.size else float("nan"),
                "min": float(finite.min()) if finite.size else float("nan"),
                "q25": float(np.quantile(finite, 0.25)) if finite.size else float("nan"),
                "median": float(np.median(finite)) if finite.size else float("nan"),
                "q75": float(np.quantile(finite, 0.75)) if finite.size else float("nan"),
                "max": float(finite.max()) if finite.size else float("nan"),
                "n_zero": int((finite == 0.0).sum()),
                "is_constant": bool(finite.size > 0 and finite.min() == finite.max()),
            }
        )
    return pd.DataFrame(rows).set_index("feature", drop=False)


def correlation_matrix(frame: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
    return frame[list(columns)].astype(np.float64).corr()


def _correlations_from_sums(
    cross: np.ndarray, sums: np.ndarray, count: int, names: Sequence[str]
) -> pd.DataFrame:
    mean = sums / count
    covariance = cross / count - np.outer(mean, mean)
    variance = np.clip(np.diag(covariance), 0.0, None)
    scale = np.sqrt(variance)
    denominator = np.outer(scale, scale)
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = np.where(denominator > 0.0, covariance / denominator, 0.0)
    corr = np.clip(corr, -1.0, 1.0)
    return pd.DataFrame(corr, index=list(names), columns=list(names))


class FeatureAccumulator:
    """Accumulateur streaming : un batch à la fois, mémoire bornée."""

    def __init__(
        self,
        feature_columns: Sequence[str],
        target_columns: Sequence[str],
        *,
        sample_per_batch: int = DEFAULT_SAMPLE_PER_BATCH,
    ) -> None:
        self.feature_columns = list(feature_columns)
        self.target_columns = list(target_columns)
        self.columns = self.feature_columns + self.target_columns
        self.sample_per_batch = int(sample_per_batch)
        size = len(self.columns)
        self.count = 0
        self.sums = np.zeros(size, dtype=np.float64)
        self.sumsq = np.zeros(size, dtype=np.float64)
        self.cross = np.zeros((size, size), dtype=np.float64)
        self.mins = np.full(size, np.inf, dtype=np.float64)
        self.maxs = np.full(size, -np.inf, dtype=np.float64)
        self.n_zero = np.zeros(len(self.feature_columns), dtype=np.int64)
        self.batch_means: dict[int, pd.Series] = {}
        self._samples: list[np.ndarray] = []

    def add_frame(self, batch_id: int, frame: pd.DataFrame) -> None:
        values = frame[self.columns].to_numpy(dtype=np.float64)
        if not np.isfinite(values).all():  # garde-fou : le pipeline amont valide déjà
            raise ValueError(f"batch {batch_id}: valeurs non finies dans l'analyse qualité")

        self.count += values.shape[0]
        self.sums += values.sum(axis=0)
        self.sumsq += np.square(values).sum(axis=0)
        self.cross += values.T @ values
        self.mins = np.minimum(self.mins, values.min(axis=0))
        self.maxs = np.maximum(self.maxs, values.max(axis=0))
        self.n_zero += np.count_nonzero(values[:, : len(self.feature_columns)] == 0.0, axis=0)
        self.batch_means[batch_id] = pd.Series(
            values[:, : len(self.feature_columns)].mean(axis=0),
            index=self.feature_columns,
        )

        take = min(self.sample_per_batch, values.shape[0])
        indices = np.linspace(0, values.shape[0] - 1, take).astype(np.int64)
        self._samples.append(values[indices])

    def _sample(self) -> np.ndarray:
        if not self._samples:
            return np.empty((0, len(self.columns)), dtype=np.float64)
        return np.vstack(self._samples)

    def statistics(self) -> pd.DataFrame:
        if self.count == 0:
            raise ValueError("Aucune donnée accumulée.")
        mean = self.sums / self.count
        variance = np.clip(self.sumsq / self.count - np.square(mean), 0.0, None)
        std = np.sqrt(variance)
        sample = self._sample()[:, : len(self.feature_columns)]
        q25, median, q75 = np.quantile(sample, [0.25, 0.5, 0.75], axis=0)
        iqr = q75 - q25
        lower = q25 - 1.5 * iqr
        upper = q75 + 1.5 * iqr
        outliers = ((sample < lower) | (sample > upper)).sum(axis=0)
        sample_size = sample.shape[0] if sample.size else 1

        rows = []
        for index, name in enumerate(self.feature_columns):
            rows.append(
                {
                    "feature": name,
                    "count": int(self.count),
                    "mean": float(mean[index]),
                    "std": float(std[index]),
                    "min": float(self.mins[index]),
                    "q25": float(q25[index]),
                    "median": float(median[index]),
                    "q75": float(q75[index]),
                    "max": float(self.maxs[index]),
                    "n_zero": int(self.n_zero[index]),
                    "outlier_rate_sample": float(outliers[index] / sample_size),
                    "is_constant": bool(self.mins[index] == self.maxs[index]),
                }
            )
        return pd.DataFrame(rows).set_index("feature", drop=False)

    def feature_correlations(self) -> pd.DataFrame:
        return _correlations_from_sums(self.cross, self.sums, self.count, self.columns).loc[
            self.feature_columns, self.feature_columns
        ]

    def target_correlations(self) -> pd.DataFrame:
        return _correlations_from_sums(self.cross, self.sums, self.count, self.columns).loc[
            self.feature_columns, self.target_columns
        ]

    def global_mean(self) -> pd.Series:
        return pd.Series(
            (self.sums / self.count)[: len(self.feature_columns)], index=self.feature_columns
        )

    def global_std(self) -> pd.Series:
        mean = self.sums / self.count
        variance = np.clip(self.sumsq / self.count - np.square(mean), 0.0, None)
        return pd.Series(np.sqrt(variance)[: len(self.feature_columns)], index=self.feature_columns)

    def per_batch_means(self) -> pd.DataFrame:
        return pd.DataFrame(self.batch_means).T.sort_index()


def high_correlation_pairs(
    correlations: pd.DataFrame,
    *,
    threshold: float = HIGH_CORRELATION_THRESHOLD,
) -> list[dict]:
    """Paires ``|r| >= threshold`` (diagnostic, aucune suppression)."""

    columns = list(correlations.columns)
    pairs = []
    for i, left in enumerate(columns):
        for right in columns[i + 1 :]:
            value = float(correlations.loc[left, right])
            if np.isfinite(value) and abs(value) >= threshold:
                pairs.append({"feature_a": left, "feature_b": right, "pearson_r": value})
    return sorted(pairs, key=lambda item: -abs(item["pearson_r"]))


def feature_target_correlations(
    frame: pd.DataFrame,
    columns: Sequence[str],
    targets: Sequence[str],
) -> pd.DataFrame:
    values = frame[list(columns) + list(targets)].astype(np.float64)
    return values.corr().loc[list(columns), list(targets)]


def per_batch_means(
    frames: Iterable[tuple[int, pd.DataFrame]],
    columns: Sequence[str],
) -> pd.DataFrame:
    rows = {}
    for batch_id, frame in frames:
        rows[batch_id] = frame[list(columns)].mean(numeric_only=True)
    return pd.DataFrame(rows).T.sort_index()


def per_batch_drift(
    batch_means: pd.DataFrame,
    global_means: pd.Series,
    global_std: pd.Series,
) -> pd.DataFrame:
    """Écart inter-batchs en unités d'écart-type global (z-score des moyennes)."""

    scale = global_std.replace(0.0, np.nan)
    return (batch_means - global_means) / scale


def summarize_drift(drift: pd.DataFrame) -> pd.DataFrame:
    absolute = drift.abs()

    def _argmax(column: pd.Series):
        return column.idxmax() if column.notna().any() else None

    return pd.DataFrame(
        {
            "max_abs_z": absolute.max(),
            "batch_of_max": absolute.apply(_argmax),
            "mean_abs_z": absolute.mean(),
        }
    )


def build_quality_report(
    *,
    stats: pd.DataFrame,
    high_corr: Sequence[dict],
    drift_summary: pd.DataFrame,
    target_correlations: pd.DataFrame,
    n_rows: int,
    n_batches: int,
    feature_version: str,
    dataset_version: str,
) -> str:
    """Rapport qualité en Markdown (artefact ``quality_report.md``)."""

    constants = stats[stats["is_constant"]]["feature"].tolist()
    nan_total = int(stats["n_nan"].sum()) if "n_nan" in stats else 0
    inf_total = int(stats["n_inf"].sum()) if "n_inf" in stats else 0
    drift_sorted = drift_summary.sort_values("max_abs_z", ascending=False).head(10)

    lines = [
        "# Rapport qualité — features",
        "",
        f"- Dataset : `{dataset_version}`",
        f"- Features : `{feature_version}` ({len(stats)} features)",
        f"- Lignes analysées : {n_rows:,} ({n_batches} batchs)",
        "- Moyennes, écarts-types, min/max et corrélations : calcul exact en streaming.",
        "- Quantiles et taux d'abordage : échantillon déterministe par batch.",
        "",
        "## Intégrité",
        "",
        f"- Valeurs manquantes (NaN) : **{nan_total}**",
        f"- Valeurs infinies : **{inf_total}**",
        f"- Features constantes : **{len(constants)}**" + (f" — {constants}" if constants else ""),
        "",
        "## Paires fortement corrélées (|r| ≥ 0.95)",
        "",
    ]
    if high_corr:
        lines += ["| Feature A | Feature B | Pearson r |", "|---|---|---|"]
        lines += [
            f"| `{pair['feature_a']}` | `{pair['feature_b']}` | {pair['pearson_r']:.4f} |"
            for pair in high_corr
        ]
        lines += ["", "> Signalées pour étude, **conservées** dans le dataset."]
    else:
        lines.append("Aucune paire au-dessus du seuil.")

    lines += [
        "",
        "## Dérive inter-batchs (10 features les plus instables)",
        "",
        "| Feature | max |z| | Batch | moyenne |z| |",
        "|---|---|---|---|",
    ]
    for name, row in drift_sorted.iterrows():
        max_abs = "n/a" if pd.isna(row["max_abs_z"]) else f"{row['max_abs_z']:.3f}"
        mean_abs = "n/a" if pd.isna(row["mean_abs_z"]) else f"{row['mean_abs_z']:.3f}"
        batch = "n/a" if pd.isna(row["batch_of_max"]) else int(row["batch_of_max"])
        lines.append(f"| `{name}` | {max_abs} | {batch} | {mean_abs} |")

    lines += [
        "",
        "## Features les plus liées aux cibles",
        "",
        "| Feature | Cible | Pearson r |",
        "|---|---|---|",
    ]
    stacked = (
        target_correlations.stack()
        .rename("r")
        .reset_index()
        .rename(columns={"level_0": "feature", "level_1": "target"})
    )
    stacked["abs_r"] = stacked["r"].abs()
    for _, row in stacked.sort_values("abs_r", ascending=False).head(15).iterrows():
        lines.append(f"| `{row['feature']}` | `{row['target']}` | {row['r']:.4f} |")

    lines += [
        "",
        "## Décisions",
        "",
        "- Aucune feature supprimée sur la base des corrélations (règle du brief).",
        "- Les cibles ne sont pas normalisées (décision reportée au Sprint 4).",
        "",
    ]
    return "\n".join(lines)


def make_figures(
    stats: pd.DataFrame,
    correlations: pd.DataFrame,
    target_correlations: pd.DataFrame,
    drift: pd.DataFrame,
    output_dir: str | Path,
    *,
    max_features: int = 30,
) -> list[Path]:
    """Génère les figures de diagnostic et retourne leurs chemins."""

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    names = list(stats.index)[:max_features]

    fig, ax = plt.subplots(figsize=(10, 8))
    ax.barh(range(len(names)), stats.loc[names, "mean"].to_numpy())
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=7)
    ax.set_xlabel("Moyenne")
    ax.set_title("Moyenne par feature")
    fig.tight_layout()
    path = output / "feature_means.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    paths.append(path)

    fig, ax = plt.subplots(figsize=(10, 8))
    mean = stats.loc[names, "mean"].replace(0.0, np.nan).abs()
    ratio = (stats.loc[names, "std"] / mean).replace([np.inf, -np.inf], np.nan)
    ax.barh(range(len(names)), ratio.to_numpy())
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=7)
    ax.set_xlabel("std / |mean|")
    ax.set_title("Dispersion relative par feature")
    fig.tight_layout()
    path = output / "feature_dispersion.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    paths.append(path)

    fig, ax = plt.subplots(figsize=(11, 9))
    image = ax.imshow(correlations.to_numpy(), vmin=-1, vmax=1, cmap="coolwarm")
    ax.set_xticks(range(len(correlations.columns)))
    ax.set_yticks(range(len(correlations.columns)))
    ax.set_xticklabels(correlations.columns, rotation=90, fontsize=6)
    ax.set_yticklabels(correlations.columns, fontsize=6)
    ax.set_title("Corrélations entre features")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    path = output / "feature_correlations.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    paths.append(path)

    fig, ax = plt.subplots(figsize=(8, 10))
    image = ax.imshow(target_correlations.to_numpy(), vmin=-1, vmax=1, cmap="coolwarm")
    ax.set_xticks(range(target_correlations.shape[1]))
    ax.set_yticks(range(target_correlations.shape[0]))
    ax.set_xticklabels(target_correlations.columns, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(target_correlations.index, fontsize=6)
    ax.set_title("Corrélations features / cibles")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    path = output / "feature_target_correlations.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    paths.append(path)

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.boxplot([drift[column].dropna().to_numpy() for column in drift.columns], showfliers=False)
    ax.set_xticks(range(1, len(drift.columns) + 1))
    ax.set_xticklabels(drift.columns, rotation=90, fontsize=6)
    ax.set_ylabel("z-score de la moyenne du batch")
    ax.set_title("Dérive inter-batchs")
    fig.tight_layout()
    path = output / "batch_drift.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    paths.append(path)

    return paths


__all__ = [
    "DEFAULT_SAMPLE_PER_BATCH",
    "HIGH_CORRELATION_THRESHOLD",
    "FeatureAccumulator",
    "build_quality_report",
    "correlation_matrix",
    "feature_statistics",
    "feature_target_correlations",
    "high_correlation_pairs",
    "make_figures",
    "per_batch_drift",
    "per_batch_means",
    "summarize_drift",
]

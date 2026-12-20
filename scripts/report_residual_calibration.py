#!/usr/bin/env python
"""P9 — Rapport descriptif de calibration/résidus (lecture seule par défaut).

Le script ne modifie jamais le run analysé et n'ajuste aucun calibrateur
post-hoc. ``--dry-run`` (défaut) valide les entrées et imprime le plan sans
écrire. ``--execute`` écrit uniquement dans ``--output-dir``.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

import numpy as np

from coenergy.data.schema import TARGET_LABELS, TARGET_UNITS
from coenergy.evaluation.calibration import (
    POSTHOC_CALIBRATION_POLICY,
    residual_diagnostics,
)


class CalibrationReportError(RuntimeError):
    """Run ou configuration de rapport invalide."""


def load_predictions_csv(path: str | Path) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], np.ndarray | None]:
    source = Path(path)
    if not source.is_file():
        raise CalibrationReportError(f"Prédictions introuvables : {source}")
    with source.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader, None)
        rows = list(reader)
    if header is None or not rows:
        raise CalibrationReportError("CSV de prédictions vide ou sans en-tête.")
    columns = {name: index for index, name in enumerate(header)}
    try:
        for target in TARGET_LABELS:
            if f"true_{target}" not in columns or f"pred_{target}" not in columns:
                raise KeyError(target)
    except KeyError as exc:
        raise CalibrationReportError(f"Colonne manquante pour la cible {exc.args[0]}.") from exc
    truths = {
        target: np.asarray([float(row[columns[f"true_{target}"]]) for row in rows], dtype=np.float64)
        for target in TARGET_LABELS
    }
    predictions = {
        target: np.asarray([float(row[columns[f"pred_{target}"]]) for row in rows], dtype=np.float64)
        for target in TARGET_LABELS
    }
    batch_ids = None
    if "batch_id" in columns:
        batch_ids = np.asarray(
            [int(row[columns["batch_id"]]) for row in rows], dtype=np.int64
        )
        if any(int(value) in range(35, 41) for value in np.unique(batch_ids)):
            raise PermissionError("Prédictions contenant un batch de test 35–40 : refus.")
    return predictions, truths, batch_ids


def _sanitize_non_finite(value: Any) -> Any:
    """Remplace les flottants non finis par null pour un JSON strictement conforme."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {key: _sanitize_non_finite(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_sanitize_non_finite(item) for item in value]
    return value


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Rapport calibration et résidus — P9",
        "",
        f"- Généré le : {report['generated_at']}",
        f"- Run : `{report['run_dir']}`",
        f"- Convention : `{report['sign_convention']}`",
        f"- Calibration post-hoc : {report['posthoc_calibration_policy']}",
        "- Aucun accès aux batches 35–40 ; aucun artefact historique modifié.",
        "",
        "## Métriques par cible",
        "",
        "| Cible | Unité | MAE | RMSE | R² | Biais | NMBE (%) | Pente OLS | Ordonnée |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for target in TARGET_LABELS:
        stats = report["per_target"][target]

        def fmt(key: str, _stats: dict[str, Any] = stats) -> str:
            value = _stats.get(key)
            return f"{value:.6g}" if isinstance(value, (int, float)) and np.isfinite(value) else "n.d."

        lines.append(
            f"| {target} | {TARGET_UNITS[target]} | {fmt('mae')} | {fmt('rmse')} | "
            f"{fmt('r2')} | {fmt('bias')} | {fmt('nmbe')} | {fmt('ols_slope')} | {fmt('ols_intercept')} |"
        )
    lines.extend([
        "",
        "## Limites",
        "",
        "- Les statistiques sont descriptives et ne prouvent ni causalité ni identifiabilité.",
        "- Aucun calibrateur post-hoc n'est ajusté sur les données rapportées.",
        "- Si `batch_id` est absent, aucune conclusion par batch n'est produite.",
        "",
    ])
    return "\n".join(lines)


def run_report(
    run_dir: str | Path,
    output_dir: str | Path,
    *,
    dry_run: bool = True,
) -> dict[str, Any]:
    root = Path(run_dir)
    predictions_path = root / "validation_predictions.csv"
    predictions, truths, batch_ids = load_predictions_csv(predictions_path)
    summary_path = root / "evaluation_summary.json"
    evaluation_summary = (
        json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else {}
    )
    report = residual_diagnostics(predictions, truths, batch_id=batch_ids)
    report.update(
        {
            "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "run_dir": str(root),
            "source_predictions": str(predictions_path),
            "n_rows": int(np.asarray(truths["HLC"]).size),
            "has_batch_id": batch_ids is not None,
            "evaluation_summary_split": evaluation_summary.get("split"),
            "evaluation_summary_test_used": evaluation_summary.get("test_used"),
            "dry_run": bool(dry_run),
        }
    )
    if dry_run:
        return report
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    sanitized = _sanitize_non_finite(report)
    non_finite_fields = sorted(
        {
            f"{target}.{key}"
            for target, stats in report.get("per_target", {}).items()
            for key, value in stats.items()
            if isinstance(value, float) and not math.isfinite(value)
        }
    )
    sanitized["non_finite_fields_replaced_with_null"] = non_finite_fields
    (destination / "calibration_summary.json").write_text(
        json.dumps(sanitized, indent=2, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    (destination / "calibration_report.md").write_text(render_markdown(report), encoding="utf-8")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(2, 3, figsize=(12, 7))
    for axis, target in zip(axes.reshape(-1), TARGET_LABELS):
        true = truths[target]
        pred = predictions[target]
        indices = np.linspace(0, max(len(true) - 1, 0), min(len(true), 2000), dtype=int)
        axis.scatter(true[indices], pred[indices], s=3, alpha=0.4)
        if len(true) > 1:
            low, high = float(true.min()), float(true.max())
            axis.plot([low, high], [low, high], color="black", linewidth=1)
        axis.set_title(f"{target} ({TARGET_UNITS[target]})")
        axis.set_xlabel("Vérité physique")
        axis.set_ylabel("Prédiction physique")
    figure.suptitle("Calibration descriptive — r = pred - true (aucun calibrateur post-hoc)")
    figure.tight_layout()
    figure.savefig(destination / "calibration_curves.png", dpi=120)
    plt.close(figure)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("reports/analysis/calibration"))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    if args.dry_run and args.execute:
        print("ERREUR : --dry-run et --execute sont exclusifs.", file=sys.stderr)
        return 2
    try:
        report = run_report(args.run_dir, args.output_dir, dry_run=not args.execute)
    except (CalibrationReportError, PermissionError, ValueError, OSError) as exc:
        print(f"ERREUR : {exc}", file=sys.stderr)
        return 2
    print(json.dumps({"dry_run": not args.execute, "run_dir": report["run_dir"], "n_rows": report["n_rows"], "has_batch_id": report["has_batch_id"], "posthoc_calibration_policy": POSTHOC_CALIBRATION_POLICY}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

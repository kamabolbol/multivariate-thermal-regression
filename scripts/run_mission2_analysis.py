#!/usr/bin/env python
"""Mission 2 — analyse du modèle d'erreur sur validation interne 1–28.

Mode par défaut : ``--dry-run`` (aucune donnée chargée, aucun fichier écrit).
Mode ``--execute`` : lit les prédictions internes et les batches 1–28
uniquement, construit la table analytique à clé ``(batch_id, row)``, décrit
les erreurs et évalue des modèles d'erreur par séparation de batches.
Les batches 29–34 et 35–40 ne sont jamais utilisés.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

import numpy as np
import pandas as pd

from coenergy.data.internal_splits import (
    selection_from_manifest_with_data,
    validate_internal_split,
)
from coenergy.data.loader import load_batch
from coenergy.data.schema import TARGET_LABELS
from coenergy.data.series_dataset import extract_batch_arrays, resolve_batch_path
from coenergy.evaluation.mission2 import (
    FEATURE_NAMES,
    Mission2Error,
    assemble_analytic_table,
    build_error_models,
    descriptive_error_summary,
    render_mission2_markdown,
    series_row_features,
    solicitation_row_features,
)


class Mission2CLIError(RuntimeError):
    """Erreur d'exécution du CLI Mission 2."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve(path: str | Path) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else PROJECT_ROOT / candidate


def _resolve_optional(path: str | Path | None) -> Path | None:
    return None if path is None else _resolve(path)


def build_plan(args: argparse.Namespace) -> dict[str, Any]:
    manifest_path = _resolve(args.split_manifest)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    validate_internal_split(manifest)
    if list(manifest.get("source_batches", [])) != list(range(1, 29)):
        raise Mission2CLIError("Le manifeste doit couvrir strictement les batches 1–28.")
    if manifest.get("test_batches_accessed") is not False:
        raise Mission2CLIError("Le manifeste doit déclarer test_batches_accessed=false.")
    if not 1 <= args.fit_batch_max < args.eval_batch_min <= 28:
        raise Mission2CLIError("Bornes de séparation invalides (1 <= fit < eval <= 28).")
    return {
        "schema_version": "coenergy_mission2_plan_v1",
        "dry_run": True,
        "split_manifest": str(manifest_path),
        "split_manifest_hash": manifest.get("hash"),
        "predictions": None if args.predictions is None else str(_resolve(args.predictions)),
        "data_dir": None if args.data_dir is None else str(_resolve(args.data_dir)),
        "output_dir": str(_resolve(args.output_dir)),
        "feature_names": list(FEATURE_NAMES),
        "targets": list(TARGET_LABELS),
        "fit_batches": list(range(1, args.fit_batch_max + 1)),
        "eval_batches": list(range(args.eval_batch_min, 29)),
        "historical_29_34_used": False,
        "test_batches_used": False,
        "seed": int(args.seed),
        "causal_claim": False,
    }


def execute(args: argparse.Namespace) -> dict[str, Any]:
    plan = build_plan(args)
    predictions_path = Path(plan["predictions"])
    data_dir = Path(plan["data_dir"])
    output_dir = Path(plan["output_dir"])
    if not predictions_path.is_file():
        raise Mission2CLIError(f"Prédictions introuvables : {predictions_path}")
    frame = pd.read_csv(predictions_path)
    required = ["batch_id", "row"]
    for target in TARGET_LABELS:
        required.extend([f"true_{target}", f"pred_{target}"])
    missing = [name for name in required if name not in frame.columns]
    if missing:
        raise Mission2CLIError(f"Colonnes de prédictions manquantes : {missing}")
    batch_ids = sorted(int(value) for value in frame["batch_id"].unique())
    if set(batch_ids) - set(range(1, 29)):
        raise PermissionError(f"Batches hors 1–28 interdits : {sorted(set(batch_ids) - set(range(1, 29)))}")

    manifest = json.loads(_resolve(args.split_manifest).read_text(encoding="utf-8"))
    validate_internal_split(manifest)
    if args.predictions_row_origin == "validation_sequence":
        _, val_selection = selection_from_manifest_with_data(manifest, data_dir)
        if val_selection is None:
            raise Mission2CLIError(
                "Le split par batches entiers ne permet pas une origine validation_sequence."
            )
        val_rows_by_batch = {
            batch_id: sorted(int(v) for v in rows) for batch_id, rows in val_selection.items()
        }
        val_global_offsets: dict[int, int] = {}
        _offset = 0
        for _batch_id in sorted(int(v) for v in manifest.get("source_batches", [])):
            if _batch_id in val_rows_by_batch:
                val_global_offsets[_batch_id] = _offset
                _offset += len(val_rows_by_batch[_batch_id])
        expected_total = sum(len(rows) for rows in val_rows_by_batch.values())
        if _offset != expected_total:
            raise Mission2CLIError("Incohérence de décompte des lignes de validation.")
    elif args.predictions_row_origin == "local_row":
        val_rows_by_batch = None
        val_global_offsets = {}
    else:
        raise Mission2CLIError(f"Origine de row inconnue : {args.predictions_row_origin!r}.")

    feature_frames: list[pd.DataFrame] = []
    mapped_rows = frame["row"].astype(np.int64).to_numpy(copy=True)
    batch_values = frame["batch_id"].astype(np.int64).to_numpy()
    for batch_id in batch_ids:
        subset = frame.loc[frame["batch_id"].astype(int) == batch_id].reset_index(drop=True)
        batch_path = resolve_batch_path(data_dir, batch_id)
        batch = load_batch(batch_id, batch_path.parent, allow_test=False)
        raw = extract_batch_arrays(batch, batch_id)
        series = raw.series.detach().cpu().numpy() if hasattr(raw.series, "detach") else np.asarray(raw.series)
        raw_rows = subset["row"].to_numpy(dtype=np.int64)
        if raw_rows.size == 0:
            continue
        if val_rows_by_batch is not None:
            expected = val_rows_by_batch.get(batch_id, [])
            if raw_rows.size != len(expected):
                raise Mission2CLIError(
                    f"Nombre de lignes de prédiction incohérent avec le split pour le batch {batch_id} : "
                    f"{raw_rows.size} ≠ {len(expected)}."
                )
            offset = val_global_offsets[batch_id]
            sequence_index = raw_rows - offset
            if sequence_index.min() < 0 or sequence_index.max() >= len(expected):
                raise Mission2CLIError(
                    f"Index séquentiel de validation hors bornes pour le batch {batch_id} "
                    f"(offset attendu {offset})."
                )
            if len(np.unique(sequence_index)) != sequence_index.size:
                raise Mission2CLIError(
                    f"Index séquentiel de validation dupliqué pour le batch {batch_id}."
                )
            rows = np.asarray(expected, dtype=np.int64)[sequence_index]
        else:
            rows = raw_rows
        if rows.min() < 0 or rows.max() >= series.shape[0]:
            raise Mission2CLIError(f"Lignes hors bornes pour le batch {batch_id}.")
        selected = series[rows]
        features = series_row_features(selected)
        solicitation = np.asarray(batch.solicitation, dtype=np.float64)
        if solicitation.shape[0] != series.shape[0]:
            raise Mission2CLIError("Dimensions de sollicitation incohérentes avec les séries.")
        sol_features = solicitation_row_features(
            solicitation[rows], list(getattr(batch, "solicitation_field_names", []) or [])
        )
        feature_frames.append(pd.DataFrame({
            "batch_id": np.full(rows.size, batch_id, dtype=np.int64),
            "row": rows,
            **features,
            **sol_features,
        }))
        mask = batch_values == batch_id
        if int(mask.sum()) != rows.size:
            raise Mission2CLIError(f"Incohérence de comptage pour le batch {batch_id}.")
        mapped_rows[mask] = rows
    frame["row"] = mapped_rows

    table = assemble_analytic_table(frame, feature_frames)
    summary = descriptive_error_summary(table)
    error_models = build_error_models(
        table,
        fit_batch_max=args.fit_batch_max,
        eval_batch_min=args.eval_batch_min,
        seed=args.seed,
        include_hist_gradient=not args.no_hist_gradient,
    )
    report: dict[str, Any] = {
        "schema_version": "coenergy_mission2_analysis_v1",
        "execution_status": "EXECUTED_REAL_INTERNAL_SPLIT",
        "plan": plan,
        "dataset_split_manifest_hash": plan["split_manifest_hash"],
        "predictions_sha256": _sha256(predictions_path),
        "n_rows": len(table),
        "hlc_consistency_max_abs_error": float(table.attrs.get("hlc_consistency_max_abs_error", 0.0)),
        "feature_names": list(FEATURE_NAMES),
        "join_key": ["batch_id", "row"],
        "predictions_row_origin": args.predictions_row_origin,
        "duplicates_on_join_key": 0,
        "missing_values": int(table[list(FEATURE_NAMES)].isna().sum().sum()),
        "descriptive": summary,
        "error_models": error_models,
        "limits": [
            "Analyse limitée au split interne 1–28 (validation row_random) ; aucune généralisation au test.",
            f"Séparation du modèle d'erreur par batches internes (fit <= {args.fit_batch_max}, eval >= {args.eval_batch_min}), sans réentraîner le modèle thermique.",
            "Corrélations et coefficients sont descriptifs, sans interprétation causale.",
            "Les batches 29–34 ne sont pas utilisés ; les batches 35–40 ne sont jamais accédés.",
            "DuckDB non requis : pandas/NumPy/SciPy suffisent à cette échelle (140000 lignes, 18 caractéristiques).",
        ],
        "test_batches_accessed": False,
        "historical_29_34_used_for_selection": False,
        "causal_claim": False,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = output_dir / "mission2_analytic_table.parquet"
    table.to_parquet(parquet_path, index=False)
    report["analytic_table"] = {
        "path": str(parquet_path),
        "size_bytes": parquet_path.stat().st_size,
        "sha256": _sha256(parquet_path),
    }
    report_path = output_dir / "mission2_report.json"
    markdown_path = output_dir / "mission2_report.md"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    markdown_path.write_text(render_mission2_markdown(report), encoding="utf-8")
    sample_path = output_dir / "mission2_analytic_table_sample.csv"
    table.head(2000).to_csv(sample_path, index=False)
    report["outputs"] = {
        "report_json": {"path": str(report_path), "sha256": _sha256(report_path)},
        "report_markdown": {"path": str(markdown_path), "sha256": _sha256(markdown_path)},
        "sample_csv": {"path": str(sample_path), "sha256": _sha256(sample_path)},
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-manifest", type=Path, default=PROJECT_ROOT / "configs/splits/internal_v001.json")
    parser.add_argument("--predictions", type=Path, default=None)
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "reports/mission2")
    parser.add_argument("--fit-batch-max", type=int, default=22)
    parser.add_argument("--eval-batch-min", type=int, default=23)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--predictions-row-origin",
        choices=("validation_sequence", "local_row"),
        default="validation_sequence",
        help=(
            "Origine de la colonne row du CSV de prédictions : index séquentiel "
            "dans la sélection de validation (sortie du moteur séries) ou ligne locale du batch."
        ),
    )
    parser.add_argument("--no-hist-gradient", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--execute", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.dry_run and args.execute:
        print("ERREUR : --dry-run et --execute sont exclusifs.", file=sys.stderr)
        return 2
    try:
        if not args.execute:
            plan = build_plan(args)
            print(json.dumps(plan, ensure_ascii=False, indent=2, sort_keys=True))
            return 0
        if args.predictions is None or args.data_dir is None:
            raise Mission2CLIError("--predictions et --data-dir sont requis avec --execute.")
        report = execute(args)
        print(json.dumps({
            "execution_status": report["execution_status"],
            "n_rows": report["n_rows"],
            "outputs": report["outputs"],
            "eval_batches": report["error_models"]["eval_batches"],
        }, ensure_ascii=False, indent=2, sort_keys=True))
        return 0
    except (OSError, ValueError, KeyError, Mission2Error, Mission2CLIError) as exc:
        print(f"ERREUR : {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

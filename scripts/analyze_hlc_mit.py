#!/usr/bin/env python
"""P1 — Diagnostic reproductible `HLC_mit` à partir d'artefacts de run.

Le script est strictement en lecture sur les artefacts fournis et n'écrit que
dans ``--output-dir``. Il ne lit aucun batch de test 35–40. Les statistiques
sont descriptives et distinction explicite est faite entre :

- faits mesurés sur le run fourni ;
- provenance historique (29–34 : comparaison descriptive uniquement) ;
- hypothèses non démontrées (aucune conclusion d'identifiabilité causale).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

# Permet l'exécution depuis un checkout sans installation éditable.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from coenergy.data.internal_splits import validate_internal_split
from coenergy.data.schema import TARGET_LABELS, TARGET_UNITS
from coenergy.evaluation.diagnostics import (
    input_target_correlations,
    summarize_target_diagnostics,
)


class HLCMitAnalysisError(ValueError):
    """Artefacts d'analyse absents, illisibles ou incohérents."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _finite_or_none(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {str(k): _finite_or_none(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite_or_none(v) for v in value]
    if isinstance(value, (np.floating, np.integer)):
        return _finite_or_none(value.item())
    return value


def _load_json(path: str | Path) -> dict[str, Any]:
    source = Path(path)
    if not source.is_file():
        raise HLCMitAnalysisError(f"Fichier JSON introuvable : {source}")
    payload = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise HLCMitAnalysisError(f"JSON non mapping : {source}")
    return payload


def load_run_predictions(run_dir: str | Path) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, Any]]:
    """Charge ``validation_predictions.csv`` (lecture seule, sans batchs)."""

    root = Path(run_dir)
    path = root / "validation_predictions.csv"
    if not path.is_file():
        raise HLCMitAnalysisError(f"Prédictions absentes : {path}")
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader, None)
        if header is None:
            raise HLCMitAnalysisError("CSV de prédictions vide.")
        rows = list(reader)
    if not rows:
        raise HLCMitAnalysisError("CSV de prédictions sans lignes.")
    header = [str(value) for value in header]
    try:
        target_columns: list[tuple[str, tuple[int, int]]] = []
        for target in TARGET_LABELS:
            true_index = header.index(f"true_{target}")
            pred_index = header.index(f"pred_{target}")
            target_columns.append((target, (true_index, pred_index)))
    except ValueError as exc:
        raise HLCMitAnalysisError(f"Colonnes de prédictions manquantes : {exc}") from exc

    truths: dict[str, np.ndarray] = {}
    predictions: dict[str, np.ndarray] = {}
    batch_ids: np.ndarray | None = None
    for target, (true_index, pred_index) in target_columns:
        truths[target] = np.asarray([float(row[true_index]) for row in rows], dtype=np.float64)
        predictions[target] = np.asarray([float(row[pred_index]) for row in rows], dtype=np.float64)
    if "batch_id" in header:
        batch_index = header.index("batch_id")
        batch_ids = np.asarray([int(row[batch_index]) for row in rows], dtype=np.int64)
    metadata = {
        "predictions_path": str(path),
        "predictions_sha256": _sha256(path),
        "n_rows": len(rows),
        "header": header,
        "has_batch_id": batch_ids is not None,
        "batch_ids": sorted(int(value) for value in np.unique(batch_ids))
        if batch_ids is not None
        else None,
    }
    if batch_ids is not None and {
        int(value) for value in np.unique(batch_ids)
    } & set(range(35, 41)):
        raise HLCMitAnalysisError("Prédictions contenant un batch de test 35–40 : refus.")
    return predictions, truths, metadata


def _load_historical_summary(path: str | Path | None) -> dict[str, Any] | None:
    if path is None:
        return None
    return _load_json(path)


def _historical_reference(summary: Mapping[str, Any]) -> dict[str, Any]:
    """Extrait les faits historiques F1 sans inventer de valeurs absentes."""

    decomposition = summary.get("hlc_residual_decomposition")
    focus = summary.get("hlc_mit_focus")
    return {
        "identity": summary.get("identity"),
        "audit": summary.get("audit"),
        "hlc_residual_decomposition": decomposition,
        "hlc_mit_focus": focus,
        "per_target": summary.get("per_target"),
        "sign_convention": "r = pred - true ; bias = mean(r) ; NMBE = 100*sum(true-pred)/sum(true)",
        "status": "faits historiques F1 (M2-30E, validation 29–34 descriptive, mono-seed)",
    }


def analyze_hlc_mit(
    run_dir: str | Path | None = None,
    *,
    split_manifest: Mapping[str, Any] | str | Path | None = None,
    historical_summary: Mapping[str, Any] | str | Path | None = None,
    inputs_npz: str | Path | None = None,
) -> dict[str, Any]:
    """Construit le diagnostic décrit sans prétendre à une preuve causale."""

    manifest_hash: str | None = None
    manifest_summary: dict[str, Any] | None = None
    if split_manifest is not None:
        manifest = (
            json.loads(Path(split_manifest).read_text(encoding="utf-8"))
            if not isinstance(split_manifest, Mapping)
            else dict(split_manifest)
        )
        validate_internal_split(manifest)
        manifest_hash = str(manifest["hash"])
        manifest_summary = {
            "hash": manifest_hash,
            "strategy": manifest["strategy"],
            "seed": manifest["seed"],
            "n_train_rows": manifest["n_train_rows"],
            "n_val_rows": manifest["n_val_rows"],
            "source_batches": manifest["source_batches"],
            "split_version": manifest["split_version"],
            "note": (
                "Le manifeste décrit le split interne 1–28 pour les nouveaux runs ; "
                "il ne transforme pas rétroactivement une validation historique 29–34 "
                "en validation indépendante."
            ),
        }

    summary: dict[str, Any] | None = None
    provenance: dict[str, Any] = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "sign_convention": "r = pred - true ; bias = mean(r) ; NMBE = 100*sum(true-pred)/sum(true)",
    }
    per_target: dict[str, Any] | None = None
    deciles: dict[str, Any] | None = None
    tails: dict[str, Any] | None = None
    accounting: dict[str, Any] | None = None
    correlations: dict[str, Any] | None = None
    historical_reference: dict[str, Any] | None = None

    if historical_summary is not None:
        historical_payload = (
            dict(historical_summary)
            if isinstance(historical_summary, Mapping)
            else _load_json(historical_summary)
        )
        historical_reference = _historical_reference(historical_payload)
        provenance["historical_summary"] = {
            "identity": historical_payload.get("identity"),
            "audit": historical_payload.get("audit"),
            "path": (
                str(historical_summary)
                if not isinstance(historical_summary, Mapping)
                else "mapping"
            ),
            "note": "Statistiques historiques F1 (M2-30E) importées sans recalcul.",
        }

    if run_dir is not None:
        predictions, truths, meta = load_run_predictions(run_dir)
        root = Path(run_dir)
        evaluation_path = root / "evaluation_summary.json"
        evaluation_summary = _load_json(evaluation_path) if evaluation_path.is_file() else None
        lineage_path = root / "lineage.json"
        lineage = _load_json(lineage_path) if lineage_path.is_file() else None
        normalization_path = root / "normalization.json"
        normalization = _load_json(normalization_path) if normalization_path.is_file() else None
        provenance["run_dir"] = str(root)
        provenance["predictions"] = meta
        provenance["evaluation_summary"] = evaluation_summary
        provenance["lineage"] = lineage
        provenance["normalization_hash"] = (
            normalization.get("hash") if isinstance(normalization, dict) else None
        )
        provenance["artifact_sha256"] = {
            path.name: _sha256(path)
            for path in (root / "metrics.json", root / "evaluation_summary.json", root / "lineage.json", root / "normalization.json")
            if path.is_file()
        }
        split_description: dict[str, Any] = {
            "description": "split historique 29–34, comparaison descriptive uniquement",
            "independent_validation": False,
        }
        if isinstance(evaluation_summary, Mapping):
            declared_split = str(evaluation_summary.get("split") or "")
            if declared_split == "internal_validation_1_28":
                split_description = {
                    "description": (
                        "validation interne 1–28 issue du manifeste S1 (split de développement) ; "
                        "sélection non indépendante"
                    ),
                    "split": declared_split,
                    "split_manifest_hash": evaluation_summary.get("split_manifest_hash"),
                    "independent_validation": False,
                }
            elif declared_split:
                split_description = {
                    "description": f"split déclaré par le run : {declared_split}",
                    "split": declared_split,
                    "split_manifest_hash": evaluation_summary.get("split_manifest_hash"),
                    "independent_validation": False,
                }
        summary = summarize_target_diagnostics(predictions, truths)
        per_target = summary["per_target"]
        deciles = summary["deciles"]
        tails = summary["tails"]
        accounting = summary["hlc_accounting"]
        provenance["observed_split"] = split_description
        if inputs_npz is not None:
            with np.load(inputs_npz) as payload:
                if "series" not in payload:
                    raise HLCMitAnalysisError("inputs_npz doit contenir la clé 'series'.")
                series = np.asarray(payload["series"], dtype=np.float64)
            if series.shape[0] != meta["n_rows"]:
                raise HLCMitAnalysisError("Nombre de lignes d'entrée incompatible avec les prédictions.")
            correlations = input_target_correlations(
                series, truths, channel_labels=("T_int", "U")
            )
        else:
            correlations = {
                target: {
                    "T_int_mean": None,
                    "T_int_std": None,
                    "U_mean": None,
                    "U_std": None,
                }
                for target in TARGET_LABELS
            }
            provenance["correlations_note"] = (
                "Aucune série d'entrée fournie (--inputs-npz) : corrélations non calculées, "
                "aucune valeur inventée."
            )
    elif historical_summary is not None:
        historical = (
            dict(historical_summary)
            if isinstance(historical_summary, Mapping)
            else _load_json(historical_summary)
        )
        per_target = historical.get("per_target")
        hlc_accounting_ref = historical.get("hlc_accounting") or historical.get("accounting")
        accounting = hlc_accounting_ref
        deciles = historical.get("deciles")
        tails = historical.get("tails")
        provenance["historical_summary"] = {
            "identity": historical.get("identity"),
            "audit": historical.get("audit"),
            "path": str(historical_summary) if not isinstance(historical_summary, Mapping) else "mapping",
            "note": "Statistiques historiques F1 (M2-30E) importées sans recalcul.",
        }
        provenance["observed_split"] = {
            "description": "split historique 29–34, comparaison descriptive uniquement",
            "independent_validation": False,
        }
    else:
        raise HLCMitAnalysisError("Fournir --run-dir ou --historical-summary.")

    # Recalcul explicite des queues/déciles si seules les métriques historiques sont présentes.
    if run_dir is not None and per_target is not None:
        accounting = {
            **accounting,
            "share_var_HLC_mit": accounting.get("share_var_HLC_mit"),
            "share_var_HLC_ext": accounting.get("share_var_HLC_ext"),
            "share_var_2cov": accounting.get("share_var_2cov"),
        }
    elif historical_summary is not None and per_target is not None and accounting is None:
        historical = (
            dict(historical_summary)
            if isinstance(historical_summary, Mapping)
            else _load_json(historical_summary)
        )
        accounting = historical.get("hlc_accounting") or historical.get("accounting")

    observed_split_info = provenance.get("observed_split", {})
    observed_split_name = (
        observed_split_info.get("split") if isinstance(observed_split_info, Mapping) else None
    )
    if observed_split_name == "internal_validation_1_28":
        split_limitation = (
            "Statistiques descriptives sur la validation interne 1–28 (split de développement) : "
            "aucune validation indépendante et aucune sélection automatique autorisée."
        )
    else:
        split_limitation = (
            "Statistiques descriptives sur un split historique déjà utilisé en développement : "
            "aucune validation indépendante et aucune sélection autorisée."
        )
    report = {
        "schema_version": "coenergy_hlc_mit_analysis_v1",
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "units": dict(TARGET_UNITS),
        "sign_convention": "r = pred - true ; bias = mean(r) ; NMBE = 100*sum(true-pred)/sum(true)",
        "split_manifest": manifest_summary,
        "provenance": provenance,
        "measured": {
            "per_target": per_target,
            "deciles": deciles,
            "tails": tails,
            "hlc_mit_accounting": accounting,
            "input_target_correlations": correlations,
        },
        "historical_reference": historical_reference,
        "limitations": [
            split_limitation,
            "Une corrélation ou attribution mesure une sensibilité du modèle, pas une causalité physique.",
            "Un faible R² de HLC_mit ne démontre pas une non-identifiabilité intrinsèque.",
            "Les données 35–40 n'ont pas été lues et ne sont pas représentées.",
        ],
        "hypotheses_to_test": [
            {
                "observation": "Régression marquée des prédictions de HLC_mit vers la moyenne et erreurs concentrées aux queues.",
                "hypothese": "Architecture, pondération de perte, normalisation ou budget d'entraînement limitent l'apprentissage de HLC_mit.",
                "experience": "Ablations contrôlées sur split interne 1–28 (pondération, normalisation, architecture) sans toucher aux artefacts M2.",
                "statut": "hypothèse non démontrée",
            },
            {
                "observation": "Décomposition descriptive de la variance résiduelle de HLC.",
                "hypothese": "Les erreurs de HLC reflètent en partie la répartition entre composantes.",
                "experience": "Analyse multivariée des résidus et explicabilité P5/P8 sur la même clé d'échantillon.",
                "statut": "hypothèse non démontrée",
            },
        ],
    }
    return _finite_or_none(report)


def _fmt(value: Any, digits: int = 6) -> str:
    if value is None:
        return "n.d."
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        if not math.isfinite(float(value)):
            return "NaN"
        return f"{float(value):.{digits}g}"
    return str(value)


def render_markdown(report: Mapping[str, Any]) -> str:
    lines = [
        "# Diagnostic `HLC_mit` — P1",
        "",
        f"- Généré le : {report['generated_at']}",
        f"- Convention : `{report['sign_convention']}`",
        "- Aucun batch 35–40 lu ; 29–34 = comparaison historique descriptive uniquement.",
        "",
    ]
    manifest = report.get("split_manifest")
    if manifest:
        lines.extend(
            [
                "## Manifeste de split interne",
                "",
                f"- Version : `{manifest['split_version']}`",
                f"- Stratégie : `{manifest['strategy']}` (seed {manifest['seed']})",
                f"- Hash SHA-256 : `{manifest['hash']}`",
                f"- Lignes train / validation interne : {manifest['n_train_rows']} / {manifest['n_val_rows']}",
                f"- Note : {manifest['note']}",
                "",
            ]
        )
    provenance = report.get("provenance", {})
    lines.extend(["## Provenance", ""])
    for key in ("run_dir", "historical_summary", "observed_split", "correlations_note"):
        if key in provenance:
            lines.append(f"- `{key}` : {provenance[key]}")
    lines.append("")
    measured = report.get("measured", {})
    per_target = measured.get("per_target")
    if per_target:
        lines.extend(
            [
                "## Faits mesurés par cible",
                "",
                "| Cible | R² | MAE | RMSE | Biais | NMBE | Pente OLS | Var prédite/réelle |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for target in TARGET_LABELS:
            values = per_target.get(target, {})
            lines.append(
                "| {t} | {r2} | {mae} | {rmse} | {bias} | {nmbe} | {slope} | {vr} |".format(
                    t=target,
                    r2=_fmt(values.get("r2")),
                    mae=_fmt(values.get("mae")),
                    rmse=_fmt(values.get("rmse")),
                    bias=_fmt(values.get("bias")),
                    nmbe=_fmt(values.get("nmbe")),
                    slope=_fmt(values.get("ols_slope") or values.get("slope")),
                    vr=_fmt(values.get("variance_ratio")),
                )
            )
        lines.append("")
    accounting = measured.get("hlc_mit_accounting")
    if accounting:
        lines.extend(
            [
                "## Décomposition descriptive de la variance résiduelle `HLC`",
                "",
                f"- Part `HLC_mit` : {_fmt(accounting.get('share_var_HLC_mit'))}",
                f"- Part `HLC_ext` : {_fmt(accounting.get('share_var_HLC_ext'))}",
                f"- Terme croisé : {_fmt(accounting.get('share_var_2cov'))}",
                f"- `corr(r_mit, r_ext)` : {_fmt(accounting.get('corr_residuals_mit_ext'))}",
                f"- Écart identité HLC max : {_fmt(accounting.get('identity_max_abs'))}",
                "",
                "Cette décomposition est descriptive : elle ne démontre ni causalité ni indépendance.",
                "",
            ]
        )
    deciles = measured.get("deciles")
    if deciles and isinstance(deciles, dict) and "HLC_mit" in deciles:
        lines.extend(["## Déciles `HLC_mit`", "", "| Décile | n | MAE | Biais | Surestimation |", "|---:|---:|---:|---:|---:|"])
        for row in deciles["HLC_mit"]:
            lines.append(
                f"| {row['decile']} | {int(row['n'])} | {_fmt(row['mae'])} | "
                f"{_fmt(row['bias'])} | {_fmt(row.get('overprediction_rate'))} |"
            )
        lines.append("")
    tails = measured.get("tails")
    if tails and isinstance(tails, dict) and "HLC_mit" in tails:
        lines.extend(["## Queues `HLC_mit`", "", "| Queue | n | Part erreur absolue | Part erreur quadratique |", "|---|---:|---:|---:|"])
        for tail, values in tails["HLC_mit"].items():
            lines.append(
                f"| {tail} | {_fmt(values.get('n'))} | {_fmt(values.get('absolute_error_share'))} | "
                f"{_fmt(values.get('squared_error_share'))} |"
            )
        lines.append("")
    correlations = measured.get("input_target_correlations")
    if correlations and isinstance(correlations, dict):
        lines.extend(
            [
                "## Corrélations entrées–cibles (descriptives)",
                "",
                "| Cible | corr(T_int mean, cible) | corr(U mean, cible) |",
                "|---|---:|---:|",
            ]
        )
        for target in TARGET_LABELS:
            values = correlations.get(target, {})
            lines.append(
                f"| {target} | {_fmt(values.get('T_int_mean'))} | "
                f"{_fmt(values.get('U_mean'))} |"
            )
        lines.append("")
    historical_ref = report.get("historical_reference")
    if historical_ref:
        lines.extend(
            [
                "## Référence historique F1 (M2-30E)",
                "",
                f"- Identité : `{historical_ref.get('identity')}`",
                f"- Statut : {historical_ref.get('status')}",
                f"- Décomposition HLC : `{historical_ref.get('hlc_residual_decomposition')}`",
                "- Ces chiffres ne sont pas attribués au run M2-100E et ne constituent pas une preuve multi-seed.",
                "",
            ]
        )
    lines.extend(["## Hypothèses à tester (non démontrées)", ""])
    for item in report.get("hypotheses_to_test", []):
        lines.append(f"- **Observation** : {item['observation']}")
        lines.append(f"  - **Hypothèse** : {item['hypothese']}")
        lines.append(f"  - **Expérience proposée** : {item['experience']}")
        lines.append(f"  - **Statut** : {item['statut']}")
    lines.extend(["", "## Limites", ""])
    for limitation in report.get("limitations", []):
        lines.append(f"- {limitation}")
    lines.append("")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=None)
    parser.add_argument("--historical-summary", type=Path, default=None)
    parser.add_argument("--split-manifest", type=Path, default=None)
    parser.add_argument("--inputs-npz", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    report = analyze_hlc_mit(
        args.run_dir,
        split_manifest=args.split_manifest,
        historical_summary=args.historical_summary,
        inputs_npz=args.inputs_npz,
    )
    if args.output_dir is not None and not args.dry_run:
        destination = Path(args.output_dir)
        destination.mkdir(parents=True, exist_ok=True)
        (destination / "hlc_mit_analysis.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        (destination / "hlc_mit_analysis.md").write_text(
            render_markdown(report), encoding="utf-8"
        )
    else:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

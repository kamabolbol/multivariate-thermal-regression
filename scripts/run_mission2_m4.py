#!/usr/bin/env python
"""Mission 2 M4 — table analytique, analyses A–J, audit et comparaison M3/M4.

Le script applique la méthodologie Mission 2 (analyses descriptives A–J) aux
prédictions de validation interne du modèle **M4 CNN1D-GRU**
(``run 381c3194a2ab4888a0fabe1de1938e45``, split ``internal_v001``, batches
1–28), puis compare les résultats à la campagne M3 déjà publiée.

Il ne réentraîne rien, ne modifie ni les sorties M3 (``p23_mission2_v6``) ni
les artefacts bruts Kaggle, et ne lit aucun batch 29–40.

Modes
-----
- Par défaut (``--dry-run``) : vérifie les préconditions et imprime le plan,
  sans aucune écriture.
- ``--execute`` : construit la table analytique M4, exécute les analyses A–J,
  écrit les artefacts, l'audit de provenance, la comparaison M3/M4 et le
  manifeste SHA-256.

Garde-fous
----------
- Refus d'écrire dans un dossier de sortie non vide (``--overwrite`` requis).
- Alignement local/global obligatoire : ``row`` du CSV est un index global
  0..139999, ``row`` de la table analytique est local au batch ; le mapping est
  reconstruit depuis ``internal_v001`` et vérifié par égalité des vérités.
- ``causal_claim=false``, ``eligible_for_selection=false``.

Codes de sortie : 0 succès, 2 erreur de précondition/validation/alignement.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from coenergy.evaluation.mission2_complete import sha256_file
from coenergy.evaluation.mission2_models import (
    CampaignError,
    ModelCampaign,
    compare_campaigns,
    run_campaign,
    write_campaign_manifest,
)

DEFAULT_RUN_ID = "381c3194a2ab4888a0fabe1de1938e45"
DEFAULT_RUN_DIR = (
    PROJECT_ROOT
    / "reports/kaggle/raw/p16_m4_cnngru_v1/output/coenergy_runs/reports"
    / DEFAULT_RUN_ID
)
DEFAULT_FEATURE_SOURCE = (
    PROJECT_ROOT
    / "reports/kaggle/raw/p23_mission2_v6/output/mission2/mission2_analytic_table.parquet"
)
DEFAULT_M3_DIR = (
    PROJECT_ROOT
    / "reports/kaggle/raw/p23_mission2_v6/output/mission2_complete_v001"
)
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "reports/kaggle/raw/p23_mission2_m4_v001"
DEFAULT_PREDICTIONS_SHA256 = (
    "72c73add27e020b9c03070ccc4f361b5b204b90f5034cb051f6aa6bdb65ff37b"
)
DEFAULT_CHECKPOINT_SHA256 = (
    "0b228228e18bed44666a360c9f582486150c0b8d41b6e0b2d320044007e7ca72"
)


class Mission2M4CLIError(RuntimeError):
    """Erreur de précondition ou d'exécution du CLI Mission 2 M4."""


def _resolve(path: str | Path) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else PROJECT_ROOT / candidate


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--predictions",
        type=Path,
        default=DEFAULT_RUN_DIR / "validation_predictions.csv",
        help="CSV validation_predictions.csv du run M4 (row = index global).",
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=DEFAULT_RUN_DIR,
        help="Répertoire d'artefacts du run M4.",
    )
    parser.add_argument(
        "--feature-source",
        type=Path,
        default=DEFAULT_FEATURE_SOURCE,
        help="Table analytique M3 vérifiée fournissant les 18 caractéristiques.",
    )
    parser.add_argument(
        "--split-manifest",
        type=Path,
        default=PROJECT_ROOT / "configs/splits/internal_v001.json",
    )
    parser.add_argument(
        "--m3-dir",
        type=Path,
        default=DEFAULT_M3_DIR,
        help="Sorties de la campagne M3 utilisées pour la comparaison.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
    )
    parser.add_argument("--run-id", default=DEFAULT_RUN_ID)
    parser.add_argument("--model-id", default="M4")
    parser.add_argument("--model-name", default="M4_CNNGru")
    parser.add_argument("--model-label", default="M4 CNNGru")
    parser.add_argument("--predictions-sha256", default=DEFAULT_PREDICTIONS_SHA256)
    parser.add_argument("--checkpoint-sha256", default=DEFAULT_CHECKPOINT_SHA256)
    parser.add_argument("--ridge-alpha", type=float, default=1.0)
    parser.add_argument(
        "--skip-comparison",
        action="store_true",
        help="N'exécute pas la comparaison M3/M4 (campagne seule).",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Autorise l'écriture dans un dossier de sortie existant (désactivé).",
    )
    return parser


def build_campaign(args: argparse.Namespace) -> ModelCampaign:
    """Construit et valide la configuration de campagne M4."""

    predictions = _resolve(args.predictions)
    run_dir = _resolve(args.run_dir)
    feature_source = _resolve(args.feature_source)
    split_manifest = _resolve(args.split_manifest)
    output_dir = _resolve(args.output_dir)
    for label, path in (
        ("prédictions M4", predictions),
        ("répertoire du run M4", run_dir),
        ("table source des caractéristiques", feature_source),
        ("manifeste de split", split_manifest),
    ):
        if not path.exists():
            raise Mission2M4CLIError(f"{label} introuvable : {path}")
    if run_dir.name != args.run_id:
        raise Mission2M4CLIError(
            f"--run-id ({args.run_id}) incohérent avec --run-dir ({run_dir.name})."
        )
    if args.ridge_alpha <= 0:
        raise Mission2M4CLIError("--ridge-alpha doit être strictement positif.")
    return ModelCampaign(
        model_id=args.model_id,
        model_name=args.model_name,
        run_id=args.run_id,
        predictions_path=predictions,
        run_dir=run_dir,
        feature_source_path=feature_source,
        split_manifest_path=split_manifest,
        output_dir=output_dir,
        expected_predictions_sha256=args.predictions_sha256,
        expected_checkpoint_sha256=args.checkpoint_sha256,
        ridge_alpha=float(args.ridge_alpha),
        model_label=args.model_label,
    )


def build_plan(
    args: argparse.Namespace, campaign: ModelCampaign
) -> dict[str, Any]:
    """Plan de dry-run : préconditions, empreintes et sorties attendues."""

    output_dir = campaign.output_dir
    existing: list[str] = []
    if output_dir.exists():
        if not output_dir.is_dir():
            raise Mission2M4CLIError(f"Chemin de sortie non répertoire : {output_dir}")
        existing = sorted(
            str(p.relative_to(output_dir)) for p in output_dir.rglob("*") if p.is_file()
        )
        if existing and not args.overwrite:
            raise Mission2M4CLIError(
                f"Le dossier de sortie contient déjà {len(existing)} fichier(s) ; "
                f"refus d'écraser sans --overwrite : {output_dir}"
            )
    predictions_sha = sha256_file(campaign.predictions_path)
    checkpoint_path = campaign.run_dir / "best_model.pt"
    checkpoint_sha = sha256_file(checkpoint_path) if checkpoint_path.is_file() else None
    m3_dir = _resolve(args.m3_dir)
    comparison_available = bool(
        (m3_dir / "mission2_complete_metrics.json").is_file()
        and (m3_dir / "analysis_A_correlations.csv").is_file()
    )
    return {
        "schema_version": "coenergy_mission2_m4_plan_v1",
        "dry_run": True,
        "model_id": campaign.model_id,
        "model_name": campaign.model_name,
        "model_label": campaign.label(),
        "run_id": campaign.run_id,
        "predictions": str(campaign.predictions_path),
        "predictions_sha256": predictions_sha,
        "predictions_sha256_expected": campaign.expected_predictions_sha256,
        "predictions_sha256_match": predictions_sha
        == campaign.expected_predictions_sha256,
        "checkpoint_sha256": checkpoint_sha,
        "checkpoint_sha256_expected": campaign.expected_checkpoint_sha256,
        "checkpoint_sha256_match": checkpoint_sha
        == campaign.expected_checkpoint_sha256,
        "run_dir": str(campaign.run_dir),
        "feature_source": str(campaign.feature_source_path),
        "feature_source_sha256": sha256_file(campaign.feature_source_path),
        "split_manifest": str(campaign.split_manifest_path),
        "split_manifest_sha256": sha256_file(campaign.split_manifest_path),
        "m3_dir": str(m3_dir),
        "comparison_available": comparison_available,
        "output_dir": str(output_dir),
        "new_output_directory": not output_dir.exists(),
        "existing_output_files": existing,
        "ridge_alpha": campaign.ridge_alpha,
        "analyses": "A–J",
        "expected_table": str(output_dir / campaign.table_filename()),
        "expected_rows": 140_000,
        "expected_columns": 44,
        "test_batches_accessed": False,
        "historical_29_34_used_for_selection": False,
        "causal_claim": False,
        "eligible_for_selection": False,
    }


def execute(args: argparse.Namespace, campaign: ModelCampaign) -> dict[str, Any]:
    """Exécute la campagne M4, la comparaison M3/M4 et le manifeste final."""

    result = run_campaign(campaign, overwrite=bool(args.overwrite))
    comparison: dict[str, Any] | None = None
    if not args.skip_comparison:
        m3_dir = _resolve(args.m3_dir)
        comparison_dir = campaign.output_dir / "comparison"
        outcome = compare_campaigns(
            m3_dir=m3_dir,
            m4_dir=campaign.output_dir,
            output_dir=comparison_dir,
            m3_label="M3 GRU",
            m4_label=campaign.label(),
        )
        summary = outcome["summary"]
        comparison = {
            "dir": str(comparison_dir),
            "summary_json": str(comparison_dir / "comparison_m3_m4_summary.json"),
            "n_files": len([p for p in comparison_dir.rglob("*") if p.is_file()]),
            "association_profile": summary["association_profile"],
            "significant_associations": summary[
                "significant_associations_abs_error_spearman"
            ],
            "pareto_batches_jaccard": summary["pareto"]["batches_jaccard"],
            "pareto_cells_jaccard": summary["pareto"]["cells_jaccard"],
        }
        # Le manifeste de campagne doit couvrir aussi les fichiers de comparaison.
        manifest = write_campaign_manifest(
            campaign,
            result["n_rows"],
            figures=result["figures"],
            existing_files_overwritten=bool(args.overwrite),
        )
        result["output_manifest_sha256"] = sha256_file(
            campaign.output_dir / "mission2_complete_manifest.json"
        )
        result["n_output_files"] = int(manifest["n_files"]) + 1
    result["comparison"] = comparison
    result["status"] = "EXECUTED_REAL_INTERNAL_SPLIT_DESCRIPTIVE_ONLY"
    return result


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.dry_run and args.execute:
        print("ERREUR : --dry-run et --execute sont exclusifs.", file=sys.stderr)
        return 2
    try:
        campaign = build_campaign(args)
        if not args.execute:
            plan = build_plan(args, campaign)
            print(json.dumps(plan, ensure_ascii=False, indent=2, sort_keys=True))
            return 0
        plan = build_plan(args, campaign)
        result = execute(args, campaign)
        print(
            json.dumps(
                {"plan": plan, "result": result},
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
            )
        )
        return 0
    except (
        OSError,
        ValueError,
        KeyError,
        PermissionError,
        CampaignError,
        Mission2M4CLIError,
    ) as exc:
        print(f"ERREUR : {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

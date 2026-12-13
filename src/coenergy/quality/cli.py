"""Interface en ligne de commande du CoEnergy Quality Assurance Framework."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from coenergy.quality.config import QualityConfig, QualityConfigError
from coenergy.quality.engine import QualityEngine
from coenergy.quality.reporting import ReportStore, ReportStoreError
from coenergy.quality.types import Decision, InspectionReport


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cqaf",
        description="CoEnergy Quality Assurance Framework — inspections en lecture seule.",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Chemin de configs/quality.yaml (defaut : configuration du projet).",
    )
    parser.add_argument(
        "--root",
        default=None,
        help="Racine de sortie des rapports (defaut : configs/quality.yaml).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    rules = sub.add_parser("rules", help="Affiche le registre des regles.")
    rules.add_argument("--json", action="store_true", help="Sortie JSON complete.")

    data = sub.add_parser("data", help="Inspecte les batchs bruts.")
    data.add_argument("--batches", default="1-28", help="Ex. 1-28 ou 1,5,9.")
    data.add_argument("--batch-dir", default=None)
    data.add_argument("--sample-size", type=int, default=10_000)
    data.add_argument("--allow-test", action="store_true", help="Reserve a l'evaluation finale.")
    _save_flags(data)

    features = sub.add_parser("features", help="Inspecte le contrat et les features materialisees.")
    features.add_argument("--batches", default="1-34", help="Batchs a inspecter.")
    features.add_argument("--feature-root", default=None)
    features.add_argument("--layer", default="raw", choices=("raw", "normalized"))
    features.add_argument("--sample-size", type=int, default=5_000)
    features.add_argument("--recompute", action="store_true")
    features.add_argument("--recompute-batch-id", type=int, default=None)
    _save_flags(features)

    dataset = sub.add_parser("dataset", help="Inspecte les partitions Parquet.")
    dataset.add_argument("--batches", default="1-28")
    dataset.add_argument("--data-root", required=True)
    dataset.add_argument("--layers", default="raw,normalized")
    dataset.add_argument("--expected-rows", type=int, default=50_000)
    dataset.add_argument("--verify-hashes", action="store_true")
    dataset.add_argument("--no-compare-layers", action="store_true")
    _save_flags(dataset)

    preprocessing = sub.add_parser("preprocessing", help="Inspecte le scaler et la normalisation.")
    preprocessing.add_argument("--batches", default="1-34")
    preprocessing.add_argument("--feature-root", default=None)
    preprocessing.add_argument("--scaler-path", default=None)
    preprocessing.add_argument("--split-path", default=None)
    preprocessing.add_argument("--sample-rows", type=int, default=20_000)
    preprocessing.add_argument("--no-transform-check", action="store_true")
    preprocessing.add_argument("--model-metadata", default=None)
    _save_flags(preprocessing)

    model = sub.add_parser("model", help="Inspecte predictions, metriques et historique.")
    model.add_argument("--predictions", default=None)
    model.add_argument("--metrics", default=None)
    model.add_argument("--history", default=None)
    model.add_argument("--checkpoint", default=None)
    model.add_argument("--require-release", action="store_true")
    _save_flags(model)

    mlflow = sub.add_parser("mlflow", help="Audite le store MLflow en lecture seule.")
    mlflow.add_argument("--experiment", action="append", default=None)
    mlflow.add_argument("--run-id", action="append", default=None)
    mlflow.add_argument("--tracking-uri", default=None)
    mlflow.add_argument("--verify-artifacts", action="store_true")
    mlflow.add_argument("--max-runs", type=int, default=500)
    _save_flags(mlflow)

    infra = sub.add_parser("infrastructure", help="Inspecte les ressources et services.")
    infra.add_argument("--project-root", default=None)
    infra.add_argument("--checkpoint-dir", action="append", default=None)
    _save_flags(infra)

    gate = sub.add_parser("gate", help="Agrege des rapports et applique une porte qualite.")
    gate.add_argument("--stage", required=True)
    gate.add_argument("--report", action="append", default=None, help="Identifiant de rapport.")
    gate.add_argument(
        "--latest", action="store_true", help="Utilise le dernier rapport par domaine."
    )
    gate.add_argument("--json", action="store_true")

    listing = sub.add_parser("list", help="Liste l'historique des inspections.")
    listing.add_argument("--domain", default=None)
    listing.add_argument("--limit", type=int, default=20)
    listing.add_argument("--json", action="store_true")

    show = sub.add_parser("show", help="Affiche un rapport archive.")
    show.add_argument("inspection_id")

    return parser


def _save_flags(parser: argparse.ArgumentParser) -> None:
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--save", dest="save", action="store_true", default=True)
    group.add_argument("--no-save", dest="save", action="store_false")
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Code retour 1 si la decision du rapport est FAIL.",
    )


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        config = QualityConfig.load(args.config) if args.config else QualityConfig.load()
        engine = QualityEngine(config, report_root=args.root)
    except QualityConfigError as exc:
        print(f"Configuration invalide : {exc}", file=sys.stderr)
        return 2

    if args.command == "rules":
        payload = engine.registry.to_dict()
        if args.json:
            print(json.dumps(payload, indent=2, ensure_ascii=False))
        else:
            for spec in engine.registry:
                print(
                    f"{spec.rule_id:7s} {spec.domain.value:15s} {spec.severity.value:8s} "
                    f"{'obligatoire' if spec.mandatory else 'indicative':11s} {spec.name}"
                )
            print(f"\n{payload['count']} regles enregistrees.")
        return 0

    if args.command == "list":
        records = engine.store.history()
        if args.domain:
            records = [record for record in records if record.get("domain") == args.domain]
        records = records[-args.limit :]
        if args.json:
            print(json.dumps(records, indent=2, ensure_ascii=False))
        else:
            for record in records:
                counts = record.get("counts", {})
                print(
                    f"{record.get('created_at', '')} {record.get('domain', ''):15s} "
                    f"{record.get('decision', ''):8s} "
                    f"P{counts.get('pass', 0)} W{counts.get('warning', 0)} "
                    f"F{counts.get('fail', 0)} S{counts.get('skipped', 0)} "
                    f"{record.get('inspection_id', '')}"
                )
        return 0

    if args.command == "show":
        try:
            payload = ReportStore(
                config.report_root if args.root is None else args.root,
                history_file=config.history_file,
            ).load(args.inspection_id)
        except ReportStoreError as exc:
            print(str(exc), file=sys.stderr)
            return 2
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0

    if args.command == "gate":
        try:
            reports = _select_reports(engine, args)
            gate = engine.assess(args.stage, reports)
        except (ReportStoreError, QualityConfigError) as exc:
            print(str(exc), file=sys.stderr)
            return 2
        if args.json:
            print(json.dumps(gate.to_dict(), indent=2, ensure_ascii=False))
        else:
            print(f"Etape : {gate.stage}")
            print(f"Decision : {gate.decision.value}")
            print(f"Peut continuer : {'oui' if gate.can_proceed else 'non'}")
            if gate.blocking_rules:
                print(f"Bloquantes : {', '.join(gate.blocking_rules)}")
            if gate.warning_rules:
                print(f"Avertissements : {', '.join(gate.warning_rules)}")
            if gate.skipped_rules:
                print(f"Non evaluees : {', '.join(gate.skipped_rules)}")
            for reason in gate.reasons:
                print(f"- {reason}")
        return 1 if gate.decision == Decision.FAIL else 0

    report = _run_inspection(engine, args)
    saved = engine.save(report) if args.save else None
    _print_report(report, saved)
    if args.strict and report.decision == Decision.FAIL:
        return 1
    return 0


def _run_inspection(engine: QualityEngine, args: argparse.Namespace) -> InspectionReport:
    if args.command == "data":
        return engine.data(
            batch_ids=parse_batches(args.batches),
            batch_dir=args.batch_dir,
            sample_size=args.sample_size,
            allow_test=args.allow_test,
        )
    if args.command == "features":
        kwargs: dict[str, Any] = {
            "batch_ids": parse_batches(args.batches),
            "layer": args.layer,
            "sample_size": args.sample_size,
            "recompute": args.recompute,
            "recompute_batch_id": args.recompute_batch_id,
        }
        if args.feature_root:
            kwargs["root"] = args.feature_root
        return engine.features(**kwargs)
    if args.command == "dataset":
        return engine.dataset(
            root=args.data_root,
            batch_ids=parse_batches(args.batches),
            layers=tuple(part.strip() for part in args.layers.split(",") if part.strip()),
            expected_rows=args.expected_rows,
            verify_hashes=args.verify_hashes,
            compare_layers=not args.no_compare_layers,
        )
    if args.command == "preprocessing":
        kwargs: dict[str, Any] = {
            "batch_ids": parse_batches(args.batches),
            "sample_rows": args.sample_rows,
            "verify_transformation": not args.no_transform_check,
            "model_metadata": args.model_metadata,
        }
        if args.feature_root:
            kwargs["root"] = args.feature_root
        if args.scaler_path:
            kwargs["scaler_path"] = args.scaler_path
        if args.split_path:
            kwargs["split_path"] = args.split_path
        return engine.preprocessing(**kwargs)
    if args.command == "model":
        return engine.model(
            predictions=args.predictions,
            metrics=args.metrics,
            history=args.history,
            checkpoint=args.checkpoint,
            require_release=args.require_release,
        )
    if args.command == "mlflow":
        return engine.mlflow(
            experiment_keys=args.experiment,
            run_ids=args.run_id,
            tracking_uri=args.tracking_uri,
            verify_artifacts=args.verify_artifacts,
            max_runs=args.max_runs,
        )
    if args.command == "infrastructure":
        return engine.infrastructure(
            root=args.project_root,
            checkpoint_dirs=args.checkpoint_dir,
        )
    raise ValueError(f"Commande inconnue : {args.command}")


def _select_reports(engine: QualityEngine, args: argparse.Namespace) -> list[dict]:
    store = engine.store
    if args.report:
        return store.find_by_id(args.report)
    policy = engine.config.stage_policy(args.stage)
    latest = engine.latest_reports(stage_domains=policy.domains)
    if not latest:
        raise ReportStoreError(
            "Aucun rapport disponible pour cette etape ; lancer les inspections d'abord."
        )
    return latest


def _print_report(report: InspectionReport, saved) -> None:
    counts = report.counts
    print(f"Inspection : {report.inspection_id}")
    print(f"Domaine    : {report.domain.value}")
    print(f"Decision   : {report.decision.value}")
    print(f"Score      : {report.quality_score}")
    print(
        "Resultats  : "
        f"PASS={counts['pass']} WARNING={counts['warning']} FAIL={counts['fail']} "
        f"SKIPPED={counts['skipped']} N/A={counts['not_applicable']}"
    )
    findings = report.findings
    if findings:
        print("Constats   :")
        for result in findings:
            print(
                f"  - {result.spec.rule_id} [{result.status.value}] "
                f"{result.spec.severity.value} {result.message}"
            )
    if saved is not None:
        print(f"JSON       : {saved.json_path}")
        print(f"Markdown   : {saved.markdown_path}")


def parse_batches(value: str) -> list[int]:
    batches: list[int] = []
    for part in str(value).split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start, end = part.split("-", 1)
            batches.extend(range(int(start), int(end) + 1))
        else:
            batches.append(int(part))
    return sorted(dict.fromkeys(batches))


__all__ = ["build_parser", "main", "parse_batches"]


if __name__ == "__main__":
    raise SystemExit(main())

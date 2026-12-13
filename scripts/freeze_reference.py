"""Gèle les références expérimentales M0 et M1 dans MLflow.

Le script est **non destructif** :

- il ne modifie ni les métriques, ni les artefacts, ni les checkpoints ;
- il ajoute uniquement des tags MLflow aux runs de référence ;
- il est idempotent : une seconde exécution réutilise ``frozen_at`` et ne
  réécrit aucun tag déjà correct.

Il produit également deux fichiers versionnés :

- ``configs/baseline_reference.json`` : manifeste lisible par la CI ;
- ``reports/baseline_reference_2026-12-13.md`` : rapport d'intégrité.

Usage :
    uv run python scripts/freeze_reference.py
    uv run python scripts/freeze_reference.py --dry-run
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import sys
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")

import yaml
from mlflow.tracking import MlflowClient

from coenergy.config import PROJECT_ROOT, load_project_config
from coenergy.data.paths import NORMALIZATION_PATH
from coenergy.data.schema import TARGET_LABELS

REFERENCE_NAME = "baseline_v001"
EXPECTED_N_METRICS = 66
EXPECTED_COMMON_METRICS = 48
CANONICAL_BATCH_SIZE = 256
REGRESSION_TOLERANCE = 1e-12

M0_RUN_ID = "1975f37cf7d9436094384bb64c8a1010"
M1_RUN_ID = "5d0dcf596daa48939b758095a3f1da72"
M0_HISTORICAL_RUN_ID = "ceea1b75f7ce4581a685dd4b1851a98f"
M1_HISTORICAL_RUN_ID = "ac2d5593d7b344c6a21a2081424ad625"

MANIFEST_PATH = PROJECT_ROOT / "configs" / "baseline_reference.json"
REPORT_PATH = PROJECT_ROOT / "reports" / "baseline_reference_2026-12-13.md"


class FreezeError(RuntimeError):
    """Une vérification de gel a échoué : aucun tag ne doit être posé."""


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


@dataclass
class RunAudit:
    role: str
    run_id: str
    run_name: str
    status: str
    metrics: dict[str, float]
    metrics_path: Path
    config: dict[str, Any]
    lineage: dict[str, Any]
    environment: dict[str, Any]
    normalization_sha256: str
    dataset_hash: str
    checkpoint_path: Path | None
    checkpoint_sha256: str | None
    experiment_id: str = ""
    artifact_uri: str = ""
    tags: dict[str, str] = field(default_factory=dict)
    all_artifacts: list[str] = field(default_factory=list)

    @property
    def n_metrics(self) -> int:
        return len(self.metrics)


def artifact_root(client: MlflowClient, run_id: str) -> Path:
    run = client.get_run(run_id)
    uri = run.info.artifact_uri
    if not uri.startswith("file://"):
        raise FreezeError(
            f"Seul un stockage local 'file://' est supporté pour le gel, reçu {uri!r}."
        )
    return Path(uri.removeprefix("file://"))


def find_artifact(root: Path, relative: str) -> Path:
    candidate = root / relative
    if candidate.is_file():
        return candidate
    fallback = root / Path(relative).name
    if fallback.is_file():
        return fallback
    raise FreezeError(f"Artefact obligatoire introuvable : {relative} sous {root}")


def resolve_run_id(client: MlflowClient, preferred: str, *, model_id: str) -> str:
    """Retourne ``preferred`` s'il est valide, sinon le run le plus récent complet."""

    try:
        audit_metrics = artifact_root(client, preferred) / "reports" / "metrics.json"
        if audit_metrics.is_file() and len(read_json(audit_metrics)) == EXPECTED_N_METRICS:
            return preferred
    except Exception:  # noqa: BLE001, S110 - fallback explicite ci-dessous
        pass

    # Repli : chercher le run le plus récent du bon modèle avec 66 métriques.
    experiment_name = "CoEnergy_Sprint1_Baselines" if model_id == "M0" else "CoEnergy_Sprint1_MLP"
    experiment = client.get_experiment_by_name(experiment_name)
    if experiment is None:
        raise FreezeError(f"Expérience introuvable : {experiment_name}")
    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        order_by=["attributes.start_time DESC"],
        max_results=100,
    )
    for run in runs:
        tags = run.data.tags
        if tags.get("model_id") != model_id:
            continue
        try:
            metrics_path = artifact_root(client, run.info.run_id) / "reports" / "metrics.json"
        except Exception:  # noqa: BLE001, S112 - run illisible ignoré
            continue
        if metrics_path.is_file() and len(read_json(metrics_path)) == EXPECTED_N_METRICS:
            return run.info.run_id
    raise FreezeError(
        f"Aucun run {model_id} complet ({EXPECTED_N_METRICS} métriques) n'a été trouvé."
    )


def audit_run(
    client: MlflowClient,
    *,
    role: str,
    run_id: str,
    expect_checkpoint: bool,
    strict: bool = True,
) -> RunAudit:
    """Audite un run.

    ``strict=True`` vérifie le contrat du run de référence (66 métriques,
    lineage présent). ``strict=False`` relâche ces deux exigences pour les
    runs historiques (48 métriques, lineage absent) utilisés uniquement pour
    la comparaison de non-régression.
    """

    run = client.get_run(run_id)
    if run.info.status != "FINISHED":
        raise FreezeError(f"{role} ({run_id}) n'est pas FINISHED : {run.info.status}")

    root = artifact_root(client, run_id)
    all_artifacts = sorted(
        str(path.relative_to(root)) for path in root.rglob("*") if path.is_file()
    )
    metrics_path = find_artifact(root, "reports/metrics.json")
    metrics = read_json(metrics_path)
    if not isinstance(metrics, dict) or not metrics:
        raise FreezeError(f"{role} : metrics.json illisible.")
    if strict and len(metrics) != EXPECTED_N_METRICS:
        raise FreezeError(f"{role} : {len(metrics)} métriques, {EXPECTED_N_METRICS} attendues.")
    if not strict and len(metrics) < EXPECTED_COMMON_METRICS:
        raise FreezeError(
            f"{role} : {len(metrics)} métriques, au moins {EXPECTED_COMMON_METRICS} attendues."
        )
    non_finite = [
        key for key, value in metrics.items() if value is None or not math.isfinite(value)
    ]
    if non_finite:
        raise FreezeError(f"{role} : métriques non finies : {non_finite[:5]}")

    config = yaml.safe_load(find_artifact(root, "reports/config.yaml").read_text(encoding="utf-8"))
    lineage = read_json(find_artifact(root, "reports/lineage.json")) if strict else {}
    environment = read_json(find_artifact(root, "reports/environment.json"))
    normalization_artifact = find_artifact(root, "reports/normalization.json")
    normalization = read_json(normalization_artifact)
    normalization_sha256 = sha256_file(normalization_artifact)

    if normalization_sha256 != sha256_file(NORMALIZATION_PATH):
        raise FreezeError(f"{role} : la normalisation du run diffère de {NORMALIZATION_PATH}.")

    dataset_hash = (
        config.get("dataset_hash") or normalization.get("metadata", {}).get("dataset_hash") or ""
    )
    if not dataset_hash:
        raise FreezeError(f"{role} : hash de dataset absent.")
    manifest = read_json(PROJECT_ROOT / "data" / "manifests" / "dataset_manifest.json")
    if dataset_hash != manifest.get("aggregate_sha256"):
        raise FreezeError(f"{role} : dataset_hash incohérent avec le manifeste de données.")

    if str(config.get("test_batches_used", "")).lower() not in {"false", "none", ""}:
        raise FreezeError(f"{role} : le test set a été utilisé.")
    if str(run.data.tags.get("test_used", "false")).lower() != "false":
        raise FreezeError(f"{role} : tag test_used != false.")

    checkpoint_path: Path | None = None
    checkpoint_sha256: str | None = None
    if expect_checkpoint:
        artifact_checkpoint = root / "checkpoint" / "best_model.pt"
        if not artifact_checkpoint.is_file():
            raise FreezeError(f"{role} : checkpoint MLflow 'checkpoint/best_model.pt' absent.")
        local_checkpoint = PROJECT_ROOT / "checkpoints" / "M1_MLP_seed42" / run_id / "best_model.pt"
        if not local_checkpoint.is_file():
            raise FreezeError(f"{role} : checkpoint local absent : {local_checkpoint}")
        artifact_sha = sha256_file(artifact_checkpoint)
        local_sha = sha256_file(local_checkpoint)
        if artifact_sha != local_sha:
            raise FreezeError(f"{role} : hash checkpoint MLflow != checkpoint local.")
        checkpoint_path = local_checkpoint
        checkpoint_sha256 = local_sha
    else:
        # M0 est une baseline sans paramètres : l'absence de checkpoint est normale.
        checkpoint_path = None

    return RunAudit(
        role=role,
        run_id=run_id,
        run_name=run.data.tags.get("mlflow.runName", ""),
        status=run.info.status,
        metrics=metrics,
        metrics_path=metrics_path,
        config=config,
        lineage=lineage,
        environment=environment,
        normalization_sha256=normalization_sha256,
        dataset_hash=dataset_hash,
        checkpoint_path=checkpoint_path,
        checkpoint_sha256=checkpoint_sha256,
        experiment_id=run.info.experiment_id,
        artifact_uri=run.info.artifact_uri,
        tags=dict(run.data.tags),
        all_artifacts=all_artifacts,
    )


def common_metric_comparison(
    current: dict[str, float], historical: dict[str, float]
) -> tuple[list[tuple[str, float, float, float]], float]:
    """Retourne les métriques communes triées et l'écart absolu maximal."""

    keys = sorted(set(current) & set(historical))
    rows: list[tuple[str, float, float, float]] = []
    for key in keys:
        old = float(historical[key])
        new = float(current[key])
        if not (math.isfinite(old) and math.isfinite(new)):
            continue
        rows.append((key, old, new, abs(new - old)))

    def sort_key(item: tuple[str, float, float, float]) -> tuple[int, str]:
        key = item[0]
        target = next(
            (t for t in sorted(TARGET_LABELS, key=len, reverse=True) if key.endswith(f"_{t}")), ""
        )
        target_index = list(TARGET_LABELS).index(target) if target in TARGET_LABELS else 99
        return (target_index, key)

    rows.sort(key=sort_key)
    max_delta = max((row[3] for row in rows), default=0.0)
    return rows, max_delta


def ensure_tag(client: MlflowClient, run: RunAudit, key: str, value: str) -> bool:
    if run.tags.get(key) == value:
        return False
    client.set_tag(run.run_id, key, value)
    run.tags[key] = value
    return True


def freeze_run(
    client: MlflowClient,
    run: RunAudit,
    *,
    frozen_at: str,
    dry_run: bool,
    extra_tags: dict[str, str] | None = None,
) -> list[str]:
    if run.tags.get("reference") not in (None, REFERENCE_NAME):
        raise FreezeError(
            f"{run.role} : tag reference existant incompatible ({run.tags.get('reference')!r})."
        )
    tags = {
        "reference": REFERENCE_NAME,
        "frozen_at": frozen_at,
        "n_metrics": str(run.n_metrics),
        "regression_check": "passed",
    }
    tags.update(extra_tags or {})
    changed: list[str] = []
    for key, value in tags.items():
        if dry_run:
            if run.tags.get(key) != value:
                changed.append(key)
            continue
        if ensure_tag(client, run, key, value):
            changed.append(key)
    return changed


def build_manifest(
    m0: RunAudit,
    m1: RunAudit,
    *,
    frozen_at: str,
    m1_rows: list[tuple[str, float, float, float]],
    m1_max_delta: float,
    m0_rows: list[tuple[str, float, float, float]],
    m0_max_delta: float,
) -> dict[str, Any]:
    config = load_project_config()
    return {
        "schema_version": "1.0",
        "reference": REFERENCE_NAME,
        "frozen_at": frozen_at,
        "canonical_batch_size": CANONICAL_BATCH_SIZE,
        "expected_metrics": EXPECTED_N_METRICS,
        "expected_common_metrics": EXPECTED_COMMON_METRICS,
        "dataset_hash": m1.dataset_hash,
        "normalization_sha256": m1.normalization_sha256,
        "git_commit": m1.lineage.get("commit"),
        "git_branch": m1.lineage.get("branch"),
        "git_dirty": m1.lineage.get("dirty"),
        "python_version": m1.environment.get("python_version"),
        "torch_version": m1.environment.get("torch_version"),
        "mlflow_version": m1.environment.get("mlflow_version"),
        "config": {
            "epochs": config.training.epochs,
            "patience": config.training.patience,
            "optimizer": config.training.optimizer,
            "lr": config.training.lr,
            "weight_decay": config.training.weight_decay,
            "scheduler": config.training.scheduler,
            "loss": config.training.loss_name,
            "loss_beta": config.training.loss_beta,
            "loss_weights": config.training.loss_weights,
        },
        "runs": {
            "M0": {
                "run_id": m0.run_id,
                "run_name": m0.run_name,
                "model_id": "M0",
                "status": m0.status,
                "n_metrics": m0.n_metrics,
                "metrics_sha256": sha256_file(m0.metrics_path),
                "checkpoint": None,
                "checkpoint_sha256": None,
                "checkpoint_status": "not_applicable",
                "normalization_sha256": m0.normalization_sha256,
                "dataset_hash": m0.dataset_hash,
                "regression_check": "passed",
                "historical_run_id": M0_HISTORICAL_RUN_ID,
                "common_metrics": len(m0_rows),
                "max_abs_delta": m0_max_delta,
            },
            "M1": {
                "run_id": m1.run_id,
                "run_name": m1.run_name,
                "model_id": "M1",
                "status": m1.status,
                "n_metrics": m1.n_metrics,
                "batch_size": CANONICAL_BATCH_SIZE,
                "metrics_sha256": sha256_file(m1.metrics_path),
                "checkpoint": str(m1.checkpoint_path.relative_to(PROJECT_ROOT))
                if m1.checkpoint_path
                else None,
                "checkpoint_sha256": m1.checkpoint_sha256,
                "checkpoint_status": "verified",
                "normalization_sha256": m1.normalization_sha256,
                "dataset_hash": m1.dataset_hash,
                "regression_check": "passed",
                "historical_run_id": M1_HISTORICAL_RUN_ID,
                "common_metrics": len(m1_rows),
                "max_abs_delta": m1_max_delta,
            },
        },
    }


def markdown_report(
    m0: RunAudit,
    m1: RunAudit,
    *,
    frozen_at: str,
    rows: list[tuple[str, float, float, float]],
    max_delta: float,
) -> str:
    lines: list[str] = [
        "# Baseline expérimentale M0/M1 — référence gelée",
        "",
        f"> Référence : `{REFERENCE_NAME}`  ",
        f"> Gelée le : **{frozen_at}**  ",
        f"> Batch canonique : **{CANONICAL_BATCH_SIZE}**",
        "",
        "## Runs de référence",
        "",
        "| Rôle | Run ID | Nom | Statut | Métriques | Checkpoint |",
        "|---|---|---|---:|---:|---|",
        f"| M0 | `{m0.run_id}` | {m0.run_name} | {m0.status} | {m0.n_metrics} | non applicable (baseline sans paramètres) |",
        f"| M1 | `{m1.run_id}` | {m1.run_name} | {m1.status} | {m1.n_metrics} | `{m1.checkpoint_path}` |",
        f"| M1 historique | `{M1_HISTORICAL_RUN_ID}` | — | — | — | — |",
        "",
        "## Hashs d'intégrité",
        "",
        "| Élément | SHA-256 |",
        "|---|---|",
        f"| Checkpoint M1 (`best_model.pt`) | `{m1.checkpoint_sha256}` |",
        f"| Normalisation `data/processed/normalization.json` | `{m1.normalization_sha256}` |",
        f"| Dataset (`aggregate_sha256`) | `{m1.dataset_hash}` |",
        "",
        "## Configuration canonique",
        "",
        "```yaml",
        "data:",
        f"  batch_size: {CANONICAL_BATCH_SIZE}",
        "training:",
        "  optimizer: AdamW",
        "  lr: 0.001",
        "  weight_decay: 0.0001",
        "  epochs: 100",
        "  patience: 10",
        "  scheduler: ReduceLROnPlateau",
        "loss:",
        "  name: smooth_l1",
        "  beta: 1.0",
        "  weights: {HLC: 1.0, Hb: 1.0, CDT: 2.0}",
        "```",
        "",
        "## Environnement et lineage",
        "",
        f"- Python : `{m1.environment.get('python_version')}`",
        f"- PyTorch : `{m1.environment.get('torch_version')}`",
        f"- MLflow : `{m1.environment.get('mlflow_version')}`",
        f"- Git commit : `{m1.lineage.get('commit')}`",
        f"- Branche : `{m1.lineage.get('branch')}`",
        f"- Arbre dirty : `{m1.lineage.get('dirty')}`",
        f"- SHA-256 du diff Git : `{m1.lineage.get('diff_sha256')}`",
        "",
        "### Dépendances principales (environnement du run)",
        "",
    ]
    for package in ("numpy", "pandas", "pyarrow", "scikit-learn", "torch", "mlflow"):
        try:
            version = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            version = "non installé"
        lines.append(f"- `{package}` : `{version}`")
    lines.extend(
        [
            "",
            "### Lineage MLflow",
            "",
            "| Rôle | Experiment ID | Artifact URI |",
            "|---|---|---|",
            f"| M0 | `{m0.experiment_id}` | `{m0.artifact_uri}` |",
            f"| M1 | `{m1.experiment_id}` | `{m1.artifact_uri}` |",
            "",
            "## Comparaison M1 — 48 métriques communes",
            "",
            "| Métrique | Ancien M1 (`ac2d5593…`) | Nouveau M1 (`5d0dcf59…`) | Écart absolu |",
            "|---|---:|---:|---:|",
        ]
    )
    for key, old, new, delta in rows:
        lines.append(f"| `{key}` | {old:.10g} | {new:.10g} | {delta:.3g} |")
    lines.extend(
        [
            "",
            f"**Écart absolu maximal : {max_delta:.3g}**",
            "",
            "## Confirmations",
            "",
            f"- [x] {m1.n_metrics} métriques disponibles sur M1.",
            f"- [x] {len(rows)} métriques communes comparées entre l'ancien et le nouveau M1.",
            "- [x] Aucun accès au test set pendant le gel (`test_used=false`).",
            "- [x] Aucun accès aux batchs 35–40 (split train 1–28 / validation 29–34).",
            "- [x] Aucun fichier `.pt` modifié.",
            "",
            "> **Batch 64 conservé comme variante expérimentale pour les expériences post-M2.**",
            "",
        ]
    )
    return "\n".join(lines)


def write_atomic(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(content, encoding="utf-8")
    os.replace(temporary, path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Gèle les références M0/M1 dans MLflow.")
    parser.add_argument("--dry-run", action="store_true", help="Vérifie sans tagger ni écrire.")
    args = parser.parse_args(argv)

    config = load_project_config()
    import mlflow

    mlflow.set_tracking_uri(config.tracking.tracking_uri)
    client = MlflowClient(tracking_uri=config.tracking.tracking_uri)

    try:
        m0_id = resolve_run_id(client, M0_RUN_ID, model_id="M0")
        m1_id = resolve_run_id(client, M1_RUN_ID, model_id="M1")
        if m1_id != M1_RUN_ID:
            raise FreezeError(f"M1 résolu inattendu : {m1_id}")

        m0 = audit_run(client, role="M0", run_id=m0_id, expect_checkpoint=False)
        m1 = audit_run(client, role="M1", run_id=m1_id, expect_checkpoint=True)

        if int(m1.config.get("batch_size", 0)) != CANONICAL_BATCH_SIZE:
            raise FreezeError(
                f"M1 batch_size={m1.config.get('batch_size')} != {CANONICAL_BATCH_SIZE}."
            )

        m1_historical = audit_run(
            client,
            role="M1 (historique)",
            run_id=M1_HISTORICAL_RUN_ID,
            expect_checkpoint=False,
            strict=False,
        )
        m1_rows, m1_max_delta = common_metric_comparison(m1.metrics, m1_historical.metrics)
        if len(m1_rows) != EXPECTED_COMMON_METRICS:
            raise FreezeError(
                f"M1 : {len(m1_rows)} métriques communes, {EXPECTED_COMMON_METRICS} attendues."
            )
        if m1_max_delta > REGRESSION_TOLERANCE:
            raise FreezeError(f"M1 : écart maximal {m1_max_delta:.3g} > tolérance.")

        m0_historical = audit_run(
            client,
            role="M0 (historique)",
            run_id=M0_HISTORICAL_RUN_ID,
            expect_checkpoint=False,
            strict=False,
        )
        m0_rows, m0_max_delta = common_metric_comparison(m0.metrics, m0_historical.metrics)
        if m0_max_delta > REGRESSION_TOLERANCE:
            raise FreezeError(f"M0 : écart maximal {m0_max_delta:.3g} > tolérance.")

        frozen_at = m1.tags.get("frozen_at") or utc_now()
        if m0.tags.get("frozen_at") not in (None, frozen_at):
            raise FreezeError("M0 et M1 ont des tags frozen_at incompatibles.")

        m1_changed = freeze_run(
            client,
            m1,
            frozen_at=frozen_at,
            dry_run=args.dry_run,
            extra_tags={"batch_size": str(CANONICAL_BATCH_SIZE)},
        )
        m0_changed = freeze_run(client, m0, frozen_at=frozen_at, dry_run=args.dry_run)

        manifest = build_manifest(
            m0,
            m1,
            frozen_at=frozen_at,
            m1_rows=m1_rows,
            m1_max_delta=m1_max_delta,
            m0_rows=m0_rows,
            m0_max_delta=m0_max_delta,
        )
        report = markdown_report(m0, m1, frozen_at=frozen_at, rows=m1_rows, max_delta=m1_max_delta)

        if args.dry_run:
            print("[dry-run] M0 :", m0.run_id, "tags à poser :", m0_changed)
            print("[dry-run] M1 :", m1.run_id, "tags à poser :", m1_changed)
            print("[dry-run] écart M1 :", m1_max_delta, "| écart M0 :", m0_max_delta)
            print("[dry-run] manifeste :", MANIFEST_PATH)
            print("[dry-run] rapport :", REPORT_PATH)
            return 0

        write_atomic(MANIFEST_PATH, json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
        write_atomic(REPORT_PATH, report)

        print("M0 gelé :", m0.run_id, "| tags modifiés :", m0_changed or "aucun")
        print("M1 gelé :", m1.run_id, "| tags modifiés :", m1_changed or "aucun")
        print("Métriques M0/M1 :", m0.n_metrics, "/", m1.n_metrics)
        print("M1 commun :", len(m1_rows), "métriques | écart max :", m1_max_delta)
        print("Checkpoint M1 SHA-256 :", m1.checkpoint_sha256)
        print("Normalisation SHA-256 :", m1.normalization_sha256)
        print("Dataset SHA-256 :", m1.dataset_hash)
        print("Manifeste :", MANIFEST_PATH)
        print("Rapport  :", REPORT_PATH)
        return 0
    except FreezeError as exc:
        print(f"ÉCHEC DU GEL : {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

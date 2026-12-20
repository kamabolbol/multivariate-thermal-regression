"""Prépare un bundle de release à partir d'un run MLflow déjà entraîné.

Le script ne lance **aucun entraînement** et n'écrit **jamais** dans MLflow.
Il vérifie le statut, les tags, les métriques, le lineage, les métadonnées et
les contraintes physiques avant de produire un bundle versionné.

Règles de publication :

- M0/M1 doivent porter ``reference=baseline_v001`` (références gelées) ;
- tout autre modèle (M2+) doit porter ``release_approved=true``, posé
  manuellement après validation, ET être autorisé par le verrou de protocole
  final P13 (``configs/final_protocol.lock.json`` par défaut) ; sans ce tag ou
  sans verrou valide contenant le ``run_id`` dans ``release_run_ids``, la
  publication est refusée ;
- ``test_used=false`` et ``artifact_status=complete`` sont obligatoires.

Usage :
    uv run python scripts/verify_release.py \
        --run-id 5d0dcf596daa48939b758095a3f1da72 \
        --model M1 --output-dir release
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import sys
from datetime import UTC, datetime
from pathlib import Path

os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")

from mlflow.tracking import MlflowClient

from coenergy.config import PROJECT_ROOT
from coenergy.evaluation.final_comparison import (
    FinalProtocolError,
    validate_release_authorization,
)

MANIFEST_PATH = PROJECT_ROOT / "configs" / "baseline_reference.json"
EXPECTED_N_METRICS = 66
BASELINE_MODELS = {
    "M0": "1975f37cf7d9436094384bb64c8a1010",
    "M1": "5d0dcf596daa48939b758095a3f1da72",
}
PHYSICAL_KEYS = ("HLC", "HLC_mit", "HLC_ext", "tau_b", "tau_n", "tau_inf")


def fail(message: str) -> None:
    print(f"[échec] {message}", file=sys.stderr)
    raise SystemExit(1)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--tracking-uri",
        default=os.environ.get("MLFLOW_TRACKING_URI", ""),
        help="URI MLflow en lecture seule. Défaut : MLFLOW_TRACKING_URI.",
    )
    parser.add_argument(
        "--protocol-lock",
        type=Path,
        default=PROJECT_ROOT / "configs" / "final_protocol.lock.json",
        help="Verrou de protocole final P13 requis pour M2+.",
    )
    args = parser.parse_args(argv)

    if not args.tracking_uri:
        print(
            "MLflow indisponible : MLFLOW_TRACKING_URI n'est pas configuré. "
            "La CD ne peut pas vérifier le run et s'arrête.",
            file=sys.stderr,
        )
        return 2

    client = MlflowClient(tracking_uri=args.tracking_uri)
    run = client.get_run(args.run_id)
    tags = run.data.tags
    if run.info.status != "FINISHED":
        fail(f"run {args.run_id} non FINISHED : {run.info.status}")
    if tags.get("test_used") != "false":
        fail(f"tag test_used={tags.get('test_used')!r} (le test set doit rester verrouillé)")
    if tags.get("artifact_status") != "complete":
        fail(f"tag artifact_status={tags.get('artifact_status')!r}")

    if args.model in BASELINE_MODELS and args.run_id != BASELINE_MODELS[args.model]:
        fail(f"{args.model} doit rester la référence gelée {BASELINE_MODELS[args.model]}")
    if args.model in BASELINE_MODELS:
        if tags.get("reference") != "baseline_v001":
            fail(f"{args.model} n'est pas tagué reference=baseline_v001")
    else:
        if tags.get("release_approved") != "true":
            fail(
                f"{args.model} n'est pas approuvé pour publication "
                "(tag release_approved=true requis après validation)"
            )
        try:
            validate_release_authorization(args.model, args.run_id, args.protocol_lock)
        except (FinalProtocolError, OSError, ValueError) as exc:
            fail(f"{args.model} : publication bloquée par le gel P13 — {exc}")

    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)

    client.download_artifacts(args.run_id, "reports/metrics.json", str(output))
    metrics = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
    if len(metrics) != EXPECTED_N_METRICS:
        fail(f"{len(metrics)} métriques, {EXPECTED_N_METRICS} attendues")
    if any(value is None or not math.isfinite(value) for value in metrics.values()):
        fail("métriques non finies détectées")
    missing_targets = [key for key in PHYSICAL_KEYS if not any(k.endswith(key) for k in metrics)]
    if missing_targets:
        fail(f"cibles physiques absentes des métriques : {missing_targets}")

    client.download_artifacts(args.run_id, "reports/lineage.json", str(output))
    lineage = json.loads((output / "lineage.json").read_text(encoding="utf-8"))
    if len(str(lineage.get("commit", ""))) != 40:
        fail("lineage : commit Git absent ou invalide")

    summary_path = Path(
        client.download_artifacts(args.run_id, "reports/evaluation_summary.json", str(output))
    )
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    consistency = summary.get("hlc_consistency")
    if not isinstance(consistency, dict) or not consistency.get("ok"):
        fail("contrainte physique HLC non vérifiée ou violée")

    checkpoint_sha: str | None = None
    try:
        checkpoint = Path(
            client.download_artifacts(args.run_id, "checkpoint/best_model.pt", str(output))
        )
        checkpoint_sha = sha256_file(checkpoint)
        target = output / "model.pt"
        if checkpoint.resolve() != target.resolve():
            shutil.copy2(checkpoint, target)
    except Exception:  # noqa: BLE001 - M0 n'a pas de checkpoint
        if args.model != "M0":
            fail(f"{args.model} : checkpoint introuvable")
        print("[info] M0 : aucun checkpoint (baseline sans paramètres)")

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    entry = manifest.get("runs", {}).get(args.model, {})
    expected_sha = entry.get("checkpoint_sha256")
    if expected_sha and checkpoint_sha != expected_sha:
        fail("hash du checkpoint différent du manifeste gelé")

    bundle = {
        "schema_version": "1.0",
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "model": args.model,
        "run_id": args.run_id,
        "run_name": tags.get("mlflow.runName"),
        "reference": tags.get("reference"),
        "metrics_count": len(metrics),
        "metrics_sha256": sha256_file(output / "metrics.json"),
        "checkpoint_sha256": checkpoint_sha,
        "lineage": lineage,
        "environment": {
            "python_version": tags.get("python_version"),
            "torch_version": tags.get("torch_version"),
            "mlflow_version": tags.get("mlflow_version"),
        },
        "hlc_consistency": consistency,
    }
    (output / "release.json").write_text(
        json.dumps(bundle, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    notes = [
        f"# {args.model} — run `{args.run_id}`",
        "",
        f"- Modèle : **{args.model}**",
        f"- Run MLflow : `{args.run_id}`",
        f"- Métriques : {len(metrics)}",
        f"- Checkpoint SHA-256 : `{checkpoint_sha}`",
        f"- Commit Git : `{lineage.get('commit')}`",
        f"- HLC cohérent : `{consistency.get('ok')}`",
        "- Publication depuis un run déjà entraîné ; aucun entraînement en CD.",
        "",
    ]
    (output / "release_notes.md").write_text("\n".join(notes), encoding="utf-8")
    print(f"Bundle prêt : {output}")
    print(f"Checkpoint SHA-256 : {checkpoint_sha}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

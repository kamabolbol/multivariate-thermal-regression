"""Vérifie en lecture seule que MLflow correspond au manifeste gelé.

Le script ne modifie ni run, ni tag, ni métrique, ni artefact. Il est utilisé
par le workflow ``ml-validation`` uniquement lorsqu'un accès MLflow sécurisé
est configuré ; sans accès, le workflow correspondant est explicitement
« skipped » et jamais présenté comme validé.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")

from mlflow.tracking import MlflowClient

from coenergy.config import PROJECT_ROOT

MANIFEST_PATH = PROJECT_ROOT / "configs" / "baseline_reference.json"
EXPECTED_N_METRICS = 66
EXPECTED_BATCH_SIZE = 256


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fail(message: str) -> None:
    print(f"[échec] {message}", file=sys.stderr)
    raise SystemExit(1)


def verify_run(client: MlflowClient, role: str, entry: dict[str, object]) -> None:
    run_id = str(entry["run_id"])
    run = client.get_run(run_id)
    tags = run.data.tags
    if run.info.status != "FINISHED":
        fail(f"{role} ({run_id}) n'est pas FINISHED : {run.info.status}")
    if tags.get("reference") != "baseline_v001":
        fail(f"{role} : tag reference={tags.get('reference')!r}")
    if tags.get("n_metrics") != str(EXPECTED_N_METRICS):
        fail(f"{role} : tag n_metrics={tags.get('n_metrics')!r}")
    if tags.get("regression_check") != "passed":
        fail(f"{role} : tag regression_check={tags.get('regression_check')!r}")
    if role == "M1" and tags.get("batch_size") != str(EXPECTED_BATCH_SIZE):
        fail(f"M1 : tag batch_size={tags.get('batch_size')!r}")

    with tempfile.TemporaryDirectory() as directory:
        local = Path(directory)
        client.download_artifacts(run_id, "reports/metrics.json", str(local))
        metrics = json.loads((local / "metrics.json").read_text(encoding="utf-8"))
        if len(metrics) != EXPECTED_N_METRICS:
            fail(f"{role} : {len(metrics)} métriques, {EXPECTED_N_METRICS} attendues")

        expected_checkpoint = entry.get("checkpoint_sha256")
        if expected_checkpoint:
            downloaded = client.download_artifacts(run_id, "checkpoint/best_model.pt", str(local))
            actual = sha256_file(Path(downloaded))
            if actual != expected_checkpoint:
                fail(f"{role} : hash du checkpoint différent du manifeste")
    print(f"[ok] {role} ({run_id}) conforme au manifeste")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tracking-uri",
        default=os.environ.get("MLFLOW_TRACKING_URI", ""),
        help="URI MLflow (lecture seule). Défaut : variable MLFLOW_TRACKING_URI.",
    )
    args = parser.parse_args(argv)

    if not args.tracking_uri:
        print("MLflow indisponible : MLFLOW_TRACKING_URI n'est pas configuré.", file=sys.stderr)
        return 2

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    client = MlflowClient(tracking_uri=args.tracking_uri)
    for role in ("M0", "M1"):
        verify_run(client, role, manifest["runs"][role])
    print("Validation MLflow en lecture seule : OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

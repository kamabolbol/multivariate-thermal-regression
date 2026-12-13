"""Contrôles CI non destructifs pour CoEnergy.

Le script est volontairement séparé en sous-commandes pour que chaque étape
GitHub Actions soit lisible et échoue avec un message explicite :

``configs``
    Syntaxe YAML/TOML, batch canonique et cohérence des configurations.
``imports``
    Imports critiques et frontières d'architecture (pas de MLflow dans le
    moteur d'entraînement, pas de framework lourd dans le CQAF).
``integrity``
    Règles d'intégrité expérimentale : aucun accès aux batchs 35–40, aucun
    binaire interdit versionné, contrat ``HLC = HLC_mit + HLC_ext``.
``manifest``
    Validation du manifeste versionné ``configs/baseline_reference.json``.

Aucune sous-commande n'écrit dans MLflow, ne charge le dataset complet ni ne
modifie un checkpoint.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import tomllib
from datetime import datetime
from pathlib import Path

import yaml

from coenergy.config import PROJECT_ROOT, load_project_config

CONFIG_DIR = PROJECT_ROOT / "configs"
MANIFEST_PATH = CONFIG_DIR / "baseline_reference.json"
EXPECTED_BATCH_SIZE = 256
EXPECTED_N_METRICS = 66
EXPECTED_COMMON_METRICS = 48
MAX_ABS_DELTA = 1e-12
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
RUN_ID_RE = re.compile(r"^[0-9a-f]{32}$")
FORBIDDEN_TRACKED = (
    "Batchs/",
    "mlruns/",
    "checkpoints/",
    "data/processed/",
)
FORBIDDEN_SUFFIXES = (".pt", ".pth", ".ckpt", ".h5", ".parquet")

FAILURES: list[str] = []


def check(condition: bool, message: str) -> None:
    if condition:
        print(f"  [ok] {message}")
        return
    FAILURES.append(message)
    print(f"  [échec] {message}")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_configs() -> None:
    print("== Configuration ==")
    yaml_files = sorted(CONFIG_DIR.glob("*.yaml"))
    check(bool(yaml_files), "au moins un fichier YAML de configuration")
    for path in yaml_files:
        try:
            yaml.safe_load(path.read_text(encoding="utf-8"))
            print(f"  [ok] YAML valide : {path.name}")
        except yaml.YAMLError as exc:  # pragma: no cover - message CI
            check(False, f"YAML invalide {path.name} : {exc}")
    for path in sorted(CONFIG_DIR.glob("*.toml")):
        try:
            tomllib.loads(path.read_text(encoding="utf-8"))
            print(f"  [ok] TOML valide : {path.name}")
        except tomllib.TOMLDecodeError as exc:  # pragma: no cover - message CI
            check(False, f"TOML invalide {path.name} : {exc}")

    training = yaml.safe_load((CONFIG_DIR / "training.yaml").read_text(encoding="utf-8"))
    batch_size = training.get("data", {}).get("batch_size")
    check(
        batch_size == EXPECTED_BATCH_SIZE,
        f"batch canonique = {EXPECTED_BATCH_SIZE} (observé : {batch_size})",
    )
    config = load_project_config()
    check(
        config.training.batch_size == EXPECTED_BATCH_SIZE,
        f"TrainingConfig.batch_size chargé = {EXPECTED_BATCH_SIZE}",
    )
    check(
        config.training.epochs == 100 and config.training.patience == 10,
        "epochs/patience canoniques inchangés (100/10)",
    )
    check(
        config.training.loss_weights == {"HLC": 1.0, "Hb": 1.0, "CDT": 2.0},
        "poids de perte canoniques inchangés",
    )


def check_imports() -> None:
    print("== Imports critiques et frontières ==")
    modules = (
        "coenergy.data",
        "coenergy.features",
        "coenergy.models",
        "coenergy.training",
        "coenergy.evaluation",
        "coenergy.quality",
    )
    for name in modules:
        try:
            __import__(name)
            print(f"  [ok] import {name}")
        except Exception as exc:  # noqa: BLE001 - message CI explicite
            check(False, f"import {name} : {exc}")

    check("mlflow" not in sys.modules, "l'import du cœur n'importe pas MLflow")
    check("streamlit" not in sys.modules, "l'import du cœur n'importe pas Streamlit")
    check("airflow" not in sys.modules, "l'import du cœur n'importe pas Airflow")


def check_integrity() -> None:
    print("== Intégrité expérimentale ==")
    from coenergy.data.loader import load_batch
    from coenergy.data.schema import TEST_BATCHES

    check(list(TEST_BATCHES) == list(range(35, 41)), "batchs de test = 35–40")
    try:
        load_batch(35, PROJECT_ROOT / "Batchs")
        check(False, "le chargement du batch 35 doit être refusé")
    except PermissionError:
        print("  [ok] le chargement du batch 35 est refusé avant tout accès disque")
    except FileNotFoundError:
        check(False, "le refus du batch 35 doit précéder l'accès disque")

    tracked = subprocess.run(
        ["git", "ls-files"],
        cwd=PROJECT_ROOT,
        check=False,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    forbidden = [
        path
        for path in tracked
        if path.startswith(FORBIDDEN_TRACKED) or path.endswith(FORBIDDEN_SUFFIXES)
    ]
    check(not forbidden, f"aucun binaire interdit versionné (trouvés : {forbidden[:3]})")

    import torch

    from coenergy.data.schema import TARGET_LABELS
    from coenergy.models.base import (
        CONSTRAINT_TOLERANCE,
        validate_model_output,
    )
    from coenergy.models.mlp import ThermalModel

    model = ThermalModel(input_dim=30)
    with torch.no_grad():
        outputs = model(torch.zeros(2, 30))
    validate_model_output(outputs, batch_size=2)
    check(
        set(outputs) == {"HLC", "Hb", "CDT"},
        "contrat de sortie du modèle inchangé",
    )
    check(
        bool((outputs["HLC"] >= 0).all()),
        "positivité des sorties garantie",
    )
    hlc = outputs["HLC"].sum(dim=1)
    check(
        bool((hlc - outputs["Hb"].sum(dim=1)).abs().max() <= CONSTRAINT_TOLERANCE),
        "HLC = HLC_mit + HLC_ext dans le contrat",
    )
    check(
        list(TARGET_LABELS) == ["HLC", "HLC_mit", "HLC_ext", "tau_b", "tau_n", "tau_inf"],
        "ordre canonique des 6 cibles",
    )


def check_manifest() -> None:
    print("== Manifeste de référence ==")
    check(MANIFEST_PATH.is_file(), f"manifeste présent : {MANIFEST_PATH.name}")
    if not MANIFEST_PATH.is_file():
        return
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    check(manifest.get("reference") == "baseline_v001", "référence = baseline_v001")
    check(
        manifest.get("canonical_batch_size") == EXPECTED_BATCH_SIZE,
        f"batch canonique du manifeste = {EXPECTED_BATCH_SIZE}",
    )
    check(manifest.get("expected_metrics") == EXPECTED_N_METRICS, "66 métriques attendues")
    check(
        manifest.get("expected_common_metrics") == EXPECTED_COMMON_METRICS,
        "48 métriques communes attendues",
    )
    for key in ("dataset_hash", "normalization_sha256"):
        check(bool(SHA256_RE.match(str(manifest.get(key, "")))), f"{key} est un SHA-256")
    try:
        datetime.fromisoformat(str(manifest.get("frozen_at")))
        print("  [ok] frozen_at est un ISO-8601 valide")
    except ValueError:
        check(False, f"frozen_at invalide : {manifest.get('frozen_at')!r}")

    runs = manifest.get("runs", {})
    check(set(runs) == {"M0", "M1"}, "runs M0 et M1 déclarés")
    for role in ("M0", "M1"):
        entry = runs.get(role, {})
        check(bool(RUN_ID_RE.match(str(entry.get("run_id", "")))), f"{role} a un run_id MLflow")
        check(entry.get("n_metrics") == EXPECTED_N_METRICS, f"{role} = 66 métriques")
        check(entry.get("regression_check") == "passed", f"{role} non-régression validée")
        check(
            entry.get("common_metrics") == EXPECTED_COMMON_METRICS,
            f"{role} = 48 métriques communes",
        )
        check(
            float(entry.get("max_abs_delta", 1.0)) <= MAX_ABS_DELTA,
            f"{role} écart maximal <= {MAX_ABS_DELTA}",
        )
    check(runs["M1"].get("batch_size") == EXPECTED_BATCH_SIZE, "M1 tagué batch 256")
    check(
        runs["M0"].get("checkpoint_status") == "not_applicable",
        "M0 sans checkpoint (baseline sans paramètres)",
    )
    checkpoint_sha = runs["M1"].get("checkpoint_sha256")
    check(bool(SHA256_RE.match(str(checkpoint_sha))), "checkpoint M1 : SHA-256 enregistré")

    checkpoint = PROJECT_ROOT / str(runs["M1"].get("checkpoint", ""))
    if checkpoint.is_file():
        check(sha256_file(checkpoint) == checkpoint_sha, "checkpoint M1 intact (SHA-256)")
    else:
        print("  [info] checkpoint absent localement : vérification de hash ignorée")

    normalization = PROJECT_ROOT / "data" / "processed" / "normalization.json"
    if normalization.is_file():
        check(
            sha256_file(normalization) == manifest.get("normalization_sha256"),
            "normalisation canonique intacte (SHA-256)",
        )
    else:
        print("  [info] normalisation absente localement : vérification de hash ignorée")

    check(
        manifest.get("git_dirty") is True,
        "le manifeste documente explicitement l'arbre dirty d'origine",
    )


COMMANDS = {
    "configs": check_configs,
    "imports": check_imports,
    "integrity": check_integrity,
    "manifest": check_manifest,
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=sorted(COMMANDS))
    parser.add_argument("--report", type=Path, help="écrit un rapport Markdown")
    args = parser.parse_args(argv)

    COMMANDS[args.command]()

    status = "OK" if not FAILURES else "ÉCHEC"
    print(f"\nRésultat {args.command} : {status}")
    if FAILURES:
        for message in FAILURES:
            print(f"  - {message}", file=sys.stderr)
        return 1
    if args.report:
        lines = [f"# Contrôle CI `{args.command}`", "", f"Résultat : **{status}**", ""]
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

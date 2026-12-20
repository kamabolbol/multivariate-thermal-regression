"""Garde P14 — accès au test 35–40 verrouillé par défaut et passage unique.

Le garde historique refusait systématiquement tout accès au test. Le mécanisme
officiel ajouté ici conserve ce refus par défaut, mais permet un accès contrôlé
uniquement lorsqu'une autorisation humaine explicite, hashée et limitée au
benchmark M0–M5 est fournie via un fichier dédié.

Garanties :

- le garde d'entraînement ``SeriesSimulationDataset`` / ``load_batch`` reste
  inchangé et continue de refuser 35–40 sans ``allow_test=True`` ;
- ``require_test_access`` sans enregistrement d'autorisation valide refuse
  toujours, même avec un simple dictionnaire ``{"human_approval": True}`` ;
- l'accès réel passe par ``authorized_final_test_session`` : vérification des
  hashes du dataset final, journalisation horodatée et consommation unique
  (lease) avant toute lecture des batches ;
- aucune écriture dans les batches, aucun entraînement, aucun réglage.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from coenergy.data.loader import load_batch
from coenergy.data.schema import TEST_BATCHES
from coenergy.evaluation.final_comparison import (
    FinalProtocolError,
    check_protocol_lock,
)

P14_STATUS = "authorized_access_available_single_pass_locked_by_default"
P14_ACCESS_IMPLEMENTED = True

AUTHORIZATION_SCHEMA_VERSION = "coenergy_final_test_campaign_authorization_v1"
AUTHORIZED_BATCHES: tuple[int, ...] = tuple(TEST_BATCHES)
AUTHORIZED_MODELS: tuple[str, ...] = ("M0", "M1", "M2", "M3", "M4", "M5")
AUTHORIZED_PURPOSE = "independent_final_test_benchmark_m0_m5_only"
PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_LOCK_RELATIVE_PATH = Path("configs/final_protocol.lock.json")
DEFAULT_COHORT_RELATIVE_PATH = Path(
    "docs/reports/phase_g_preregistration/model_cohort_manifest.json"
)
DEFAULT_TEST_MANIFEST_RELATIVE_PATHS = (
    "manifests/SHA256SUMS",
    "manifests/split.json",
    "manifests/dataset-metadata.json",
)
DEFAULT_ACCESS_LOG_DIR = Path("reports/kaggle/final_test_campaign")


class FinalTestAccessError(PermissionError):
    """Tentative d'accès au test 35–40 avant autorisation humaine valide."""


def _canonical(payload: Any) -> bytes:
    return json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str
    ).encode("utf-8")


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def authorization_checksum(record: Mapping[str, Any]) -> str:
    body = {key: value for key, value in record.items() if key != "checksum"}
    return _sha256_bytes(_canonical(body))


def _load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FinalTestAccessError(f"Fichier JSON introuvable : {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise FinalTestAccessError(f"JSON illisible ({path}) : {exc}") from exc
    if not isinstance(payload, dict):
        raise FinalTestAccessError(f"Objet JSON attendu dans {path}.")
    return payload


def _iso_utc(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value:
        raise FinalTestAccessError(f"Champ {field} manquant ou invalide.")
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as exc:
        raise FinalTestAccessError(f"Champ {field} non ISO-8601 : {value!r}") from exc
    if parsed.tzinfo is None:
        raise FinalTestAccessError(f"Champ {field} sans fuseau horaire UTC.")
    return value


def _utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.tmp-", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _append_jsonl(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False, sort_keys=True) + "\n")


def verify_p13_prerequisites(lock_path: str | Path, *, protocol_dir: str | Path | None = None) -> dict[str, Any]:
    """Vérifie le verrou P13 et retourne l'état des prérequis P14 (sans test)."""

    kwargs: dict[str, Any] = {}
    if protocol_dir is not None:
        kwargs["protocol_dir"] = protocol_dir
    report = check_protocol_lock(lock_path, **kwargs)
    if report.get("test_access_authorized") is not False:
        raise FinalTestAccessError("Le verrou P13 ne doit jamais autoriser le test.")
    selected = report.get("selected_candidate")
    candidate_ready = selected is not None and bool(report.get("candidate_run_ids"))
    return {
        "p14_status": P14_STATUS,
        "p13_lock_ok": True,
        "test_access_authorized": False,
        "access_implemented": P14_ACCESS_IMPLEMENTED,
        "authorized_access_mechanism": "single_pass_authorization_record",
        "authorization_required": True,
        "selected_candidate": selected,
        "candidate_ready": candidate_ready,
        "candidate_run_ids": list(report.get("candidate_run_ids", [])),
        "release_run_ids": list(report.get("release_run_ids", [])),
        "test_batches_forbidden": list(TEST_BATCHES),
        "note": (
            "Mécanisme P14 disponible mais verrouillé par défaut : un enregistrement "
            "d'autorisation humaine explicite, hashé et à passage unique est requis."
        ),
    }


def _validate_authorization_structure(record: Mapping[str, Any]) -> dict[str, Any]:
    if record.get("schema_version") != AUTHORIZATION_SCHEMA_VERSION:
        raise FinalTestAccessError("Version de schéma d'autorisation invalide.")
    for field in ("authorization_id", "approved_at_utc", "approver", "scope", "models"):
        if not record.get(field):
            raise FinalTestAccessError(f"Champ d'autorisation manquant : {field}")
    _iso_utc(record.get("approved_at_utc"), "approved_at_utc")
    checksum = record.get("checksum")
    if not isinstance(checksum, str) or len(checksum) != 64:
        raise FinalTestAccessError("Checksum d'autorisation absent ou invalide.")
    if checksum != authorization_checksum(record):
        raise FinalTestAccessError("Checksum d'autorisation altéré.")

    approver = record.get("approver")
    if not isinstance(approver, Mapping):
        raise FinalTestAccessError("Bloc approver invalide.")
    for field in ("role", "approval_channel", "approval_text"):
        if not approver.get(field):
            raise FinalTestAccessError(f"Approbateur incomplet : {field}")
    if approver.get("signature_claimed") is not False:
        raise FinalTestAccessError(
            "Aucune signature cryptographique ne doit être revendiquée sans vérification."
        )
    if approver.get("cryptographic_signature") not in (None, ""):
        raise FinalTestAccessError(
            "Signature cryptographique non prise en charge : ne pas inventer de signature."
        )

    scope = record.get("scope")
    if not isinstance(scope, Mapping):
        raise FinalTestAccessError("Bloc scope invalide.")
    if [int(v) for v in scope.get("batches", [])] != list(AUTHORIZED_BATCHES):
        raise FinalTestAccessError("Périmètre batches différent de 35–40.")
    if [str(v) for v in scope.get("models", [])] != list(AUTHORIZED_MODELS):
        raise FinalTestAccessError("Périmètre modèles différent de M0–M5.")
    if scope.get("purpose") != AUTHORIZED_PURPOSE:
        raise FinalTestAccessError("Finalité d'autorisation non conforme.")
    for flag in ("single_pass", "no_training", "no_tuning", "no_selection"):
        if scope.get(flag) is not True:
            raise FinalTestAccessError(f"Contrainte d'autorisation non satisfaite : {flag}.")
    forbidden = {str(item).lower() for item in scope.get("forbidden_operations", [])}
    required_forbidden = {
        "training",
        "fine_tuning",
        "calibration",
        "hyperparameter_tuning",
        "model_selection",
        "test_data_modification",
    }
    if not required_forbidden <= forbidden:
        raise FinalTestAccessError("Liste des opérations interdites incomplète.")

    state = str(record.get("state", ""))
    if not state.startswith("RECORDED_ACTIVE"):
        raise FinalTestAccessError(f"État d'autorisation non actif : {state!r}.")
    audit_trail = record.get("audit_trail")
    if not isinstance(audit_trail, list) or not audit_trail:
        raise FinalTestAccessError("Trace d'audit d'autorisation manquante.")

    models = record.get("models")
    if not isinstance(models, list) or len(models) != len(AUTHORIZED_MODELS):
        raise FinalTestAccessError("Cohorte d'autorisation incomplète.")
    model_map = {str(item.get("id")): item for item in models if isinstance(item, Mapping)}
    if tuple(sorted(model_map)) != tuple(sorted(AUTHORIZED_MODELS)):
        raise FinalTestAccessError("Identifiants de modèles autorisés incohérents.")
    for model_id in AUTHORIZED_MODELS:
        entry = model_map[model_id]
        for field in ("model_name", "run_id", "config_sha256", "normalizer_sha256"):
            if not entry.get(field):
                raise FinalTestAccessError(f"Modèle {model_id} incomplet : {field}")
        if model_id == "M0":
            if entry.get("checkpoint_sha256") not in (None, ""):
                raise FinalTestAccessError("M0 ne doit pas déclarer de checkpoint.")
        elif not entry.get("checkpoint_sha256"):
            raise FinalTestAccessError(f"Checkpoint hash manquant pour {model_id}.")

    protocol = record.get("protocol")
    if not isinstance(protocol, Mapping):
        raise FinalTestAccessError("Bloc protocol invalide.")
    for field in (
        "protocol_version",
        "lock_sha256",
        "cohort_manifest_path",
        "cohort_manifest_sha256",
    ):
        if not protocol.get(field):
            raise FinalTestAccessError(f"Protocole incomplet : {field}")

    test_dataset = record.get("test_dataset")
    if not isinstance(test_dataset, Mapping):
        raise FinalTestAccessError("Bloc test_dataset invalide.")
    if [int(v) for v in test_dataset.get("batches", [])] != list(AUTHORIZED_BATCHES):
        raise FinalTestAccessError("Batches du dataset final différents de 35–40.")
    if int(test_dataset.get("n_files", 0)) != 6:
        raise FinalTestAccessError("Le dataset final doit déclarer exactement 6 fichiers.")
    manifest_files = test_dataset.get("manifest_files")
    if not isinstance(manifest_files, Mapping):
        raise FinalTestAccessError("Hashes de manifestes du dataset final absents.")
    for rel in DEFAULT_TEST_MANIFEST_RELATIVE_PATHS:
        if not manifest_files.get(rel):
            raise FinalTestAccessError(f"Hash de manifeste manquant : {rel}")
    batch_hashes = test_dataset.get("batch_sha256")
    if not isinstance(batch_hashes, Mapping):
        raise FinalTestAccessError("Hashes des batches finaux absents.")
    if sorted(int(key) for key in batch_hashes) != list(AUTHORIZED_BATCHES):
        raise FinalTestAccessError("Hashes de batches finaux incomplets.")
    return json.loads(json.dumps(record))


def validate_authorization_record(
    record_path: str | Path,
    *,
    project_root: str | Path | None = None,
    lock_path: str | Path | None = None,
    dataset_root: str | Path | None = None,
) -> dict[str, Any]:
    """Valide l'enregistrement d'autorisation et ses liaisons de protocole.

    Sans ``dataset_root``, seuls le protocole, la cohorte et les manifestes
    d'en-tête sont vérifiés ; aucun batch n'est lu. Avec ``dataset_root``, les
    manifestes du dataset final sont aussi vérifiés octet par octet.
    """

    root = Path(project_root).resolve() if project_root is not None else PROJECT_ROOT
    record = _load_json(Path(record_path))
    record = _validate_authorization_structure(record)
    protocol = record["protocol"]
    effective_lock = (
        Path(lock_path)
        if lock_path is not None
        else root / str(protocol.get("lock_path") or DEFAULT_LOCK_RELATIVE_PATH)
    )
    if not effective_lock.is_file():
        raise FinalTestAccessError(f"Verrou P13 introuvable : {effective_lock}")
    actual_lock_sha = sha256_file(effective_lock)
    if actual_lock_sha != str(protocol.get("lock_sha256")):
        raise FinalTestAccessError("SHA-256 du verrou P13 différent de l'autorisation.")
    if record["protocol"].get("protocol_version") != "coenergy_final_v001":
        raise FinalTestAccessError("Version de protocole d'autorisation non supportée.")
    try:
        lock_report = check_protocol_lock(effective_lock, protocol_dir=root)
    except (FinalProtocolError, OSError, ValueError) as exc:
        raise FinalTestAccessError(f"Prérequis P13 invalides : {exc}") from exc
    if lock_report.get("test_access_authorized") is not False:
        raise FinalTestAccessError("Le verrou P13 ne doit jamais autoriser le test.")
    if lock_report.get("selected_candidate") is not None:
        raise FinalTestAccessError(
            "Le benchmark M0–M5 requiert selected_candidate=null (aucune sélection)."
        )
    if lock_report.get("release_run_ids"):
        raise FinalTestAccessError(
            "Le benchmark M0–M5 requiert release_run_ids vide (aucune sélection)."
        )

    cohort_path = root / str(protocol["cohort_manifest_path"])
    if not cohort_path.is_file():
        raise FinalTestAccessError(f"Manifeste de cohorte introuvable : {cohort_path}")
    if sha256_file(cohort_path) != str(protocol["cohort_manifest_sha256"]):
        raise FinalTestAccessError("SHA-256 du manifeste de cohorte modifié.")
    cohort = _load_json(cohort_path)
    cohort_models = {str(item.get("id")): item for item in cohort.get("models", [])}
    if tuple(sorted(cohort_models)) != tuple(sorted(AUTHORIZED_MODELS)):
        raise FinalTestAccessError("Cohorte préenregistrée différente de M0–M5.")
    auth_models = {str(item["id"]): item for item in record["models"]}
    for model_id in AUTHORIZED_MODELS:
        source = cohort_models[model_id]
        entry = auth_models[model_id]
        if str(entry["run_id"]) != str(source.get("run_id")):
            raise FinalTestAccessError(f"Run ID autorisé incohérent pour {model_id}.")
        if str(entry["config_sha256"]) != str(source.get("config_sha256")):
            raise FinalTestAccessError(f"Hash config incohérent pour {model_id}.")
        normalizer = source.get("normalizer") or {}
        if normalizer.get("artifact_sha256") and str(entry["normalizer_sha256"]) != str(
            normalizer["artifact_sha256"]
        ):
            raise FinalTestAccessError(f"Hash normalizer incohérent pour {model_id}.")
        checkpoint = source.get("checkpoint") or {}
        expected_ckpt = checkpoint.get("reported_sha256")
        if model_id == "M0":
            if expected_ckpt is not None:
                raise FinalTestAccessError("Cohorte M0 incohérente (checkpoint inattendu).")
        elif str(entry["checkpoint_sha256"]) != str(expected_ckpt):
            raise FinalTestAccessError(f"Hash checkpoint incohérent pour {model_id}.")

    test_dataset = record["test_dataset"]
    manifest_files = test_dataset["manifest_files"]
    if dataset_root is not None:
        dataset = Path(dataset_root)
        for rel in DEFAULT_TEST_MANIFEST_RELATIVE_PATHS:
            path = dataset / rel
            if not path.is_file():
                raise FinalTestAccessError(f"Manifeste du dataset final introuvable : {path}")
            actual = sha256_file(path)
            if actual != str(manifest_files[rel]):
                raise FinalTestAccessError(f"Hash de manifeste dataset altéré : {rel}")
        expected_bundle = str(test_dataset.get("manifest_bundle_sha256") or "")
        bundle_payload = {
            rel: str(manifest_files[rel]) for rel in DEFAULT_TEST_MANIFEST_RELATIVE_PATHS
        }
        if expected_bundle and authorization_checksum(bundle_payload) != expected_bundle:
            raise FinalTestAccessError("Hash canonique du bundle de manifestes incohérent.")
    return record


def require_test_access(
    *,
    lock_path: str | Path | None = None,
    authorization: Mapping[str, Any] | None = None,
    target_batch_ids: tuple[int, ...] | list[int] | None = None,
    authorization_record_path: str | Path | None = None,
    project_root: str | Path | None = None,
    models: tuple[str, ...] | list[str] | None = None,
) -> dict[str, Any] | None:
    """Contrôle l'accès test ; refuse par défaut, accepte uniquement un enregistrement valide."""

    requested_batches = [int(value) for value in target_batch_ids] if target_batch_ids is not None else []
    if authorization_record_path is None:
        if target_batch_ids is not None:
            forbidden = [value for value in requested_batches if value in set(TEST_BATCHES)]
            if forbidden:
                raise FinalTestAccessError(
                    f"Accès aux batches de test 35–40 {forbidden} refusé : "
                    "enregistrement d'autorisation requis."
                )
        detail = "aucun mécanisme d'accès test fourni (enregistrement requis)"
        if authorization is not None and not authorization.get("human_approval", False):
            detail = "autorisation humaine absente"
        elif lock_path is not None:
            try:
                verify_p13_prerequisites(lock_path, protocol_dir=project_root)
            except (FinalProtocolError, OSError, ValueError) as exc:
                raise FinalTestAccessError(f"Prérequis P13 invalides : {exc}") from exc
        raise FinalTestAccessError(
            "Accès au test 35–40 refusé (P14 verrouillé par défaut) : "
            f"{detail} ; autorisation humaine explicite nominative requise."
        )

    record = validate_authorization_record(
        authorization_record_path,
        project_root=project_root,
        lock_path=lock_path,
    )
    unauthorized_batches = [b for b in requested_batches if b not in set(AUTHORIZED_BATCHES)]
    if unauthorized_batches:
        raise FinalTestAccessError(
            f"Batches hors périmètre autorisé 35–40 : {unauthorized_batches}."
        )
    if models is not None:
        requested_models = [str(value) for value in models]
        unauthorized_models = [m for m in requested_models if m not in set(AUTHORIZED_MODELS)]
        if unauthorized_models:
            raise FinalTestAccessError(
                f"Modèles hors périmètre autorisé M0–M5 : {unauthorized_models}."
            )
    return record


class AuthorizedFinalTestSession:
    """Session d'accès unique et journalisée aux six batches 35–40."""

    def __init__(
        self,
        *,
        record: Mapping[str, Any],
        dataset_root: Path,
        raw_dir: Path,
        log_dir: Path,
        manifest_verification: Mapping[str, Any],
    ) -> None:
        self.record = dict(record)
        self.dataset_root = dataset_root
        self.raw_dir = raw_dir
        self.log_dir = log_dir
        self.manifest_verification = dict(manifest_verification)
        self.journal_path = log_dir / "access_journal.jsonl"
        self.lease_path = log_dir / "access_lease.json"
        self._loaded: set[int] = set()
        self._iterated = False
        self._batch_meta = {
            int(entry["batch_id"]): dict(entry)
            for entry in manifest_verification.get("batches", [])
        }

    def _log(self, event: str, **details: Any) -> None:
        payload = {
            "timestamp_utc": _utc_now(),
            "event": event,
            "authorization_id": self.record["authorization_id"],
            **details,
        }
        _append_jsonl(self.journal_path, payload)

    def iter_batches(self) -> Iterator[tuple[int, Any, dict[str, Any]]]:
        if self._iterated:
            raise FinalTestAccessError("Passage unique : itération déjà commencée.")
        self._iterated = True
        for batch_id in AUTHORIZED_BATCHES:
            if batch_id in self._loaded:
                raise FinalTestAccessError(f"Batch {batch_id} déjà chargé dans cette session.")
            meta = self._batch_meta[batch_id]
            path = self.raw_dir / f"batch_{batch_id}.pt"
            if not path.is_file():
                raise FinalTestAccessError(f"Batch final introuvable : {path}")
            actual_size = int(path.stat().st_size)
            actual_sha = sha256_file(path)
            if actual_size != int(meta["size_bytes"]) or actual_sha != str(meta["sha256"]):
                raise FinalTestAccessError(
                    f"Intégrité du batch {batch_id} non conforme au manifeste final."
                )
            self._log(
                "batch_open_start",
                batch_id=batch_id,
                file=str(path.name),
                size_bytes=actual_size,
                sha256=actual_sha,
            )
            batch = load_batch(batch_id, self.raw_dir, allow_test=True)
            self._loaded.add(batch_id)
            self._log(
                "batch_open_end",
                batch_id=batch_id,
                sha256=actual_sha,
                shape_hlc=list(getattr(batch.HLC, "shape", [])),
            )
            yield batch_id, batch, meta

    @property
    def loaded_batches(self) -> list[int]:
        return sorted(self._loaded)


def _verify_final_dataset_manifest(
    *,
    record: Mapping[str, Any],
    dataset_root: Path,
) -> dict[str, Any]:
    test_dataset = record["test_dataset"]
    manifest_files = test_dataset["manifest_files"]
    for rel in DEFAULT_TEST_MANIFEST_RELATIVE_PATHS:
        path = dataset_root / rel
        if not path.is_file():
            raise FinalTestAccessError(f"Manifeste dataset manquant : {path}")
        if sha256_file(path) != str(manifest_files[rel]):
            raise FinalTestAccessError(f"Hash de manifeste dataset altéré : {rel}")

    split = _load_json(dataset_root / "manifests/split.json")
    groups = split.get("groups") or {}
    test_group = groups.get("test") or {}
    files = test_group.get("files") or []
    declared_batches = sorted(int(item.get("batch")) for item in files)
    if declared_batches != list(AUTHORIZED_BATCHES):
        raise FinalTestAccessError("split.json ne couvre pas exactement les batches 35–40.")
    if int(test_group.get("n_files", 0)) != 6:
        raise FinalTestAccessError("split.json ne déclare pas 6 fichiers finaux.")
    raw_dir = dataset_root / "raw"
    if not raw_dir.is_dir():
        raise FinalTestAccessError(f"Répertoire raw absent : {raw_dir}")
    actual_files = sorted(path.name for path in raw_dir.iterdir() if path.is_file())
    expected_files = sorted(f"batch_{batch_id}.pt" for batch_id in AUTHORIZED_BATCHES)
    if actual_files != expected_files:
        raise FinalTestAccessError(
            "Contenu brut du dataset final non conforme (6 fichiers batch_35..40 attendus)."
        )

    sha_sums_path = dataset_root / "manifests/SHA256SUMS"
    sha_entries: dict[str, str] = {}
    for line in sha_sums_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        parts = stripped.split()
        if len(parts) != 2:
            raise FinalTestAccessError("Ligne SHA256SUMS invalide.")
        sha_entries[parts[1]] = parts[0]
    if len(sha_entries) != 6:
        raise FinalTestAccessError("SHA256SUMS doit contenir exactement 6 entrées.")

    batch_meta: list[dict[str, Any]] = []
    total_bytes = 0
    for entry in sorted(files, key=lambda item: int(item["batch"])):
        batch_id = int(entry["batch"])
        rel = str(entry["path"])
        expected_name = f"raw/batch_{batch_id}.pt"
        if rel != expected_name:
            raise FinalTestAccessError(f"Chemin de batch inattendu dans split.json : {rel}")
        expected_sha = str(test_dataset["batch_sha256"][str(batch_id)])
        if sha_entries.get(rel) != expected_sha:
            raise FinalTestAccessError(
                f"Hash batch {batch_id} incohérent entre SHA256SUMS et l'autorisation."
            )
        path = dataset_root / rel
        if not path.is_file():
            raise FinalTestAccessError(f"Batch final manquant : {path}")
        size = int(path.stat().st_size)
        if size != int(entry["bytes"]):
            raise FinalTestAccessError(f"Taille batch {batch_id} différente du manifeste.")
        actual_sha = sha256_file(path)
        if actual_sha != expected_sha:
            raise FinalTestAccessError(f"SHA-256 batch {batch_id} non conforme.")
        total_bytes += size
        batch_meta.append(
            {
                "batch_id": batch_id,
                "path": rel,
                "size_bytes": size,
                "sha256": actual_sha,
            }
        )
    if total_bytes != int(test_dataset.get("total_bytes", total_bytes)):
        raise FinalTestAccessError("Volume total des batches finaux non conforme.")
    return {
        "dataset_root": str(dataset_root),
        "batches": batch_meta,
        "n_files": len(batch_meta),
        "total_bytes": total_bytes,
        "manifest_files": {rel: str(manifest_files[rel]) for rel in DEFAULT_TEST_MANIFEST_RELATIVE_PATHS},
    }


@contextmanager
def authorized_final_test_session(
    *,
    authorization_record_path: str | Path,
    dataset_root: str | Path,
    project_root: str | Path | None = None,
    lock_path: str | Path | None = None,
    log_dir: str | Path | None = None,
) -> Iterator[AuthorizedFinalTestSession]:
    """Ouvre une session unique, journalisée et vérifiée sur les six batches 35–40.

    Toute erreur de validation survient avant le rendu de la session. Le lease
    est consommé avant la première lecture de batch : relancer la campagne est
    refusé même en cas d'échec ultérieur, ce qui garantit le passage unique.
    """

    root = Path(project_root).resolve() if project_root is not None else PROJECT_ROOT
    dataset = Path(dataset_root).resolve()
    output_log_dir = (
        Path(log_dir).resolve()
        if log_dir is not None
        else (root / DEFAULT_ACCESS_LOG_DIR).resolve()
    )
    record = validate_authorization_record(
        authorization_record_path,
        project_root=root,
        lock_path=lock_path,
        dataset_root=dataset,
    )
    manifest_verification = _verify_final_dataset_manifest(record=record, dataset_root=dataset)
    lease_path = output_log_dir / "access_lease.json"
    if lease_path.exists():
        raise FinalTestAccessError(
            f"Passage unique déjà consommé : lease présent ({lease_path})."
        )
    output_log_dir.mkdir(parents=True, exist_ok=True)
    started_at = _utc_now()
    lease = {
        "schema_version": "coenergy_final_test_access_lease_v1",
        "authorization_id": record["authorization_id"],
        "state": "CONSUMED_SINGLE_PASS",
        "consumed_at_utc": started_at,
        "dataset_root": str(dataset),
        "manifest_verification": manifest_verification,
        "journal_path": str(output_log_dir / "access_journal.jsonl"),
    }
    _atomic_write_json(lease_path, lease)
    journal_path = output_log_dir / "access_journal.jsonl"
    _append_jsonl(
        journal_path,
        {
            "timestamp_utc": started_at,
            "event": "session_start",
            "authorization_id": record["authorization_id"],
            "dataset_root": str(dataset),
            "n_files": manifest_verification["n_files"],
            "total_bytes": manifest_verification["total_bytes"],
            "batch_shas": {
                str(item["batch_id"]): item["sha256"] for item in manifest_verification["batches"]
            },
        },
    )
    session = AuthorizedFinalTestSession(
        record=record,
        dataset_root=dataset,
        raw_dir=dataset / "raw",
        log_dir=output_log_dir,
        manifest_verification=manifest_verification,
    )
    try:
        yield session
    except Exception as exc:
        session._log("session_error", error_type=type(exc).__name__, message=str(exc))
        raise
    finally:
        session._log(
            "session_end",
            loaded_batches=session.loaded_batches,
            all_six_loaded=len(session.loaded_batches) == len(AUTHORIZED_BATCHES),
        )


__all__ = [
    "AUTHORIZATION_SCHEMA_VERSION",
    "AUTHORIZED_BATCHES",
    "AUTHORIZED_MODELS",
    "AUTHORIZED_PURPOSE",
    "DEFAULT_ACCESS_LOG_DIR",
    "DEFAULT_COHORT_RELATIVE_PATH",
    "DEFAULT_LOCK_RELATIVE_PATH",
    "P14_ACCESS_IMPLEMENTED",
    "P14_STATUS",
    "AuthorizedFinalTestSession",
    "FinalTestAccessError",
    "authorization_checksum",
    "authorized_final_test_session",
    "require_test_access",
    "sha256_file",
    "validate_authorization_record",
    "verify_p13_prerequisites",
]

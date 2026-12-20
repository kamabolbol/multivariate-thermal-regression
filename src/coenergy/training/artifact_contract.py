"""Contrat versionné des artefacts M0–M4 et vérification de manifeste.

Le contrat central décrit, pour chaque modèle du registre, les artefacts
obligatoires et optionnels attendus dans le répertoire d'un run. Le manifeste
produit est un document JSON versionné qui liste chaque fichier avec son chemin
relatif, sa taille, son SHA-256, son caractère obligatoire et sa vérification.

Les chemins sont toujours confinés au répertoire de run : toute tentative
d'évasion (chemin absolu, ``..``, séparateur Windows, lien sortant) est refusée.
Le patch ``git_diff.patch`` reste optionnel lorsqu'un snapshot propre ne
possède pas d'historique Git ; l'omission est alors explicitée dans le manifeste
et la provenance reste vérifiée via ``lineage.json`` (aucun faux fichier vide).
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from coenergy.utils.serialization import write_json

ARTIFACT_CONTRACT_SCHEMA_VERSION = "coenergy_artifact_contract_v1"
ARTIFACT_MANIFEST_SCHEMA_VERSION = "coenergy_artifact_manifest_v1"
VERIFICATION_VERIFIED = "VERIFIED"
VERIFICATION_PARTIAL = "PARTIALLY_VERIFIED"
VERIFICATION_BLOCKED = "BLOCKED"
MANIFEST_FILENAME = "artifact_manifest.json"
PUBLICATION_REPORT_FILENAME = "publication_report.json"
ALLOWED_VERIFICATION_STATUSES = (
    VERIFICATION_VERIFIED,
    VERIFICATION_PARTIAL,
    VERIFICATION_BLOCKED,
)
REQUIRED_MANIFEST_FIELDS = (
    "schema_version",
    "run_id",
    "model_key",
    "created_at",
    "git_commit",
    "git_dirty",
    "split_version",
    "split_hash",
    "normalization_hash",
    "seed",
    "training_completed",
    "test_used",
    "artifacts",
    "verification_status",
)
FULL_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


class ArtifactContractError(ValueError):
    """Artefact manquant, manifeste incomplet ou chemin invalide."""


@dataclass(frozen=True)
class ArtifactContract:
    """Contrat d'artefacts d'un modèle (obligatoires, optionnels, exceptions)."""

    model_id: str
    model_key: str
    mandatory: tuple[str, ...]
    optional: tuple[str, ...] = ()
    exceptions: tuple[str, ...] = ()
    schema_version: str = ARTIFACT_CONTRACT_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if not self.model_id or not self.model_key:
            raise ArtifactContractError("Identité de contrat incomplète.")
        seen: set[str] = set()
        for name in (*self.mandatory, *self.optional):
            validate_relative_artifact_path(name)
            if name in seen:
                raise ArtifactContractError(f"Artefact déclaré deux fois : {name!r}.")
            seen.add(name)
        if self.optional and set(self.mandatory) & set(self.optional):
            raise ArtifactContractError("Un artefact ne peut pas être à la fois obligatoire et optionnel.")

    @property
    def expected(self) -> tuple[str, ...]:
        return (*self.mandatory, *self.optional)

    def is_mandatory(self, name: str) -> bool:
        return name in self.mandatory

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "model_id": self.model_id,
            "model_key": self.model_key,
            "mandatory": list(self.mandatory),
            "optional": list(self.optional),
            "exceptions": list(self.exceptions),
        }


def validate_relative_artifact_path(path: Any) -> str:
    """Valide un nom relatif simple sans évasion hors du répertoire de run."""

    if not isinstance(path, str) or not path.strip():
        raise ArtifactContractError("Chemin d'artefact vide ou non textuel.")
    if "\\" in path or "\x00" in path:
        raise ArtifactContractError(f"Chemin d'artefact interdit : {path!r}.")
    pure = PurePosixPath(path)
    if pure.is_absolute() or any(part in {"", ".", ".."} for part in pure.parts):
        raise ArtifactContractError(f"Chemin d'artefact non relatif ou évasion : {path!r}.")
    if pure.as_posix() != path or len(pure.parts) != 1:
        raise ArtifactContractError(
            f"Chemin d'artefact invalide (nom de fichier relatif simple attendu) : {path!r}."
        )
    return path


_GIT_DIFF_EXCEPTION = (
    "git_diff.patch est optionnel pour un snapshot propre sans historique Git : "
    "l'absence est consignée dans omissions et la provenance reste contrôlée via lineage.json."
)
_SAVE_LAST_EXCEPTION = (
    "last_model.pt est optionnel dans le contrat central mais devient obligatoire "
    "lorsque la configuration déclare save_last=true (marqué mandatory=true dans le manifeste)."
)

ARTIFACT_CONTRACTS: dict[str, ArtifactContract] = {
    "mean_baseline": ArtifactContract(
        model_id="M0",
        model_key="mean_baseline",
        mandatory=(
            "config.yaml",
            "metrics.json",
            "normalization.json",
            "evaluation_summary.json",
            "environment.json",
            "lineage.json",
        ),
        optional=("git_diff.patch",),
        exceptions=(_GIT_DIFF_EXCEPTION,),
    ),
    "mlp": ArtifactContract(
        model_id="M1",
        model_key="mlp",
        mandatory=(
            "config.yaml",
            "metrics.json",
            "normalization.json",
            "split_manifest.json",
            "data_manifest.json",
            "feature_schema.json",
            "model_summary.txt",
            "training_history.csv",
            "training_curves.png",
            "validation_predictions.csv",
            "validation_residuals.csv",
            "best_model.pt",
            "evaluation_summary.json",
            "environment.json",
            "lineage.json",
        ),
        optional=("git_diff.patch",),
        exceptions=(_GIT_DIFF_EXCEPTION,),
    ),
    "cnn1d": ArtifactContract(
        model_id="M2",
        model_key="cnn1d",
        mandatory=(
            "config.yaml",
            "metrics.json",
            "normalization.json",
            "model_summary.txt",
            "environment.json",
            "lineage.json",
            "training_history.csv",
            "training_curves.png",
            "validation_predictions.csv",
            "validation_residuals.csv",
            "best_model.pt",
            "evaluation_summary.json",
        ),
        optional=("last_model.pt", "git_diff.patch"),
        exceptions=(_SAVE_LAST_EXCEPTION, _GIT_DIFF_EXCEPTION),
    ),
    "gru": ArtifactContract(
        model_id="M3",
        model_key="gru",
        mandatory=(
            "config.yaml",
            "metrics.json",
            "normalization.json",
            "split_manifest.json",
            "model_summary.txt",
            "environment.json",
            "lineage.json",
            "training_history.csv",
            "training_curves.png",
            "validation_predictions.csv",
            "validation_residuals.csv",
            "best_model.pt",
            "evaluation_summary.json",
        ),
        optional=("last_model.pt", "git_diff.patch"),
        exceptions=(_SAVE_LAST_EXCEPTION, _GIT_DIFF_EXCEPTION),
    ),
    "cnn_gru": ArtifactContract(
        model_id="M4",
        model_key="cnn_gru",
        mandatory=(
            "config.yaml",
            "metrics.json",
            "normalization.json",
            "split_manifest.json",
            "model_summary.txt",
            "environment.json",
            "lineage.json",
            "training_history.csv",
            "training_curves.png",
            "validation_predictions.csv",
            "validation_residuals.csv",
            "best_model.pt",
            "evaluation_summary.json",
        ),
        optional=("last_model.pt", "git_diff.patch"),
        exceptions=(_SAVE_LAST_EXCEPTION, _GIT_DIFF_EXCEPTION),
    ),
    "lstm": ArtifactContract(
        model_id="M5",
        model_key="lstm",
        mandatory=(
            "config.yaml",
            "metrics.json",
            "normalization.json",
            "split_manifest.json",
            "model_summary.txt",
            "environment.json",
            "lineage.json",
            "training_history.csv",
            "training_curves.png",
            "validation_predictions.csv",
            "validation_residuals.csv",
            "best_model.pt",
            "evaluation_summary.json",
        ),
        optional=("last_model.pt", "git_diff.patch"),
        exceptions=(_SAVE_LAST_EXCEPTION, _GIT_DIFF_EXCEPTION),
    ),
}


def canonical_git_dirty(snapshot: Mapping[str, Any]) -> str:
    """Normalise l'état Git pour le manifeste (``true``/``false``/``unknown``)."""

    dirty = snapshot.get("dirty")
    if dirty is None:
        return "unknown"
    return "true" if bool(dirty) else "false"


def get_artifact_contract(model_key: str) -> ArtifactContract:
    try:
        return ARTIFACT_CONTRACTS[str(model_key)]
    except KeyError as exc:
        raise ArtifactContractError(f"Contrat d'artefacts inconnu pour {model_key!r}.") from exc


def resolve_artifact_path(run_dir: str | Path, name: str) -> Path:
    """Résout un artefact en garantissant qu'il reste sous ``run_dir``."""

    relative = validate_relative_artifact_path(name)
    root = Path(run_dir).resolve()
    destination = (root / relative).resolve(strict=False)
    if destination != root and destination.parent != root:
        raise ArtifactContractError(f"Évasion du répertoire de run refusée : {name!r}.")
    if not destination.is_relative_to(root):
        raise ArtifactContractError(f"Évasion du répertoire de run refusée : {name!r}.")
    return Path(run_dir) / relative


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_sha256_format(value: Any, field: str) -> str:
    if not isinstance(value, str) or not SHA256_RE.fullmatch(value):
        raise ArtifactContractError(
            f"Manifeste invalide : {field} doit être un SHA-256 hexadécimal de 64 caractères."
        )
    return value


def _validate_full_sha(value: Any, field: str) -> str:
    if not isinstance(value, str) or not FULL_SHA_RE.fullmatch(value):
        raise ArtifactContractError(
            f"Manifeste invalide : {field} doit être un commit Git complet de 40 caractères."
        )
    return value


def _validate_non_empty_str(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ArtifactContractError(f"Manifeste invalide : {field} doit être non vide.")
    return value


def _validate_bool(value: Any, field: str) -> bool:
    if not isinstance(value, bool):
        raise ArtifactContractError(f"Manifeste invalide : {field} doit être un booléen.")
    return value


def validate_provenance_file(run_dir: str | Path) -> tuple[dict[str, Any] | None, list[str]]:
    """Vérifie la provenance minimale portée par ``lineage.json``."""

    issues: list[str] = []
    path = Path(run_dir) / "lineage.json"
    if not path.is_file():
        return None, ["Provenance absente : lineage.json introuvable."]
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return None, [f"Provenance illisible : {exc}"]
    if not isinstance(payload, dict):
        return None, ["Provenance invalide : objet JSON attendu."]
    commit = payload.get("commit")
    if not isinstance(commit, str) or not FULL_SHA_RE.fullmatch(commit):
        issues.append("Provenance incomplète : commit Git complet manquant ou invalide.")
    for field in ("parent_commit", "branch", "provenance_source", "parent_verification"):
        if not isinstance(payload.get(field), str) or not str(payload.get(field)).strip():
            issues.append(f"Provenance incomplète : champ {field!r} manquant.")
    if payload.get("provenance_source") not in {"git", "snapshot_manifest"}:
        issues.append("Provenance invalide : provenance_source inconnu.")
    if not isinstance(payload.get("git_available"), bool):
        issues.append("Provenance incomplète : git_available booléen manquant.")
    if not isinstance(payload.get("git_history_included"), bool):
        issues.append("Provenance incomplète : git_history_included booléen manquant.")
    if not isinstance(payload.get("source_tree_clean"), bool):
        issues.append("Provenance incomplète : source_tree_clean booléen manquant.")
    if "dirty" not in payload:
        issues.append("Provenance incomplète : champ dirty manquant.")
    if payload.get("provenance_source") == "snapshot_manifest":
        if payload.get("git_available") is not False:
            issues.append("Provenance incohérente : snapshot_manifest exige git_available=false.")
        if payload.get("git_history_included") is not False:
            issues.append(
                "Provenance incohérente : snapshot_manifest exige git_history_included=false."
            )
        if payload.get("dirty") is not None:
            issues.append("Provenance incohérente : snapshot_manifest exige dirty=null.")
        if payload.get("parent_verification") != "declared_in_manifest":
            issues.append(
                "Provenance incohérente : parent_verification doit valoir declared_in_manifest."
            )
    return payload, issues


def _inspect_expected_artifacts(
    run_dir: Path,
    contract: ArtifactContract,
    *,
    effective_mandatory: Sequence[str] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, str]], list[str]]:
    mandatory = set(contract.mandatory)
    if effective_mandatory is not None:
        mandatory = set(effective_mandatory)
    entries: list[dict[str, Any]] = []
    omissions: list[dict[str, str]] = []
    issues: list[str] = []
    for name in contract.expected:
        path = resolve_artifact_path(run_dir, name)
        is_mandatory = name in mandatory
        if not path.is_file():
            if is_mandatory:
                issues.append(f"Artefact obligatoire absent : {name}.")
            else:
                omissions.append({"path": name, "reason": "optional_artifact_not_present"})
            continue
        size = path.stat().st_size
        if size <= 0:
            issues.append(f"Artefact vide interdit : {name}.")
            continue
        entries.append(
            {
                "path": name,
                "size_bytes": int(size),
                "sha256": sha256_file(path),
                "mandatory": bool(is_mandatory),
                "verification": VERIFICATION_VERIFIED,
            }
        )
    return entries, omissions, issues


def validate_manifest_payload(
    manifest: Any,
    *,
    contract: ArtifactContract | None = None,
) -> dict[str, Any]:
    """Valide la structure d'un manifeste sans accès disque."""

    if not isinstance(manifest, Mapping):
        raise ArtifactContractError("Manifeste invalide : objet JSON attendu.")
    missing = [field for field in REQUIRED_MANIFEST_FIELDS if field not in manifest]
    if missing:
        raise ArtifactContractError(f"Manifeste incomplet : champs manquants {missing}.")
    if manifest["schema_version"] != ARTIFACT_MANIFEST_SCHEMA_VERSION:
        raise ArtifactContractError(
            f"Manifeste invalide : schema_version attendu {ARTIFACT_MANIFEST_SCHEMA_VERSION!r}."
        )
    _validate_non_empty_str(manifest["run_id"], "run_id")
    model_key = _validate_non_empty_str(manifest["model_key"], "model_key")
    if contract is None:
        contract = get_artifact_contract(model_key)
    elif model_key != contract.model_key:
        raise ArtifactContractError(
            f"Manifeste incohérent : model_key={model_key!r} ≠ contrat {contract.model_key!r}."
        )
    _validate_non_empty_str(manifest["created_at"], "created_at")
    _validate_full_sha(manifest["git_commit"], "git_commit")
    git_dirty = manifest["git_dirty"]
    if not isinstance(git_dirty, str) or git_dirty not in {"true", "false", "unknown"}:
        raise ArtifactContractError(
            "Manifeste invalide : git_dirty doit valoir 'true', 'false' ou 'unknown'."
        )
    for field in ("split_version", "split_hash", "normalization_hash"):
        _validate_non_empty_str(manifest[field], field)
    seed = manifest["seed"]
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise ArtifactContractError("Manifeste invalide : seed doit être un entier >= 0.")
    _validate_bool(manifest["training_completed"], "training_completed")
    test_used = _validate_bool(manifest["test_used"], "test_used")
    if test_used:
        raise ArtifactContractError("Manifeste invalide : test_used doit rester false.")
    if manifest["verification_status"] not in ALLOWED_VERIFICATION_STATUSES:
        raise ArtifactContractError(
            "Manifeste invalide : verification_status inconnu "
            f"({manifest['verification_status']!r})."
        )
    artifacts = manifest["artifacts"]
    if not isinstance(artifacts, list) or not artifacts:
        raise ArtifactContractError("Manifeste incomplet : liste artifacts vide ou invalide.")
    seen: set[str] = set()
    expected = set(contract.expected)
    for index, entry in enumerate(artifacts):
        if not isinstance(entry, Mapping):
            raise ArtifactContractError(f"Manifeste invalide : artifacts[{index}] non objet.")
        required_entry = {"path", "size_bytes", "sha256", "mandatory", "verification"}
        missing_entry = sorted(required_entry - set(entry))
        if missing_entry:
            raise ArtifactContractError(
                f"Manifeste incomplet : artifacts[{index}] champs manquants {missing_entry}."
            )
        name = validate_relative_artifact_path(entry["path"])
        if name in seen:
            raise ArtifactContractError(f"Manifeste invalide : artefact dupliqué {name!r}.")
        seen.add(name)
        if name not in expected:
            raise ArtifactContractError(f"Manifeste invalide : artefact inconnu du contrat {name!r}.")
        size = entry["size_bytes"]
        if not isinstance(size, int) or isinstance(size, bool) or size <= 0:
            raise ArtifactContractError(
                f"Manifeste invalide : size_bytes doit être un entier > 0 pour {name}."
            )
        _validate_sha256_format(entry["sha256"], f"artifacts[{index}].sha256")
        if not isinstance(entry["mandatory"], bool):
            raise ArtifactContractError(
                f"Manifeste invalide : mandatory doit être booléen pour {name}."
            )
        if entry["verification"] != VERIFICATION_VERIFIED:
            raise ArtifactContractError(
                f"Manifeste invalide : verification doit valoir VERIFIED pour {name}."
            )
        if contract.is_mandatory(name) and entry["mandatory"] is not True:
            raise ArtifactContractError(
                f"Manifeste incohérent : {name} est obligatoire mais mandatory=false."
            )
    if manifest["verification_status"] == VERIFICATION_VERIFIED:
        missing_mandatory = sorted(set(contract.mandatory) - seen)
        if missing_mandatory:
            raise ArtifactContractError(
                f"Manifeste incomplet : artefacts obligatoires absents {missing_mandatory}."
            )
    omissions = manifest.get("omissions", [])
    if not isinstance(omissions, list):
        raise ArtifactContractError("Manifeste invalide : omissions doit être une liste.")
    for index, omission in enumerate(omissions):
        if not isinstance(omission, Mapping):
            raise ArtifactContractError(f"Manifeste invalide : omissions[{index}] non objet.")
        name = validate_relative_artifact_path(omission.get("path"))
        if name not in set(contract.optional):
            raise ArtifactContractError(
                f"Manifeste invalide : omission non optionnelle interdite ({name!r})."
            )
        if not isinstance(omission.get("reason"), str) or not omission["reason"].strip():
            raise ArtifactContractError(
                f"Manifeste invalide : raison d'omission manquante pour {name}."
            )
    return dict(manifest)


@dataclass(frozen=True)
class ArtifactVerification:
    """Résultat de vérification d'un run sur disque."""

    status: str
    verified: bool
    issues: tuple[str, ...]
    manifest_sha256: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "verified": self.verified,
            "issues": list(self.issues),
            "manifest_sha256": self.manifest_sha256,
        }


def verify_artifact_manifest(
    run_dir: str | Path,
    manifest: Mapping[str, Any] | None = None,
    *,
    contract: ArtifactContract | None = None,
    manifest_path: str | Path | None = None,
) -> ArtifactVerification:
    """Vérifie manifeste, fichiers, tailles, SHA-256 et provenance sur disque."""

    root = Path(run_dir)
    issues: list[str] = []
    resolved_manifest_path = (
        Path(manifest_path) if manifest_path is not None else root / MANIFEST_FILENAME
    )
    manifest_sha: str | None = None
    payload: Any = manifest
    if payload is None:
        if not resolved_manifest_path.is_file():
            return ArtifactVerification(
                status=VERIFICATION_BLOCKED,
                verified=False,
                issues=("Manifeste d'artefacts absent.",),
            )
        try:
            manifest_sha = sha256_file(resolved_manifest_path)
            payload = json.loads(resolved_manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            return ArtifactVerification(
                status=VERIFICATION_BLOCKED,
                verified=False,
                issues=(f"Manifeste d'artefacts illisible : {exc}",),
            )
    elif resolved_manifest_path.is_file():
        manifest_sha = sha256_file(resolved_manifest_path)
    try:
        validated = validate_manifest_payload(payload, contract=contract)
    except ArtifactContractError as exc:
        return ArtifactVerification(
            status=VERIFICATION_BLOCKED,
            verified=False,
            issues=(str(exc),),
            manifest_sha256=manifest_sha,
        )
    if contract is None:
        contract = get_artifact_contract(str(validated["model_key"]))
    listed = {str(entry["path"]): entry for entry in validated["artifacts"]}
    omissions = {
        str(item["path"]): str(item["reason"]) for item in validated.get("omissions", [])
    }
    for name in contract.expected:
        expected_path = resolve_artifact_path(root, name)
        if name in listed:
            entry = listed[name]
            if not expected_path.is_file():
                issues.append(f"Artefact absent sur disque : {name}.")
                continue
            size = expected_path.stat().st_size
            if size <= 0:
                issues.append(f"Artefact vide interdit : {name}.")
                continue
            if int(entry["size_bytes"]) != int(size):
                issues.append(
                    f"Taille incohérente pour {name} : manifeste={entry['size_bytes']} disque={size}."
                )
            digest = sha256_file(expected_path)
            if digest != entry["sha256"]:
                issues.append(f"SHA-256 incohérent pour {name}.")
        elif expected_path.is_file():
            issues.append(f"Artefact présent mais absent du manifeste : {name}.")
        elif name in contract.mandatory:
            issues.append(f"Artefact obligatoire manquant du manifeste et du disque : {name}.")
        elif name in contract.optional and name not in omissions and not expected_path.is_file():
            omissions[name] = "optional_artifact_not_present"
        elif name in contract.optional and expected_path.is_file() and name not in omitted_ok(
            contract, omissions
        ):
            issues.append(f"Artefact optionnel présent mais non listé : {name}.")
    for name in listed:
        if name not in contract.expected:
            issues.append(f"Artefact inconnu listé dans le manifeste : {name}.")
    provenance, provenance_issues = validate_provenance_file(root)
    issues.extend(provenance_issues)
    if provenance is not None:
        if provenance.get("provenance_source") == "git" and provenance.get("dirty") is True:
            diff_chars = provenance.get("diff_chars")
            if isinstance(diff_chars, int) and diff_chars > 0:
                diff_path = root / "git_diff.patch"
                if not diff_path.is_file():
                    issues.append(
                        "Provenance Git sale sans git_diff.patch alors qu'un diff est enregistré."
                    )
                else:
                    if "git_diff.patch" not in listed:
                        issues.append("git_diff.patch présent mais absent du manifeste.")
        if provenance.get("provenance_source") == "snapshot_manifest" and "git_diff.patch" in listed:
            issues.append(
                "Snapshot sans historique Git : git_diff.patch ne doit pas être présent."
            )
    if not validated.get("training_completed", False):
        issues.append("Manifeste : training_completed doit valoir true.")
    if validated.get("test_used", True) is not False:
        issues.append("Manifeste : test_used doit rester false.")
    if issues:
        return ArtifactVerification(
            status=VERIFICATION_BLOCKED,
            verified=False,
            issues=tuple(dict.fromkeys(issues)),
            manifest_sha256=manifest_sha,
        )
    return ArtifactVerification(
        status=VERIFICATION_VERIFIED,
        verified=True,
        issues=(),
        manifest_sha256=manifest_sha,
    )


def omitted_ok(
    contract: ArtifactContract, omissions: Mapping[str, str]
) -> set[str]:
    """Retourne les noms optionnels dont l'absence est explicitement consignée."""

    return {name for name, reason in omissions.items() if name in contract.optional and reason}


def create_artifact_manifest(
    run_dir: str | Path,
    *,
    contract: ArtifactContract,
    run_id: str,
    git_commit: str,
    git_dirty: str,
    split_version: str,
    split_hash: str,
    normalization_hash: str,
    seed: int,
    training_completed: bool,
    test_used: bool = False,
    effective_mandatory: Sequence[str] | None = None,
    omissions: Sequence[Mapping[str, str]] | None = None,
    created_at: str | None = None,
) -> dict[str, Any]:
    """Construit et vérifie un manifeste prêt à être écrit sur disque."""

    from coenergy.utils.serialization import utc_now

    root = Path(run_dir)
    if not root.is_dir():
        raise ArtifactContractError(f"Répertoire de run introuvable : {root}.")
    if test_used:
        raise ArtifactContractError("Un manifeste de run ne peut jamais déclarer test_used=true.")
    entries, detected_omissions, issues = _inspect_expected_artifacts(
        root, contract, effective_mandatory=effective_mandatory
    )
    provenance, provenance_issues = validate_provenance_file(root)
    issues.extend(provenance_issues)
    supplied_omissions = [dict(item) for item in (omissions or [])]
    for item in supplied_omissions:
        validate_relative_artifact_path(item.get("path"))
    merge_omissions = {str(item["path"]): item for item in supplied_omissions}
    for item in detected_omissions:
        if item["path"] not in merge_omissions:
            merge_omissions[item["path"]] = item
    if provenance is not None:
        if provenance.get("provenance_source") == "git" and provenance.get("dirty") is True:
            diff_chars = provenance.get("diff_chars")
            if isinstance(diff_chars, int) and diff_chars > 0 and "git_diff.patch" not in {
                entry["path"] for entry in entries
            }:
                issues.append(
                    "Provenance Git sale sans git_diff.patch alors qu'un diff est enregistré."
                )
        if provenance.get("provenance_source") == "snapshot_manifest":
            if "git_diff.patch" in {entry["path"] for entry in entries}:
                issues.append(
                    "Snapshot sans historique Git : git_diff.patch ne doit pas être présent."
                )
            merge_omissions["git_diff.patch"] = {
                "path": "git_diff.patch",
                "reason": "snapshot_manifest_without_git_history",
            }
    if issues:
        raise ArtifactContractError("; ".join(dict.fromkeys(issues)))
    manifest = {
        "schema_version": ARTIFACT_MANIFEST_SCHEMA_VERSION,
        "contract_schema_version": contract.schema_version,
        "run_id": run_id,
        "model_key": contract.model_key,
        "contract_model_id": contract.model_id,
        "created_at": created_at or utc_now(),
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "split_version": split_version,
        "split_hash": split_hash,
        "normalization_hash": normalization_hash,
        "seed": int(seed),
        "training_completed": bool(training_completed),
        "test_used": bool(test_used),
        "artifacts": entries,
        "omissions": list(merge_omissions.values()),
        "verification_status": VERIFICATION_VERIFIED,
    }
    validate_manifest_payload(manifest, contract=contract)
    return manifest


def compute_split_hash(
    *,
    split_version: str,
    dataset_id: str,
    dataset_version: str,
    train_batch_ids: Sequence[int],
    val_batch_ids: Sequence[int],
) -> str:
    """Hash SHA-256 déterministe d'une définition de split (sans accès disque)."""

    payload = {
        "split_version": str(split_version),
        "dataset_id": str(dataset_id),
        "dataset_version": str(dataset_version),
        "train_batch_ids": [int(value) for value in train_batch_ids],
        "val_batch_ids": [int(value) for value in val_batch_ids],
        "test_batches_used": False,
    }
    canonical = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def write_artifact_manifest(
    run_dir: str | Path,
    manifest: Mapping[str, Any],
    *,
    filename: str = MANIFEST_FILENAME,
) -> Path:
    """Écrit le manifeste de façon atomique après validation structurelle."""

    validate_manifest_payload(manifest)
    destination = resolve_artifact_path(Path(run_dir), filename)
    return write_json(dict(manifest), destination)


__all__ = [
    "ALLOWED_VERIFICATION_STATUSES",
    "ARTIFACT_CONTRACTS",
    "ARTIFACT_CONTRACT_SCHEMA_VERSION",
    "ARTIFACT_MANIFEST_SCHEMA_VERSION",
    "MANIFEST_FILENAME",
    "PUBLICATION_REPORT_FILENAME",
    "REQUIRED_MANIFEST_FIELDS",
    "VERIFICATION_BLOCKED",
    "VERIFICATION_PARTIAL",
    "VERIFICATION_VERIFIED",
    "ArtifactContract",
    "ArtifactContractError",
    "ArtifactVerification",
    "canonical_git_dirty",
    "compute_split_hash",
    "create_artifact_manifest",
    "get_artifact_contract",
    "resolve_artifact_path",
    "sha256_file",
    "validate_manifest_payload",
    "validate_provenance_file",
    "validate_relative_artifact_path",
    "verify_artifact_manifest",
    "write_artifact_manifest",
]

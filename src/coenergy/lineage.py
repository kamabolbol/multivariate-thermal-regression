"""Traçabilité de provenance : Git runtime ou manifeste de snapshot publié.

Deux sources sont supportées, dans cet ordre :

1. **Dépôt Git disponible** (``.git`` présent à la racine du projet) : le
   comportement historique est conservé. Le commit, le parent, la branche,
   l'état de l'arbre de travail et le diff sont lus avec Git à l'exécution.
   ``provenance_source="git"``, ``git_available=true``,
   ``git_history_included=true``.

2. **Snapshot sans ``.git``** : la provenance est lue dans
   ``SNAPSHOT_PROVENANCE.json``. Le manifeste doit être valide et complet ;
   en cas d'absence, de JSON malformé, de champ manquant ou invalide, une
   :class:`LineageError` bloquante est levée. Aucun fallback silencieux vers
   ``unversioned`` n'est autorisé. Le parent est alors enregistré comme
   déclaré dans le manifeste (``parent_verification="declared_in_manifest"``)
   et non comme vérifié par l'historique Git absent.
   ``provenance_source="snapshot_manifest"``, ``git_available=false``,
   ``git_history_included=false``.

Sémantique des champs historiques :

- ``dirty`` / ``n_dirty_files`` / ``dirty_files`` décrivent uniquement l'état
  de l'arbre de travail Git vérifié à l'exécution. Dans un snapshot sans Git,
  aucune vérification runtime n'est possible : ``dirty`` et ``n_dirty_files``
  valent ``None`` et le tag MLflow historique ``git_dirty`` vaut ``"unknown"``.
  Il ne faut donc jamais enregistrer ``git_dirty="false"`` dans ce cas.
- ``source_tree_clean`` décrit l'état du code source : pour Git, il vaut
  ``not dirty`` ; pour un snapshot, il n'est ``True`` que si les métadonnées de
  construction justifient que la copie correspond exactement à l'arbre du
  commit (``git archive <commit>``, compteurs cohérents, tous les fichiers
  suivis inclus).

Le diff complet n'est pas embarqué par défaut (volume variable) ; on enregistre
son SHA-256, sa taille et le nombre de lignes lorsqu'un dépôt Git est présent.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from pathlib import Path
from typing import Any

from coenergy.config import PROJECT_ROOT

GIT_TIMEOUT_SECONDS = 10
MANIFEST_FILENAME = "SNAPSHOT_PROVENANCE.json"
SNAPSHOT_SCHEMA_VERSION = "coenergy_snapshot_provenance_v1"
FULL_SHA_RE = re.compile(r"^[0-9a-fA-F]{40}$")
SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")


class LineageError(RuntimeError):
    """Provenance absente, invalide ou incohérente : le run doit s'arrêter."""


def _run_git(cwd: Path, *args: str) -> str:
    try:
        completed = subprocess.run(
            ["git", *args],
            cwd=cwd,
            capture_output=True,
            check=True,
            text=True,
            timeout=GIT_TIMEOUT_SECONDS,
        )
    except (subprocess.CalledProcessError, FileNotFoundError, subprocess.TimeoutExpired):
        return ""
    return completed.stdout


def _git(*args: str) -> str:
    """Exécute une commande Git dans ``PROJECT_ROOT`` et retourne stdout.

    Retourne une chaîne vide si Git est absent ou si la commande échoue. Les
    appelants doivent distinguer explicitement l'absence de Git de la présence
    d'un dépôt inutilisable ; :func:`resolve_provenance` lève alors une erreur.
    """

    return _run_git(Path(PROJECT_ROOT), *args)


def _git_at(project_root: str | Path, *args: str) -> str:
    """Exécute une commande Git dans ``project_root`` et retourne stdout."""

    root = Path(project_root)
    if root.resolve() == Path(PROJECT_ROOT).resolve():
        # Conserve le point d'extension historique `_git` (tests et monkeypatch).
        return _git(*args)
    return _run_git(root, *args)


def _git_available(root: Path) -> bool:
    """Indique si ``root`` contient les métadonnées Git (répertoire ou worktree)."""

    return (root / ".git").exists()


def _validate_full_sha(value: Any, field: str) -> str:
    if not isinstance(value, str) or not FULL_SHA_RE.fullmatch(value.strip()):
        raise LineageError(
            f"Manifeste de provenance invalide : '{field}' doit être un SHA Git complet "
            "de 40 caractères hexadécimaux."
        )
    return value.strip().lower()


def _validate_sha256(value: Any, field: str) -> str:
    if not isinstance(value, str) or not SHA256_RE.fullmatch(value.strip()):
        raise LineageError(
            f"Manifeste de provenance invalide : '{field}' doit être un SHA-256 "
            "de 64 caractères hexadécimaux."
        )
    return value.strip().lower()


def _require_non_negative_int(value: Any, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise LineageError(
            f"Manifeste de provenance invalide : '{field}' doit être un entier positif ou nul."
        )
    return value


def _find_snapshot_manifest(project_root: Path) -> Path:
    """Localise le manifeste du snapshot sans chemin spécifique à une plateforme.

    Le manifeste est cherché à la racine du projet fournie, puis dans le parent
    immédiat. Le second emplacement correspond au layout publié où le dataset
    contient le répertoire ``coenergy/`` et le manifeste à la racine du snapshot.
    """

    candidates = [project_root / MANIFEST_FILENAME]
    if project_root.parent != project_root:
        candidates.append(project_root.parent / MANIFEST_FILENAME)
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    searched = ", ".join(str(candidate) for candidate in candidates)
    raise LineageError(
        "Git absent et manifeste de provenance introuvable "
        f"({MANIFEST_FILENAME}) ; emplacements vérifiés : {searched}. "
        "Impossible de résoudre la provenance du snapshot."
    )


def _validate_manifest_payload(data: Any, path: Path) -> dict[str, Any]:
    """Valide strictement le manifeste et retourne ses champs normalisés."""

    if not isinstance(data, dict):
        raise LineageError(
            f"Manifeste de provenance invalide ({path}) : un objet JSON est attendu."
        )
    if data.get("schema_version") != SNAPSHOT_SCHEMA_VERSION:
        raise LineageError(
            f"Manifeste de provenance invalide ({path}) : schema_version attendu "
            f"'{SNAPSHOT_SCHEMA_VERSION}', reçu {data.get('schema_version')!r}."
        )

    commit = _validate_full_sha(data.get("source_commit"), "source_commit")
    parent_commit = _validate_full_sha(data.get("source_parent_commit"), "source_parent_commit")
    branch_raw = data.get("source_branch")
    if not isinstance(branch_raw, str) or not branch_raw.strip():
        raise LineageError(
            f"Manifeste de provenance invalide ({path}) : 'source_branch' doit être non vide."
        )
    branch = branch_raw.strip()

    if data.get("git_history_included") is not False:
        raise LineageError(
            f"Manifeste de provenance invalide ({path}) : 'git_history_included' doit valoir "
            "false pour un snapshot sans .git. Un manifeste déclarant une histoire Git incluse "
            "est refusé."
        )

    # Champs optionnels du format publié : s'ils sont présents, ils sont
    # contrôlés strictement pour éviter un manifeste tronqué ou incohérent.
    if "snapshot_id" in data and (
        not isinstance(data["snapshot_id"], str) or not data["snapshot_id"].strip()
    ):
        raise LineageError(
            f"Manifeste de provenance invalide ({path}) : 'snapshot_id' doit être non vide."
        )
    if "source_tree_sha" in data:
        _validate_full_sha(data["source_tree_sha"], "source_tree_sha")
    if "source_commit_subject" in data and not isinstance(data["source_commit_subject"], str):
        raise LineageError(
            f"Manifeste de provenance invalide ({path}) : 'source_commit_subject' doit être "
            "une chaîne."
        )
    if "built_at_utc" in data and (
        not isinstance(data["built_at_utc"], str) or not data["built_at_utc"].strip()
    ):
        raise LineageError(
            f"Manifeste de provenance invalide ({path}) : 'built_at_utc' doit être non vide."
        )
    if "build_method" in data and (
        not isinstance(data["build_method"], str) or not data["build_method"].strip()
    ):
        raise LineageError(
            f"Manifeste de provenance invalide ({path}) : 'build_method' doit être non vide."
        )
    if "snapshot_content_sha256" in data:
        _validate_sha256(data["snapshot_content_sha256"], "snapshot_content_sha256")
    for flag in ("manifest_self_excluded", "dataset_metadata_self_excluded"):
        if flag in data and not isinstance(data[flag], bool):
            raise LineageError(
                f"Manifeste de provenance invalide ({path}) : '{flag}' doit être un booléen."
            )

    if "tracked_files_count" in data:
        _require_non_negative_int(data["tracked_files_count"], "tracked_files_count")
    if "included_files_count" in data:
        included_count = _require_non_negative_int(
            data["included_files_count"], "included_files_count"
        )
    else:
        included_count = None
    if "included_total_bytes" in data:
        total_bytes = _require_non_negative_int(
            data["included_total_bytes"], "included_total_bytes"
        )
    else:
        total_bytes = None

    if "included_files" in data:
        files = data["included_files"]
        if not isinstance(files, list):
            raise LineageError(
                f"Manifeste de provenance invalide ({path}) : 'included_files' doit être une liste."
            )
        computed_total = 0
        for index, entry in enumerate(files):
            if not isinstance(entry, dict):
                raise LineageError(
                    f"Manifeste de provenance invalide ({path}) : included_files[{index}] "
                    "doit être un objet."
                )
            entry_path = entry.get("path")
            if not isinstance(entry_path, str) or not entry_path.strip():
                raise LineageError(
                    f"Manifeste de provenance invalide ({path}) : included_files[{index}].path "
                    "doit être non vide."
                )
            size = _require_non_negative_int(
                entry.get("size_bytes"), f"included_files[{index}].size_bytes"
            )
            _validate_sha256(entry.get("sha256"), f"included_files[{index}].sha256")
            computed_total += size
        if included_count is not None and included_count != len(files):
            raise LineageError(
                f"Manifeste de provenance invalide ({path}) : included_files_count="
                f"{included_count} ne correspond pas à {len(files)} entrées."
            )
        if total_bytes is not None and total_bytes != computed_total:
            raise LineageError(
                f"Manifeste de provenance invalide ({path}) : included_total_bytes="
                f"{total_bytes} ne correspond pas à {computed_total} octets listés."
            )

    return {
        "commit": commit,
        "parent_commit": parent_commit,
        "branch": branch,
        "manifest": data,
    }


def _load_snapshot_manifest(project_root: Path) -> tuple[Path, dict[str, Any]]:
    path = _find_snapshot_manifest(project_root)
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise LineageError(f"Manifeste de provenance illisible ({path}) : {exc}") from exc
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise LineageError(
            f"Manifeste de provenance JSON malformé ({path}) : {exc.msg} "
            f"(ligne {exc.lineno}, colonne {exc.colno})."
        ) from exc
    return path, _validate_manifest_payload(data, path)


def _manifest_source_tree_clean(data: dict[str, Any]) -> bool:
    """Vrai uniquement si les métadonnées de construction justifient un arbre propre."""

    commit = data.get("source_commit")
    build_method = data.get("build_method")
    tracked = data.get("tracked_files_count")
    included = data.get("included_files_count")
    files = data.get("included_files")
    total_bytes = data.get("included_total_bytes")

    if not isinstance(commit, str) or not FULL_SHA_RE.fullmatch(commit.strip()):
        return False
    if not isinstance(build_method, str):
        return False
    tokens = build_method.strip().split()
    if len(tokens) != 3 or tokens[:2] != ["git", "archive"]:
        return False
    if tokens[2].lower() != commit.strip().lower():
        return False
    if any(isinstance(value, bool) or not isinstance(value, int) for value in (tracked, included)):
        return False
    if (
        not isinstance(files, list)
        or not isinstance(total_bytes, int)
        or isinstance(total_bytes, bool)
    ):
        return False
    if tracked != included or len(files) != included or total_bytes < 0:
        return False
    try:
        computed_total = sum(int(entry["size_bytes"]) for entry in files)
    except (KeyError, TypeError, ValueError):
        return False
    return computed_total == total_bytes


def _git_snapshot(root: Path, *, include_diff: bool) -> dict[str, Any]:
    commit = _git_at(root, "rev-parse", "HEAD").strip()
    if not commit or not FULL_SHA_RE.fullmatch(commit):
        raise LineageError(
            "Dépôt Git détecté mais le commit HEAD est illisible ou invalide ; "
            "provenance impossible."
        )
    parent_commit = _git_at(root, "rev-parse", "HEAD^").strip() or "unknown"
    branch = _git_at(root, "rev-parse", "--abbrev-ref", "HEAD").strip() or "unknown"
    status = _git_at(root, "status", "--porcelain").strip()
    dirty_files = [line[3:] for line in status.splitlines() if line.strip()]
    dirty = bool(status)
    snapshot: dict[str, Any] = {
        "commit": commit,
        "parent_commit": parent_commit,
        "branch": branch,
        "provenance_source": "git",
        "git_available": True,
        "git_history_included": True,
        "parent_verification": (
            "verified_by_git" if FULL_SHA_RE.fullmatch(parent_commit) else "unavailable"
        ),
        "source_tree_clean": not dirty,
        "dirty": dirty,
        "n_dirty_files": len(dirty_files),
        "dirty_files": dirty_files[:50],
    }

    if include_diff:
        diff = _git_at(root, "diff", "HEAD")
        snapshot.update(
            {
                "diff_sha256": hashlib.sha256(diff.encode("utf-8")).hexdigest() if diff else None,
                "diff_chars": len(diff),
                "diff_lines": diff.count("\n"),
            }
        )
    return snapshot


def _manifest_snapshot(root: Path, *, include_diff: bool) -> dict[str, Any]:
    _path, validated = _load_snapshot_manifest(root)
    manifest = validated["manifest"]
    snapshot: dict[str, Any] = {
        "commit": validated["commit"],
        "parent_commit": validated["parent_commit"],
        "branch": validated["branch"],
        "provenance_source": "snapshot_manifest",
        "git_available": False,
        "git_history_included": False,
        "parent_verification": "declared_in_manifest",
        "source_tree_clean": _manifest_source_tree_clean(manifest),
        # Pas de vérification Git runtime possible : ne pas prétendre dirty=false.
        "dirty": None,
        "n_dirty_files": None,
        "dirty_files": [],
    }
    if include_diff:
        snapshot.update({"diff_sha256": None, "diff_chars": 0, "diff_lines": 0})
    return snapshot


def resolve_provenance(
    *, project_root: str | Path | None = None, include_diff: bool = False
) -> dict[str, Any]:
    """Résout la provenance depuis Git ou, sans ``.git``, depuis le manifeste.

    ``project_root`` permet de tester le résolveur sur un répertoire explicite.
    Lève :class:`LineageError` si aucune provenance fiable n'est disponible.
    """

    root = Path(project_root) if project_root is not None else Path(PROJECT_ROOT)
    if _git_available(root):
        return _git_snapshot(root, include_diff=include_diff)
    return _manifest_snapshot(root, include_diff=include_diff)


def resolve_run_name(
    template: str,
    *,
    commit: str | None = None,
    project_root: str | Path | None = None,
) -> str:
    """Résout les marqueurs de commit d'un nom de run à l'exécution.

    Marqueurs supportés : ``{git_commit}`` (SHA complet) et
    ``{git_commit_short}`` (7 premiers caractères). Le commit provient de Git
    ou du manifeste de snapshot ; un commit absent, invalide ou ``unversioned``
    lève une :class:`LineageError` au lieu de produire un nom tronqué.
    """

    if commit is not None:
        runtime_commit = _validate_full_sha(commit, "commit")
    else:
        runtime_commit = resolve_provenance(project_root=project_root, include_diff=False)["commit"]
    return (
        str(template)
        .replace("{git_commit_short}", runtime_commit[:7])
        .replace("{git_commit}", runtime_commit)
    )


def git_snapshot(
    *, include_diff: bool = True, project_root: str | Path | None = None
) -> dict[str, Any]:
    """Décrit la provenance courante de façon sérialisable."""

    return resolve_provenance(project_root=project_root, include_diff=include_diff)


def write_git_diff(path: str | Path) -> Path | None:
    """Écrit le patch complet ``git diff HEAD`` s'il est non vide.

    Sans dépôt Git, aucun patch n'est écrit et ``None`` est retourné : le
    manifeste de snapshot reste la source de provenance.
    """

    root = Path(PROJECT_ROOT)
    if not _git_available(root):
        return None
    diff = _git("diff", "HEAD")
    if not diff:
        return None
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(diff, encoding="utf-8")
    return destination


__all__ = [
    "MANIFEST_FILENAME",
    "SNAPSHOT_SCHEMA_VERSION",
    "LineageError",
    "git_snapshot",
    "resolve_provenance",
    "resolve_run_name",
    "write_git_diff",
]

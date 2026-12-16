"""Traçabilité Git : commit, branche, propreté et empreinte du diff.

Objectif : rendre un run auditable même si l'arbre de travail était modifié au
moment de l'exécution. Le diff complet n'est pas embarqué par défaut (volume
variable) ; on enregistre son SHA-256, sa taille et le nombre de fichiers
modifiés. Le patch complet peut être écrit à la demande.
"""

from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path
from typing import Any

from coenergy.config import PROJECT_ROOT

GIT_TIMEOUT_SECONDS = 10


def _git(*args: str) -> str:
    """Exécute une commande Git et retourne sa sortie standard.

    Retourne une chaîne vide si Git est absent ou si le dépôt n'est pas
    initialisé : la traçabilité ne doit jamais faire échouer un entraînement.
    """

    try:
        completed = subprocess.run(
            ["git", *args],
            cwd=PROJECT_ROOT,
            capture_output=True,
            check=True,
            text=True,
            timeout=GIT_TIMEOUT_SECONDS,
        )
    except (subprocess.CalledProcessError, FileNotFoundError, subprocess.TimeoutExpired):
        return ""
    return completed.stdout


def resolve_run_name(template: str, *, commit: str | None = None) -> str:
    """Résout les marqueurs de commit d'un nom de run à l'exécution.

    Marqueurs supportés : ``{git_commit}`` (SHA complet) et
    ``{git_commit_short}`` (7 premiers caractères). Cela permet de nommer un
    run avec son commit réel sans devoir réécrire la configuration après le
    commit (ce qui modifierait son propre hash).
    """

    runtime_commit = (commit or _git("rev-parse", "HEAD").strip() or "unversioned").strip()
    return (
        str(template)
        .replace("{git_commit_short}", runtime_commit[:7])
        .replace("{git_commit}", runtime_commit)
    )


def git_snapshot(*, include_diff: bool = True) -> dict[str, Any]:
    """Décrit l'état Git courant de façon sérialisable."""

    commit = _git("rev-parse", "HEAD").strip() or "unversioned"
    parent_commit = _git("rev-parse", "HEAD^").strip() or "unknown"
    branch = _git("rev-parse", "--abbrev-ref", "HEAD").strip() or "unversioned"
    status = _git("status", "--porcelain").strip()
    dirty_files = [line[3:] for line in status.splitlines() if line.strip()]
    snapshot: dict[str, Any] = {
        "commit": commit,
        "parent_commit": parent_commit,
        "branch": branch,
        "dirty": bool(status),
        "n_dirty_files": len(dirty_files),
        "dirty_files": dirty_files[:50],
    }

    if include_diff:
        diff = _git("diff", "HEAD")
        snapshot.update(
            {
                "diff_sha256": hashlib.sha256(diff.encode("utf-8")).hexdigest() if diff else None,
                "diff_chars": len(diff),
                "diff_lines": diff.count("\n"),
            }
        )
    return snapshot


def write_git_diff(path: str | Path) -> Path | None:
    """Écrit le patch complet ``git diff HEAD`` s'il est non vide."""

    diff = _git("diff", "HEAD")
    if not diff:
        return None
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(diff, encoding="utf-8")
    return destination


__all__ = ["git_snapshot", "resolve_run_name", "write_git_diff"]

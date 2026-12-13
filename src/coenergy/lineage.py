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


def git_snapshot(*, include_diff: bool = True) -> dict[str, Any]:
    """Décrit l'état Git courant de façon sérialisable."""

    commit = _git("rev-parse", "HEAD").strip() or "unversioned"
    branch = _git("rev-parse", "--abbrev-ref", "HEAD").strip() or "unversioned"
    status = _git("status", "--porcelain").strip()
    dirty_files = [line[3:] for line in status.splitlines() if line.strip()]
    snapshot: dict[str, Any] = {
        "commit": commit,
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


__all__ = ["git_snapshot", "write_git_diff"]

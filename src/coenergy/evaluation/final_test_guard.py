"""Garde P14 — préparation uniquement, accès au test 35–40 toujours refusé.

Aucune fonction de chargement, de listing ou d'évaluation de batch n'est
exposée ici. Le garde vérifie éventuellement le verrou P13 puis refuse toute
demande d'accès tant qu'une autorisation humaine nominative et un mécanisme
d'accès dédié n'ont pas été revus et approuvés.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from coenergy.data.schema import TEST_BATCHES
from coenergy.evaluation.final_comparison import (
    FinalProtocolError,
    check_protocol_lock,
)

P14_STATUS = "blocked_pending_explicit_human_authorization"
P14_ACCESS_IMPLEMENTED = False


class FinalTestAccessError(PermissionError):
    """Tentative d'accès au test 35–40 avant autorisation humaine explicite."""


def verify_p13_prerequisites(lock_path: str | Path) -> dict[str, Any]:
    """Vérifie le verrou P13 et retourne l'état des prérequis P14 (sans test)."""

    report = check_protocol_lock(lock_path)
    if report.get("test_access_authorized") is not False:
        raise FinalTestAccessError("Le verrou P13 ne doit jamais autoriser le test.")
    selected = report.get("selected_candidate")
    candidate_ready = selected is not None and bool(report.get("candidate_run_ids"))
    return {
        "p14_status": P14_STATUS,
        "p13_lock_ok": True,
        "test_access_authorized": False,
        "access_implemented": False,
        "test_batches_forbidden": list(TEST_BATCHES),
        "selected_candidate": selected,
        "candidate_ready": candidate_ready,
        "authorization_required": True,
        "note": (
            "Préparation P14 uniquement : aucune autorisation ni commande d'accès "
            "au test 35–40 n'est fournie."
        ),
    }


def require_test_access(
    *,
    lock_path: str | Path | None = None,
    authorization: Mapping[str, Any] | None = None,
    target_batch_ids: tuple[int, ...] | list[int] | None = None,
) -> None:
    """Refuse toujours l'accès test dans l'état actuel du projet.

    Même avec un verrou P13 valide ou une structure d'autorisation fournie,
    aucun mécanisme d'accès test n'est implémenté : la fonction lève une
    ``FinalTestAccessError`` avant tout accès disque.
    """

    if target_batch_ids is not None:
        forbidden = [int(value) for value in target_batch_ids if int(value) in set(TEST_BATCHES)]
        if forbidden:
            raise FinalTestAccessError(
                f"Accès aux batches de test 35–40 {forbidden} refusé : {P14_STATUS}."
            )
    detail = "aucun mécanisme d'accès test n'est implémenté"
    if authorization is not None and not authorization.get("human_approval", False):
        detail = "autorisation humaine absente"
    elif lock_path is not None:
        try:
            verify_p13_prerequisites(lock_path)
        except (FinalProtocolError, OSError, ValueError) as exc:
            raise FinalTestAccessError(f"Prérequis P13 invalides : {exc}") from exc
    raise FinalTestAccessError(
        "Accès au test 35–40 refusé (P14 préparé mais non autorisé) : "
        f"{detail} ; revue de sécurité et autorisation humaine nominative requises."
    )


__all__ = [
    "P14_ACCESS_IMPLEMENTED",
    "P14_STATUS",
    "FinalTestAccessError",
    "require_test_access",
    "verify_p13_prerequisites",
]

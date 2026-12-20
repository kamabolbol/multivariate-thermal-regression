"""Comparaison finale multi-cibles, sélection déterministe et gel (P13).

Règles non négociables :

- aucune sélection sur les batches 29–34 (comparaison historique descriptive
  seulement) ni sur 35–40 (jamais accédés avant P14 et autorisation humaine) ;
- aucun score agrégé de type R² global unique : le classement est fait cible
  par cible avec primaire/secondaires déclarés ;
- le protocole est figé par hashes de fichiers, split, normalizer, seeds et
  run IDs dans un verrou dont toute altération est détectable ;
- ``test_access_authorized`` vaut toujours ``false`` dans le verrou P13.

Ce module ne communique jamais avec MLflow (lecture ou écriture) et ne lit
aucun batch.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from coenergy.data.schema import TARGET_LABELS, TEST_BATCHES

PROJECT_ROOT = Path(__file__).resolve().parents[3]
LOCK_SCHEMA_VERSION = "coenergy_final_protocol_lock_v1"
DIRECTIONS = {"asc": 1.0, "desc": -1.0}
ALLOWED_METRICS = {
    "mae", "rmse", "r2", "nmbe", "bias", "ols_slope", "ols_intercept",
    "pct_positive", "max_abs_error", "mae_hlc_mit", "mae_hlc_ext",
}
FORBIDDEN_RULE_KEYS = {"global_r2", "global_score", "single_score", "r2_global"}


class FinalProtocolError(ValueError):
    """Règle de sélection, candidat ou verrou de protocole invalide."""


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical(payload: Any) -> bytes:
    return json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str
    ).encode("utf-8")


def _is_test_batch(batch_id: int) -> bool:
    return int(batch_id) in set(TEST_BATCHES)


def _is_historical_val(batch_id: int) -> bool:
    return int(batch_id) in {29, 30, 31, 32, 33, 34}


def validate_selection_rule(rule: Any) -> dict[str, Any]:
    """Valide une règle multi-cibles explicite (sans score global unique)."""

    if not isinstance(rule, Mapping):
        raise FinalProtocolError("selection_rule doit être un mapping.")
    forbidden = FORBIDDEN_RULE_KEYS & set(rule)
    if forbidden:
        raise FinalProtocolError(
            f"Règle interdite : score global unique détecté ({sorted(forbidden)})."
        )
    global_targets = {t for t in TARGET_LABELS}
    if rule.get("scope") != "per_target":
        raise FinalProtocolError("selection_rule.scope doit valoir 'per_target'.")
    if rule.get("forbid_single_global_score") is not True:
        raise FinalProtocolError(
            "selection_rule.forbid_single_global_score doit valoir true."
        )
    if rule.get("selection_split") != "internal_validation_1_28":
        raise FinalProtocolError(
            "selection_rule.selection_split doit valoir 'internal_validation_1_28'."
        )
    if rule.get("historical_29_34_used_for_selection") not in (False, None):
        raise FinalProtocolError("29–34 ne peuvent jamais servir à la sélection.")
    if rule.get("test_used") not in (False, None):
        raise FinalProtocolError("test_used doit valoir false.")
    targets = rule.get("targets")
    if not isinstance(targets, Mapping):
        raise FinalProtocolError("selection_rule.targets doit être un mapping.")
    if set(targets) != global_targets:
        raise FinalProtocolError(
            f"selection_rule.targets doit couvrir exactement {sorted(global_targets)}."
        )
    normalized_targets: dict[str, Any] = {}
    for target, spec in targets.items():
        if not isinstance(spec, Mapping):
            raise FinalProtocolError(f"Spécification invalide pour {target}.")
        primary = spec.get("primary")
        if not isinstance(primary, str) or not primary:
            raise FinalProtocolError(f"Primaire absent pour {target}.")
        if primary.startswith("r2_") or primary in {"r2", "global_r2"}:
            raise FinalProtocolError(
                f"Le R² ne peut pas être le critère primaire unique ({target}); utiliser MAE."
            )
        if primary not in ALLOWED_METRICS:
            raise FinalProtocolError(f"Métrique primaire non autorisée pour {target} : {primary}.")
        direction = str(spec.get("direction", "asc"))
        if direction not in DIRECTIONS:
            raise FinalProtocolError(f"Direction invalide pour {target} : {direction}.")
        tie_breakers = spec.get("tie_breakers", [])
        if not isinstance(tie_breakers, list):
            raise FinalProtocolError(f"tie_breakers doit être une liste pour {target}.")
        normalized_tb: list[dict[str, str]] = []
        for entry in tie_breakers:
            if isinstance(entry, str):
                metric, entry_direction = entry, "asc"
            elif isinstance(entry, Mapping):
                metric = str(entry.get("metric", ""))
                entry_direction = str(entry.get("direction", "asc"))
            else:
                raise FinalProtocolError(f"tie_breaker invalide pour {target}.")
            if metric not in ALLOWED_METRICS:
                raise FinalProtocolError(f"Métrique secondaire non autorisée : {metric}.")
            if entry_direction not in DIRECTIONS:
                raise FinalProtocolError(f"Direction secondaire invalide : {entry_direction}.")
            if metric == "r2" and direction != "asc":
                entry_direction = "desc"
            normalized_tb.append({"metric": metric, "direction": entry_direction})
        normalized_targets[str(target)] = {
            "primary": primary,
            "direction": direction,
            "tie_breakers": normalized_tb,
        }
    return {
        "scope": "per_target",
        "selection_split": "internal_validation_1_28",
        "forbid_single_global_score": True,
        "historical_29_34_used_for_selection": False,
        "test_used": False,
        "targets": normalized_targets,
        "final_tie_breaker": "candidate_id_lexicographic_asc",
        "rationale": str(rule.get("rationale", "")),
    }


def _candidate_batches(candidate: Mapping[str, Any]) -> list[int]:
    batches: set[int] = set()
    for key in ("batches", "batch_ids", "used_batches"):
        raw = candidate.get(key)
        if raw is not None:
            if not isinstance(raw, (list, tuple, set)):
                raise FinalProtocolError(f"{key} doit être une liste d'entiers.")
            batches.update(int(value) for value in raw)
    return sorted(batches)


def _check_candidate_common(candidate: Any) -> dict[str, Any]:
    if not isinstance(candidate, Mapping):
        raise FinalProtocolError("Candidat invalide : mapping attendu.")
    cid = str(candidate.get("id", "")).strip()
    if not cid:
        raise FinalProtocolError("Candidat sans identifiant.")
    if candidate.get("test_used") is True:
        raise FinalProtocolError(f"Candidat {cid} avec test_used=true : refusé.")
    tags = candidate.get("tags")
    if isinstance(tags, Mapping) and str(tags.get("test_used", "false")).lower() == "true":
        raise FinalProtocolError(f"Candidat {cid} avec tag test_used=true : refusé.")
    for key in ("test_batches_used", "test_batches_accessed"):
        if candidate.get(key) is True:
            raise FinalProtocolError(f"Candidat {cid} avec {key}=true : refusé.")
    if candidate.get("test_batch_ids_used"):
        raise FinalProtocolError(f"Candidat {cid} déclare des batches test utilisés : refusé.")
    batches = _candidate_batches(candidate)
    if any(_is_test_batch(batch) for batch in batches):
        raise FinalProtocolError(
            f"Candidat {cid} référence un batch de test 35–40 : refusé."
        )
    if candidate.get("split") in {"test_35_40", "test", "final_test"}:
        raise FinalProtocolError(f"Candidat {cid} évalué sur le test : refusé.")
    metrics = candidate.get("metrics")
    if not isinstance(metrics, Mapping) or not metrics:
        raise FinalProtocolError(f"Candidat {cid} sans métriques.")
    if candidate.get("has_global_only_r2") is True:
        raise FinalProtocolError(f"Candidat {cid} ne fournit qu'un R² global : refusé.")
    return {
        "id": cid,
        "metrics": {str(k): float(v) for k, v in metrics.items()},
        "batches": batches,
        "split": candidate.get("split", "unknown"),
        "run_id": candidate.get("run_id"),
        "model": candidate.get("model"),
        "tags": dict(tags) if isinstance(tags, Mapping) else {},
        "metadata": dict(candidate.get("metadata", {}))
        if isinstance(candidate.get("metadata"), Mapping)
        else {},
    }


def _selection_eligibility(record: Mapping[str, Any]) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    batches = record["batches"]
    if batches and any(_is_historical_val(b) for b in batches):
        reasons.append("uses_historical_29_34_descriptive_only")
    if batches and any(b not in range(1, 29) for b in batches):
        reasons.append("outside_internal_1_28")
    if str(record["split"]) not in {
        "internal_validation_1_28",
        "internal_v001",
        "internal",
        "unknown",
    }:
        reasons.append(f"split_ineligible:{record['split']}")
    if record.get("metadata", {}).get("descriptive_only") is True:
        reasons.append("declared_descriptive_only")
    if record.get("tags", {}).get("descriptive_only") in {True, "true", "True"}:
        reasons.append("declared_descriptive_only")
    return not reasons, reasons


def compare_candidates(candidates: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Comparaison descriptive multi-cibles sans score global unique."""

    if not candidates:
        raise FinalProtocolError("Aucun candidat à comparer.")
    records = [_check_candidate_common(candidate) for candidate in candidates]
    ids = [record["id"] for record in records]
    if len(set(ids)) != len(ids):
        raise FinalProtocolError("Identifiants de candidats dupliqués.")
    per_candidate: dict[str, Any] = {}
    for record in records:
        cid = record["id"]
        eligible, reasons = _selection_eligibility(record)
        per_target: dict[str, Any] = {}
        for target in TARGET_LABELS:
            entry: dict[str, float | None] = {}
            for metric in ("mae", "rmse", "r2", "nmbe", "bias"):
                key = f"{metric}_{target}"
                value = record["metrics"].get(key)
                entry[metric] = float(value) if value is not None else None
            per_target[target] = entry
        per_candidate[cid] = {
            "id": cid,
            "run_id": record["run_id"],
            "model": record["model"],
            "split": record["split"],
            "batches": record["batches"],
            "eligible_for_selection": bool(eligible),
            "ineligibility_reasons": reasons,
            "per_target": per_target,
            "physical_metrics": {
                key: record["metrics"][key]
                for key in record["metrics"]
                if key.startswith("hlc_") or "positive" in key
            },
        }
    return {
        "schema_version": "final_comparison_v1",
        "candidates": per_candidate,
        "candidate_ids": ids,
        "note": (
            "Comparaison descriptive par cible et par critère ; aucun R² global "
            "unique n'est calculé. 29–34 restent descriptifs et non éligibles."
        ),
        "test_used": False,
        "test_batches_accessed": False,
        "historical_29_34_used_for_selection": False,
    }


def _metric_sort_value(
    metrics: Mapping[str, float], target: str, metric: str, direction: str
) -> float:
    if metric in {"mae", "rmse", "r2", "nmbe", "bias", "pct_positive", "ols_slope", "ols_intercept"}:
        key = f"{metric}_{target}"
    elif metric.startswith("mae_"):
        key = metric
    else:
        key = metric
    value = metrics.get(key)
    if value is None:
        value = metrics.get(metric)
    if value is None or math.isnan(float(value)):  # NaN/missing => pénalisé
        return float("inf")
    numeric = float(value)
    if direction == "asc":
        return numeric
    return -numeric


def rank_candidates(
    candidates: Sequence[Mapping[str, Any]], selection_rule: Mapping[str, Any]
) -> dict[str, Any]:
    """Classement déterministe par cible ; refuse tout candidat hors 1–28."""

    rule = validate_selection_rule(selection_rule)
    records = [_check_candidate_common(candidate) for candidate in candidates]
    if not records:
        raise FinalProtocolError("Aucun candidat à classer.")
    ids = [record["id"] for record in records]
    if len(set(ids)) != len(ids):
        raise FinalProtocolError("Identifiants de candidats dupliqués.")
    eligible: list[dict[str, Any]] = []
    excluded: dict[str, list[str]] = {}
    for record in records:
        ok, reasons = _selection_eligibility(record)
        if ok:
            eligible.append(record)
        else:
            excluded[record["id"]] = reasons
    if not eligible:
        raise FinalProtocolError("Aucun candidat éligible sur validation interne 1–28.")
    per_target_ranking: dict[str, list[str]] = {}
    per_target_details: dict[str, list[dict[str, Any]]] = {}
    for target in TARGET_LABELS:
        spec = rule["targets"][target]
        criteria: list[tuple[str, str]] = [
            (spec["primary"], spec["direction"])
        ] + [
            (entry["metric"], entry["direction"]) for entry in spec["tie_breakers"]
        ]

        def sort_key(
            record: Mapping[str, Any],
            target: str = target,
            criteria: list[tuple[str, str]] = criteria,
        ) -> tuple[Any, ...]:
            values = tuple(
                _metric_sort_value(record["metrics"], target, metric, direction)
                for metric, direction in criteria
            )
            return (*values, record["id"])

        ordered = sorted(eligible, key=sort_key)
        per_target_ranking[target] = [record["id"] for record in ordered]
        per_target_details[target] = [
            {
                "rank": index + 1,
                "id": record["id"],
                "metrics": {
                    f"{metric}_{target}": record["metrics"].get(f"{metric}_{target}")
                    for metric, _ in criteria
                },
            }
            for index, record in enumerate(ordered)
        ]
    wins: dict[str, int] = {record["id"]: 0 for record in eligible}
    for target in TARGET_LABELS:
        wins[per_target_ranking[target][0]] += 1
    return {
        "schema_version": "final_selection_v1",
        "selection_rule": rule,
        "eligible_candidates": [record["id"] for record in eligible],
        "excluded_candidates": excluded,
        "per_target_ranking": per_target_ranking,
        "per_target_details": per_target_details,
        "per_target_wins": wins,
        "single_global_score_used": False,
        "test_used": False,
        "test_batches_accessed": False,
        "historical_29_34_used_for_selection": False,
        "note": (
            "Classement par cible uniquement ; les victoires par cible sont "
            "descriptives et ne remplacent pas une décision humaine."
        ),
    }


def default_selection_rule() -> dict[str, Any]:
    """Règle multi-cibles par défaut : MAE primaire, aucun score global unique."""

    return validate_selection_rule(
        {
            "scope": "per_target",
            "selection_split": "internal_validation_1_28",
            "forbid_single_global_score": True,
            "historical_29_34_used_for_selection": False,
            "test_used": False,
            "rationale": (
                "Classement par cible : MAE croissant (primaire), puis RMSE, |NMBE| et "
                "R² comme départages ; aucun R² global unique. Sélection sur validation "
                "interne 1–28 uniquement ; 29–34 descriptifs ; 35–40 jamais accédés."
            ),
            "targets": {
                target: {
                    "primary": "mae",
                    "direction": "asc",
                    "tie_breakers": [
                        {"metric": "rmse", "direction": "asc"},
                        {"metric": "nmbe", "direction": "asc"},
                        {"metric": "r2", "direction": "desc"},
                    ],
                }
                for target in TARGET_LABELS
            },
        }
    )


DEFAULT_LOCKED_FILES = (
    "docs/protocols/coenergy_final_protocol.md",
    "configs/splits/internal_v001.json",
    "configs/model_registry.toml",
    "configs/models/m2_cnn1d.yaml",
    "configs/models/m2_cnn1d_100e.yaml",
    "configs/models/m3_gru.yaml",
    "configs/models/m4_cnn_gru.yaml",
    "configs/protocols/hypotheses_v001.yaml",
    "configs/protocols/multiseed_v001.yaml",
    "configs/protocols/deep_ensemble_v001.yaml",
    "configs/protocols/physics_informed_v001.yaml",
    "docs/decisions/physics_informed_decision_v001.md",
)


def freeze_protocol(
    *,
    protocol_dir: Path | str,
    selection_rule: Mapping[str, Any],
    locked_files: Sequence[str] = DEFAULT_LOCKED_FILES,
    selected_candidate: str | None = None,
    candidate_run_ids: Sequence[str] = (),
    seeds: Sequence[int] = (42, 43, 44),
    notes: str = "",
    created_at: str | None = None,
) -> dict[str, Any]:
    """Construit un verrou hashé ; aucune écriture MLflow, aucun accès batch."""

    root = Path(protocol_dir).resolve()
    rule = validate_selection_rule(selection_rule)
    if not locked_files:
        raise FinalProtocolError("locked_files ne peut pas être vide.")
    file_hashes: dict[str, str] = {}
    normalized_paths: list[str] = []
    for relative in locked_files:
        rel = str(Path(relative).as_posix())
        if rel.startswith("/") or ".." in Path(rel).parts:
            raise FinalProtocolError(f"Chemin verrouillé invalide : {relative}")
        path = root / rel
        if not path.is_file():
            raise FinalProtocolError(f"Fichier verrouillé introuvable : {path}")
        file_hashes[rel] = sha256_file(path)
        normalized_paths.append(rel)
    split_rel = "configs/splits/internal_v001.json"
    if split_rel not in file_hashes:
        raise FinalProtocolError(f"{split_rel} doit être inclus dans le verrou.")
    manifest = json.loads((root / split_rel).read_text(encoding="utf-8"))
    if manifest.get("test_batches_accessed") is not False:
        raise FinalProtocolError("Le manifeste de split doit déclarer test_batches_accessed=false.")
    source = {int(v) for v in manifest.get("source_batches", [])}
    if not source or not source <= set(range(1, 29)):
        raise FinalProtocolError("Le manifeste verrouillé doit rester inclus dans 1–28.")
    if set(candidate_run_ids) and selected_candidate and selected_candidate not in candidate_run_ids:
        raise FinalProtocolError("selected_candidate doit figurer dans candidate_run_ids.")
    payload: dict[str, Any] = {
        "schema_version": LOCK_SCHEMA_VERSION,
        "protocol_version": "coenergy_final_v001",
        "generated_at": created_at
        or datetime.now(UTC).isoformat(timespec="seconds"),
        "selection_rule": rule,
        "selected_candidate": selected_candidate,
        "candidate_run_ids": [str(value) for value in candidate_run_ids],
        "release_run_ids": [],
        "seeds": [int(value) for value in seeds],
        "split_manifest": split_rel,
        "split_manifest_hash": str(manifest["hash"]),
        "split_version": str(manifest.get("split_version")),
        "split_strategy": str(manifest.get("strategy")),
        "normalization_hash": manifest.get("normalization_hash"),
        "dataset_fingerprint": manifest.get("dataset_fingerprint"),
        "locked_files": {path: file_hashes[path] for path in normalized_paths},
        "test_access_authorized": False,
        "test_batch_ids": list(TEST_BATCHES),
        "historical_29_34_for_selection": False,
        "human_approval_required": True,
        "limits": [
            "Sélection uniquement sur validation interne 1–28 ; 29–34 descriptifs.",
            "Batches 35–40 jamais accédés avant P14 et autorisation humaine explicite.",
            "Dispersion inter-seeds et attributions ne prouvent pas une causalité.",
            "Toute modification du protocole exige un nouveau gel et une revue humaine.",
        ],
        "notes": str(notes),
    }
    payload["checksum"] = _sha256_bytes(_canonical(payload))
    return payload


def write_protocol_lock(lock: Mapping[str, Any], destination: Path | str) -> Path:
    path = Path(destination)
    if "checksum" not in lock:
        raise FinalProtocolError("Verrou sans checksum.")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(lock, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return path


def _verify_lock_payload(payload: Any) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise FinalProtocolError("Verrou de protocole : objet JSON attendu.")
    if payload.get("schema_version") != LOCK_SCHEMA_VERSION:
        raise FinalProtocolError("Version de schéma du verrou invalide.")
    if payload.get("test_access_authorized") is not False:
        raise FinalProtocolError("Le verrou P13 doit conserver test_access_authorized=false.")
    if payload.get("historical_29_34_for_selection") is not False:
        raise FinalProtocolError("29–34 ne peuvent jamais être utilisés pour la sélection.")
    if list(payload.get("test_batch_ids", [])) != list(TEST_BATCHES):
        raise FinalProtocolError("test_batch_ids du verrou doit rester 35–40.")
    if payload.get("human_approval_required") is not True:
        raise FinalProtocolError("human_approval_required doit valoir true.")
    checksum = payload.get("checksum")
    if not isinstance(checksum, str) or len(checksum) != 64:
        raise FinalProtocolError("Checksum du verrou absent ou invalide.")
    body = {key: value for key, value in payload.items() if key != "checksum"}
    expected = _sha256_bytes(_canonical(body))
    if checksum != expected:
        raise FinalProtocolError("Checksum du verrou altéré : incohérence détectée.")
    validate_selection_rule(payload.get("selection_rule"))
    locked_files = payload.get("locked_files")
    if not isinstance(locked_files, dict) or not locked_files:
        raise FinalProtocolError("locked_files absent ou vide.")
    split_rel = str(payload.get("split_manifest", ""))
    if split_rel not in locked_files:
        raise FinalProtocolError("Le manifeste de split doit être verrouillé.")
    return payload


def check_protocol_lock(
    lock_path: Path | str,
    *,
    protocol_dir: Path | str | None = None,
    verify_files: bool = True,
) -> dict[str, Any]:
    """Vérifie le verrou ; refuse toute altération et tout test autorisé."""

    path = Path(lock_path)
    if not path.is_file():
        raise FinalProtocolError(f"Verrou de protocole introuvable : {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise FinalProtocolError(f"Verrou illisible : {exc}") from exc
    lock = _verify_lock_payload(payload)
    root = Path(protocol_dir).resolve() if protocol_dir is not None else PROJECT_ROOT
    verified: dict[str, str] = {}
    if verify_files:
        for relative, expected_hash in lock["locked_files"].items():
            rel = str(relative)
            if rel.startswith("/") or ".." in Path(rel).parts:
                raise FinalProtocolError(f"Chemin verrouillé invalide : {rel}")
            target = root / rel
            if not target.is_file():
                raise FinalProtocolError(f"Fichier verrouillé introuvable : {rel}")
            actual = sha256_file(target)
            if actual != expected_hash:
                raise FinalProtocolError(f"Hash altéré pour {rel}.")
            verified[rel] = actual
        split_path = root / lock["split_manifest"]
        manifest = json.loads(split_path.read_text(encoding="utf-8"))
        if str(manifest.get("hash")) != str(lock.get("split_manifest_hash")):
            raise FinalProtocolError("split_manifest_hash incohérent avec le manifeste.")
        if manifest.get("normalization_hash") != lock.get("normalization_hash"):
            raise FinalProtocolError("normalization_hash incohérent avec le manifeste.")
    selected = lock.get("selected_candidate")
    run_ids = [str(value) for value in lock.get("candidate_run_ids", [])]
    if selected is not None and str(selected) not in run_ids:
        raise FinalProtocolError("selected_candidate absent de candidate_run_ids.")
    return {
        "ok": True,
        "lock_path": str(path),
        "protocol_version": lock["protocol_version"],
        "schema_version": lock["schema_version"],
        "checksum": lock["checksum"],
        "test_access_authorized": False,
        "selected_candidate": selected,
        "candidate_run_ids": run_ids,
        "release_run_ids": [str(value) for value in lock.get("release_run_ids", [])],
        "split_manifest_hash": lock["split_manifest_hash"],
        "normalization_hash": lock.get("normalization_hash"),
        "verified_files": sorted(verified),
        "mlflow_accessed": False,
    }


def validate_release_authorization(
    model: str,
    run_id: str,
    lock_path: Path | str,
    *,
    protocol_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Contrôle P13 pour publication M2+ : verrou valide et run autorisé."""

    report = check_protocol_lock(lock_path, protocol_dir=protocol_dir)
    allowed = set(report.get("release_run_ids", []))
    if run_id not in allowed:
        raise FinalProtocolError(
            f"Publication {model} refusée : run {run_id} absent du verrou P13 "
            "(release_run_ids vide ou run non gelé)."
        )
    return report


__all__ = [
    "DEFAULT_LOCKED_FILES",
    "LOCK_SCHEMA_VERSION",
    "FinalProtocolError",
    "check_protocol_lock",
    "compare_candidates",
    "default_selection_rule",
    "freeze_protocol",
    "rank_candidates",
    "sha256_file",
    "validate_release_authorization",
    "validate_selection_rule",
    "write_protocol_lock",
]

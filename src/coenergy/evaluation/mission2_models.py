"""Mission 2 multi-modèles — pipeline générique M3/M4 (split interne 1–28).

Ce module exécute la Mission 2 (analyses descriptives A–J) sur les prédictions
d'un modèle du split interne ``internal_v001`` (batches 1–28) sans réentraîner
ni modifier les campagnes existantes. Il factorise :

- l'alignement des clés ``(batch_id, row)`` entre un CSV de prédictions
  (index séquentiel global de validation) et une table analytique de
  caractéristiques (ligne locale au batch) ;
- la construction d'une table analytique 44 colonnes pour un nouveau modèle ;
- un audit de provenance générique (run vérifié, split, normalisation,
  identité physique, positivité, alignement) ;
- l'écriture des artefacts A–J, figures et manifeste SHA-256 ;
- la comparaison scientifique de deux campagnes (M3 vs M4).

Contraintes
-----------
- Seuls les batches 1–28 sont admis. Les batches 29–34 (historiques) ne sont
  jamais utilisés pour la sélection et les batches 35–40 (test final) ne sont
  jamais lus, listés ni hachés.
- Aucune conclusion causale : toutes les associations sont descriptives.
- Les caractéristiques de sollicitation (18) proviennent d'une source
  analytique partagée (table M3 vérifiée) et sont rattachées par clé après
  preuve de bijection et d'égalité des vérités terrain.
"""

from __future__ import annotations

import datetime as dt
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from coenergy.data.internal_splits import (
    manifest_hash,
    row_selection_from_manifest,
    validate_internal_split,
)
from coenergy.data.schema import TARGET_UNITS
from coenergy.evaluation.mission2 import FEATURE_NAMES, add_error_columns
from coenergy.evaluation.mission2_complete import (
    TARGETS,
    compact_metrics_json,
    render_complete_report,
    render_recommendations_markdown,
    run_analyses,
    sha256_file,
)

ALLOWED_BATCH_IDS = tuple(range(1, 29))
N_VALIDATION_ROWS = 140_000
ROWS_PER_BATCH = 5_000
JOIN_KEY = ("batch_id", "row")
EXPECTED_TABLE_COLUMNS = 44
GIT_COMMIT = "5c13eaaa83340767e27a3540ea0ca04d2742a0e4"
SPLIT_MANIFEST_FILE_SHA256 = (
    "f25df013927bc9c9c5ec0b36ffa5da87a68cef980b8a4d00ae9a2e45af7a88b6"
)
SPLIT_MANIFEST_HASH = (
    "c3f6d56e56a6097e111efbd448ff3dbf609b809164ed37fc122db706a7d72db5"
)
NORMALIZATION_HASH = (
    "db16ab5c5777e1dc02c403a8a17aa44854d0461c663f9217329c125e8306dd28"
)
DATASET_FINGERPRINT = (
    "577b8fa13e9610a11b148447fb1e9eb4f85746ba21dde7daaea374ff0941c917"
)


class CampaignError(ValueError):
    """Campagne Mission 2 multi-modèles invalide, non alignée ou incomplète."""


@dataclass(frozen=True)
class ModelCampaign:
    """Configuration d'une campagne Mission 2 pour un modèle donné.

    Attributes
    ----------
    model_id, model_name:
        Identité contractuelle du modèle (``M3``/``M3_GRU``, ``M4``/``M4_CNNGru``).
    run_id:
        Identifiant du run MLflow attendu dans le répertoire ``run_dir``.
    predictions_path:
        CSV ``validation_predictions.csv`` (14 colonnes, ``row`` = index
        séquentiel global 0..139999).
    run_dir:
        Répertoire d'artefacts du run (checkpoint, manifeste, métadonnées).
    feature_source_path:
        Table analytique de référence contenant les 18 caractéristiques de
        sollicitation et les vérités terrain du split interne partagé.
    split_manifest_path:
        Manifeste ``internal_v001`` (jamais modifié).
    output_dir:
        Répertoire de sortie dédié, distinct des campagnes existantes.
    expected_predictions_sha256, expected_checkpoint_sha256:
        Empreintes SHA-256 attendues des artefacts bruts.
    expected_git_commit:
        Commit de référence du dépôt.
    ridge_alpha:
        Régularisation Ridge des diagnostics d'identifiabilité.
    model_label:
        Libellé humain utilisé dans les rapports (ex. ``M4 CNNGru``).
    """

    model_id: str
    model_name: str
    run_id: str
    predictions_path: Path
    run_dir: Path
    feature_source_path: Path
    split_manifest_path: Path
    output_dir: Path
    expected_predictions_sha256: str
    expected_checkpoint_sha256: str
    expected_git_commit: str = GIT_COMMIT
    ridge_alpha: float = 1.0
    model_label: str = ""

    def label(self) -> str:
        """Libellé humain de la campagne (modèle + identifiant)."""

        return self.model_label or f"{self.model_id} {self.model_name}"

    def table_filename(self) -> str:
        """Nom du fichier Parquet de la table analytique du modèle."""

        return f"mission2_analytic_table_{self.model_id.lower()}.parquet"


def _as_int_key(frame: pd.DataFrame, column: str) -> pd.Series:
    values = frame[column]
    if values.isna().any():
        raise CampaignError(f"Valeur manquante dans la clé {column}.")
    numeric = pd.to_numeric(values, errors="raise")
    if not np.all(numeric.to_numpy(dtype=np.float64) == np.floor(numeric.to_numpy(dtype=np.float64))):
        raise CampaignError(f"La clé {column} doit contenir des entiers.")
    return numeric.astype(np.int64)


def _validate_batches(frame: pd.DataFrame, label: str) -> None:
    batches = sorted(int(v) for v in frame["batch_id"].unique())
    forbidden = [b for b in batches if b not in ALLOWED_BATCH_IDS]
    if forbidden:
        raise PermissionError(
            f"Batches hors 1–28 interdits dans {label} : {forbidden}."
        )
    if batches != list(ALLOWED_BATCH_IDS):
        raise CampaignError(
            f"{label} doit couvrir exactement les batches 1–28 ; reçu {batches}."
        )


def _validate_feature_source(feature_source: pd.DataFrame) -> pd.DataFrame:
    required = ["batch_id", "row", *FEATURE_NAMES]
    missing = [name for name in required if name not in feature_source.columns]
    if missing:
        raise CampaignError(f"Caractéristiques manquantes dans la source : {missing}.")
    frame = feature_source.copy()
    frame["batch_id"] = _as_int_key(frame, "batch_id")
    frame["row"] = _as_int_key(frame, "row")
    if frame.duplicated(subset=list(JOIN_KEY)).any():
        raise CampaignError("Doublons de clé (batch_id, row) dans la source de caractéristiques.")
    _validate_batches(frame, "la source de caractéristiques")
    if len(frame) != N_VALIDATION_ROWS:
        raise CampaignError(
            f"La source de caractéristiques doit contenir {N_VALIDATION_ROWS} lignes ; "
            f"reçu {len(frame)}."
        )
    counts = frame.groupby("batch_id", observed=True).size()
    if not bool((counts == ROWS_PER_BATCH).all()):
        raise CampaignError("La source de caractéristiques n'a pas 5000 lignes par batch.")
    for name in FEATURE_NAMES:
        values = pd.to_numeric(frame[name], errors="coerce").to_numpy(dtype=np.float64)
        if not np.isfinite(values).all():
            raise CampaignError(f"Caractéristique non finie dans la source : {name}.")
        frame[name] = values
    return frame.reset_index(drop=True)


def _validate_predictions(predictions: pd.DataFrame) -> pd.DataFrame:
    required = ["batch_id", "row"]
    for target in TARGETS:
        required.extend([f"true_{target}", f"pred_{target}"])
    missing = [name for name in required if name not in predictions.columns]
    if missing:
        raise CampaignError(f"Colonnes de prédictions manquantes : {missing}.")
    frame = predictions.copy()
    frame["batch_id"] = _as_int_key(frame, "batch_id")
    frame["row"] = _as_int_key(frame, "row")
    if frame.duplicated(subset=list(JOIN_KEY)).any():
        raise CampaignError("Doublons de clé (batch_id, row) dans les prédictions.")
    _validate_batches(frame, "les prédictions")
    if len(frame) != N_VALIDATION_ROWS:
        raise CampaignError(
            f"Les prédictions doivent contenir {N_VALIDATION_ROWS} lignes ; reçu {len(frame)}."
        )
    counts = frame.groupby("batch_id", observed=True).size()
    if not bool((counts == ROWS_PER_BATCH).all()):
        raise CampaignError("Les prédictions n'ont pas 5000 lignes par batch.")
    numeric_cols = [name for name in required if name not in JOIN_KEY]
    for column in numeric_cols:
        values = pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=np.float64)
        if not np.isfinite(values).all():
            raise CampaignError(f"Valeur non finie dans la colonne {column}.")
        frame[column] = values
    if bool((frame["row"] < 0).any()):
        raise CampaignError("La clé row doit être non négative.")
    return frame.reset_index(drop=True)


def reconstruct_global_index(
    table: pd.DataFrame, manifest: Mapping[str, Any]
) -> np.ndarray:
    """Reconstruit l'index global de validation pour chaque ligne locale.

    ``table`` doit contenir ``batch_id`` et ``row`` (ligne locale au batch).
    Retourne un vecteur ``global_index`` tel que ``global_index[i]`` est la
    position 0-based de la ligne ``i`` dans la séquence de validation
    ``internal_v001``. Lève ``CampaignError`` si la bijection échoue.
    """

    validate_internal_split(manifest)
    validation = row_selection_from_manifest(manifest, "validation")
    if validation is None:
        raise CampaignError(
            "Le split ne fournit pas de sélection de lignes de validation ; "
            "alignement local/global impossible."
        )
    batch_arr = table["batch_id"].to_numpy(dtype=np.int64)
    row_arr = table["row"].to_numpy(dtype=np.int64)
    global_index = np.full(len(table), -1, dtype=np.int64)
    offset = 0
    for batch_id in sorted(int(v) for v in manifest.get("source_batches", [])):
        expected_rows = np.asarray(
            sorted(int(v) for v in validation.get(batch_id, [])), dtype=np.int64
        )
        mask = batch_arr == batch_id
        local_rows = row_arr[mask]
        if local_rows.size != expected_rows.size:
            raise CampaignError(
                f"Batch {batch_id} : {local_rows.size} lignes table ≠ "
                f"{expected_rows.size} lignes de validation."
            )
        positions = np.searchsorted(expected_rows, local_rows)
        if (
            (positions >= expected_rows.size).any()
            or not np.array_equal(expected_rows[positions], local_rows)
        ):
            raise CampaignError(
                f"Batch {batch_id} : lignes locales absentes de la sélection validation."
            )
        global_index[np.flatnonzero(mask)] = offset + positions
        offset += expected_rows.size
    if offset != len(table):
        raise CampaignError(
            f"Couverture incomplète : {offset} lignes de validation pour {len(table)} lignes."
        )
    if not np.array_equal(np.sort(global_index), np.arange(len(table), dtype=np.int64)):
        raise CampaignError("Le mapping local → global n'est pas une bijection sur 0..139999.")
    return global_index


def build_analytic_table(
    predictions: pd.DataFrame,
    feature_source: pd.DataFrame,
    manifest: Mapping[str, Any],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Construit la table analytique 44 colonnes d'un modèle.

    Le CSV de prédictions est aligné sur la source de caractéristiques via
    l'index global de validation reconstruit depuis ``internal_v001``. Les
    vérités terrain des deux sources sont comparées ; un écart supérieur à
    ``1e-5`` déclenche ``CampaignError`` (``BLOCKED_ALIGNMENT``).
    """

    pred = _validate_predictions(predictions)
    features = _validate_feature_source(feature_source)
    global_index = reconstruct_global_index(features, manifest)

    row_is_global = bool(
        np.array_equal(pred["row"].to_numpy(dtype=np.int64), np.arange(len(pred)))
    )
    if row_is_global:
        # Le CSV suit la séquence de validation ; global_index mappe chaque
        # ligne locale de la source vers sa position dans cette séquence.
        aligned = pred.iloc[global_index].reset_index(drop=True)
        semantics = "global_validation_sequence_0_139999"
    else:
        merged = features[list(JOIN_KEY)].merge(
            pred,
            on=list(JOIN_KEY),
            how="left",
            validate="one_to_one",
            indicator=True,
        )
        if (merged["_merge"] != "both").any():
            missing = int((merged["_merge"] != "both").sum())
            raise CampaignError(
                f"BLOCKED_ALIGNMENT : {missing} clés locales sans prédiction ; "
                "sémantique de row ambiguë."
            )
        aligned = merged.drop(columns=["_merge"]).reset_index(drop=True)
        semantics = "local_batch_row"

    if not np.array_equal(
        aligned["batch_id"].to_numpy(dtype=np.int64),
        features["batch_id"].to_numpy(dtype=np.int64),
    ):
        raise CampaignError("BLOCKED_ALIGNMENT : batch_id désaligné après jointure.")

    truth_diffs: dict[str, float] = {}
    for target in TARGETS:
        diff = np.abs(
            aligned[f"true_{target}"].to_numpy(dtype=np.float64)
            - features[f"true_{target}"].to_numpy(dtype=np.float64)
        )
        truth_diffs[target] = float(diff.max()) if diff.size else 0.0
    truth_max = max(truth_diffs.values()) if truth_diffs else 0.0
    if truth_max > 1e-5:
        raise CampaignError(
            "BLOCKED_ALIGNMENT : les vérités terrain ne correspondent pas "
            f"(écart max {truth_max:.3e})."
        )

    table = pd.DataFrame(
        {
            "batch_id": features["batch_id"].to_numpy(dtype=np.int64),
            "row": features["row"].to_numpy(dtype=np.int64),
        }
    )
    for target in TARGETS:
        table[f"true_{target}"] = aligned[f"true_{target}"].to_numpy(dtype=np.float64)
        table[f"pred_{target}"] = aligned[f"pred_{target}"].to_numpy(dtype=np.float64)
    for name in FEATURE_NAMES:
        table[name] = features[name].to_numpy(dtype=np.float64)

    table = add_error_columns(table, tolerance=1e-3)
    if len(table.columns) != EXPECTED_TABLE_COLUMNS:
        raise CampaignError(
            f"Table analytique : {len(table.columns)} colonnes au lieu de "
            f"{EXPECTED_TABLE_COLUMNS}."
        )

    positivity = {
        target: float((table[f"pred_{target}"] > 0).mean()) for target in TARGETS
    }
    hlc_pred_max = float(
        np.max(
            np.abs(
                table["pred_HLC"]
                - table["pred_HLC_mit"]
                - table["pred_HLC_ext"]
            )
        )
    )
    hlc_true_max = float(
        np.max(
            np.abs(
                table["true_HLC"]
                - table["true_HLC_mit"]
                - table["true_HLC_ext"]
            )
        )
    )
    alignment = {
        "predictions_row_semantics": semantics,
        "predictions_rows": len(pred),
        "feature_source_rows": len(features),
        "rows_after_alignment": len(table),
        "global_index_min": int(global_index.min()),
        "global_index_max": int(global_index.max()),
        "global_index_unique": len(np.unique(global_index)),
        "global_index_bijection": bool(
            np.array_equal(np.sort(global_index), np.arange(len(table)))
        ),
        "batch_id_match": True,
        "truth_max_abs_diff": truth_diffs,
        "truth_max_abs_diff_overall": truth_max,
        "hlc_pred_identity_max_abs": hlc_pred_max,
        "hlc_true_identity_max_abs": hlc_true_max,
        "positivity_fraction": positivity,
        "duplicates_predictions": 0,
        "duplicates_feature_source": 0,
        "orphan_rows": 0,
        "row_mapping_note": (
            "row du CSV = index séquentiel global 0..139999 ; row de la table "
            "analytique = ligne locale du batch ; mapping reconstruit via "
            "row_selection_from_manifest(internal_v001, 'validation')."
        ),
    }
    return table, alignment


def _add_check(
    checks: list[dict[str, Any]],
    name: str,
    status: str,
    *,
    expected: Any = None,
    actual: Any = None,
    detail: str = "",
) -> None:
    if status not in {"PASS", "WARNING", "FAIL", "INFO"}:
        raise CampaignError(f"Statut de contrôle inconnu : {status}.")
    checks.append(
        {
            "name": name,
            "status": status,
            "expected": expected,
            "actual": actual,
            "detail": detail,
        }
    )


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def audit_campaign(
    campaign: ModelCampaign,
    table: pd.DataFrame,
    alignment: Mapping[str, Any],
) -> dict[str, Any]:
    """Audit de provenance générique d'une campagne Mission 2.

    Vérifie le run (``VERIFIED``/``COMPLETE``), l'absence de test, le split,
    la normalisation, les empreintes SHA-256, la table analytique et
    l'alignement local/global. Aucun batch brut n'est lu.
    """

    checks: list[dict[str, Any]] = []
    pred_path = campaign.predictions_path
    run_dir = campaign.run_dir
    split_path = campaign.split_manifest_path

    publication = _load_json(run_dir / "publication_report.json")
    statuses = publication.get("statuses") or {}
    publication_ok = bool(
        publication.get("verification_status") == "VERIFIED"
        and publication.get("publication_status") == "PUBLICATION_COMPLETED"
        and statuses
        and all(value == "COMPLETED" for value in statuses.values())
    )
    _add_check(
        checks,
        "run_verified_and_complete",
        "PASS" if publication_ok else "FAIL",
        expected="VERIFIED / PUBLICATION_COMPLETED / tous statuts COMPLETED",
        actual={
            "verification_status": publication.get("verification_status"),
            "publication_status": publication.get("publication_status"),
            "statuses": statuses,
        },
    )

    evaluation = _load_json(run_dir / "evaluation_summary.json")
    artifact_manifest = _load_json(run_dir / "artifact_manifest.json")
    normalization = _load_json(run_dir / "normalization.json")
    config: dict[str, Any] = {}
    config_path = run_dir / "config.yaml"
    if config_path.is_file():
        try:
            import yaml

            loaded = yaml.safe_load(config_path.read_text(encoding="utf-8"))
            config = loaded if isinstance(loaded, dict) else {}
        except (OSError, ValueError, yaml.YAMLError) as exc:  # pragma: no cover
            _add_check(checks, "config_parse", "WARNING", detail=str(exc))

    manifest = json.loads(split_path.read_text(encoding="utf-8"))
    validate_internal_split(manifest)
    actual_split_hash = manifest_hash(manifest)

    _add_check(
        checks,
        "evaluation_summary_identity",
        "PASS"
        if evaluation.get("model_id") == campaign.model_id
        and evaluation.get("model") == campaign.model_name
        else "FAIL",
        expected={"model_id": campaign.model_id, "model": campaign.model_name},
        actual={
            "model_id": evaluation.get("model_id"),
            "model": evaluation.get("model"),
        },
    )
    _add_check(
        checks,
        "evaluation_summary_test_used_false",
        "PASS" if evaluation.get("test_used") is False else "FAIL",
        expected=False,
        actual=evaluation.get("test_used"),
    )
    _add_check(
        checks,
        "evaluation_summary_historical_not_used",
        "PASS"
        if evaluation.get("historical_29_34_used_for_selection") is False
        else "FAIL",
        expected=False,
        actual=evaluation.get("historical_29_34_used_for_selection"),
    )
    _add_check(
        checks,
        "evaluation_summary_split_hash",
        "PASS" if evaluation.get("split_manifest_hash") == manifest.get("hash") else "FAIL",
        expected=manifest.get("hash"),
        actual=evaluation.get("split_manifest_hash"),
    )
    _add_check(
        checks,
        "evaluation_summary_normalization_hash",
        "PASS"
        if evaluation.get("normalization_hash") == manifest.get("normalization_hash")
        else "FAIL",
        expected=manifest.get("normalization_hash"),
        actual=evaluation.get("normalization_hash"),
    )
    _add_check(
        checks,
        "evaluation_summary_checkpoint_sha256",
        "PASS"
        if evaluation.get("checkpoint_sha256") == campaign.expected_checkpoint_sha256
        else "FAIL",
        expected=campaign.expected_checkpoint_sha256,
        actual=evaluation.get("checkpoint_sha256"),
    )
    _add_check(
        checks,
        "evaluation_summary_git_commit",
        "PASS"
        if evaluation.get("git_commit") == campaign.expected_git_commit
        else "FAIL",
        expected=campaign.expected_git_commit,
        actual=evaluation.get("git_commit"),
    )

    _add_check(
        checks,
        "artifact_manifest_identity",
        "PASS"
        if artifact_manifest.get("run_id") == campaign.run_id
        and artifact_manifest.get("contract_model_id") == campaign.model_id
        and int(artifact_manifest.get("seed", -1)) == 42
        and run_dir.name == campaign.run_id
        else "FAIL",
        expected={
            "run_id": campaign.run_id,
            "contract_model_id": campaign.model_id,
            "seed": 42,
            "directory": campaign.run_id,
        },
        actual={
            "run_id": artifact_manifest.get("run_id"),
            "contract_model_id": artifact_manifest.get("contract_model_id"),
            "seed": artifact_manifest.get("seed"),
            "directory": run_dir.name,
        },
    )
    _add_check(
        checks,
        "artifact_manifest_test_used_false",
        "PASS" if artifact_manifest.get("test_used") is False else "FAIL",
        expected=False,
        actual=artifact_manifest.get("test_used"),
    )
    _add_check(
        checks,
        "artifact_manifest_split_normalization",
        "PASS"
        if artifact_manifest.get("split_hash") == manifest.get("hash")
        and artifact_manifest.get("normalization_hash") == manifest.get("normalization_hash")
        else "FAIL",
        expected={
            "split_hash": manifest.get("hash"),
            "normalization_hash": manifest.get("normalization_hash"),
        },
        actual={
            "split_hash": artifact_manifest.get("split_hash"),
            "normalization_hash": artifact_manifest.get("normalization_hash"),
        },
    )
    artifact_entries = {
        str(item.get("path")): item
        for item in (artifact_manifest.get("artifacts") or [])
        if isinstance(item, Mapping)
    }
    for artifact_name, expected_sha in (
        ("validation_predictions.csv", campaign.expected_predictions_sha256),
        ("best_model.pt", campaign.expected_checkpoint_sha256),
        ("split_manifest.json", sha256_file(split_path)),
    ):
        entry = artifact_entries.get(artifact_name, {})
        _add_check(
            checks,
            f"artifact_manifest_{artifact_name}_sha256",
            "PASS" if entry.get("sha256") == expected_sha else "FAIL",
            expected=expected_sha,
            actual=entry.get("sha256"),
        )

    config_model = config.get("model") if isinstance(config.get("model"), dict) else {}
    training = config.get("training") if isinstance(config.get("training"), dict) else {}
    data_config = config.get("data") if isinstance(config.get("data"), dict) else {}
    _add_check(
        checks,
        "config_identity",
        "PASS"
        if config_model.get("id") == campaign.model_id
        and config_model.get("name") == campaign.model_name
        and int(training.get("seed", config.get("seed", -1))) == 42
        and data_config.get("split_manifest_hash") == manifest.get("hash")
        else "FAIL",
        expected={
            "model_id": campaign.model_id,
            "model_name": campaign.model_name,
            "seed": 42,
            "split_manifest_hash": manifest.get("hash"),
        },
        actual={
            "model_id": config_model.get("id"),
            "model_name": config_model.get("name"),
            "seed": training.get("seed", config.get("seed")),
            "split_manifest_hash": data_config.get("split_manifest_hash"),
        },
    )

    _add_check(
        checks,
        "predictions_sha256",
        "PASS" if sha256_file(pred_path) == campaign.expected_predictions_sha256 else "FAIL",
        expected=campaign.expected_predictions_sha256,
        actual=sha256_file(pred_path),
    )
    _add_check(
        checks,
        "checkpoint_sha256",
        "PASS"
        if sha256_file(run_dir / "best_model.pt") == campaign.expected_checkpoint_sha256
        else "FAIL",
        expected=campaign.expected_checkpoint_sha256,
        actual=sha256_file(run_dir / "best_model.pt"),
    )
    _add_check(
        checks,
        "split_manifest_file_sha256",
        "PASS" if sha256_file(split_path) == SPLIT_MANIFEST_FILE_SHA256 else "FAIL",
        expected=SPLIT_MANIFEST_FILE_SHA256,
        actual=sha256_file(split_path),
        detail="Fichier internal_v001 inchangé.",
    )
    _add_check(
        checks,
        "split_manifest_hash",
        "PASS"
        if actual_split_hash == manifest.get("hash") == SPLIT_MANIFEST_HASH
        else "FAIL",
        expected=SPLIT_MANIFEST_HASH,
        actual=actual_split_hash,
    )
    _add_check(
        checks,
        "split_source_batches_1_28",
        "PASS"
        if sorted(int(v) for v in manifest.get("source_batches", []))
        == list(ALLOWED_BATCH_IDS)
        else "FAIL",
        expected="1..28",
        actual=manifest.get("source_batches"),
    )
    _add_check(
        checks,
        "split_test_batches_accessed_false",
        "PASS" if manifest.get("test_batches_accessed") is False else "FAIL",
        expected=False,
        actual=manifest.get("test_batches_accessed"),
    )
    _add_check(
        checks,
        "split_normalization_hash",
        "PASS"
        if manifest.get("normalization_hash") == normalization.get("hash") == NORMALIZATION_HASH
        else "FAIL",
        expected=NORMALIZATION_HASH,
        actual={
            "manifest": manifest.get("normalization_hash"),
            "normalization_file": normalization.get("hash"),
        },
    )
    _add_check(
        checks,
        "dataset_fingerprint",
        "PASS" if manifest.get("dataset_fingerprint") == DATASET_FINGERPRINT else "FAIL",
        expected=DATASET_FINGERPRINT,
        actual=manifest.get("dataset_fingerprint"),
    )
    metadata = normalization.get("metadata") if isinstance(normalization.get("metadata"), dict) else {}
    _add_check(
        checks,
        "normalization_fit_on_train_only",
        "PASS"
        if metadata.get("fit_on") == "train_only"
        and int(metadata.get("n_rows_fit", -1)) == 1_260_000
        else "FAIL",
        expected={"fit_on": "train_only", "n_rows_fit": 1_260_000},
        actual={
            "fit_on": metadata.get("fit_on"),
            "n_rows_fit": metadata.get("n_rows_fit"),
        },
    )

    _add_check(
        checks,
        "table_rows_140000",
        "PASS" if len(table) == N_VALIDATION_ROWS else "FAIL",
        expected=N_VALIDATION_ROWS,
        actual=len(table),
    )
    _add_check(
        checks,
        "table_columns_44",
        "PASS" if len(table.columns) == EXPECTED_TABLE_COLUMNS else "FAIL",
        expected=EXPECTED_TABLE_COLUMNS,
        actual=len(table.columns),
    )
    batch_values = sorted(int(v) for v in table["batch_id"].unique())
    _add_check(
        checks,
        "table_batches_1_28",
        "PASS" if batch_values == list(ALLOWED_BATCH_IDS) else "FAIL",
        expected=list(ALLOWED_BATCH_IDS),
        actual=batch_values,
    )
    batch_counts = table.groupby("batch_id", observed=True).size()
    _add_check(
        checks,
        "table_5000_rows_per_batch",
        "PASS"
        if bool((batch_counts == ROWS_PER_BATCH).all() and len(batch_counts) == 28)
        else "FAIL",
        expected=ROWS_PER_BATCH,
        actual={str(int(k)): int(v) for k, v in batch_counts.items()},
    )
    duplicates = int(table.duplicated(subset=list(JOIN_KEY)).sum())
    _add_check(
        checks,
        "table_duplicates_0",
        "PASS" if duplicates == 0 else "FAIL",
        expected=0,
        actual=duplicates,
    )
    missing_values = int(table.isna().sum().sum())
    _add_check(
        checks,
        "table_missing_0",
        "PASS" if missing_values == 0 else "FAIL",
        expected=0,
        actual=missing_values,
    )
    numeric = table.select_dtypes(include=[np.number]).to_numpy(dtype=np.float64)
    _add_check(
        checks,
        "table_finite",
        "PASS" if bool(np.isfinite(numeric).all()) else "FAIL",
        expected="toutes les valeurs numériques finies",
        actual=bool(np.isfinite(numeric).all()),
    )
    _add_check(
        checks,
        "six_targets_present",
        "PASS"
        if all(
            f"true_{t}" in table.columns and f"pred_{t}" in table.columns for t in TARGETS
        )
        else "FAIL",
        expected=list(TARGETS),
        actual=[t for t in TARGETS if f"pred_{t}" in table.columns],
    )
    _add_check(
        checks,
        "eighteen_features_present",
        "PASS" if all(name in table.columns for name in FEATURE_NAMES) else "FAIL",
        expected=len(FEATURE_NAMES),
        actual=sum(name in table.columns for name in FEATURE_NAMES),
    )

    residual_diffs = {}
    abs_diffs = {}
    for target in TARGETS:
        residual = table[f"pred_{target}"].to_numpy(dtype=np.float64) - table[
            f"true_{target}"
        ].to_numpy(dtype=np.float64)
        residual_diffs[target] = float(
            np.max(np.abs(residual - table[f"residual_{target}"].to_numpy(dtype=np.float64)))
        )
        abs_diffs[target] = float(
            np.max(
                np.abs(
                    np.abs(residual)
                    - table[f"abs_error_{target}"].to_numpy(dtype=np.float64)
                )
            )
        )
    convention_diff = max(max(residual_diffs.values()), max(abs_diffs.values()))
    _add_check(
        checks,
        "residual_convention_pred_minus_true",
        "PASS" if convention_diff < 1e-12 else "FAIL",
        expected="residual = pred - true ; abs_error = |residual|",
        actual=convention_diff,
    )
    _add_check(
        checks,
        "hlc_prediction_identity_tolerance_1e_3",
        "PASS" if alignment["hlc_pred_identity_max_abs"] < 1e-3 else "FAIL",
        expected="<1e-3",
        actual=alignment["hlc_pred_identity_max_abs"],
    )
    _add_check(
        checks,
        "hlc_true_identity_tolerance_1e_3",
        "PASS" if alignment["hlc_true_identity_max_abs"] < 1e-3 else "FAIL",
        expected="<1e-3",
        actual=alignment["hlc_true_identity_max_abs"],
    )
    positivity = alignment["positivity_fraction"]
    positivity_ok = all(value == 1.0 for value in positivity.values())
    _add_check(
        checks,
        "positivity_all_targets",
        "PASS" if positivity_ok else "WARNING",
        expected=1.0,
        actual=positivity,
        detail="Sorties softplus attendues positives ; un écart serait documenté.",
    )
    _add_check(
        checks,
        "alignment_global_index_bijection",
        "PASS" if alignment["global_index_bijection"] else "FAIL",
        expected="bijection 0..139999",
        actual={
            "min": alignment["global_index_min"],
            "max": alignment["global_index_max"],
            "unique": alignment["global_index_unique"],
        },
    )
    _add_check(
        checks,
        "alignment_batch_id_match",
        "PASS" if alignment["batch_id_match"] else "FAIL",
        expected="identique",
        actual=alignment["batch_id_match"],
    )
    _add_check(
        checks,
        "alignment_truth_correspondence",
        "PASS" if alignment["truth_max_abs_diff_overall"] < 1e-5 else "FAIL",
        expected="<1e-5",
        actual=alignment["truth_max_abs_diff_overall"],
        detail="Vérités terrain M4 vs source analytique partagée.",
    )
    _add_check(
        checks,
        "predictions_row_global_sequence",
        "PASS"
        if alignment["predictions_row_semantics"] == "global_validation_sequence_0_139999"
        else "WARNING",
        expected="row = 0..139999 séquentiel",
        actual=alignment["predictions_row_semantics"],
    )
    _add_check(
        checks,
        "no_forbidden_batch",
        "PASS"
        if not any(b not in ALLOWED_BATCH_IDS for b in batch_values)
        else "FAIL",
        expected="aucun batch 29–40",
        actual=batch_values,
    )

    counts: dict[str, int] = {}
    for item in checks:
        counts[item["status"]] = counts.get(item["status"], 0) + 1
    failures = [item for item in checks if item["status"] == "FAIL"]
    warnings = [item for item in checks if item["status"] == "WARNING"]
    overall = "FAIL" if failures else ("PASS_WITH_WARNINGS" if warnings else "PASS")
    return {
        "schema_version": "coenergy_mission2_campaign_audit_v1",
        "generated_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "scope": (
            f"Audit de provenance Mission 2 ({campaign.label()}) sur validation "
            "interne 1–28 ; aucun batch 29–40 ni test final accédé."
        ),
        "overall_status": overall,
        "counts": counts,
        "checks": checks,
        "failures": failures,
        "warnings": warnings,
        "source": {
            "model_id": campaign.model_id,
            "model_name": campaign.model_name,
            "run_id": campaign.run_id,
            "predictions_path": str(pred_path),
            "predictions_sha256": campaign.expected_predictions_sha256,
            "checkpoint_sha256": campaign.expected_checkpoint_sha256,
            "run_dir": str(run_dir),
            "split_manifest_path": str(split_path),
            "split_manifest_hash": manifest.get("hash"),
            "normalization_hash": manifest.get("normalization_hash"),
            "dataset_fingerprint": manifest.get("dataset_fingerprint"),
            "git_commit": campaign.expected_git_commit,
        },
        "alignment": dict(alignment),
        "constraints": {
            "causal_claim": False,
            "test_batches_accessed": False,
            "historical_29_34_used_for_selection": False,
            "no_retraining": True,
        },
    }


def _json_default(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Objet non sérialisable JSON : {type(value)!r}")


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(
            payload,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
            default=_json_default,
        )
        + "\n",
        encoding="utf-8",
    )


def _save_figures(
    analyses: Mapping[str, Any], figures_dir: Path, model_label: str
) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figures_dir.mkdir(parents=True, exist_ok=True)
    created: list[str] = []

    def _save(fig: Any, filename: str) -> None:
        path = figures_dir / filename
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        created.append(filename)

    correlations: pd.DataFrame = analyses["correlations"]
    subset = correlations.loc[
        (correlations["response_type"] == "abs_error")
        & (correlations["method"] == "spearman")
    ]
    pivot = subset.pivot(index="feature", columns="target", values="correlation")
    pivot = pivot.reindex(index=list(FEATURE_NAMES), columns=TARGETS)
    fig, ax = plt.subplots(figsize=(8.8, 7.2))
    limit = float(np.nanmax(np.abs(pivot.to_numpy(dtype=np.float64)))) or 0.1
    image = ax.imshow(
        pivot.to_numpy(dtype=np.float64),
        cmap="RdBu_r",
        vmin=-limit,
        vmax=limit,
        aspect="auto",
    )
    ax.set_xticks(range(len(TARGETS)), TARGETS, rotation=35, ha="right")
    ax.set_yticks(range(len(FEATURE_NAMES)), FEATURE_NAMES, fontsize=8)
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            value = float(pivot.iloc[i, j])
            ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=6.5)
    fig.colorbar(image, ax=ax, fraction=0.035, pad=0.02)
    ax.set_title(f"Mission 2 — Spearman(feature, abs_error) par cible ({model_label})")
    _save(fig, "fig_01_correlations_abs_error_spearman.png")

    matrices = analyses["error_matrices"]["matrices"]
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.8))
    for axis, key, title in (
        (axes[0], "signed_residual_pearson", "Résidus signés — Pearson"),
        (axes[1], "abs_error_spearman", "Erreurs absolues — Spearman"),
    ):
        matrix = matrices[key].reindex(index=TARGETS, columns=TARGETS)
        values = matrix.to_numpy(dtype=np.float64)
        image = axis.imshow(values, cmap="RdBu_r", vmin=-1.0, vmax=1.0)
        axis.set_xticks(range(len(TARGETS)), TARGETS, rotation=40, ha="right")
        axis.set_yticks(range(len(TARGETS)), TARGETS)
        for i in range(len(TARGETS)):
            for j in range(len(TARGETS)):
                axis.text(
                    j, i, f"{values[i, j]:.2f}", ha="center", va="center", fontsize=7.5
                )
        axis.set_title(title)
        fig.colorbar(image, ax=axis, fraction=0.046, pad=0.03)
    fig.suptitle(f"Mission 2 — matrices d'erreurs 6×6 ({model_label}, interne 1–28)")
    _save(fig, "fig_02_error_matrices_6x6.png")

    quintiles: pd.DataFrame = analyses["quintiles"]
    t_int = quintiles.loc[quintiles["feature"] == "T_int_mean"]
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.8))
    label_order = ["Q1", "Q2", "Q3", "Q4", "Q5"]
    for axis, targets, title in (
        (axes[0], ["HLC", "HLC_mit", "HLC_ext"], "Famille HLC (W/K)"),
        (axes[1], ["tau_b", "tau_n", "tau_inf"], "Famille CDT (h)"),
    ):
        for target in targets:
            series = (
                t_int.loc[t_int["target"] == target]
                .set_index("quintile")
                .reindex(label_order)
            )
            axis.plot(
                label_order,
                series["mae"].to_numpy(dtype=np.float64),
                marker="o",
                label=target,
            )
        axis.set_title(f"MAE par quintile de T_int_mean — {title}")
        axis.set_xlabel("Quintile de T_int_mean")
        axis.set_ylabel("MAE")
        axis.grid(alpha=0.3)
        axis.legend(fontsize=8)
    fig.suptitle(
        f"Mission 2 — erreurs par quintiles de T_int_mean ({model_label}, n=28000/quintile)"
    )
    _save(fig, "fig_03_quintiles_T_int_mean.png")

    batch_metrics: pd.DataFrame = analyses["batch_metrics"]
    pivot_batch = batch_metrics.pivot(
        index="batch_id", columns="target", values="rel_mae_to_global"
    )
    fig, ax = plt.subplots(figsize=(11.8, 5.0))
    for target in TARGETS:
        ax.plot(
            pivot_batch.index.to_numpy(dtype=np.int64),
            pivot_batch[target].to_numpy(dtype=np.float64),
            marker="o",
            markersize=3,
            label=target,
        )
    ax.axhline(1.0, color="black", linestyle="--", linewidth=1.0)
    ax.set_xlabel("Batch interne (1–28)")
    ax.set_ylabel("MAE batch / MAE globale")
    ax.set_title(f"Mission 2 — robustesse inter-batches ({model_label})")
    ax.grid(alpha=0.3)
    ax.legend(ncol=3, fontsize=8)
    _save(fig, "fig_04_batch_relative_mae.png")

    batches: pd.DataFrame = analyses["pareto"]["batches"]
    fig, ax = plt.subplots(figsize=(8.4, 5.6))
    non_front = batches.loc[~batches["pareto_front"]]
    front = batches.loc[batches["pareto_front"]]
    ax.scatter(
        non_front["compromise_mean_norm_mae"],
        non_front["worst_norm_mae"],
        color="#7f8c8d",
        label="dominés",
    )
    ax.scatter(
        front["compromise_mean_norm_mae"],
        front["worst_norm_mae"],
        color="#c0392b",
        label="front de Pareto",
        zorder=3,
    )
    for _, row in batches.iterrows():
        ax.annotate(
            str(int(row["batch_id"])),
            (float(row["compromise_mean_norm_mae"]), float(row["worst_norm_mae"])),
            fontsize=7,
            xytext=(2, 2),
            textcoords="offset points",
        )
    ax.set_xlabel("Compromis moyen (moyenne des 6 MAE normalisées)")
    ax.set_ylabel("Pire MAE normalisée parmi les 6 cibles")
    ax.set_title(f"Mission 2 — compromis multiobjectifs par batch ({model_label})")
    ax.grid(alpha=0.3)
    ax.legend()
    _save(fig, "fig_05_pareto_batches.png")

    ident = analyses["identifiability"]
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.6))
    x_pos = np.arange(len(TARGETS))
    axes[0].bar(x_pos, ident["r2_prediction"].to_numpy(dtype=np.float64), color="#2980b9")
    axes[0].set_xticks(x_pos, TARGETS, rotation=35, ha="right")
    axes[0].set_ylim(min(0.0, float(ident["r2_prediction"].min()) - 0.05), 1.0)
    axes[0].set_ylabel("R² prédiction (validation interne)")
    axes[0].set_title(f"Qualité de prédiction {model_label}")
    axes[0].grid(axis="y", alpha=0.3)
    axes[1].bar(
        x_pos,
        ident["ridge_linear_predictability_r2_eval"].to_numpy(dtype=np.float64),
        color="#27ae60",
    )
    axes[1].set_xticks(x_pos, TARGETS, rotation=35, ha="right")
    axes[1].set_ylabel("R² Ridge (fit 1–22, eval 23–28)")
    axes[1].set_title("Prédictibilité linéaire des cibles (descriptive)")
    axes[1].grid(axis="y", alpha=0.3)
    fig.suptitle(
        f"Mission 2 — identifiabilité descriptive ({model_label}, aucune inférence causale)"
    )
    _save(fig, "fig_06_identifiability_summary.png")
    return created


def write_campaign_manifest(
    campaign: ModelCampaign,
    n_rows: int,
    *,
    figures: Sequence[str] | None = None,
    existing_files_overwritten: bool = False,
) -> dict[str, Any]:
    """(Ré)écrit le manifeste SHA-256 de tous les fichiers du dossier de sortie."""

    output_dir = campaign.output_dir
    manifest_files = []
    for path in sorted(p for p in output_dir.rglob("*") if p.is_file()):
        if path.name == "mission2_complete_manifest.json":
            continue
        manifest_files.append(
            {
                "path": path.relative_to(output_dir).as_posix(),
                "size_bytes": int(path.stat().st_size),
                "sha256": sha256_file(path),
            }
        )
    manifest = {
        "schema_version": "coenergy_mission2_complete_manifest_v1",
        "generated_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "model_id": campaign.model_id,
        "model_name": campaign.model_name,
        "run_id": campaign.run_id,
        "output_dir": str(output_dir),
        "n_rows": n_rows,
        "n_files": len(manifest_files),
        "figures": list(figures or []),
        "files": manifest_files,
        "constraints": {
            "causal_claim": False,
            "test_batches_accessed": False,
            "historical_29_34_used_for_selection": False,
            "no_retraining": True,
            "existing_files_overwritten": bool(existing_files_overwritten),
        },
        "note": (
            "Le manifeste exclut son propre fichier ; les campagnes M3 (p23 v6) "
            "et les sorties brutes Kaggle ne sont pas modifiées."
        ),
    }
    _write_json(output_dir / "mission2_complete_manifest.json", manifest)
    return manifest


def write_campaign_artifacts(
    *,
    campaign: ModelCampaign,
    table: pd.DataFrame,
    analyses: Mapping[str, Any],
    metrics: Mapping[str, Any],
    provenance: Mapping[str, Any],
    alignment: Mapping[str, Any],
    overwrite: bool = False,
) -> dict[str, Any]:
    """Écrit les artefacts A–J, figures et manifeste SHA-256 d'une campagne."""

    output_dir = campaign.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = output_dir / "figures"

    def _save_csv(name: str, frame: pd.DataFrame, *, index: bool = False) -> None:
        frame.to_csv(output_dir / name, index=index, encoding="utf-8")

    _save_csv("analysis_A_correlations.csv", analyses["correlations"])
    _save_csv("analysis_B_nonlinear.csv", analyses["nonlinear"])
    _save_csv("analysis_C_error_matrix_long.csv", analyses["error_matrices"]["long"])
    matrices = analyses["error_matrices"]["matrices"]
    for key, filename in (
        ("signed_residual_pearson", "analysis_C_residual_pearson.csv"),
        ("signed_residual_spearman", "analysis_C_residual_spearman.csv"),
        ("abs_error_pearson", "analysis_C_abs_error_pearson.csv"),
        ("abs_error_spearman", "analysis_C_abs_error_spearman.csv"),
    ):
        _save_csv(
            filename,
            matrices[key].reindex(index=TARGETS, columns=TARGETS),
            index=True,
        )
    _save_csv(
        "analysis_C_true_target_pearson.csv",
        analyses["error_matrices"]["true_target_pearson"].reindex(
            index=TARGETS, columns=TARGETS
        ),
        index=True,
    )
    _save_csv("analysis_D_intertarget_tradeoffs.csv", analyses["tradeoffs"])
    _save_csv("analysis_E_quintiles.csv", analyses["quintiles"])
    _save_csv("analysis_E_quintile_contrasts.csv", analyses["quintile_contrasts"])
    _save_csv("analysis_F_families_per_target.csv", analyses["families"])
    _save_csv("analysis_F_family_summary.csv", analyses["family_summary"])
    _save_csv("analysis_G_pareto_batches.csv", analyses["pareto"]["batches"])
    _save_csv("analysis_G_pareto_cells.csv", analyses["pareto"]["cells"])
    _save_csv("analysis_H_batch_target_metrics.csv", analyses["batch_metrics"])
    _save_csv("analysis_H_batch_summary.csv", analyses["batch_summary"])
    _save_csv("analysis_I_identifiability.csv", analyses["identifiability"])
    _write_json(output_dir / "analysis_J_recommendations.json", analyses["recommendations"])
    (output_dir / "analysis_J_recommendations.md").write_text(
        render_recommendations_markdown(analyses["recommendations"]), encoding="utf-8"
    )

    _write_json(output_dir / "mission2_complete_metrics.json", metrics)
    _write_json(output_dir / "mission2_provenance_audit.json", provenance)
    _write_json(output_dir / "mission2_alignment_report.json", alignment)
    (output_dir / "mission2_provenance_audit.md").write_text(
        _render_provenance_markdown(provenance), encoding="utf-8"
    )
    (output_dir / "mission2_complete_report.md").write_text(
        render_complete_report(
            metrics,
            provenance,
            model_label=campaign.label(),
            source_path=str(campaign.output_dir / campaign.table_filename()),
        ),
        encoding="utf-8",
    )
    figures = _save_figures(analyses, figures_dir, campaign.label())

    manifest = write_campaign_manifest(
        campaign,
        len(table),
        figures=figures,
        existing_files_overwritten=overwrite,
    )
    manifest_path = output_dir / "mission2_complete_manifest.json"
    return {
        "execution_status": "EXECUTED_REAL_INTERNAL_SPLIT",
        "model_id": campaign.model_id,
        "model_name": campaign.model_name,
        "run_id": campaign.run_id,
        "n_rows": len(table),
        "n_output_files": int(manifest["n_files"]) + 1,
        "provenance_status": provenance["overall_status"],
        "provenance_counts": provenance["counts"],
        "output_dir": str(output_dir),
        "output_manifest": str(manifest_path),
        "output_manifest_sha256": sha256_file(manifest_path),
        "figures": figures,
        "constraints": manifest["constraints"],
    }


def _render_provenance_markdown(audit: Mapping[str, Any]) -> str:
    lines = [
        f"# Audit de provenance — {audit['source']['model_id']} ({audit['source']['model_name']})",
        "",
        f"- Statut global : **`{audit['overall_status']}`**",
        f"- Contrôles : `{audit['counts']}`",
        f"- Run : `{audit['source']['run_id']}`",
        f"- Prédictions SHA-256 : `{audit['source']['predictions_sha256']}`",
        f"- Checkpoint SHA-256 : `{audit['source']['checkpoint_sha256']}`",
        f"- Split : `{audit['source']['split_manifest_hash']}`",
        "",
        "## Contrôles",
        "",
        "| Contrôle | Statut | Attendu | Observé |",
        "|---|---|---|---|",
    ]
    for check in audit["checks"]:
        expected = check.get("expected")
        actual = check.get("actual")
        lines.append(
            f"| `{check['name']}` | `{check['status']}` | "
            f"`{_short(expected)}` | `{_short(actual)}` |"
        )
    lines += [
        "",
        "## Contraintes",
        "",
        "- Aucun batch 29–34 utilisé pour la sélection ; aucun batch 35–40 lu.",
        "- Aucune conclusion causale (`causal_claim=false`).",
        "- Aucun réentraînement.",
        "",
    ]
    return "\n".join(lines)


def _short(value: Any, limit: int = 120) -> str:
    text = json.dumps(value, ensure_ascii=False, default=_json_default) if not isinstance(
        value, str
    ) else value
    return text if len(text) <= limit else text[: limit - 1] + "…"


def run_campaign(campaign: ModelCampaign, *, overwrite: bool = False) -> dict[str, Any]:
    """Exécute une campagne Mission 2 complète pour un modèle donné.

    Refuse par défaut un répertoire de sortie non vide ; ``overwrite=True``
    autorise l'écrasement explicite.
    """

    if (
        not overwrite
        and campaign.output_dir.exists()
        and any(p.is_file() for p in campaign.output_dir.rglob("*"))
    ):
        raise CampaignError(
            f"Le dossier de sortie contient déjà des fichiers : {campaign.output_dir}. "
            "Utiliser un nouveau dossier pour ne rien écraser."
        )
    predictions = pd.read_csv(campaign.predictions_path)
    feature_source = pd.read_parquet(campaign.feature_source_path)
    manifest = json.loads(campaign.split_manifest_path.read_text(encoding="utf-8"))
    table, alignment = build_analytic_table(predictions, feature_source, manifest)
    campaign.output_dir.mkdir(parents=True, exist_ok=True)
    table_path = campaign.output_dir / campaign.table_filename()
    table.to_parquet(table_path, index=False)
    analyses = run_analyses(
        table, seed_alpha=campaign.ridge_alpha, model_label=campaign.label()
    )
    metrics = compact_metrics_json(analyses)
    provenance = audit_campaign(campaign, table, alignment)
    if provenance["overall_status"] == "FAIL":
        failures = [item["name"] for item in provenance["failures"]]
        raise CampaignError(
            f"Audit de provenance en échec ({len(failures)} contrôle(s)) : {failures}"
        )
    result = write_campaign_artifacts(
        campaign=campaign,
        table=table,
        analyses=analyses,
        metrics=metrics,
        provenance=provenance,
        alignment=alignment,
        overwrite=overwrite,
    )
    result["analytic_table_path"] = str(table_path)
    result["analytic_table_sha256"] = sha256_file(table_path)
    return result


# ---------------------------------------------------------------------------
# Comparaison M3 / M4
# ---------------------------------------------------------------------------
def _read_csv(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise CampaignError(f"Artefact de comparaison absent : {path}")
    return pd.read_csv(path)


def compare_campaigns(
    *,
    m3_dir: Path,
    m4_dir: Path,
    output_dir: Path,
    m3_label: str = "M3 GRU",
    m4_label: str = "M4 CNNGru",
) -> dict[str, Any]:
    """Compare deux campagnes Mission 2 (M3 vs M4) sur artefacts sauvegardés."""

    output_dir.mkdir(parents=True, exist_ok=True)
    for label, path in (
        ("M3", m3_dir / "mission2_complete_metrics.json"),
        ("M4", m4_dir / "mission2_complete_metrics.json"),
    ):
        if not path.is_file():
            raise CampaignError(f"Artefact de comparaison absent ({label}) : {path}")
    m3_metrics = json.loads((m3_dir / "mission2_complete_metrics.json").read_text("utf-8"))
    m4_metrics = json.loads((m4_dir / "mission2_complete_metrics.json").read_text("utf-8"))

    # 1) Métriques par cible.
    metric_rows: list[dict[str, Any]] = []
    m3_by_target = {row["target"]: row for row in m3_metrics["target_metrics"]}
    m4_by_target = {row["target"]: row for row in m4_metrics["target_metrics"]}
    for target in TARGETS:
        m3_row = m3_by_target[target]
        m4_row = m4_by_target[target]
        for metric in ("mae", "rmse", "r2", "bias"):
            m3_value = float(m3_row[metric])
            m4_value = float(m4_row[metric])
            metric_rows.append(
                {
                    "target": target,
                    "unit": TARGET_UNITS[target],
                    "metric": metric,
                    "m3": m3_value,
                    "m4": m4_value,
                    "delta_m4_minus_m3": m4_value - m3_value,
                    "relative_delta": (
                        (m4_value - m3_value) / abs(m3_value) if m3_value != 0 else None
                    ),
                }
            )
    metrics_frame = pd.DataFrame(metric_rows)
    metrics_frame.to_csv(output_dir / "comparison_m3_m4_metrics.csv", index=False)

    # 2) Corrélations 18 × 6.
    m3_a = _read_csv(m3_dir / "analysis_A_correlations.csv")
    m4_a = _read_csv(m4_dir / "analysis_A_correlations.csv")
    merged = m3_a.merge(
        m4_a,
        on=["method", "response_type", "target", "feature"],
        suffixes=("_m3", "_m4"),
        validate="one_to_one",
    )
    merged["delta_m4_minus_m3"] = merged["correlation_m4"] - merged["correlation_m3"]
    merged["abs_delta"] = merged["delta_m4_minus_m3"].abs()
    correlation_columns = [
        "method",
        "response_type",
        "target",
        "feature",
        "n_m3",
        "correlation_m3",
        "ci95_low_m3",
        "ci95_high_m3",
        "p_bh_m3",
        "significant_bh_0_05_m3",
        "correlation_m4",
        "ci95_low_m4",
        "ci95_high_m4",
        "p_bh_m4",
        "significant_bh_0_05_m4",
        "delta_m4_minus_m3",
        "abs_delta",
    ]
    merged[correlation_columns].to_csv(
        output_dir / "comparison_m3_m4_correlations.csv", index=False
    )

    # 3) Matrices 6 × 6.
    matrix_rows: list[dict[str, Any]] = []
    matrix_files = {
        "abs_error_pearson": "analysis_C_abs_error_pearson.csv",
        "abs_error_spearman": "analysis_C_abs_error_spearman.csv",
        "signed_residual_pearson": "analysis_C_residual_pearson.csv",
        "signed_residual_spearman": "analysis_C_residual_spearman.csv",
    }
    for name, filename in matrix_files.items():
        m3_matrix = pd.read_csv(m3_dir / filename, index_col=0)
        m4_matrix = pd.read_csv(m4_dir / filename, index_col=0)
        for target_a in TARGETS:
            for target_b in TARGETS:
                matrix_rows.append(
                    {
                        "matrix": name,
                        "target_a": target_a,
                        "target_b": target_b,
                        "m3": float(m3_matrix.loc[target_a, target_b]),
                        "m4": float(m4_matrix.loc[target_a, target_b]),
                        "delta_m4_minus_m3": float(
                            m4_matrix.loc[target_a, target_b]
                            - m3_matrix.loc[target_a, target_b]
                        ),
                    }
                )
    pd.DataFrame(matrix_rows).to_csv(
        output_dir / "comparison_m3_m4_correlation_matrices.csv", index=False
    )

    # 4) Quintiles.
    m3_q = _read_csv(m3_dir / "analysis_E_quintiles.csv")
    m4_q = _read_csv(m4_dir / "analysis_E_quintiles.csv")
    quintile_merge = m3_q.merge(
        m4_q,
        on=["feature", "target", "quintile"],
        suffixes=("_m3", "_m4"),
        validate="one_to_one",
    )
    quintile_merge["delta_mae_m4_minus_m3"] = (
        quintile_merge["mae_m4"] - quintile_merge["mae_m3"]
    )
    quintile_merge[
        [
            "feature",
            "target",
            "quintile",
            "n_m3",
            "mae_m3",
            "mae_m4",
            "delta_mae_m4_minus_m3",
            "rmse_m3",
            "rmse_m4",
            "bias_m3",
            "bias_m4",
        ]
    ].to_csv(output_dir / "comparison_m3_m4_quintiles.csv", index=False)

    # 5) Familles.
    m3_f = _read_csv(m3_dir / "analysis_F_families_per_target.csv")
    m4_f = _read_csv(m4_dir / "analysis_F_families_per_target.csv")
    family_merge = m3_f.merge(
        m4_f,
        on=["family", "target"],
        suffixes=("_m3", "_m4"),
        validate="one_to_one",
    )
    family_merge["delta_mae_m4_minus_m3"] = family_merge["mae_m4"] - family_merge["mae_m3"]
    family_merge["delta_r2_m4_minus_m3"] = family_merge["r2_m4"] - family_merge["r2_m3"]
    family_merge[
        [
            "family",
            "target",
            "unit_m3",
            "mae_m3",
            "mae_m4",
            "delta_mae_m4_minus_m3",
            "r2_m3",
            "r2_m4",
            "delta_r2_m4_minus_m3",
            "share_abs_error_total_m3",
            "share_abs_error_total_m4",
        ]
    ].to_csv(output_dir / "comparison_m3_m4_families.csv", index=False)

    # 6) Pareto.
    m3_pb = _read_csv(m3_dir / "analysis_G_pareto_batches.csv")
    m4_pb = _read_csv(m4_dir / "analysis_G_pareto_batches.csv")
    pareto_batches = m3_pb.merge(
        m4_pb, on="batch_id", suffixes=("_m3", "_m4"), validate="one_to_one"
    )
    pareto_batches[
        [
            "batch_id",
            "pareto_front_m3",
            "pareto_front_m4",
            "compromise_mean_norm_mae_m3",
            "compromise_mean_norm_mae_m4",
            "worst_norm_mae_m3",
            "worst_norm_mae_m4",
        ]
    ].to_csv(output_dir / "comparison_m3_m4_pareto_batches.csv", index=False)
    m3_pc = _read_csv(m3_dir / "analysis_G_pareto_cells.csv")
    m4_pc = _read_csv(m4_dir / "analysis_G_pareto_cells.csv")
    pareto_cells = m3_pc.merge(
        m4_pc, on="cell_id", suffixes=("_m3", "_m4"), validate="one_to_one"
    )
    pareto_cells[
        [
            "cell_id",
            "pareto_front_m3",
            "pareto_front_m4",
            "compromise_mean_norm_mae_m3",
            "compromise_mean_norm_mae_m4",
            "worst_norm_mae_m3",
            "worst_norm_mae_m4",
        ]
    ].to_csv(output_dir / "comparison_m3_m4_pareto_cells.csv", index=False)

    # 7) Robustesse.
    m3_h = _read_csv(m3_dir / "analysis_H_batch_summary.csv")
    m4_h = _read_csv(m4_dir / "analysis_H_batch_summary.csv")
    robustness = m3_h.merge(
        m4_h, on="target", suffixes=("_m3", "_m4"), validate="one_to_one"
    )
    robustness[
        [
            "target",
            "cv_batch_mae_m3",
            "cv_batch_mae_m4",
            "max_min_ratio_m3",
            "max_min_ratio_m4",
            "eval_minus_fit_mae_m3",
            "eval_minus_fit_mae_m4",
            "p_spearman_bh_m3",
            "p_spearman_bh_m4",
        ]
    ].to_csv(output_dir / "comparison_m3_m4_robustness.csv", index=False)

    # 8) Identifiabilité.
    m3_i = _read_csv(m3_dir / "analysis_I_identifiability.csv")
    m4_i = _read_csv(m4_dir / "analysis_I_identifiability.csv")
    identifiability = m3_i.merge(
        m4_i, on="target", suffixes=("_m3", "_m4"), validate="one_to_one"
    )
    identifiability[
        [
            "target",
            "pred_std_ratio_m3",
            "pred_std_ratio_m4",
            "r2_prediction_m3",
            "r2_prediction_m4",
            "ridge_linear_predictability_r2_eval_m3",
            "ridge_linear_predictability_r2_eval_m4",
            "residual_true_pearson_m3",
            "residual_true_pearson_m4",
            "ols_slope_pred_on_true_m3",
            "ols_slope_pred_on_true_m4",
        ]
    ].to_csv(output_dir / "comparison_m3_m4_identifiability.csv", index=False)

    # 9) Synthèse.
    abs_spearman = merged.loc[
        (merged["response_type"] == "abs_error") & (merged["method"] == "spearman")
    ].copy()
    m3_vector = abs_spearman["correlation_m3"].to_numpy(dtype=np.float64)
    m4_vector = abs_spearman["correlation_m4"].to_numpy(dtype=np.float64)
    profile_pearson = float(np.corrcoef(m3_vector, m4_vector)[0, 1])
    from scipy import stats as _stats

    profile_spearman = float(_stats.spearmanr(m3_vector, m4_vector).statistic)
    sig_m3 = set(
        map(
            tuple,
            abs_spearman.loc[abs_spearman["significant_bh_0_05_m3"], ["feature", "target"]]
            .to_numpy()
            .tolist(),
        )
    )
    sig_m4 = set(
        map(
            tuple,
            abs_spearman.loc[abs_spearman["significant_bh_0_05_m4"], ["feature", "target"]]
            .to_numpy()
            .tolist(),
        )
    )
    top_m3 = set(
        map(
            tuple,
            abs_spearman.assign(abs_r=abs_spearman["correlation_m3"].abs())
            .sort_values("abs_r", ascending=False)
            .head(10)[["feature", "target"]]
            .to_numpy()
            .tolist(),
        )
    )
    top_m4 = set(
        map(
            tuple,
            abs_spearman.assign(abs_r=abs_spearman["correlation_m4"].abs())
            .sort_values("abs_r", ascending=False)
            .head(10)[["feature", "target"]]
            .to_numpy()
            .tolist(),
        )
    )
    m3_front = {int(v) for v in m3_pb.loc[m3_pb["pareto_front"], "batch_id"].tolist()}
    m4_front = {int(v) for v in m4_pb.loc[m4_pb["pareto_front"], "batch_id"].tolist()}
    m3_cells = set(m3_pc.loc[m3_pc["pareto_front"], "cell_id"].tolist())
    m4_cells = set(m4_pc.loc[m4_pc["pareto_front"], "cell_id"].tolist())

    summary = {
        "schema_version": "coenergy_mission2_m3_m4_comparison_v1",
        "generated_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "m3": {
            "label": m3_label,
            "dir": str(m3_dir),
            "n_rows": m3_metrics["n_rows"],
            "metrics_sha256": sha256_file(m3_dir / "mission2_complete_metrics.json"),
        },
        "m4": {
            "label": m4_label,
            "dir": str(m4_dir),
            "n_rows": m4_metrics["n_rows"],
            "metrics_sha256": sha256_file(m4_dir / "mission2_complete_metrics.json"),
        },
        "target_metrics": metric_rows,
        "association_profile": {
            "n_abs_error_spearman_tests": len(abs_spearman),
            "pearson_r_between_m3_m4": profile_pearson,
            "spearman_r_between_m3_m4": profile_spearman,
            "max_abs_delta": float(abs_spearman["abs_delta"].max()),
            "mean_abs_delta": float(abs_spearman["abs_delta"].mean()),
        },
        "significant_associations_abs_error_spearman": {
            "m3_count": len(sig_m3),
            "m4_count": len(sig_m4),
            "common_count": len(sig_m3 & sig_m4),
            "only_m3_count": len(sig_m3 - sig_m4),
            "only_m4_count": len(sig_m4 - sig_m3),
            "top10_overlap_count": len(top_m3 & top_m4),
            "top10_m3": sorted([list(item) for item in top_m3]),
            "top10_m4": sorted([list(item) for item in top_m4]),
        },
        "pareto": {
            "batches_front_m3": sorted(m3_front),
            "batches_front_m4": sorted(m4_front),
            "batches_common": sorted(m3_front & m4_front),
            "batches_jaccard": (
                len(m3_front & m4_front) / len(m3_front | m4_front)
                if (m3_front | m4_front)
                else None
            ),
            "cells_front_m3": sorted(m3_cells),
            "cells_front_m4": sorted(m4_cells),
            "cells_common": sorted(m3_cells & m4_cells),
            "cells_jaccard": (
                len(m3_cells & m4_cells) / len(m3_cells | m4_cells)
                if (m3_cells | m4_cells)
                else None
            ),
        },
        "families": family_merge[
            [
                "family",
                "target",
                "mae_m3",
                "mae_m4",
                "delta_mae_m4_minus_m3",
                "r2_m3",
                "r2_m4",
                "share_abs_error_total_m3",
                "share_abs_error_total_m4",
            ]
        ].to_dict(orient="records"),
        "robustness": robustness[
            [
                "target",
                "cv_batch_mae_m3",
                "cv_batch_mae_m4",
                "max_min_ratio_m3",
                "max_min_ratio_m4",
                "eval_minus_fit_mae_m3",
                "eval_minus_fit_mae_m4",
            ]
        ].to_dict(orient="records"),
        "identifiability": identifiability[
            [
                "target",
                "pred_std_ratio_m3",
                "pred_std_ratio_m4",
                "r2_prediction_m3",
                "r2_prediction_m4",
                "ridge_linear_predictability_r2_eval_m3",
                "ridge_linear_predictability_r2_eval_m4",
                "residual_true_pearson_m3",
                "residual_true_pearson_m4",
            ]
        ].to_dict(orient="records"),
        "constraints": {
            "causal_claim": False,
            "test_batches_accessed": False,
            "historical_29_34_used_for_selection": False,
            "descriptive_only": True,
            "no_official_selection": True,
        },
        "caveats": [
            (
                "Comparaison descriptive sur validation interne 1–28 uniquement ; "
                "aucune validation finale indépendante."
            ),
            (
                "M4 n'est pas déclaré supérieur sur la seule base d'une MAE globale ; "
                "les six cibles sont évaluées séparément."
            ),
            (
                "Les deux campagnes partagent la même source de caractéristiques et "
                "le même split ; les écarts reflètent le modèle, pas un changement de données."
            ),
            (
                "Aucune conclusion causale ; p-values/IC supposent l'indépendance des "
                "observations, non vérifiable sans métadonnées de familles."
            ),
        ],
    }
    _write_json(output_dir / "comparison_m3_m4_summary.json", summary)
    return {
        "summary": summary,
        "metrics": metrics_frame,
        "correlations": merged[correlation_columns],
        "quintiles": quintile_merge,
        "families": family_merge,
        "robustness": robustness,
        "identifiability": identifiability,
        "pareto_batches": pareto_batches,
        "pareto_cells": pareto_cells,
    }


__all__ = [
    "ALLOWED_BATCH_IDS",
    "CampaignError",
    "ModelCampaign",
    "audit_campaign",
    "build_analytic_table",
    "compare_campaigns",
    "reconstruct_global_index",
    "run_campaign",
    "write_campaign_artifacts",
]

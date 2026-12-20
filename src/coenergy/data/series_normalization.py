"""Normalisation temporelle dédiée M2, ajustée sur le train uniquement.

Le normalizer produit un JSON auditable (sans pickle) contenant :

- les statistiques par canal d'entrée (``T_int``, ``U``) appliquées aux séries
  brutes ``(N, 2, 240)`` ;
- les statistiques par cible (``HLC``, ``HLC_mit``, ``HLC_ext``, ``tau_b``,
  ``tau_n``, ``tau_inf``) au format attendu par
  :func:`coenergy.training.loop.build_target_statistics` ;
- les métadonnées de provenance (batches utilisés, lignes vues, empreinte du
  jeu de données) ;
- un hash SHA-256 canonique permettant de détecter toute altération.

Le fit n'accepte que des batches de train (1–28) : tout batch de test lève
``PermissionError`` avant lecture. La validation n'est jamais utilisée pour
ajuster les statistiques.

La sauvegarde est atomique et le rechargement vérifie le schéma complet, la
cohérence des métadonnées avec le dataset courant ainsi que le hash SHA-256.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import uuid
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch

from coenergy.data.loader import load_batch
from coenergy.data.normalization import NormalizationError
from coenergy.data.schema import (
    INPUT_LABELS,
    N_INPUT_CHANNELS,
    TARGET_LABELS,
    TRAIN_BATCHES,
    T,
)
from coenergy.data.series_dataset import (
    SeriesDatasetError,
    detect_layout,
    extract_batch_arrays,
    resolve_batch_path,
    validate_allowed_batch_ids,
)

SERIES_NORMALIZATION_VERSION = "series_standard_v001"
_FINGERPRINT_CHUNK_BYTES = 1024 * 1024


def _utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _canonical_json(payload: dict[str, Any]) -> str:
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )


def _is_finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _is_positive_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(_FINGERPRINT_CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalization_hash(payload: dict[str, Any]) -> str:
    """Hash SHA-256 canonique du normalizer (horodatage ``created_at`` exclu).

    Le hash couvre toutes les valeurs scientifiques et les métadonnées de
    provenance (batches, sélection de lignes, empreinte dataset, split).
    ``metadata.created_at`` est exclu et ``metadata.source_layout`` est
    canonisé à ``"flat"`` : le layout de stockage (plat local ou
    ``train/``+``validation/`` Kaggle) n'est pas un contenu scientifique et ne
    doit pas changer le hash d'un même jeu de données.
    """

    try:
        body = {key: value for key, value in payload.items() if key != "hash"}
        if isinstance(body.get("metadata"), dict):
            metadata = {
                key: value
                for key, value in body["metadata"].items()
                if key != "created_at"
            }
            if "source_layout" in metadata:
                metadata["source_layout"] = "flat"
            body = {**body, "metadata": metadata}
        return hashlib.sha256(_canonical_json(body).encode("utf-8")).hexdigest()
    except (TypeError, ValueError) as exc:
        raise NormalizationError(f"Normalizer non sérialisable en JSON strict : {exc}") from exc


def _normalize_row_selection(
    row_selection: Any,
    batch_ids: Sequence[int],
) -> dict[int, list[int]] | None:
    """Valide une sélection de lignes par batch et la normalise en entiers triés."""

    if row_selection is None:
        return None
    if not isinstance(row_selection, dict):
        raise NormalizationError("row_selection doit être un mapping batch_id -> indices de lignes.")
    normalized: dict[int, list[int]] = {}
    allowed = {int(value) for value in batch_ids}
    for raw_batch_id, raw_rows in row_selection.items():
        if not isinstance(raw_batch_id, int) or isinstance(raw_batch_id, bool):
            raise NormalizationError("row_selection : batch_id doit être un entier.")
        batch_id = int(raw_batch_id)
        if batch_id not in allowed:
            raise NormalizationError(
                f"row_selection référence le batch {batch_id} hors des batches de fit {sorted(allowed)}."
            )
        if raw_rows is None:
            raise NormalizationError(f"row_selection vide (None) pour le batch {batch_id}.")
        rows = list(raw_rows)
        if any(not isinstance(row, int) or isinstance(row, bool) for row in rows):
            raise NormalizationError(
                f"row_selection du batch {batch_id} doit contenir uniquement des entiers."
            )
        if len(rows) != len(set(rows)):
            raise NormalizationError(f"row_selection du batch {batch_id} contient des doublons.")
        if any(row < 0 for row in rows):
            raise NormalizationError(f"row_selection du batch {batch_id} contient un indice négatif.")
        normalized[batch_id] = sorted(rows)
    if not normalized:
        return None
    return normalized


def row_selection_hash(row_selection: dict[int, Sequence[int]] | None) -> str | None:
    """Hash canonique d'une sélection de lignes ``(batch_id, row)``."""

    if row_selection is None:
        return None
    payload = [
        {"batch_id": int(batch_id), "rows": [int(row) for row in sorted(rows)]}
        for batch_id, rows in sorted(row_selection.items())
    ]
    return hashlib.sha256(_canonical_json({"row_selection": payload}).encode("utf-8")).hexdigest()


def dataset_fingerprint(data_dir: str | Path, batch_ids: Sequence[int]) -> str:
    """Empreinte déterministe du contenu des batches (taille, SHA-256).

    Le chemin canonique est toujours ``batch_<id>.pt`` afin que l'empreinte
    reste identique entre un dépôt plat et un montage Kaggle
    ``train/`` + ``validation/`` : le layout de stockage n'est pas un contenu.
    """

    root = Path(data_dir)
    entries: list[dict[str, Any]] = []
    for batch_id in sorted(int(value) for value in batch_ids):
        path = resolve_batch_path(root, batch_id)
        entries.append(
            {
                "batch_id": batch_id,
                "path": f"batch_{batch_id}.pt",
                "size_bytes": int(path.stat().st_size),
                "sha256": _sha256_file(path),
            }
        )
    return hashlib.sha256(_canonical_json({"files": entries}).encode("utf-8")).hexdigest()


def _statistics(sum_value: float, sum_square: float, count: int, ddof: int, epsilon: float):
    if count <= 0:
        raise NormalizationError("Aucune valeur pour calculer les statistiques.")
    if count <= ddof:
        raise NormalizationError("Nombre de valeurs insuffisant pour le ddof demandé.")
    mean = sum_value / count
    variance = (sum_square - (sum_value * sum_value) / count) / (count - ddof)
    variance = max(variance, 0.0)
    std = max(variance**0.5, epsilon)
    return float(mean), float(std)


def _validate_statistics_section(
    section: Any,
    labels: Sequence[str],
    *,
    section_name: str,
) -> None:
    if not isinstance(section, dict):
        raise NormalizationError(f"Section {section_name} invalide.")
    expected = set(labels)
    missing = [label for label in labels if label not in section]
    if missing:
        libelle = "entrée" if section_name == "inputs" else "cible"
        raise NormalizationError(f"Statistiques de {libelle} manquantes : {missing}")
    extra = sorted(set(section) - expected)
    if extra:
        raise NormalizationError(f"Cibles ou canaux inconnus dans {section_name} : {extra}")
    for label in labels:
        stats = section[label]
        libelle = "entrée" if section_name == "inputs" else "cible"
        if not isinstance(stats, dict) or "mean" not in stats:
            raise NormalizationError(f"Statistiques de {libelle} manquantes : {label}")
        if "std" not in stats and "scale" not in stats:
            raise NormalizationError(f"Écart-type de {libelle} manquant : {label}")
        raw_mean = stats["mean"]
        raw_std = stats["std"] if "std" in stats else stats["scale"]
        if (
            "std" in stats
            and "scale" in stats
            and not (
                _is_finite_number(stats["std"])
                and _is_finite_number(stats["scale"])
                and float(stats["std"]) == float(stats["scale"])
            )
        ):
            raise NormalizationError(f"std et scale incohérents pour {libelle} : {label}")
        if not (_is_finite_number(raw_mean) and _is_finite_number(raw_std)):
            raise NormalizationError(
                f"Statistiques de {libelle} non numériques ou non finies : {label}"
            )
        if not (float(raw_std) > 0.0):
            raise NormalizationError(f"Écart-type de {libelle} nul ou négatif : {label}")


def _validate_metadata(metadata: Any) -> None:
    if not isinstance(metadata, dict):
        raise NormalizationError("Métadonnées de normalisation invalides.")
    if metadata.get("method") != "standard":
        raise NormalizationError(
            f"Méthode de normalisation non prise en charge : {metadata.get('method')!r}"
        )
    if metadata.get("fit_on") != "train_only":
        raise NormalizationError("Le normalizer doit déclarer fit_on='train_only'.")

    ddof = metadata.get("ddof")
    if not isinstance(ddof, int) or isinstance(ddof, bool) or ddof < 0:
        raise NormalizationError(f"ddof invalide dans le normalizer : {ddof!r}")
    epsilon = metadata.get("epsilon")
    if not _is_finite_number(epsilon) or float(epsilon) <= 0.0:
        raise NormalizationError(f"epsilon invalide dans le normalizer : {epsilon!r}")

    raw_ids = metadata.get("batch_ids")
    if not isinstance(raw_ids, list) or not raw_ids:
        raise NormalizationError("batch_ids invalides dans le normalizer.")
    if any(not isinstance(value, int) or isinstance(value, bool) for value in raw_ids):
        raise NormalizationError("batch_ids doit contenir uniquement des entiers.")
    try:
        ids = validate_allowed_batch_ids(raw_ids)
    except (SeriesDatasetError, PermissionError) as exc:
        raise NormalizationError(f"batch_ids invalides dans le normalizer : {exc}") from exc
    if ids != raw_ids:
        raise NormalizationError("batch_ids doit être trié et sans doublon dans le normalizer.")
    non_train = sorted(set(ids) - set(TRAIN_BATCHES))
    if non_train:
        raise NormalizationError(
            "Le normalizer déclare fit_on='train_only' mais inclut des batches hors train : "
            f"{non_train}"
        )

    n_rows = metadata.get("n_rows_fit")
    if not _is_positive_int(n_rows):
        raise NormalizationError(f"n_rows_fit invalide dans le normalizer : {n_rows!r}")
    n_series_values = metadata.get("n_series_values")
    if not _is_positive_int(n_series_values) or n_series_values != n_rows * T:
        raise NormalizationError(
            "n_series_values invalide ou incohérent avec n_rows_fit × sequence_length."
        )
    if metadata.get("input_channels") != list(INPUT_LABELS):
        raise NormalizationError(
            f"input_channels attendu {list(INPUT_LABELS)}, reçu {metadata.get('input_channels')!r}"
        )
    if metadata.get("sequence_length") != T:
        raise NormalizationError(
            f"sequence_length attendu {T}, reçu {metadata.get('sequence_length')!r}"
        )
    max_rows = metadata.get("max_rows_per_batch")
    if max_rows is not None and not _is_positive_int(max_rows):
        raise NormalizationError(f"max_rows_per_batch invalide : {max_rows!r}")
    if max_rows is not None and n_rows > len(ids) * max_rows:
        raise NormalizationError(
            "n_rows_fit incohérent avec max_rows_per_batch et le nombre de batches."
        )
    fingerprint = metadata.get("dataset_fingerprint")
    if (
        not isinstance(fingerprint, str)
        or len(fingerprint) != 64
        or any(character not in "0123456789abcdef" for character in fingerprint)
    ):
        raise NormalizationError("dataset_fingerprint invalide dans le normalizer.")
    if metadata.get("source_layout") not in {"flat", "train_validation"}:
        raise NormalizationError(
            f"source_layout invalide dans le normalizer : {metadata.get('source_layout')!r}"
        )
    created_at = metadata.get("created_at")
    if not isinstance(created_at, str) or not created_at:
        raise NormalizationError("created_at manquant ou invalide dans le normalizer.")
    row_hash = metadata.get("row_selection_sha256")
    if row_hash is not None and (
        not isinstance(row_hash, str)
        or len(row_hash) != 64
        or any(character not in "0123456789abcdef" for character in row_hash)
    ):
        raise NormalizationError("row_selection_sha256 invalide dans le normalizer.")
    if metadata.get("row_key_definition") not in (None, "(batch_id, row)"):
        raise NormalizationError("row_key_definition invalide dans le normalizer.")
    split_hash = metadata.get("split_manifest_hash")
    if split_hash is not None and (
        not isinstance(split_hash, str)
        or len(split_hash) != 64
        or any(character not in "0123456789abcdef" for character in split_hash)
    ):
        raise NormalizationError("split_manifest_hash invalide dans le normalizer.")


def validate_series_normalization_payload(
    payload: Any,
    *,
    require_hash: bool = True,
    validate_hash: bool = True,
) -> None:
    """Valide le schéma, les valeurs, les métadonnées et éventuellement le hash."""

    if not isinstance(payload, dict):
        raise NormalizationError("Normalizer attendu sous forme de mapping.")
    for section in ("metadata", "inputs", "targets"):
        if section not in payload or not isinstance(payload[section], dict):
            raise NormalizationError(f"Section de normalisation manquante : {section}")
    if payload.get("version") != SERIES_NORMALIZATION_VERSION:
        raise NormalizationError(
            f"Version de normalizer non prise en charge : {payload.get('version')!r}"
        )

    _validate_statistics_section(payload["inputs"], INPUT_LABELS, section_name="inputs")
    _validate_statistics_section(payload["targets"], TARGET_LABELS, section_name="targets")
    _validate_metadata(payload["metadata"])

    stored_hash = payload.get("hash")
    expected = normalization_hash(payload) if validate_hash else None
    if stored_hash is not None:
        if not isinstance(stored_hash, str) or not stored_hash:
            raise NormalizationError("Hash du normalizer invalide.")
        if validate_hash and stored_hash != expected:
            raise NormalizationError("Hash du normalizer invalide (fichier altéré ?).")
    elif require_hash:
        raise NormalizationError("Hash manquant dans le normalizer.")


def fit_series_normalization(
    data_dir: str | Path,
    batch_ids: Sequence[int],
    *,
    ddof: int = 0,
    epsilon: float = 1e-8,
    max_rows_per_batch: int | None = None,
    validate_train_only: bool = True,
    row_selection: dict[int, Sequence[int]] | None = None,
    split_manifest_hash: str | None = None,
) -> dict[str, Any]:
    """Ajuste le normalizer temporel en streaming sur les batches fournis.

    Parameters
    ----------
    data_dir:
        Répertoire plat ou racine ``train/`` + ``validation/``.
    batch_ids:
        Batches de fit. Par défaut, seuls les batches de train (1–28) sont
        autorisés ; un batch de validation ou de test lève une erreur.
    max_rows_per_batch:
        Plafonne les lignes lues par batch (smoke tests uniquement).
    validate_train_only:
        Si vrai (défaut), exige que ``batch_ids`` soit un sous-ensemble non
        vide de ``TRAIN_BATCHES`` et aucun batch de test.
    """

    ids = validate_allowed_batch_ids(batch_ids)
    if validate_train_only:
        non_train = sorted(set(ids) - set(TRAIN_BATCHES))
        if non_train:
            raise NormalizationError(
                f"Normalisation ajustée uniquement sur le train {TRAIN_BATCHES[0]}.."
                f"{TRAIN_BATCHES[-1]} ; batches refusés : {non_train}."
            )
    normalized_selection = _normalize_row_selection(row_selection, ids)
    if split_manifest_hash is not None and (
        not isinstance(split_manifest_hash, str)
        or len(split_manifest_hash) != 64
        or any(character not in "0123456789abcdef" for character in split_manifest_hash)
    ):
        raise NormalizationError("split_manifest_hash invalide (SHA-256 hexadécimal attendu).")
    if not isinstance(ddof, int) or isinstance(ddof, bool) or ddof < 0:
        raise NormalizationError("ddof doit être un entier >= 0.")
    if not _is_finite_number(epsilon) or not (float(epsilon) > 0.0):
        raise NormalizationError("epsilon doit être un nombre fini > 0.")
    if max_rows_per_batch is not None and (
        not isinstance(max_rows_per_batch, int)
        or isinstance(max_rows_per_batch, bool)
        or max_rows_per_batch <= 0
    ):
        raise NormalizationError("max_rows_per_batch doit être un entier > 0 ou None.")

    channel_sums = [0.0] * len(INPUT_LABELS)
    channel_squares = [0.0] * len(INPUT_LABELS)
    channel_counts = [0] * len(INPUT_LABELS)
    target_sums = {name: 0.0 for name in TARGET_LABELS}
    target_squares = {name: 0.0 for name in TARGET_LABELS}
    target_counts = {name: 0 for name in TARGET_LABELS}
    total_rows = 0

    root = Path(data_dir)
    for batch_id in ids:
        path = resolve_batch_path(root, batch_id)
        batch = load_batch(batch_id, path.parent, allow_test=False)
        raw = extract_batch_arrays(
            batch,
            batch_id,
            input_channels=N_INPUT_CHANNELS,
            sequence_length=T,
        )
        series = raw.series
        targets = raw.targets_physical
        if normalized_selection is not None:
            selected_rows = normalized_selection.get(batch_id, [])
            if selected_rows:
                if selected_rows[-1] >= raw.length:
                    raise NormalizationError(
                        f"row_selection du batch {batch_id} dépasse sa longueur ({raw.length})."
                    )
                index = torch.as_tensor(selected_rows, dtype=torch.int64)
                series = series.index_select(0, index)
                targets = {
                    name: values.index_select(0, index)
                    for name, values in targets.items()
                }
            else:
                series = series[:0]
                targets = {name: values[:0] for name, values in targets.items()}
        if max_rows_per_batch is not None:
            limit = min(int(max_rows_per_batch), int(series.shape[0]))
            series = series[:limit]
            targets = {name: values[:limit] for name, values in targets.items()}
        n_rows = int(series.shape[0])
        total_rows += n_rows

        for index in range(len(INPUT_LABELS)):
            channel = series[:, index, :].to(torch.float64)
            channel_sums[index] += float(channel.sum().item())
            channel_squares[index] += float((channel * channel).sum().item())
            channel_counts[index] += int(channel.numel())

        for name in TARGET_LABELS:
            values = targets[name].to(torch.float64)
            target_sums[name] += float(values.sum().item())
            target_squares[name] += float((values * values).sum().item())
            target_counts[name] += int(values.numel())

    if total_rows == 0:
        raise NormalizationError("Aucune ligne disponible pour la normalisation.")

    inputs_payload: dict[str, dict[str, float]] = {}
    for index, channel_name in enumerate(INPUT_LABELS):
        mean, std = _statistics(
            channel_sums[index],
            channel_squares[index],
            channel_counts[index],
            int(ddof),
            float(epsilon),
        )
        inputs_payload[channel_name] = {"mean": mean, "std": std}

    targets_payload: dict[str, dict[str, float]] = {}
    for target in TARGET_LABELS:
        mean, std = _statistics(
            target_sums[target],
            target_squares[target],
            target_counts[target],
            int(ddof),
            float(epsilon),
        )
        targets_payload[target] = {"mean": mean, "std": std}

    train_dir, validation_dir = detect_layout(root)
    layout = "train_validation" if train_dir and validation_dir else "flat"
    payload: dict[str, Any] = {
        "version": SERIES_NORMALIZATION_VERSION,
        "metadata": {
            "method": "standard",
            "fit_on": "train_only",
            "ddof": int(ddof),
            "epsilon": float(epsilon),
            "batch_ids": ids,
            "n_rows_fit": int(total_rows),
            "n_series_values": int(total_rows * T),
            "input_channels": list(INPUT_LABELS),
            "sequence_length": int(T),
            "max_rows_per_batch": (None if max_rows_per_batch is None else int(max_rows_per_batch)),
            "dataset_fingerprint": dataset_fingerprint(root, ids),
            "source_layout": layout,
            "created_at": _utc_now(),
        },
        "inputs": inputs_payload,
        "targets": targets_payload,
    }
    if normalized_selection is not None:
        payload["metadata"]["row_selection_sha256"] = row_selection_hash(normalized_selection)
        payload["metadata"]["row_key_definition"] = "(batch_id, row)"
    if split_manifest_hash is not None:
        payload["metadata"]["split_manifest_hash"] = split_manifest_hash
    payload["hash"] = normalization_hash(payload)
    validate_series_normalization_payload(payload)
    return payload


def save_series_normalization(payload: dict[str, Any], path: str | Path) -> Path:
    """Écrit le normalizer en JSON strict avec hash recalculé et écriture atomique."""

    stored = dict(payload)
    validate_series_normalization_payload(stored, require_hash=False, validate_hash=True)
    expected = normalization_hash(stored)
    stored["hash"] = expected
    serialized = json.dumps(stored, indent=2, ensure_ascii=False, allow_nan=False) + "\n"

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_text(serialized, encoding="utf-8")
        os.replace(temporary, destination)
    except BaseException:
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return destination


def load_series_normalization(path: str | Path) -> dict[str, Any]:
    """Charge un normalizer JSON et vérifie schéma, valeurs, métadonnées et hash SHA-256."""

    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Normalizer introuvable : {source}")
    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise NormalizationError(f"Normalizer JSON invalide : {source}") from exc
    validate_series_normalization_payload(payload, require_hash=True, validate_hash=True)
    return payload


def load_or_fit_series_normalization(
    data_dir: str | Path,
    train_batch_ids: Sequence[int],
    *,
    path: str | Path | None = None,
    refit: bool = False,
    ddof: int = 0,
    epsilon: float = 1e-8,
    max_rows_per_batch: int | None = None,
    row_selection: dict[int, Sequence[int]] | None = None,
    split_manifest_hash: str | None = None,
) -> tuple[dict[str, Any], str]:
    """Recharge un normalizer existant ou l'ajuste sur le train puis le sauvegarde.

    Returns:
        ``(payload, source)`` où ``source`` vaut ``"loaded:<path>"`` ou
        ``"fitted_train_only"``.
    """

    ids = validate_allowed_batch_ids(train_batch_ids)
    non_train = sorted(set(ids) - set(TRAIN_BATCHES))
    if non_train:
        raise NormalizationError(
            f"Normalisation ajustée uniquement sur le train {TRAIN_BATCHES[0]}.."
            f"{TRAIN_BATCHES[-1]} ; batches refusés : {non_train}."
        )
    if not isinstance(ddof, int) or isinstance(ddof, bool) or ddof < 0:
        raise NormalizationError("ddof doit être un entier >= 0.")
    if not _is_finite_number(epsilon) or not (float(epsilon) > 0.0):
        raise NormalizationError("epsilon doit être un nombre fini > 0.")
    if max_rows_per_batch is not None and (
        not isinstance(max_rows_per_batch, int)
        or isinstance(max_rows_per_batch, bool)
        or max_rows_per_batch <= 0
    ):
        raise NormalizationError("max_rows_per_batch doit être un entier > 0 ou None.")

    normalized_selection = _normalize_row_selection(row_selection, ids)
    expected_row_hash = row_selection_hash(normalized_selection)
    if split_manifest_hash is not None and (
        not isinstance(split_manifest_hash, str)
        or len(split_manifest_hash) != 64
        or any(character not in "0123456789abcdef" for character in split_manifest_hash)
    ):
        raise NormalizationError("split_manifest_hash invalide (SHA-256 hexadécimal attendu).")

    destination = Path(path) if path is not None else None
    if destination is not None and destination.is_file() and not refit:
        payload = load_series_normalization(destination)
        metadata = payload["metadata"]
        if metadata.get("batch_ids") != ids:
            raise NormalizationError(
                "Le normalizer existant n'a pas été ajusté sur le split train attendu "
                f"({destination})."
            )
        if metadata.get("ddof") != int(ddof):
            raise NormalizationError(
                f"ddof du normalizer existant incompatible avec la configuration ({destination})."
            )
        if float(metadata.get("epsilon")) != float(epsilon):
            raise NormalizationError(
                "epsilon du normalizer existant incompatible avec la configuration "
                f"({destination})."
            )
        if metadata.get("max_rows_per_batch") != (
            None if max_rows_per_batch is None else int(max_rows_per_batch)
        ):
            raise NormalizationError(
                "max_rows_per_batch du normalizer existant incompatible avec la requête "
                f"({destination})."
            )
        if metadata.get("row_selection_sha256") != expected_row_hash:
            raise NormalizationError(
                "La sélection de lignes du normalizer existant ne correspond pas à la "
                f"requête ({destination})."
            )
        if metadata.get("row_key_definition") != (
            "(batch_id, row)" if expected_row_hash is not None else None
        ):
            raise NormalizationError(
                "row_key_definition du normalizer existant incompatible avec la requête "
                f"({destination})."
            )
        if metadata.get("split_manifest_hash") != split_manifest_hash:
            raise NormalizationError(
                "split_manifest_hash du normalizer existant incompatible avec la requête "
                f"({destination})."
            )
        expected_fingerprint = dataset_fingerprint(data_dir, ids)
        if metadata.get("dataset_fingerprint") != expected_fingerprint:
            raise NormalizationError(
                "L'empreinte du jeu de données ne correspond pas au normalizer existant "
                f"({destination}). Utiliser --refit-normalization après vérification."
            )
        # Le layout de stockage n'est pas une propriété du contenu : l'empreinte
        # dataset (canonique) et la sélection suffisent à garantir l'identité.
        return payload, f"loaded:{destination}"
    payload = fit_series_normalization(
        data_dir,
        ids,
        ddof=ddof,
        epsilon=epsilon,
        max_rows_per_batch=max_rows_per_batch,
        row_selection=normalized_selection,
        split_manifest_hash=split_manifest_hash,
    )
    if destination is not None:
        save_series_normalization(payload, destination)
        return payload, f"fitted_train_only->{destination}"
    return payload, "fitted_train_only"


__all__ = [
    "SERIES_NORMALIZATION_VERSION",
    "dataset_fingerprint",
    "fit_series_normalization",
    "load_or_fit_series_normalization",
    "load_series_normalization",
    "normalization_hash",
    "row_selection_hash",
    "save_series_normalization",
    "validate_series_normalization_payload",
]

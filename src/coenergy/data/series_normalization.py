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
"""

from __future__ import annotations

import hashlib
import json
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
    detect_layout,
    extract_batch_arrays,
    resolve_batch_path,
    validate_allowed_batch_ids,
)

SERIES_NORMALIZATION_VERSION = "series_standard_v001"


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


def normalization_hash(payload: dict[str, Any]) -> str:
    """Hash SHA-256 canonique du normalizer (clé ``hash`` exclue)."""

    body = {key: value for key, value in payload.items() if key != "hash"}
    return hashlib.sha256(_canonical_json(body).encode("utf-8")).hexdigest()


def dataset_fingerprint(data_dir: str | Path, batch_ids: Sequence[int]) -> str:
    """Empreinte déterministe (identifiants, chemins relatifs, tailles)."""

    root = Path(data_dir)
    entries: list[dict[str, Any]] = []
    for batch_id in sorted(int(value) for value in batch_ids):
        path = resolve_batch_path(root, batch_id)
        relative = str(path.relative_to(root))
        entries.append(
            {
                "batch_id": batch_id,
                "path": relative,
                "size_bytes": int(path.stat().st_size),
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


def fit_series_normalization(
    data_dir: str | Path,
    batch_ids: Sequence[int],
    *,
    ddof: int = 0,
    epsilon: float = 1e-8,
    max_rows_per_batch: int | None = None,
    validate_train_only: bool = True,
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
    if ddof < 0:
        raise NormalizationError("ddof doit être >= 0.")
    if not (epsilon > 0.0):
        raise NormalizationError("epsilon doit être > 0.")
    if max_rows_per_batch is not None and int(max_rows_per_batch) <= 0:
        raise NormalizationError("max_rows_per_batch doit être > 0 ou None.")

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
        if max_rows_per_batch is not None:
            limit = min(int(max_rows_per_batch), raw.length)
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
    payload["hash"] = normalization_hash(payload)
    return payload


def save_series_normalization(payload: dict[str, Any], path: str | Path) -> Path:
    """Écrit le normalizer en JSON avec hash recalculé et vérifié."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    stored = dict(payload)
    expected = normalization_hash(stored)
    if "hash" in stored and stored["hash"] != expected:
        raise NormalizationError("Hash du normalizer incohérent avant sauvegarde.")
    stored["hash"] = expected
    destination.write_text(
        json.dumps(stored, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return destination


def load_series_normalization(path: str | Path) -> dict[str, Any]:
    """Charge un normalizer JSON et vérifie schéma, valeurs et hash SHA-256."""

    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Normalizer introuvable : {source}")
    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise NormalizationError(f"Normalizer JSON invalide : {source}") from exc
    if not isinstance(payload, dict):
        raise NormalizationError(f"Normalizer attendu sous forme de mapping : {source}")
    for section in ("metadata", "inputs", "targets"):
        if section not in payload or not isinstance(payload[section], dict):
            raise NormalizationError(f"Section de normalisation manquante : {section}")
    if not isinstance(payload["inputs"], dict) or not isinstance(payload["targets"], dict):
        raise NormalizationError("Sections inputs/targets invalides.")
    for channel in INPUT_LABELS:
        stats = payload["inputs"].get(channel)
        if not isinstance(stats, dict) or "mean" not in stats:
            raise NormalizationError(f"Statistiques d'entrée manquantes : {channel}")
        std = stats.get("std", stats.get("scale"))
        if std is None:
            raise NormalizationError(f"Écart-type d'entrée manquant : {channel}")
        if not (isinstance(stats["mean"], (int, float)) and isinstance(std, (int, float))):
            raise NormalizationError(f"Statistiques d'entrée non numériques : {channel}")
        if not (float(std) > 0.0):
            raise NormalizationError(f"Écart-type d'entrée nul ou négatif : {channel}")
    for target in TARGET_LABELS:
        stats = payload["targets"].get(target)
        if not isinstance(stats, dict) or "mean" not in stats:
            raise NormalizationError(f"Statistiques de cible manquantes : {target}")
        std = stats.get("std", stats.get("scale"))
        if std is None:
            raise NormalizationError(f"Écart-type de cible manquant : {target}")
        if not (isinstance(stats["mean"], (int, float)) and isinstance(std, (int, float))):
            raise NormalizationError(f"Statistiques de cible non numériques : {target}")
        if not (float(std) > 0.0):
            raise NormalizationError(f"Écart-type de cible nul ou négatif : {target}")
    stored_hash = payload.get("hash")
    if not isinstance(stored_hash, str) or not stored_hash:
        raise NormalizationError(f"Hash manquant dans le normalizer : {source}")
    if stored_hash != normalization_hash(payload):
        raise NormalizationError(f"Hash du normalizer invalide (fichier altéré ?) : {source}")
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
) -> tuple[dict[str, Any], str]:
    """Recharge un normalizer existant ou l'ajuste sur le train puis le sauvegarde.

    Returns:
        ``(payload, source)`` où ``source`` vaut ``"loaded:<path>"`` ou
        ``"fitted_train_only"``.
    """

    ids = validate_allowed_batch_ids(train_batch_ids)
    destination = Path(path) if path is not None else None
    if destination is not None and destination.is_file() and not refit:
        payload = load_series_normalization(destination)
        if payload["metadata"].get("batch_ids") != ids:
            raise NormalizationError(
                "Le normalizer existant n'a pas été ajusté sur le split train attendu "
                f"({destination})."
            )
        return payload, f"loaded:{destination}"
    payload = fit_series_normalization(
        data_dir,
        ids,
        ddof=ddof,
        epsilon=epsilon,
        max_rows_per_batch=max_rows_per_batch,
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
    "save_series_normalization",
]

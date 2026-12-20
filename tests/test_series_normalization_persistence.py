"""Tests indépendants de persistance du normalizer temporel M2.

Ces tests vérifient la sauvegarde/rechargement réel sur disque, sans dépendre
du pipeline d'entraînement ni de MLflow :

- écriture JSON stricte et atomique ;
- rechargement dans un processus Python neuf ;
- contrôle du hash SHA-256, du schéma, des valeurs non finies et des
  métadonnées de provenance ;
- détection d'un changement de contenu des batchs de fit.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from m2_helpers import make_batch, write_batches

from coenergy.data.normalization import NormalizationError
from coenergy.data.series_normalization import (
    dataset_fingerprint,
    fit_series_normalization,
    load_or_fit_series_normalization,
    load_series_normalization,
    normalization_hash,
    save_series_normalization,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _make_root(tmp_path: Path) -> Path:
    root = tmp_path / "data"
    write_batches(
        root,
        {
            1: make_batch(5, seed=11),
            2: make_batch(4, seed=12),
            29: make_batch(3, seed=29),
        },
    )
    return root


def test_save_writes_strict_json_and_reloads_in_fresh_process(tmp_path: Path) -> None:
    root = _make_root(tmp_path)
    payload = fit_series_normalization(root, [1, 2], max_rows_per_batch=3)
    destination = tmp_path / "nested" / "series_normalization.json"

    saved = save_series_normalization(payload, destination)
    assert saved == destination
    assert destination.is_file()
    assert not list(destination.parent.glob("*.tmp"))
    assert not list(destination.parent.glob(".*.tmp"))

    raw = destination.read_text(encoding="utf-8")
    assert "NaN" not in raw
    assert "Infinity" not in raw
    decoded = json.loads(raw)
    assert decoded["hash"] == normalization_hash(decoded)

    # Rechargement dans un interpréteur neuf : ne partage aucun état mémoire.
    script = (
        "import json, sys\n"
        "from coenergy.data.series_normalization import (\n"
        "    load_series_normalization, normalization_hash,\n"
        ")\n"
        "payload = load_series_normalization(sys.argv[1])\n"
        "assert payload['hash'] == normalization_hash(payload)\n"
        "print(json.dumps({\n"
        "    'hash': payload['hash'],\n"
        "    'inputs': payload['inputs'],\n"
        "    'targets': payload['targets'],\n"
        "    'metadata': payload['metadata'],\n"
        "}, sort_keys=True))\n"
    )
    env = dict(os.environ)
    src = str(PROJECT_ROOT / "src")
    env["PYTHONPATH"] = src + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    completed = subprocess.run(
        [sys.executable, "-c", script, str(destination)],
        cwd=PROJECT_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    reloaded = json.loads(completed.stdout)
    assert reloaded["hash"] == payload["hash"]
    assert reloaded["inputs"] == payload["inputs"]
    assert reloaded["targets"] == payload["targets"]
    assert reloaded["metadata"] == payload["metadata"]


def test_save_rejects_invalid_payload_without_overwriting_existing_file(
    tmp_path: Path,
) -> None:
    root = _make_root(tmp_path)
    payload = fit_series_normalization(root, [1])
    destination = tmp_path / "series_normalization.json"
    save_series_normalization(payload, destination)
    original = destination.read_bytes()

    invalid = json.loads(json.dumps(payload))
    invalid["inputs"]["T_int"]["mean"] = float("nan")
    with pytest.raises(NormalizationError):
        save_series_normalization(invalid, destination)
    assert destination.read_bytes() == original
    assert not list(tmp_path.glob("*.tmp"))

    incomplete = json.loads(json.dumps(payload))
    del incomplete["metadata"]["dataset_fingerprint"]
    with pytest.raises(NormalizationError, match="dataset_fingerprint"):
        save_series_normalization(incomplete, destination)
    assert destination.read_bytes() == original


def test_load_rejects_malformed_json_and_invalid_schema(tmp_path: Path) -> None:
    root = _make_root(tmp_path)
    payload = fit_series_normalization(root, [1])
    path = tmp_path / "norm.json"
    save_series_normalization(payload, path)

    path.write_text("{ceci n'est pas du JSON", encoding="utf-8")
    with pytest.raises(NormalizationError, match="JSON invalide"):
        load_series_normalization(path)

    missing = json.loads(json.dumps(payload))
    del missing["targets"]["tau_inf"]
    path.write_text(json.dumps(missing), encoding="utf-8")
    with pytest.raises(NormalizationError, match="manquantes"):
        load_series_normalization(path)

    non_finite = json.loads(json.dumps(payload))
    non_finite["inputs"]["T_int"]["std"] = float("nan")
    path.write_text(json.dumps(non_finite), encoding="utf-8")
    with pytest.raises(NormalizationError, match="non finies"):
        load_series_normalization(path)

    zero_std = json.loads(json.dumps(payload))
    zero_std["targets"]["HLC"]["std"] = 0.0
    path.write_text(json.dumps(zero_std), encoding="utf-8")
    with pytest.raises(NormalizationError, match="nul ou négatif"):
        load_series_normalization(path)


def test_load_rejects_tampered_value_and_tampered_non_train_metadata(
    tmp_path: Path,
) -> None:
    root = _make_root(tmp_path)
    payload = fit_series_normalization(root, [1])
    path = tmp_path / "norm.json"
    save_series_normalization(payload, path)

    tampered = json.loads(path.read_text(encoding="utf-8"))
    tampered["targets"]["HLC"]["mean"] += 1.0
    path.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(NormalizationError, match="Hash"):
        load_series_normalization(path)

    non_train = json.loads(json.dumps(payload))
    non_train["metadata"]["batch_ids"] = [1, 29]
    non_train["hash"] = normalization_hash(non_train)
    path.write_text(json.dumps(non_train), encoding="utf-8")
    with pytest.raises(NormalizationError, match="hors train"):
        load_series_normalization(path)


def test_stored_hash_is_verified_on_reload(tmp_path: Path) -> None:
    root = _make_root(tmp_path)
    payload = fit_series_normalization(root, [1, 2])
    path = tmp_path / "norm.json"
    save_series_normalization(payload, path)
    loaded = load_series_normalization(path)
    assert loaded["hash"] == payload["hash"]
    assert loaded == payload


def test_dataset_fingerprint_is_invariant_to_storage_layout(tmp_path: Path) -> None:
    flat = _make_root(tmp_path)
    layout = tmp_path / "kaggle_layout"
    (layout / "train").mkdir(parents=True)
    (layout / "validation").mkdir(parents=True)
    for batch_id in (1, 2):
        os.link(flat / f"batch_{batch_id}.pt", layout / "train" / f"batch_{batch_id}.pt")
    os.link(flat / "batch_29.pt", layout / "validation" / "batch_29.pt")

    assert dataset_fingerprint(flat, [1, 2]) == dataset_fingerprint(layout, [1, 2])
    assert dataset_fingerprint(flat, [1, 2, 29]) == dataset_fingerprint(layout, [1, 2, 29])

    flat_payload = fit_series_normalization(flat, [1, 2], max_rows_per_batch=3)
    layout_payload = fit_series_normalization(layout, [1, 2], max_rows_per_batch=3)
    assert flat_payload["metadata"]["source_layout"] == "flat"
    assert layout_payload["metadata"]["source_layout"] == "train_validation"
    assert flat_payload["hash"] == layout_payload["hash"]
    assert flat_payload["inputs"] == layout_payload["inputs"]
    assert flat_payload["targets"] == layout_payload["targets"]


def test_load_or_fit_detects_dataset_content_change(tmp_path: Path) -> None:
    root = _make_root(tmp_path)
    path = tmp_path / "canonical" / "series_normalization.json"
    first, source = load_or_fit_series_normalization(root, [1, 2], path=path)
    assert source.startswith("fitted_train_only")
    fingerprint_before = first["metadata"]["dataset_fingerprint"]
    assert fingerprint_before == dataset_fingerprint(root, [1, 2])

    # Même identifiant de batch, même nombre de lignes, contenu différent.
    write_batches(root, {1: make_batch(5, seed=999)})
    assert dataset_fingerprint(root, [1, 2]) != fingerprint_before
    with pytest.raises(NormalizationError, match="empreinte"):
        load_or_fit_series_normalization(root, [1, 2], path=path)


def test_load_or_fit_rejects_explicit_provenance_mismatches(tmp_path: Path) -> None:
    root = _make_root(tmp_path)
    path = tmp_path / "canonical" / "series_normalization.json"
    load_or_fit_series_normalization(root, [1, 2], path=path, max_rows_per_batch=2)

    with pytest.raises(NormalizationError, match="ddof"):
        load_or_fit_series_normalization(root, [1, 2], path=path, ddof=1, max_rows_per_batch=2)
    with pytest.raises(NormalizationError, match="epsilon"):
        load_or_fit_series_normalization(
            root, [1, 2], path=path, epsilon=1e-6, max_rows_per_batch=2
        )
    with pytest.raises(NormalizationError, match="max_rows_per_batch"):
        load_or_fit_series_normalization(root, [1, 2], path=path, max_rows_per_batch=3)

    payload = load_series_normalization(path)
    assert payload["hash"] == normalization_hash(payload)

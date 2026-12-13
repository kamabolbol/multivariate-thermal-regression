"""Tests de l'inspecteur d'integrite des partitions Parquet."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from coenergy.config import load_project_config
from coenergy.data.dataset import sha256_file, write_partition
from coenergy.data.schema import TARGET_LABELS
from coenergy.features.pipeline import DATASET_COLUMNS, simulation_ids
from coenergy.features.schema import FEATURE_NAMES
from coenergy.quality.inspectors.dataset import DatasetIntegrityInspector
from coenergy.quality.types import Status

ROWS = 5


def _frame(batch_id: int = 1, rows: int = ROWS) -> pd.DataFrame:
    rng = np.random.default_rng(11)
    data = {
        "simulation_id": simulation_ids(batch_id, rows),
        "batch_id": np.full(rows, batch_id, dtype=np.int32),
        "split": np.array(["train"] * rows, dtype=object),
    }
    for index, name in enumerate(FEATURE_NAMES):
        data[name] = rng.normal(index, 1.0 + index / 10.0, size=rows).astype(np.float32)
    for label in TARGET_LABELS:
        data[label] = rng.uniform(1.0, 100.0, size=rows).astype(np.float32)
    return pd.DataFrame(data)[list(DATASET_COLUMNS)]


def _write_dataset(root, frame: pd.DataFrame, *, manifest: bool = True) -> None:
    config = load_project_config()
    record = write_partition(
        frame,
        root,
        int(frame["batch_id"].iloc[0]),
        layer="raw",
        dataset_version=config.data.dataset_version,
        feature_version=config.features.feature_version,
    )
    if manifest:
        payload = {
            "n_rows": int(record["rows"]),
            "n_partitions": 1,
            "aggregate_sha256": "test-aggregate",
            "partitions": [record],
        }
        (root / "manifest.json").write_text(json.dumps(payload), encoding="utf-8")


def _inspect(root, **kwargs):
    return DatasetIntegrityInspector().inspect(
        root,
        kwargs.pop("batch_ids", [1]),
        layers=("raw",),
        expected_rows=ROWS,
        compare_layers=False,
        **kwargs,
    )


def _result(report, rule_id):
    return next(result for result in report.results if result.spec.rule_id == rule_id)


def test_valid_partition_passes(tmp_path) -> None:
    _write_dataset(tmp_path, _frame())
    report = _inspect(tmp_path)
    assert _result(report, "DS-001").status == Status.PASS
    assert _result(report, "DS-002").status == Status.PASS
    assert _result(report, "DS-004").status == Status.PASS
    assert _result(report, "DS-010").status == Status.PASS


def test_missing_partition_fails(tmp_path) -> None:
    report = _inspect(tmp_path)
    assert _result(report, "DS-001").status == Status.FAIL


def test_duplicate_identifiers_fail(tmp_path) -> None:
    frame = _frame()
    frame.loc[1, "simulation_id"] = frame.loc[0, "simulation_id"]
    _write_dataset(tmp_path, frame)
    report = _inspect(tmp_path)
    assert _result(report, "DS-004").status == Status.FAIL


def test_wrong_column_order_fails(tmp_path) -> None:
    frame = _frame()
    columns = list(frame.columns)
    columns[3], columns[4] = columns[4], columns[3]
    _write_dataset(tmp_path, frame[columns])
    report = _inspect(tmp_path)
    assert _result(report, "DS-002").status == Status.FAIL


def test_non_positive_target_fails(tmp_path) -> None:
    frame = _frame()
    frame.loc[0, TARGET_LABELS[0]] = -1.0
    _write_dataset(tmp_path, frame)
    report = _inspect(tmp_path)
    assert _result(report, "DS-007").status == Status.FAIL


def test_wrong_split_fails(tmp_path) -> None:
    frame = _frame()
    frame["split"] = "validation"
    _write_dataset(tmp_path, frame)
    report = _inspect(tmp_path)
    assert _result(report, "DS-008").status == Status.FAIL


def test_missing_manifest_fails(tmp_path) -> None:
    _write_dataset(tmp_path, _frame(), manifest=False)
    report = _inspect(tmp_path)
    assert _result(report, "DS-010").status == Status.FAIL


def test_manifest_hash_is_checked_when_requested(tmp_path) -> None:
    _write_dataset(tmp_path, _frame(), manifest=False)
    config = load_project_config()
    frame = _frame()
    record = write_partition(
        frame,
        tmp_path,
        1,
        layer="raw",
        dataset_version=config.data.dataset_version,
        feature_version=config.features.feature_version,
    )
    record["sha256"] = "0" * 64
    payload = {
        "n_rows": int(record["rows"]),
        "n_partitions": 1,
        "aggregate_sha256": "test-aggregate",
        "partitions": [record],
    }
    (tmp_path / "manifest.json").write_text(json.dumps(payload), encoding="utf-8")
    report = _inspect(tmp_path, verify_hashes=True)
    assert _result(report, "DS-010").status == Status.FAIL
    assert sha256_file(tmp_path / "raw" / "part-batch_01.parquet") != record["sha256"]


def test_test_batch_never_inspected(tmp_path) -> None:
    report = DatasetIntegrityInspector().inspect(
        tmp_path, [35], layers=("raw",), expected_rows=ROWS, compare_layers=False
    )
    assert _result(report, "DS-008").status == Status.FAIL

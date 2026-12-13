"""Tests de l'inspecteur de features sur partitions synthetiques."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from coenergy.data.schema import TARGET_LABELS
from coenergy.features.pipeline import DATASET_COLUMNS, simulation_ids
from coenergy.features.schema import FEATURE_NAMES
from coenergy.quality.inspectors.features import FeatureQualityInspector
from coenergy.quality.types import Status


def _frame(rows: int = 200, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    data = {
        "simulation_id": simulation_ids(1, rows),
        "batch_id": np.full(rows, 1, dtype=np.int32),
        "split": np.array(["train"] * rows, dtype=object),
    }
    for index, name in enumerate(FEATURE_NAMES):
        data[name] = rng.normal(loc=index, scale=1.0 + index / 10.0, size=rows).astype(np.float32)
    for label in TARGET_LABELS:
        data[label] = rng.uniform(1.0, 100.0, size=rows).astype(np.float32)
    frame = pd.DataFrame(data)
    return frame[list(DATASET_COLUMNS)]


def _write(root, frame: pd.DataFrame) -> None:
    path = root / "raw" / "part-batch_01.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pandas(frame, preserve_index=False), path)


def _result(report, rule_id):
    return next(result for result in report.results if result.spec.rule_id == rule_id)


def test_contract_and_materialized_columns_pass(tmp_path) -> None:
    _write(tmp_path, _frame())
    report = FeatureQualityInspector().inspect([1], root=tmp_path, sample_size=None)
    assert _result(report, "FQ-001").status == Status.PASS
    assert _result(report, "FQ-005").status == Status.PASS
    assert _result(report, "FQ-006").status == Status.PASS
    assert _result(report, "FQ-007").status == Status.PASS


def test_extra_column_fails_materialized_contract(tmp_path) -> None:
    frame = _frame()
    frame["unexpected"] = 1.0
    _write(tmp_path, frame)
    report = FeatureQualityInspector().inspect([1], root=tmp_path, sample_size=None)
    assert _result(report, "FQ-005").status == Status.FAIL


def test_column_order_change_fails(tmp_path) -> None:
    frame = _frame()
    columns = list(frame.columns)
    columns[3], columns[4] = columns[4], columns[3]
    _write(tmp_path, frame[columns])
    report = FeatureQualityInspector().inspect([1], root=tmp_path, sample_size=None)
    assert _result(report, "FQ-005").status == Status.FAIL


def test_nan_feature_fails(tmp_path) -> None:
    frame = _frame()
    frame.loc[0, FEATURE_NAMES[0]] = float("nan")
    _write(tmp_path, frame)
    report = FeatureQualityInspector().inspect([1], root=tmp_path, sample_size=None)
    assert _result(report, "FQ-006").status == Status.FAIL


def test_constant_feature_fails(tmp_path) -> None:
    frame = _frame()
    frame[FEATURE_NAMES[0]] = 1.0
    _write(tmp_path, frame)
    report = FeatureQualityInspector().inspect([1], root=tmp_path, sample_size=None)
    assert _result(report, "FQ-007").status == Status.FAIL


def test_test_batch_is_rejected(tmp_path) -> None:
    _write(tmp_path, _frame())
    inspector = FeatureQualityInspector()
    report = inspector.inspect([35], root=tmp_path, sample_size=None)
    assert _result(report, "FQ-011").status == Status.FAIL


def test_missing_partition_is_skipped_not_hidden(tmp_path) -> None:
    report = FeatureQualityInspector().inspect([1], root=tmp_path, sample_size=None)
    assert _result(report, "FQ-005").status == Status.FAIL
    assert report.decision.value in {"FAIL", "WARNING"}

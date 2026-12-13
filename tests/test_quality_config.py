"""Tests de la configuration CQAF."""

from __future__ import annotations

import pytest

from coenergy.quality.config import QualityConfig, QualityConfigError


def test_default_config_loads_thresholds_and_rationales() -> None:
    config = QualityConfig.load()
    assert config.version
    assert config.report_root.is_absolute()
    assert config.threshold("high_correlation_min") == pytest.approx(0.95)
    assert config.rationales["high_correlation_min"]
    assert config.source.is_file()


def test_stage_policies_cover_expected_stages() -> None:
    config = QualityConfig.load()
    for stage in (
        "data_ingestion",
        "feature_materialization",
        "dataset_materialization",
        "training",
        "evaluation",
        "release",
        "monitoring",
    ):
        policy = config.stage_policy(stage)
        assert policy.domains
    assert config.stage_policy("release").allow_warnings is True


def test_unknown_threshold_raises() -> None:
    with pytest.raises(QualityConfigError):
        QualityConfig.load().threshold("does_not_exist")


def test_unknown_stage_raises() -> None:
    with pytest.raises(QualityConfigError):
        QualityConfig.load().stage_policy("does_not_exist")


def test_registry_copy_applies_severity_override(tmp_path) -> None:
    source = QualityConfig.load().source
    text = source.read_text(encoding="utf-8")
    text = text.replace("rules: {}", "rules:\n  FQ-009:\n    severity: LOW\n    mandatory: false")
    destination = tmp_path / "quality.yaml"
    destination.write_text(text, encoding="utf-8")
    config = QualityConfig.load(destination)
    assert config.registry().get("FQ-009").severity.value == "LOW"
    assert config.registry().get("FQ-009").mandatory is False


def test_missing_section_is_rejected(tmp_path) -> None:
    destination = tmp_path / "broken.yaml"
    destination.write_text("thresholds: {}\n", encoding="utf-8")
    with pytest.raises(QualityConfigError):
        QualityConfig.load(destination)

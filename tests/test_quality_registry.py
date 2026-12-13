"""Tests du registre et du catalogue de regles CQAF."""

from __future__ import annotations

import pytest

from coenergy.quality.registry import RuleRegistry, default_registry
from coenergy.quality.types import Domain, RuleSpec, Severity


def test_registry_is_complete_and_unique() -> None:
    registry = default_registry()
    ids = [spec.rule_id for spec in registry]
    assert len(ids) == len(set(ids)) == 92
    assert all(spec.stages for spec in registry)
    assert all(spec.description for spec in registry)
    assert all(spec.expected for spec in registry)


def test_every_domain_has_rules() -> None:
    registry = default_registry()
    for domain in Domain:
        assert registry.by_domain(domain), f"aucune regle pour {domain}"


def test_duplicate_registration_is_refused() -> None:
    registry = RuleRegistry()
    spec = RuleSpec("X-1", Domain.DATA, "x", "x", Severity.LOW)
    registry.register(spec)
    with pytest.raises(ValueError):
        registry.register(spec)


def test_unknown_override_is_refused() -> None:
    registry = default_registry().copy()
    with pytest.raises(KeyError):
        registry.apply_overrides({"UNKNOWN": {"severity": "LOW"}})


def test_override_changes_severity_without_mutating_default() -> None:
    base = default_registry()
    before = base.get("FQ-009").severity
    registry = base.copy()
    registry.apply_overrides({"FQ-009": {"severity": "LOW", "mandatory": False}})
    assert registry.get("FQ-009").severity == Severity.LOW
    assert base.get("FQ-009").severity == before


def test_stage_selection_only_returns_declared_rules() -> None:
    registry = default_registry()
    for spec in registry.for_stage("training"):
        assert "training" in spec.stages


def test_registry_dictionary_exposes_rationale_fields() -> None:
    payload = default_registry().to_dict()
    assert payload["count"] == 92
    assert len(payload["rules"]) == 92
    assert {"rule_id", "domain", "severity", "mandatory", "stages", "rationale"} <= set(
        payload["rules"][0]
    )

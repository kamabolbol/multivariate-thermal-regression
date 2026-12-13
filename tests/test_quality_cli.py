"""Tests de l'interface CLI CQAF."""

from __future__ import annotations

import json

from coenergy.quality.cli import main, parse_batches


def test_parse_batches_ranges_and_lists() -> None:
    assert parse_batches("1-3,5") == [1, 2, 3, 5]
    assert parse_batches("3,1,2,1") == [1, 2, 3]
    assert parse_batches("") == []


def test_rules_command_lists_all_rules(capsys) -> None:
    assert main(["rules"]) == 0
    output = capsys.readouterr().out
    assert "DQ-001" in output
    assert "92 regles" in output


def test_rules_json_is_valid(capsys) -> None:
    assert main(["rules", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["count"] == 92


def test_gate_without_reports_returns_usage_error(tmp_path, capsys) -> None:
    code = main(["--root", str(tmp_path), "gate", "--stage", "data_ingestion"])
    assert code == 2
    assert "Aucun rapport" in capsys.readouterr().err


def test_list_on_empty_store(capsys, tmp_path) -> None:
    assert main(["--root", str(tmp_path), "list"]) == 0
    assert capsys.readouterr().out == ""

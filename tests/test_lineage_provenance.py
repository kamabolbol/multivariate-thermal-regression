"""Tests de résolution de provenance : Git runtime ou manifeste de snapshot."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from coenergy import lineage as lineage_module
from coenergy import tracking as tracking_module
from coenergy.lineage import LineageError, resolve_provenance, resolve_run_name

COMMIT = "e4ceda7cf641354eaa72b556666470719a0e36f4"
PARENT = "ab14dcc51427ed6374972b1a311636c158f40479"
BRANCH = "experiment/m2-cnn1d-kaggle"
EXPECTED_RUN_NAME = "M2_CNN1D_100E_e4ceda7_seed42"


def _manifest_payload(
    *,
    omit: set[str] | None = None,
    **overrides,
) -> dict:
    data = {
        "schema_version": "coenergy_snapshot_provenance_v1",
        "snapshot_id": "boulbebabouchelliga/coenergy-code-e4ceda7",
        "source_commit": COMMIT,
        "source_parent_commit": PARENT,
        "source_tree_sha": "e" * 40,
        "source_branch": BRANCH,
        "source_commit_subject": "test fixture",
        "built_at_utc": "2026-12-16T03:01:39+00:00",
        "build_method": f"git archive {COMMIT}",
        "git_history_included": False,
        "parent_verification": "declared from source repository",
        "expected_python_version": "==3.12.*",
        "python_version_file": "3.12",
        "tracked_files_count": 1,
        "included_files_count": 1,
        "included_total_bytes": 5,
        "snapshot_content_sha256": "a" * 64,
        "manifest_self_excluded": True,
        "dataset_metadata_self_excluded": True,
        "included_files": [
            {
                "path": "coenergy/pyproject.toml",
                "size_bytes": 5,
                "sha256": "b" * 64,
            }
        ],
    }
    for key in omit or set():
        data.pop(key, None)
    data.update(overrides)
    return data


def _write_manifest(
    directory: Path,
    *,
    payload: dict | None = None,
    raw: str | None = None,
) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / lineage_module.MANIFEST_FILENAME
    path.write_text(
        raw if raw is not None else json.dumps(payload or _manifest_payload()),
        encoding="utf-8",
    )
    return path


def _git(repo: Path, *args: str) -> str:
    completed = subprocess.run(
        ["git", *args],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip()


def _init_git_repo(repo: Path) -> tuple[str, str]:
    repo.mkdir(parents=True, exist_ok=True)
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "user.name", "Test User")
    (repo / "file.txt").write_text("one\n", encoding="utf-8")
    _git(repo, "add", "file.txt")
    _git(repo, "commit", "-q", "-m", "first")
    first = _git(repo, "rev-parse", "HEAD")
    (repo / "file.txt").write_text("two\n", encoding="utf-8")
    _git(repo, "commit", "-q", "-am", "second")
    second = _git(repo, "rev-parse", "HEAD")
    return first, second


def test_git_repository_keeps_historical_behavior(tmp_path):
    repo = tmp_path / "repo"
    first, second = _init_git_repo(repo)

    snapshot = lineage_module.git_snapshot(project_root=repo)
    assert snapshot["commit"] == second
    assert snapshot["parent_commit"] == first
    assert snapshot["branch"] == _git(repo, "rev-parse", "--abbrev-ref", "HEAD")
    assert snapshot["dirty"] is False
    assert snapshot["source_tree_clean"] is True
    assert snapshot["provenance_source"] == "git"
    assert snapshot["git_available"] is True
    assert snapshot["git_history_included"] is True
    assert snapshot["parent_verification"] == "verified_by_git"
    assert "diff_sha256" in snapshot

    (repo / "file.txt").write_text("dirty\n", encoding="utf-8")
    dirty = resolve_provenance(project_root=repo)
    assert dirty["dirty"] is True
    assert dirty["source_tree_clean"] is False
    assert dirty["provenance_source"] == "git"


def test_manifest_without_git_resolves_e4ceda7_provenance(tmp_path):
    root = tmp_path / "coenergy"
    root.mkdir()
    _write_manifest(root)

    snapshot = resolve_provenance(project_root=root)
    assert snapshot["commit"] == COMMIT
    assert snapshot["parent_commit"] == PARENT
    assert snapshot["branch"] == BRANCH
    assert snapshot["provenance_source"] == "snapshot_manifest"
    assert snapshot["git_available"] is False
    assert snapshot["git_history_included"] is False
    assert snapshot["parent_verification"] == "declared_in_manifest"
    assert snapshot["source_tree_clean"] is True
    assert snapshot["dirty"] is None
    assert snapshot["n_dirty_files"] is None

    with_diff = lineage_module.git_snapshot(project_root=root)
    assert with_diff["diff_sha256"] is None
    assert with_diff["diff_chars"] == 0
    assert with_diff["diff_lines"] == 0


def test_manifest_at_parent_dataset_root_is_found(tmp_path):
    root = tmp_path / "coenergy"
    root.mkdir()
    _write_manifest(tmp_path)

    snapshot = resolve_provenance(project_root=root)
    assert snapshot["commit"] == COMMIT
    assert snapshot["provenance_source"] == "snapshot_manifest"


def test_missing_manifest_without_git_is_blocking(tmp_path):
    root = tmp_path / "isolated" / "coenergy"
    root.mkdir(parents=True)
    with pytest.raises(LineageError, match="introuvable"):
        resolve_provenance(project_root=root)


def test_malformed_manifest_json_is_blocking(tmp_path):
    root = tmp_path / "coenergy"
    root.mkdir()
    _write_manifest(root, raw="{not valid json")
    with pytest.raises(LineageError, match="malformé"):
        resolve_provenance(project_root=root)


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [
        ("source_commit", "abc123", "source_commit"),
        ("source_commit", "z" * 40, "source_commit"),
        ("source_parent_commit", "123456", "source_parent_commit"),
        ("source_parent_commit", "g" * 40, "source_parent_commit"),
        ("source_branch", "", "source_branch"),
        ("source_branch", "   ", "source_branch"),
        ("source_branch", None, "source_branch"),
    ],
)
def test_invalid_manifest_fields_are_blocking(tmp_path, field, value, match):
    root = tmp_path / "coenergy"
    root.mkdir()
    _write_manifest(root, payload=_manifest_payload(**{field: value}))
    with pytest.raises(LineageError, match=match):
        resolve_provenance(project_root=root)


def test_manifest_declaring_git_history_included_is_refused(tmp_path):
    root = tmp_path / "coenergy"
    root.mkdir()
    _write_manifest(root, payload=_manifest_payload(git_history_included=True))
    with pytest.raises(LineageError, match="git_history_included"):
        resolve_provenance(project_root=root)


@pytest.mark.parametrize(
    ("omit", "match"),
    [
        ({"schema_version"}, "schema_version"),
        ({"source_commit"}, "source_commit"),
        ({"source_parent_commit"}, "source_parent_commit"),
        ({"git_history_included"}, "git_history_included"),
        ({"included_files_count"}, "included_files_count"),
    ],
)
def test_missing_or_inconsistent_manifest_fields_are_blocking(tmp_path, omit, match):
    root = tmp_path / "coenergy"
    root.mkdir()
    payload = _manifest_payload(omit=omit)
    if omit == {"included_files_count"}:
        payload["included_files_count"] = 2
    _write_manifest(root, payload=payload)
    with pytest.raises(LineageError, match=match):
        resolve_provenance(project_root=root)


def test_resolve_run_name_uses_seven_char_manifest_commit(tmp_path):
    root = tmp_path / "coenergy"
    root.mkdir()
    _write_manifest(root)

    assert (
        resolve_run_name(
            "M2_CNN1D_100E_{git_commit_short}_seed42",
            project_root=root,
        )
        == EXPECTED_RUN_NAME
    )
    assert (
        resolve_run_name(
            "M2_CNN1D_100E_{git_commit_short}_seed42",
            commit=COMMIT,
        )
        == EXPECTED_RUN_NAME
    )


def test_no_silent_fallback_to_unversioned(tmp_path):
    root = tmp_path / "isolated" / "coenergy"
    root.mkdir(parents=True)
    with pytest.raises(LineageError):
        resolve_run_name("M2_CNN1D_100E_{git_commit_short}_seed42", project_root=root)
    with pytest.raises(LineageError, match="commit"):
        resolve_run_name("M2_CNN1D_100E_{git_commit_short}_seed42", commit="unversioned")
    with pytest.raises(LineageError, match="commit"):
        resolve_run_name("M2_CNN1D_100E_{git_commit_short}_seed42", commit="e4ceda7")


def test_env_tags_expose_explicit_snapshot_provenance(tmp_path, monkeypatch):
    root = tmp_path / "coenergy"
    root.mkdir()
    _write_manifest(root)
    monkeypatch.setattr(lineage_module, "PROJECT_ROOT", root)

    tags = tracking_module.get_env_tags()
    assert tags["git_commit"] == COMMIT
    assert tags["git_parent_commit"] == PARENT
    assert tags["git_branch"] == BRANCH
    assert tags["git_dirty"] == "unknown"
    assert tags["provenance_source"] == "snapshot_manifest"
    assert tags["git_available"] == "False"
    assert tags["git_history_included"] == "False"
    assert tags["parent_verification"] == "declared_in_manifest"
    assert tags["source_tree_clean"] == "True"
    assert tags["python_version"]
    assert tags["torch_version"]

"""Tests ciblés de reproductibilité M2 : seeds, CLI et métadonnées."""

from __future__ import annotations

import importlib.util
import random
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from coenergy.training.seeding import seed_everything

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _restore_determinism_flags():
    cudnn_deterministic = torch.backends.cudnn.deterministic
    cudnn_benchmark = torch.backends.cudnn.benchmark
    yield
    torch.use_deterministic_algorithms(False)
    torch.backends.cudnn.deterministic = cudnn_deterministic
    torch.backends.cudnn.benchmark = cudnn_benchmark


def test_seed_everything_fixes_python_numpy_torch_and_determinism(monkeypatch):
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)

    def draw_sequence() -> tuple[float, float, float]:
        return (
            random.random(),
            float(np.random.rand()),
            float(torch.rand(1)),
        )

    device = seed_everything(1234, device="cpu", deterministic=True)
    assert device == torch.device("cpu")
    assert torch.are_deterministic_algorithms_enabled()
    assert torch.backends.cudnn.deterministic is True
    assert torch.backends.cudnn.benchmark is False
    assert torch.initial_seed() == 1234
    first = draw_sequence()

    seed_everything(1234, device="cpu", deterministic=True)
    second = draw_sequence()
    assert second == first


def test_seed_everything_honours_deterministic_false(monkeypatch):
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    seed_everything(7, device="cpu", deterministic=False)
    assert not torch.are_deterministic_algorithms_enabled()
    assert torch.backends.cudnn.deterministic is False
    assert torch.backends.cudnn.benchmark is False
    # Les graines restent posées même sans forçage des algorithmes.
    assert random.random() == pytest.approx(random.Random(7).random())


def _load_train_script():
    path = PROJECT_ROOT / "scripts" / "train_cnn1d.py"
    spec = importlib.util.spec_from_file_location("train_cnn1d_under_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_cli_parse_args_preserves_effective_argv(monkeypatch):
    script = _load_train_script()
    explicit = script.parse_args(["--data-dir", "data", "--smoke-test"])
    assert explicit.argv == ["--data-dir", "data", "--smoke-test"]
    assert explicit.smoke_test is True

    monkeypatch.setattr(
        sys,
        "argv",
        ["scripts/train_cnn1d.py", "--data-dir", "Batchs", "--epochs", "1"],
    )
    implicit = script.parse_args(None)
    assert implicit.argv == ["--data-dir", "Batchs", "--epochs", "1"]
    assert implicit.data_dir == Path("Batchs")

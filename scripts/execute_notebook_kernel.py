#!/usr/bin/env python
"""Exécution d'un notebook avec un véritable kernel Jupyter (ipykernel).

Le script utilise ``nbclient``/``nbformat`` installés dans l'environnement UV
du projet. Le kernel ``python3`` est lancé par ``jupyter_client`` depuis
l'environnement courant (``uv run python``) ; le notebook est exécuté de haut
en bas dans un processus kernel séparé. Les sorties et ``execution_count``
sont réécrites de façon atomique et un rapport JSON est produit.

Aucune donnée ``Batchs/`` n'est lue par le script lui-même : seul le code du
notebook décide de ses lectures.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import nbformat
from jupyter_client.kernelspec import KernelSpecManager
from nbclient import NotebookClient

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def run_notebook_kernel(
    notebook_path: Path,
    *,
    output_path: Path,
    report_path: Path | None,
    working_dir: Path,
    kernel_name: str,
    timeout: int,
) -> dict[str, Any]:
    notebook = nbformat.read(notebook_path, as_version=4)
    code_cells = [cell for cell in notebook.cells if cell.cell_type == "code"]
    if not code_cells:
        raise ValueError("Le notebook ne contient aucune cellule code.")
    sha_before = sha256_file(notebook_path)
    started = time.monotonic()
    previous_cwd = Path.cwd()
    previous_mpl = os.environ.get("MPLBACKEND")
    os.environ.setdefault("MPLBACKEND", "Agg")
    try:
        os.chdir(working_dir)
        client = NotebookClient(
            notebook,
            timeout=timeout,
            kernel_name=kernel_name,
            allow_errors=False,
            resources={"metadata": {"path": str(working_dir)}},
        )
        client.execute()
    finally:
        os.chdir(previous_cwd)
        if previous_mpl is None:
            os.environ.pop("MPLBACKEND", None)
        else:
            os.environ["MPLBACKEND"] = previous_mpl

    elapsed = round(time.monotonic() - started, 3)
    cell_reports: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    execution_count = 0
    for index, cell in enumerate(notebook.cells):
        if cell.cell_type != "code":
            continue
        execution_count += 1
        outputs = list(cell.get("outputs", []))
        cell_errors = [out for out in outputs if out.get("output_type") == "error"]
        status = "ERROR" if cell_errors else "OK"
        cell_reports.append(
            {
                "cell_index": index,
                "execution_count": cell.get("execution_count", execution_count),
                "status": status,
                "n_outputs": len(outputs),
                "source_chars": len(cell.get("source", "")),
            }
        )
        if cell_errors:
            error = cell_errors[0]
            errors.append(
                {
                    "cell_index": index,
                    "execution_count": cell.get("execution_count", execution_count),
                    "ename": error.get("ename"),
                    "evalue": error.get("evalue"),
                }
            )

    executed_ok = sum(1 for report in cell_reports if report["status"] == "OK")
    status = "COMPLETED" if not errors and executed_ok == len(code_cells) else "FAILED"
    executed_at = dt.datetime.now(dt.UTC).isoformat(timespec="seconds")
    kernel_spec = KernelSpecManager().get_kernel_spec(kernel_name)
    notebook.metadata["kernelspec"] = {
        "display_name": "Python 3 (ipykernel)",
        "language": "python",
        "name": kernel_name,
    }
    notebook.metadata["language_info"] = {"name": "python", "pygments_lexer": "ipython3"}
    notebook.metadata["coenergy_execution"] = {
        "engine": "nbclient + ipykernel (véritable kernel Jupyter via environnement UV)",
        "kernel_name": kernel_name,
        "python": sys.version.split()[0],
        "executable": ".venv/bin/python",
        "executed_at": executed_at,
        "n_code_cells": len(code_cells),
        "n_executed_ok": executed_ok,
        "n_errors": len(errors),
        "status": status,
    }
    _atomic_write_text(output_path, nbformat.writes(notebook))
    report: dict[str, Any] = {
        "schema_version": "coenergy_notebook_execution_report_v2",
        "status": status,
        "notebook_input": notebook_path.as_posix(),
        "notebook_output": output_path.as_posix(),
        "sha256_before": sha_before,
        "sha256_after": sha256_file(output_path),
        "executed_at": executed_at,
        "elapsed_seconds": elapsed,
        "n_cells": len(notebook.cells),
        "n_code_cells": len(code_cells),
        "n_executed_ok": executed_ok,
        "n_errors": len(errors),
        "errors": errors,
        "cell_reports": cell_reports,
        "mechanism": (
            "Notebook exécuté de haut en bas par nbclient avec un véritable kernel "
            "ipykernel (kernel_name=python3) lancé depuis l'environnement UV .venv."
        ),
        "kernel": {
            "implementation": "ipykernel",
            "kernel_name": kernel_name,
            "python": sys.version.split()[0],
            "executable": ".venv/bin/python",
            "jupyter_spec": {
                "display_name": getattr(kernel_spec, "display_name", None),
                "language": getattr(kernel_spec, "language", None),
                "argv_executable": Path(str(kernel_spec.argv[0])).name if kernel_spec.argv else None,
            },
        },
        "constraints": {
            "real_jupyter_kernel": True,
            "no_test_batches_accessed_by_runner": True,
            "in_place_output": notebook_path.resolve() == output_path.resolve(),
        },
    }
    if report_path is not None:
        _atomic_write_text(
            report_path, json.dumps(report, ensure_ascii=False, indent=1) + "\n"
        )
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--notebook", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument("--working-dir", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--kernel-name", default="python3")
    parser.add_argument("--timeout", type=int, default=600)
    args = parser.parse_args(argv)
    output_path = args.output if args.output is not None else args.notebook
    try:
        report = run_notebook_kernel(
            args.notebook,
            output_path=output_path,
            report_path=args.report,
            working_dir=args.working_dir.resolve(),
            kernel_name=args.kernel_name,
            timeout=args.timeout,
        )
    except Exception as exc:  # noqa: BLE001 - rapport CLI explicite
        print(f"ERREUR : {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print(
        json.dumps(
            {
                key: report[key]
                for key in (
                    "status",
                    "notebook_output",
                    "sha256_before",
                    "sha256_after",
                    "elapsed_seconds",
                    "n_cells",
                    "n_code_cells",
                    "n_executed_ok",
                    "n_errors",
                    "errors",
                )
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0 if report["status"] == "COMPLETED" else 1


if __name__ == "__main__":
    raise SystemExit(main())

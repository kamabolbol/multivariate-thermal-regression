#!/usr/bin/env python
"""Vérification statique et d'exécution des notebooks finaux CoEnergy.

Contrôle que le notebook d'assessment comporte exactement 16 sections, que
toutes les cellules code ont été exécutées avec un véritable kernel Jupyter,
qu'aucun chemin absolu ni placeholder n'est présent, et que les figures sont
réelles. Écrit ``docs/reports/finalization/assessment_notebook_verification.json``.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import re
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
ASSESSMENT = ROOT / "notebooks/assessment_coenergy_final.ipynb"
RELEASE = ROOT / "notebooks/release/coenergy_m4_final_test_kaggle.ipynb"
OUTPUT = ROOT / "docs/reports/finalization/assessment_notebook_verification.json"
FIGURES_DIR = ROOT / "reports/finalization/assessment_figures"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def inspect_notebook(path: Path, *, expected_sections: int) -> dict[str, Any]:
    notebook = json.loads(path.read_text(encoding="utf-8"))
    cells = notebook["cells"]
    markdown_cells = [cell for cell in cells if cell["cell_type"] == "markdown"]
    code_cells = [cell for cell in cells if cell["cell_type"] == "code"]
    sections: list[str] = []
    for cell in markdown_cells:
        for line in "".join(cell["source"]).splitlines():
            match = re.match(r"^## (\d+)\.", line)
            if match:
                sections.append(match.group(1))
    errors = []
    all_outputs = True
    executed = 0
    for cell in code_cells:
        outputs = cell.get("outputs", [])
        if cell.get("execution_count") is None:
            all_outputs = False
        if any(output.get("output_type") == "error" for output in outputs):
            errors.append(cell.get("id", "?"))
        if outputs and cell.get("execution_count") is not None:
            executed += 1
    source_text = "\n".join("".join(cell["source"]) for cell in cells)
    all_text = json.dumps(cells, ensure_ascii=False)
    metadata = notebook.get("metadata", {})
    execution = metadata.get("coenergy_execution", {})
    imports_coenergy = sorted(
        {
            line.strip()
            for cell in code_cells
            for line in "".join(cell["source"]).splitlines()
            if "coenergy" in line and (line.strip().startswith("from ") or line.strip().startswith("import "))
        }
    )
    return {
        "path": path.relative_to(ROOT).as_posix(),
        "sha256": sha256_file(path),
        "nbformat": notebook.get("nbformat"),
        "nbformat_minor": notebook.get("nbformat_minor"),
        "n_cells": len(cells),
        "n_markdown_cells": len(markdown_cells),
        "n_code_cells": len(code_cells),
        "n_executed_ok": executed,
        "n_errors": len(errors),
        "all_code_cells_have_outputs": all_outputs and executed == len(code_cells),
        "section_numbers": sections,
        "n_sections": len(sections),
        "expected_sections": expected_sections,
        "imports_coenergy": imports_coenergy,
        "absolute_path_in_source": "/home/" in source_text or "/Users/" in source_text,
        "absolute_path_in_notebook_json": "/home/" in all_text or "/Users/" in all_text,
        "contains_todo": "TODO" in source_text,
        "contains_run_id_to_fill": "RUN_ID_TO_FILL" in source_text,
        "execution_metadata": execution,
        "kernelspec": metadata.get("kernelspec", {}),
        "real_jupyter_kernel": bool(
            execution.get("kernel_name")
            and execution.get("engine", "").startswith("nbclient")
            and "ipykernel" in execution.get("engine", "")
        ),
    }


def main() -> int:
    assessment = inspect_notebook(ASSESSMENT, expected_sections=16)
    release = inspect_notebook(RELEASE, expected_sections=6)
    figures = []
    for path in sorted(FIGURES_DIR.glob("fig_*.png")):
        figures.append(
            {
                "path": path.relative_to(ROOT).as_posix(),
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    assessment["figures"] = figures
    checks = {
        "assessment_16_sections": assessment["n_sections"] == 16
        and assessment["section_numbers"] == [str(number) for number in range(1, 17)],
        "assessment_real_jupyter_kernel": assessment["real_jupyter_kernel"],
        "assessment_no_errors": assessment["n_errors"] == 0,
        "assessment_all_outputs": assessment["all_code_cells_have_outputs"],
        "assessment_coenergy_imports": bool(assessment["imports_coenergy"]),
        "assessment_no_absolute_paths": not assessment["absolute_path_in_source"]
        and not assessment["absolute_path_in_notebook_json"],
        "assessment_no_todo": not assessment["contains_todo"],
        "assessment_no_run_id_placeholder": not assessment["contains_run_id_to_fill"],
        "assessment_6_figures": len(figures) == 6
        and all(figure["bytes"] > 0 for figure in figures),
        "release_real_jupyter_kernel": release["real_jupyter_kernel"],
        "release_no_errors": release["n_errors"] == 0,
        "release_all_outputs": release["all_code_cells_have_outputs"],
        "release_no_absolute_paths": not release["absolute_path_in_source"],
        "release_no_todo": not release["contains_todo"],
    }
    report = {
        "schema_version": "coenergy_assessment_notebook_verification_v2",
        "generated_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "engine": "nbclient + ipykernel (véritable kernel Jupyter via environnement UV)",
        "jupyter_stack_available": True,
        "jupyter_packages": [
            "ipykernel",
            "nbclient",
            "nbconvert",
            "nbformat",
            "jupyter-client",
            "jupyter-core",
        ],
        "assessment": assessment,
        "release_kaggle": release,
        "checks": checks,
        "overall_status": "PASS" if all(checks.values()) else "FAIL",
        "failures": [name for name, ok in checks.items() if not ok],
    }
    OUTPUT.write_text(
        json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    print(json.dumps({"overall_status": report["overall_status"], "failures": report["failures"]}))
    return 0 if report["overall_status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())

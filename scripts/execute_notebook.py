#!/usr/bin/env python
"""Exécution reproductible d'un notebook Jupyter sans stack Jupyter.

La stack ``nbclient``/``nbconvert``/``ipykernel`` est absente de l'environnement
``.venv`` du projet. Ce script fournit un mécanisme équivalent minimal : il lit
un notebook ``nbformat 4`` (JSON), exécute ses cellules code séquentiellement
dans l'interpréteur Python courant (donc ``.venv``), capture ``stdout``,
``stderr``, les résultats d'expression finale et les erreurs, remplit
``execution_count``/``outputs`` puis réécrit atomiquement le notebook.

Garanties et limites
--------------------
- Aucun sous-processus, aucun kernel externe : le code s'exécute dans le
  processus du script ; ``matplotlib`` est forcé en backend ``Agg`` par défaut.
- Les cellules sont exécutées dans un espace de noms partagé, dans l'ordre,
  avec arrêt à la première erreur (sauf ``--continue-on-error``).
- Aucune donnée batch n'est lue par le runner lui-même ; seul le code du
  notebook décide de ses lectures (lecture seule attendue).
- La sauvegarde est atomique (fichier temporaire dans le même dossier puis
  ``os.replace``) ; l'original n'est jamais modifié en cas d'erreur de lecture.
- Ce runner n'est pas un kernel Jupyter complet (pas de widgets, magics,
  ``display`` riche, exécution asynchrone) ; il couvre les cellules Python
  standards du rapport 13. La méthode est documentée dans
  ``docs/reports/finalization/notebook_execution_report.md``.

Codes de sortie
---------------
- ``0`` : notebook exécuté intégralement sans erreur (ou ``--dry-run`` valide).
- ``1`` : au moins une cellule a échoué (le notebook et le rapport sont écrits).
- ``2`` : précondition/usage invalide (fichier absent, JSON/notebook invalide).
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import datetime as dt
import hashlib
import io
import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class NotebookRunnerError(RuntimeError):
    """Précondition ou structure de notebook invalide."""


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _source_text(cell: dict[str, Any]) -> str:
    source = cell.get("source", "")
    if isinstance(source, list):
        parts = [str(part) for part in source]
        if len(parts) > 1 and not any(part.endswith("\n") for part in parts[:-1]):
            return "\n".join(parts)
        return "".join(parts)
    return str(source)


def _load_notebook(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise NotebookRunnerError(f"Notebook introuvable : {path}")
    try:
        notebook = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise NotebookRunnerError(f"Notebook JSON illisible : {exc}") from exc
    if not isinstance(notebook, dict) or not isinstance(notebook.get("cells"), list):
        raise NotebookRunnerError("Structure nbformat invalide (clé 'cells' absente).")
    if int(notebook.get("nbformat", -1)) != 4:
        raise NotebookRunnerError(
            f"Seul nbformat 4 est pris en charge (reçu {notebook.get('nbformat')!r})."
        )
    for index, cell in enumerate(notebook["cells"]):
        if not isinstance(cell, dict) or cell.get("cell_type") not in {
            "code",
            "markdown",
            "raw",
        }:
            raise NotebookRunnerError(f"Cellule {index} invalide ou de type inconnu.")
    return notebook


def _text_lines(text: str) -> list[str]:
    return text.splitlines(keepends=True)


def _execute_cell(
    source: str,
    namespace: dict[str, Any],
    execution_count: int,
    cell_index: int,
    filename: str,
) -> tuple[list[dict[str, Any]], bool]:
    outputs: list[dict[str, Any]] = []
    stdout_buffer = io.StringIO()
    stderr_buffer = io.StringIO()
    error_payload: dict[str, Any] | None = None
    result: Any = None
    has_result = False

    try:
        with contextlib.redirect_stdout(stdout_buffer), contextlib.redirect_stderr(
            stderr_buffer
        ):
            tree = ast.parse(source, filename=filename, mode="exec")
            body = tree.body
            if body and isinstance(body[-1], ast.Expr):
                prefix = ast.Module(body=body[:-1], type_ignores=[])
                if prefix.body:
                    exec(compile(prefix, filename, "exec"), namespace)  # noqa: S102
                expression = ast.Expression(body=body[-1].value)
                result = eval(compile(expression, filename, "eval"), namespace)
                has_result = result is not None
            else:
                exec(compile(tree, filename, "exec"), namespace)  # noqa: S102
    except (Exception, SystemExit) as exc:  # noqa: BLE001 - capture contrôlée
        error_payload = {
            "ename": type(exc).__name__,
            "evalue": str(exc),
            "traceback": [
                line.rstrip("\n")
                for line in traceback.format_exc().splitlines(keepends=True)
            ],
        }

    if stdout_buffer.getvalue():
        outputs.append(
            {
                "output_type": "stream",
                "name": "stdout",
                "text": _text_lines(stdout_buffer.getvalue()),
            }
        )
    if stderr_buffer.getvalue():
        outputs.append(
            {
                "output_type": "stream",
                "name": "stderr",
                "text": _text_lines(stderr_buffer.getvalue()),
            }
        )
    if error_payload is not None:
        outputs.append({"output_type": "error", **error_payload})
        return outputs, True
    if has_result:
        outputs.append(
            {
                "output_type": "execute_result",
                "execution_count": execution_count,
                "data": {"text/plain": _text_lines(repr(result))},
                "metadata": {},
            }
        )
    return outputs, False


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=1) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def run_notebook(
    notebook_path: Path,
    *,
    output_path: Path,
    report_path: Path | None,
    working_dir: Path,
    continue_on_error: bool,
) -> dict[str, Any]:
    notebook = _load_notebook(notebook_path)
    sha_before = sha256_file(notebook_path)
    code_cells_total = sum(1 for cell in notebook["cells"] if cell["cell_type"] == "code")
    if code_cells_total == 0:
        raise NotebookRunnerError("Le notebook ne contient aucune cellule code.")
    started = time.monotonic()
    previous_cwd = Path.cwd()
    namespace: dict[str, Any] = {
        "__name__": "__main__",
        "__builtins__": __builtins__,
    }
    execution_count = 0
    cell_reports: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    try:
        os.chdir(working_dir)
        for index, cell in enumerate(notebook["cells"]):
            if cell["cell_type"] != "code":
                continue
            execution_count += 1
            source = _source_text(cell)
            cell_started = time.monotonic()
            filename = f"{notebook_path.name}:cell_{index + 1}"
            outputs, failed = _execute_cell(
                source, namespace, execution_count, index, filename
            )
            cell["execution_count"] = execution_count
            cell["outputs"] = outputs
            cell_reports.append(
                {
                    "cell_index": index,
                    "execution_count": execution_count,
                    "status": "ERROR" if failed else "OK",
                    "elapsed_seconds": round(time.monotonic() - cell_started, 4),
                    "n_outputs": len(outputs),
                    "source_chars": len(source),
                }
            )
            if failed:
                error_output = next(
                    out for out in outputs if out["output_type"] == "error"
                )
                errors.append(
                    {
                        "cell_index": index,
                        "execution_count": execution_count,
                        "ename": error_output["ename"],
                        "evalue": error_output["evalue"],
                    }
                )
                if not continue_on_error:
                    break
    finally:
        os.chdir(previous_cwd)

    executed = sum(1 for report in cell_reports if report["status"] == "OK")
    status = "COMPLETED" if not errors and executed == code_cells_total else "FAILED"
    notebook.setdefault("metadata", {})
    notebook["metadata"]["coenergy_execution"] = {
        "engine": "scripts/execute_notebook.py (runner Python équivalent, sans kernel Jupyter)",
        "python": sys.version.split()[0],
        "executable": sys.executable,
        "executed_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "n_code_cells": code_cells_total,
        "n_executed_ok": executed,
        "n_errors": len(errors),
        "status": status,
    }
    _atomic_write_json(output_path, notebook)
    elapsed = round(time.monotonic() - started, 3)
    report = {
        "schema_version": "coenergy_notebook_execution_report_v1",
        "status": status,
        "notebook_input": str(notebook_path),
        "notebook_output": str(output_path),
        "sha256_before": sha_before,
        "sha256_after": sha256_file(output_path),
        "executed_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "elapsed_seconds": elapsed,
        "n_cells": len(notebook["cells"]),
        "n_code_cells": code_cells_total,
        "n_executed_ok": executed,
        "n_errors": len(errors),
        "errors": errors,
        "cell_reports": cell_reports,
        "mechanism": (
            "Exécution séquentielle des cellules code dans l'interpréteur courant "
            "(.venv) avec capture stdout/stderr/expression finale, équivalent "
            "fonctionnel au besoin de rapport 13 (stack Jupyter absente)."
        ),
        "constraints": {
            "no_kernel_external": True,
            "no_test_batches_accessed_by_runner": True,
            "in_place_output": notebook_path.resolve() == output_path.resolve(),
        },
    }
    if report_path is not None:
        _atomic_write_json(report_path, report)
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--notebook", type=Path, required=True)
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Notebook de sortie (défaut : même fichier que --notebook, écriture atomique).",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=None,
        help="Rapport JSON d'exécution du notebook.",
    )
    parser.add_argument(
        "--working-dir",
        type=Path,
        default=PROJECT_ROOT,
        help="Répertoire de travail pendant l'exécution (défaut : racine du dépôt).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Valide uniquement le notebook et affiche le plan sans l'exécuter.",
    )
    parser.add_argument(
        "--continue-on-error",
        action="store_true",
        help="Continue après une cellule en erreur (statut final FAILED si erreurs).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    notebook_path = args.notebook
    output_path = args.output if args.output is not None else notebook_path
    working_dir = args.working_dir.resolve()
    if not working_dir.is_dir():
        print(f"ERREUR : --working-dir introuvable : {working_dir}", file=sys.stderr)
        return 2
    try:
        notebook = _load_notebook(notebook_path)
        code_cells = [
            (index, cell)
            for index, cell in enumerate(notebook["cells"])
            if cell["cell_type"] == "code"
        ]
        if not code_cells:
            raise NotebookRunnerError("Le notebook ne contient aucune cellule code.")
        if args.dry_run:
            print(
                json.dumps(
                    {
                        "dry_run": True,
                        "notebook": str(notebook_path),
                        "output": str(output_path),
                        "working_dir": str(working_dir),
                        "n_cells": len(notebook["cells"]),
                        "n_code_cells": len(code_cells),
                        "code_cell_indices": [index for index, _ in code_cells],
                        "sha256": sha256_file(notebook_path),
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
            return 0
        if os.environ.get("MPLBACKEND") is None:
            os.environ["MPLBACKEND"] = "Agg"
        report = run_notebook(
            notebook_path,
            output_path=output_path,
            report_path=args.report,
            working_dir=working_dir,
            continue_on_error=args.continue_on_error,
        )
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
    except NotebookRunnerError as exc:
        print(f"ERREUR : {exc}", file=sys.stderr)
        return 2
    except OSError as exc:
        print(f"ERREUR E/S : {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

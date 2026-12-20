#!/usr/bin/env python
"""Valide le notebook scientifique final ``notebooks/coenergy_kaggle_final.ipynb``.

Contrôles : JSON nbformat 4, 21 sections numérotées, 21 cellules code exécutées
avec un kernel Jupyter réel sans erreur, imports depuis ``coenergy``, absence de
chemins locaux, secrets, références aux batches 35–40 ou au dataset final,
présence des mentions clés (M0 historique indisponible, échecs shap_deep,
Optuna non exécuté). Écrit ``kaggle_notebook_validation.json``.
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import UTC, datetime
from pathlib import Path

from coenergy.data.schema import TEST_BATCHES
from coenergy.kaggle_integration import SECRET_PATTERNS

PROJECT_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = PROJECT_ROOT / "notebooks/coenergy_kaggle_final.ipynb"
OUTPUT = PROJECT_ROOT / "docs/reports/kaggle_preparation/kaggle_notebook_validation.json"
EXPECTED_SECTIONS = [
    "Présentation du projet",
    "Objectifs scientifiques",
    "Environnement et reproductibilité",
    "Chargement sécurisé des données de développement",
    "Exploration statistique",
    "Analyse temporelle et thermique",
    "Feature engineering",
    "Normalisation",
    "Architectures M0–M5",
    "Historiques d'entraînement",
    "Comparaison des modèles",
    "Analyse des prédictions",
    "Analyse des résidus",
    "Mission 2",
    "Cohérence physique",
    "Explainability SHAP/Captum",
    "Optuna et optimisation",
    "Dashboard global",
    "Limites et perspectives",
    "Conclusions",
    "Manifeste des figures et livrables",
]


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    failures: list[str] = []
    text = NOTEBOOK.read_text(encoding="utf-8")
    try:
        nb = json.loads(text)
    except json.JSONDecodeError as exc:
        print(json.dumps({"overall_status": "FAIL", "failures": [f"JSON invalide: {exc}"]}, indent=2))
        return 1
    if nb.get("nbformat") != 4:
        failures.append("nbformat != 4")
    cells = nb.get("cells", [])
    if not isinstance(cells, list) or not cells:
        failures.append("cells absent/vide")

    headings: list[str] = []
    code_cells: list[dict] = []
    for cell in cells:
        if cell.get("cell_type") == "markdown":
            source = "".join(cell.get("source", []))
            first = source.splitlines()[0] if source.splitlines() else ""
            m = re.match(r"^## (\d+)\.\s+(.+)$", first)
            if m:
                headings.append(f"{m.group(1)}. {m.group(2).strip()}")
        elif cell.get("cell_type") == "code":
            code_cells.append(cell)

    expected = [f"{i}. {title}" for i, title in enumerate(EXPECTED_SECTIONS, start=1)]
    if headings != expected:
        failures.append(f"sections attendues {len(expected)}, trouvées {len(headings)}: {headings}")

    executed = 0
    errors = 0
    cells_without_outputs = 0
    for cell in code_cells:
        if cell.get("execution_count") is not None:
            executed += 1
        if not cell.get("outputs"):
            cells_without_outputs += 1
        for output in cell.get("outputs", []):
            if output.get("output_type") == "error":
                errors += 1
    if len(code_cells) != 21:
        failures.append(f"21 cellules code attendues, trouvées {len(code_cells)}")
    if executed != len(code_cells):
        failures.append(f"cellules exécutées {executed}/{len(code_cells)}")
    if errors:
        failures.append(f"sorties d'erreur: {errors}")
    if cells_without_outputs:
        failures.append(f"cellules code sans sortie: {cells_without_outputs}")

    code_text = "\n".join("".join(c.get("source", [])) for c in code_cells)
    markdown_text = "\n".join(
        "".join(c.get("source", [])) for c in cells if c.get("cell_type") == "markdown"
    )
    all_text = code_text + "\n" + markdown_text
    n_imports = len(re.findall(r"from coenergy\.", code_text))
    if n_imports == 0:
        failures.append("aucun import depuis coenergy")
    home_prefix = "/" + "home" + "/"
    if home_prefix in text:
        failures.append("chemin local /home/ détecté")
    if "coenergy-final-test" in code_text:
        failures.append("dataset final référencé dans le code")
    for batch in TEST_BATCHES:
        if f"batch_{batch}" in code_text:
            failures.append(f"référence batch_{batch} dans le code")
    for pattern in SECRET_PATTERNS:
        if pattern.lower() in code_text.lower():
            failures.append(f"motif secret détecté: {pattern}")
    if "torch.load" in code_text:
        failures.append("torch.load détecté dans le code du notebook")
    for token, message in [
        ("Historique indisponible", "mention M0 historique indisponible absente"),
        ("shap_deep", "mention des échecs shap_deep absente"),
        ("Optuna", "mention Optuna absente"),
    ]:
        if token not in all_text:
            failures.append(message)

    metadata = nb.get("metadata", {})
    coenergy_meta = metadata.get("coenergy_execution", {})
    real_kernel = (
        metadata.get("kernelspec", {}).get("name") == "python3"
        and coenergy_meta.get("kernel_name") == "python3"
    )
    if not real_kernel:
        failures.append("métadonnées de kernel Jupyter réel absentes")

    report = {
        "schema_version": "coenergy_kaggle_final_notebook_validation_v1",
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "notebook": str(NOTEBOOK.relative_to(PROJECT_ROOT)),
        "sha256": sha256_file(NOTEBOOK),
        "size_bytes": NOTEBOOK.stat().st_size,
        "nbformat": nb.get("nbformat"),
        "n_cells": len(cells),
        "n_markdown_cells": sum(1 for c in cells if c.get("cell_type") == "markdown"),
        "n_code_cells": len(code_cells),
        "n_sections": len(headings),
        "expected_sections": 21,
        "sections": headings,
        "n_executed_code_cells": executed,
        "n_errors": errors,
        "n_cells_without_outputs": cells_without_outputs,
        "n_coenergy_imports": n_imports,
        "absolute_path_in_source_or_outputs": "/home/" in text,
        "final_dataset_referenced_in_code": "coenergy-final-test" in code_text,
        "test_batch_reference_in_code": any(f"batch_{b}" in code_text for b in TEST_BATCHES),
        "secrets_detected": any(p.lower() in code_text.lower() for p in SECRET_PATTERNS),
        "real_jupyter_kernel": real_kernel,
        "kernel": coenergy_meta.get("kernel_name"),
        "overall_status": "PASS" if not failures else "FAIL",
        "failures": failures,
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"overall_status": report["overall_status"], "failures": failures}, ensure_ascii=False))
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())

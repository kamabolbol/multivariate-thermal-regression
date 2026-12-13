"""Persistance et rendu des rapports CQAF.

Chaque inspection produit un repertoire immuable
``<report_root>/<inspection_id>/`` contenant ``report.json`` et
``report.md``. Un index append-only ``history.jsonl`` conserve toutes les
inspections. Aucun rapport existant n'est ecrase.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from coenergy.quality.types import InspectionReport, Status


class ReportStoreError(RuntimeError):
    """Erreur de persistance ou de lecture d'un rapport."""


@dataclass(frozen=True)
class SavedReport:
    inspection_id: str
    directory: Path
    json_path: Path
    markdown_path: Path


class ReportStore:
    """Stockage append-only des rapports qualite."""

    def __init__(self, root: str | Path, *, history_file: str = "history.jsonl") -> None:
        self.root = Path(root)
        self.history_path = self.root / history_file

    def save(self, report: InspectionReport) -> SavedReport:
        directory = self.root / report.inspection_id
        if directory.exists():
            raise FileStoreConflict(
                f"Le rapport {report.inspection_id} existe deja ; aucun ecrasement autorise."
            )
        directory.mkdir(parents=True)
        json_path = directory / "report.json"
        markdown_path = directory / "report.md"
        _write_exclusive(json_path, report.to_json())
        _write_exclusive(markdown_path, render_markdown(report))
        saved = SavedReport(
            inspection_id=report.inspection_id,
            directory=directory,
            json_path=json_path,
            markdown_path=markdown_path,
        )
        self._append_history(report, saved)
        return saved

    def load(self, inspection_id: str) -> dict[str, Any]:
        path = self.root / inspection_id / "report.json"
        if not path.is_file():
            raise ReportStoreError(f"Rapport introuvable : {inspection_id}")
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ReportStoreError(f"Rapport illisible : {path}") from exc

    def history(self) -> list[dict[str, Any]]:
        if not self.history_path.is_file():
            return []
        records = []
        for line_number, line in enumerate(
            self.history_path.read_text(encoding="utf-8").splitlines(), start=1
        ):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except ValueError as exc:
                raise ReportStoreError(
                    f"Ligne {line_number} illisible dans {self.history_path}"
                ) from exc
        return records

    def latest(
        self,
        *,
        domain: str | None = None,
        limit: int = 1,
    ) -> list[dict[str, Any]]:
        records = self.history()
        if domain:
            records = [record for record in records if record.get("domain") == domain]
        records.sort(key=lambda record: record.get("created_at", ""))
        return records[-limit:]

    def find_by_id(self, inspection_ids: list[str]) -> list[dict[str, Any]]:
        wanted = list(dict.fromkeys(inspection_ids))
        records = {record.get("inspection_id"): record for record in self.history()}
        missing = [item for item in wanted if item not in records]
        if missing:
            raise ReportStoreError(f"Rapports absents de l'historique : {missing}")
        return [records[item] for item in wanted]

    def _append_history(self, report: InspectionReport, saved: SavedReport) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        payload = report.to_dict()
        payload["report_json"] = str(saved.json_path.relative_to(self.root))
        payload["report_markdown"] = str(saved.markdown_path.relative_to(self.root))
        line = json.dumps(payload, ensure_ascii=False, sort_keys=True)
        with self.history_path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")


class FileStoreConflict(ReportStoreError):
    """Un rapport immuable existe deja."""


def render_markdown(report: InspectionReport) -> str:
    """Rend un rapport lisible en separant faits, interpretations et actions."""

    counts = report.counts
    lines: list[str] = []
    lines.append(f"# Rapport qualite CQAF — {report.domain.value} — {report.inspection_id}")
    lines.append("")
    lines.append("## Provenance")
    lines.append("")
    lines.append("| Champ | Valeur |")
    lines.append("| --- | --- |")
    for label, value in (
        ("Inspection", report.inspection_id),
        ("Date (UTC)", report.created_at),
        ("Version CQAF", report.cqaf_version),
        ("Version projet (commit)", report.project_version),
        ("Domaine", report.domain.value),
        ("Cible", report.target),
        ("Dataset", report.dataset_version or "non applicable"),
        ("Hash dataset", report.dataset_hash or "non trace"),
        ("Features", report.feature_version or "non applicable"),
        ("Batchs inspectes", _batch_scope(report)),
        ("Etape", report.stage or "inspection autonome"),
        ("Empreinte de contenu", report.content_hash),
    ):
        lines.append(f"| {label} | {_escape(str(value))} |")
    lines.append("")

    lines.append("## Decision")
    lines.append("")
    lines.append(f"- **Decision par defaut** : `{report.decision.value}`")
    lines.append(
        f"- **Score descriptif** : {report.quality_score if report.quality_score is not None else 'non calculable'}"
    )
    lines.append(
        "- Le score ne remplace jamais la decision : un FAIL obligatoire bloque "
        "meme si le score est eleve."
    )
    lines.append("")
    lines.append("| PASS | WARNING | FAIL | SKIPPED | NOT_APPLICABLE | Total |")
    lines.append("| --- | --- | --- | --- | --- | --- |")
    lines.append(
        f"| {counts['pass']} | {counts['warning']} | {counts['fail']} | "
        f"{counts['skipped']} | {counts['not_applicable']} | {counts['total']} |"
    )
    lines.append("")

    lines.append("## Observations (faits mesures)")
    lines.append("")
    lines.append("| Regle | Domaine | Severite | Obligatoire | Statut | Observation |")
    lines.append("| --- | --- | --- | --- | --- | --- |")
    for result in report.results:
        observed = _summarise_observed(result.observed)
        lines.append(
            f"| {result.spec.rule_id} | {result.spec.domain.value} | "
            f"{result.spec.severity.value} | {'oui' if result.spec.mandatory else 'non'} | "
            f"{result.status.value} | {_escape(observed)} |"
        )
    lines.append("")

    findings = report.findings
    lines.append("## Constats detailles")
    lines.append("")
    if not findings:
        lines.append("Aucun constat bloquant ou avertissement.")
        lines.append("")
    for result in findings:
        lines.append(f"### {result.spec.rule_id} — {result.spec.name} ({result.status.value})")
        lines.append("")
        lines.append(f"- **Severite** : {result.spec.severity.value}")
        lines.append(f"- **Obligatoire** : {'oui' if result.spec.mandatory else 'non'}")
        lines.append(f"- **Attendu** : {result.spec.expected or 'non specifie'}")
        lines.append(f"- **Message** : {result.message}")
        if result.observed not in (None, {}, []):
            lines.append(f"- **Observation** : `{_compact(result.observed)}`")
        if result.evidence:
            lines.append(f"- **Preuve** : `{_compact(result.evidence)}`")
        if result.affected:
            lines.append(f"- **Elements affectes** : `{_compact(result.affected)}`")
        if result.action:
            lines.append(f"- **Action recommandee** : {result.action}")
        lines.append(f"- **Evalue a (UTC)** : {result.evaluated_at}")
        lines.append("")

    lines.append("## Interpretation")
    lines.append("")
    lines.append(_interpretation(report))
    lines.append("")

    lines.append("## Recommandations")
    lines.append("")
    actions = [
        result
        for result in report.results
        if result.action and result.status in (Status.FAIL, Status.WARNING)
    ]
    if actions:
        for result in actions:
            lines.append(f"- **{result.spec.rule_id}** ({result.status.value}) : {result.action}")
    else:
        lines.append("- Aucune action corrective immediate.")
    lines.append("")

    if report.metadata:
        lines.append("## Metadonnees d'inspection")
        lines.append("")
        lines.append("```json")
        lines.append(json.dumps(report.metadata, indent=2, ensure_ascii=False, sort_keys=True))
        lines.append("```")
        lines.append("")

    lines.append("## Reproductibilite")
    lines.append("")
    lines.append(
        "Ce rapport a ete produit en lecture seule. Les seuils et leurs justifications "
        "proviennent de `configs/quality.yaml`. Le rejeu de l'inspection avec les memes "
        "entrees doit produire la meme empreinte `content_hash`."
    )
    lines.append("")
    return "\n".join(lines)


def _interpretation(report: InspectionReport) -> str:
    blocking = [
        result
        for result in report.results
        if result.status == Status.FAIL and result.spec.mandatory
    ]
    warnings = [result for result in report.results if result.status == Status.WARNING]
    skipped = [
        result
        for result in report.results
        if result.status == Status.SKIPPED and result.spec.mandatory
    ]
    parts = []
    if blocking:
        parts.append(
            f"{len(blocking)} regle(s) obligatoire(s) en echec : "
            + ", ".join(result.spec.rule_id for result in blocking)
            + ". L'etape concernee ne doit pas etre validee."
        )
    else:
        parts.append("Aucune regle obligatoire n'est en echec dans ce perimetre.")
    if warnings:
        parts.append(
            f"{len(warnings)} avertissement(s) non bloquant(s) meritent une revue : "
            + ", ".join(result.spec.rule_id for result in warnings)
            + "."
        )
    if skipped:
        parts.append(
            f"{len(skipped)} verification(s) obligatoire(s) n'ont pas pu etre executees : "
            + ", ".join(result.spec.rule_id for result in skipped)
            + "."
        )
    parts.append(
        "Les observations ci-dessus sont des faits mesures ; les interpretations et "
        "recommandations sont separees et n'entrainent aucune correction automatique."
    )
    return " ".join(parts)


def _batch_scope(report: InspectionReport) -> str:
    if not report.batch_scope:
        return "non applicable"
    return ", ".join(str(value) for value in sorted(report.batch_scope))


def _escape(value: str) -> str:
    return value.replace("|", "\\|").replace("\n", " ")


def _summarise_observed(observed: Any) -> str:
    if observed is None:
        return ""
    if isinstance(observed, dict):
        parts = []
        for key, value in list(observed.items())[:5]:
            text = _compact(value)
            if len(text) > 80:
                text = text[:77] + "..."
            parts.append(f"{key}={text}")
        suffix = " ..." if len(observed) > 5 else ""
        return "; ".join(parts) + suffix
    text = _compact(observed)
    return text if len(text) <= 160 else text[:157] + "..."


def _compact(value: Any) -> str:
    try:
        return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
    except TypeError:
        return str(value)


def _write_exclusive(path: Path, content: str) -> None:
    with path.open("x", encoding="utf-8") as handle:
        handle.write(content)


__all__ = [
    "FileStoreConflict",
    "ReportStore",
    "ReportStoreError",
    "SavedReport",
    "render_markdown",
]

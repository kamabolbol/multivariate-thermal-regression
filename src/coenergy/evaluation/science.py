"""Diagnostic scientifique structuré (P6) : faits → hypothèses falsifiables.

Chaque entrée relie une observation sourcée à une hypothèse, une expérience
candidate, un résultat attendu et une conclusion *permise* limitée. Aucune
recommInférence causale n'est autorisée sans expérience dédiée.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml

from coenergy.data.schema import TARGET_LABELS

REQUIRED_HYPOTHESIS_FIELDS = (
    "id",
    "observation",
    "source",
    "hypothesis",
    "experiment",
    "expected_result",
    "allowed_conclusion",
    "limits",
)
ALLOWED_EXPERIMENTS = (
    "loss_weighting",
    "target_normalization",
    "robust_loss",
    "representation_sharing",
    "auxiliary_task",
    "none_no_model_change",
)
FORBIDDEN_CAUSAL_TERMS = (
    "prouve que",
    "démontre la causalité",
    "est causal",
    "identifie définitivement",
)


class ScienceDiagnosticError(ValueError):
    """Fiche d'hypothèse incomplète ou surinterprétée."""


def load_hypotheses(path: str | Path) -> dict[str, Any]:
    source = Path(path)
    if not source.is_file():
        raise ScienceDiagnosticError(f"Configuration d'hypothèses introuvable : {source}")
    payload = yaml.safe_load(source.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ScienceDiagnosticError("La configuration d'hypothèses doit être un mapping.")
    result = dict(payload)
    result["hypotheses"] = validate_hypotheses(result.get("hypotheses"))
    return result


def validate_hypotheses(hypotheses: Any) -> list[dict[str, Any]]:
    if not isinstance(hypotheses, list) or not hypotheses:
        raise ScienceDiagnosticError("La liste hypotheses doit être non vide.")
    validated: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for index, raw in enumerate(hypotheses):
        if not isinstance(raw, Mapping):
            raise ScienceDiagnosticError(f"Hypothèse #{index} doit être un mapping.")
        missing = [field for field in REQUIRED_HYPOTHESIS_FIELDS if field not in raw]
        if missing:
            raise ScienceDiagnosticError(f"Hypothèse #{index} champs manquants : {missing}.")
        identifier = str(raw["id"]).strip()
        if not identifier or identifier in seen_ids:
            raise ScienceDiagnosticError(f"Identifiant d'hypothèse invalide ou dupliqué : {identifier!r}.")
        seen_ids.add(identifier)
        experiment = str(raw["experiment"])
        if experiment not in ALLOWED_EXPERIMENTS:
            raise ScienceDiagnosticError(
                f"Expérience candidate non autorisée pour {identifier} : {experiment!r}."
            )
        if experiment == "none_no_model_change":
            pass
        text_parts: list[str] = []
        for field in ("observation", "hypothesis", "expected_result", "allowed_conclusion", "limits", "source"):
            value = raw[field]
            if isinstance(value, (list, tuple)):
                text = "; ".join(str(item) for item in value)
            else:
                text = str(value)
            if not text.strip():
                raise ScienceDiagnosticError(f"Champ {field} vide pour {identifier}.")
            text_parts.append(text)
        joined = " ".join(text_parts).lower()
        for forbidden in FORBIDDEN_CAUSAL_TERMS:
            if forbidden in joined:
                raise ScienceDiagnosticError(
                    f"Formulation causale interdite dans {identifier} : {forbidden!r}."
                )
        targets = raw.get("targets", list(TARGET_LABELS))
        if not isinstance(targets, (list, tuple)) or any(target not in TARGET_LABELS for target in targets):
            raise ScienceDiagnosticError(f"Cibles invalides pour {identifier}.")
        normalized = {str(key): raw[key] for key in raw}
        normalized["id"] = identifier
        normalized["experiment"] = experiment
        normalized["targets"] = [str(target) for target in targets]
        normalized["status"] = str(raw.get("status", "hypothesis_not_tested"))
        normalized["causal_claim"] = False
        validated.append(normalized)
    return validated


def build_science_diagnostic(config: Mapping[str, Any], *, context: Mapping[str, Any] | None = None) -> dict[str, Any]:
    hypotheses = validate_hypotheses(config.get("hypotheses"))
    return {
        "schema_version": "science_diagnostic_v1",
        "protocol_version": str(config.get("protocol_version", "hypotheses_v001")),
        "distinction": {
            "measured_facts": "statistiques observées sourcées et bornées au split indiqué",
            "hypotheses": "explications candidates non démontrées, testables",
            "forbidden": "aucune conclusion causale ou d'identifiabilité définitive",
        },
        "context": dict(context or {}),
        "hypotheses": hypotheses,
        "candidate_experiments": sorted({entry["experiment"] for entry in hypotheses}),
        "model_change_in_this_phase": False,
        "test_batches_accessed": False,
        "limits": list(config.get("limits", [])),
    }


def render_markdown(report: Mapping[str, Any]) -> str:
    lines = [
        "# Diagnostic scientifique — P6",
        "",
        f"- Protocole : `{report['protocol_version']}`",
        "- Aucune modification de modèle dans cette phase ; aucune conclusion causale.",
        "- Batches 35–40 non accédés ; 29–34 réservés à une comparaison descriptive.",
        "",
        "## Hypothèses falsifiables",
        "",
    ]
    for item in report["hypotheses"]:
        lines.extend(
            [
                f"### {item['id']}",
                "",
                f"- **Observation** : {item['observation']}",
                f"- **Source** : {item['source']}",
                f"- **Hypothèse** : {item['hypothesis']}",
                f"- **Expérience candidate** : `{item['experiment']}`",
                f"- **Résultat attendu** : {item['expected_result']}",
                f"- **Conclusion permise** : {item['allowed_conclusion']}",
                f"- **Limites** : {item['limits']}",
                f"- **Statut** : `{item['status']}`",
                "",
            ]
        )
    lines.extend(["## Limites générales", ""])
    for limit in report["limits"]:
        lines.append(f"- {limit}")
    lines.append("")
    return "\n".join(lines)


__all__ = [
    "ALLOWED_EXPERIMENTS",
    "REQUIRED_HYPOTHESIS_FIELDS",
    "ScienceDiagnosticError",
    "build_science_diagnostic",
    "load_hypotheses",
    "render_markdown",
    "validate_hypotheses",
]

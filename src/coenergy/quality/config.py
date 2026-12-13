"""Configuration du sous-systeme qualite.

Le fichier ``configs/quality.yaml`` est lu via le chargeur YAML central du
projet afin de conserver une seule convention de parsing. CQAF ne modifie
jamais les contrats scientifiques de ``configs/data.yaml`` ou
``configs/features.yaml``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from coenergy.config import PROJECT_ROOT, load_yaml
from coenergy.quality.registry import RuleRegistry, default_registry
from coenergy.quality.types import Domain, StagePolicy

QUALITY_CONFIG_PATH = PROJECT_ROOT / "configs" / "quality.yaml"
CQAF_VERSION = "1.0.0"


class QualityConfigError(ValueError):
    """Configuration qualite absente, invalide ou incoherente."""


@dataclass(frozen=True)
class QualityConfig:
    version: str
    report_root: Path
    history_file: str
    thresholds: dict[str, float]
    rationales: dict[str, str]
    stage_policies: dict[str, StagePolicy]
    experiment_contract: dict[str, list[str]]
    rule_overrides: dict[str, dict] = field(default_factory=dict)
    source: Path = QUALITY_CONFIG_PATH

    def threshold(self, name: str) -> float:
        try:
            return float(self.thresholds[name])
        except KeyError as exc:
            raise QualityConfigError(f"Seuil inconnu : {name}") from exc

    def stage_policy(self, stage: str) -> StagePolicy:
        try:
            return self.stage_policies[stage]
        except KeyError as exc:
            raise QualityConfigError(
                f"Etape inconnue : {stage}. Disponibles : {sorted(self.stage_policies)}"
            ) from exc

    def contract_list(self, name: str) -> list[str]:
        return list(self.experiment_contract.get(name, []))

    def registry(self) -> RuleRegistry:
        """Retourne une copie independante du registre avec surcharges."""

        registry = default_registry().copy()
        registry.apply_overrides(self.rule_overrides)
        return registry

    @classmethod
    def load(cls, path: str | Path = QUALITY_CONFIG_PATH) -> QualityConfig:
        source = Path(path)
        try:
            raw = load_yaml(source)
        except Exception as exc:  # ConfigError herite de ValueError
            raise QualityConfigError(str(exc)) from exc

        if "cqaf" not in raw:
            raise QualityConfigError(f"{source}: section 'cqaf' manquante")
        cqaf = raw["cqaf"]
        for key in ("version", "report_root", "history_file"):
            if key not in cqaf:
                raise QualityConfigError(f"{source}:cqaf.{key} manquant")

        thresholds = _float_mapping(raw.get("thresholds", {}), "thresholds")
        rationales = {str(key): str(value) for key, value in raw.get("rationales", {}).items()}
        stage_policies = _parse_stage_policies(raw.get("stage_gates", {}))
        contract = _parse_contract(raw.get("experiment_contract", {}))
        overrides = raw.get("rules", {}) or {}
        if not isinstance(overrides, dict):
            raise QualityConfigError("rules doit etre un mapping")

        report_root = Path(str(cqaf["report_root"]))
        if not report_root.is_absolute():
            report_root = PROJECT_ROOT / report_root

        config = cls(
            version=str(cqaf["version"]),
            report_root=report_root,
            history_file=str(cqaf["history_file"]),
            thresholds=thresholds,
            rationales=rationales,
            stage_policies=stage_policies,
            experiment_contract=contract,
            rule_overrides={str(key): dict(value) for key, value in overrides.items()},
            source=source,
        )
        # Valide les identifiants de regles et les seuils references.
        config.registry()
        return config


def _float_mapping(raw: object, context: str) -> dict[str, float]:
    if not isinstance(raw, dict):
        raise QualityConfigError(f"{context} doit etre un mapping")
    values: dict[str, float] = {}
    for key, value in raw.items():
        try:
            values[str(key)] = float(value)
        except (TypeError, ValueError) as exc:
            raise QualityConfigError(f"{context}.{key} doit etre numerique") from exc
    return values


def _parse_stage_policies(raw: object) -> dict[str, StagePolicy]:
    if not isinstance(raw, dict) or not raw:
        raise QualityConfigError("stage_gates doit etre un mapping non vide")
    policies: dict[str, StagePolicy] = {}
    for stage, payload in raw.items():
        if not isinstance(payload, dict):
            raise QualityConfigError(f"stage_gates.{stage} doit etre un mapping")
        domain_values = payload.get("domains", [])
        try:
            domains = tuple(Domain(str(value)) for value in domain_values)
        except ValueError as exc:
            raise QualityConfigError(f"stage_gates.{stage}.domains invalide") from exc
        policies[str(stage)] = StagePolicy(
            stage=str(stage),
            domains=domains,
            fail_on_skipped_mandatory=bool(payload.get("fail_on_skipped_mandatory", True)),
            fail_on_any_fail=bool(payload.get("fail_on_any_fail", False)),
            allow_warnings=bool(payload.get("allow_warnings", True)),
        )
    return policies


def _parse_contract(raw: object) -> dict[str, list[str]]:
    if not isinstance(raw, dict):
        return {}
    return {
        str(key): [str(item) for item in value]
        for key, value in raw.items()
        if isinstance(value, list)
    }


__all__ = [
    "CQAF_VERSION",
    "QUALITY_CONFIG_PATH",
    "QualityConfig",
    "QualityConfigError",
]

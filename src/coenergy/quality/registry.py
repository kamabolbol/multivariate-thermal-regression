"""Registre central et extensible des regles CQAF."""

from __future__ import annotations

from collections.abc import Iterable, Iterator

from coenergy.quality.types import Domain, RuleSpec, Severity, Status


class RuleRegistry:
    """Registre en memoire, deterministe et sans dependance externe."""

    def __init__(self, specs: Iterable[RuleSpec] | None = None) -> None:
        self._specs: dict[str, RuleSpec] = {}
        if specs:
            self.register_many(specs)

    def register(self, spec: RuleSpec) -> RuleSpec:
        if spec.rule_id in self._specs:
            raise ValueError(f"Regle deja enregistree : {spec.rule_id}")
        self._specs[spec.rule_id] = spec
        return spec

    def register_many(self, specs: Iterable[RuleSpec]) -> None:
        for spec in specs:
            self.register(spec)

    def replace(self, spec: RuleSpec) -> None:
        if spec.rule_id not in self._specs:
            raise KeyError(f"Regle inconnue : {spec.rule_id}")
        self._specs[spec.rule_id] = spec

    def get(self, rule_id: str) -> RuleSpec:
        try:
            return self._specs[rule_id]
        except KeyError as exc:
            raise KeyError(f"Regle inconnue : {rule_id}") from exc

    def __contains__(self, rule_id: object) -> bool:
        return rule_id in self._specs

    def __iter__(self) -> Iterator[RuleSpec]:
        return iter(self._specs.values())

    def __len__(self) -> int:
        return len(self._specs)

    def copy(self) -> RuleRegistry:
        return RuleRegistry(self._specs.values())

    def by_domain(self, domain: Domain) -> list[RuleSpec]:
        return [spec for spec in self._specs.values() if spec.domain == domain]

    def for_stage(self, stage: str) -> list[RuleSpec]:
        return [spec for spec in self._specs.values() if stage in spec.stages]

    def mandatory(self, stage: str | None = None) -> list[RuleSpec]:
        return [
            spec
            for spec in self._specs.values()
            if spec.mandatory and (stage is None or stage in spec.stages)
        ]

    def to_dict(self) -> dict:
        return {
            "count": len(self._specs),
            "rules": [
                {
                    "rule_id": spec.rule_id,
                    "domain": spec.domain.value,
                    "name": spec.name,
                    "description": spec.description,
                    "severity": spec.severity.value,
                    "mandatory": spec.mandatory,
                    "stages": list(spec.stages),
                    "expected": spec.expected,
                    "rationale": spec.rationale,
                }
                for spec in sorted(self._specs.values(), key=lambda item: item.rule_id)
            ],
        }

    def apply_overrides(self, overrides: dict[str, dict]) -> None:
        """Applique des surcharges YAML de severite / mandatory.

        Une surcharge inconnue leve ``KeyError`` : une faute de frappe ne doit
        pas desactiver silencieusement une regle.
        """

        for rule_id, payload in overrides.items():
            spec = self.get(rule_id)
            severity = spec.severity
            if "severity" in payload:
                severity = Severity(str(payload["severity"]).upper())
            mandatory = bool(payload.get("mandatory", spec.mandatory))
            self.replace(
                RuleSpec(
                    rule_id=spec.rule_id,
                    domain=spec.domain,
                    name=spec.name,
                    description=spec.description,
                    severity=severity,
                    mandatory=mandatory,
                    stages=spec.stages,
                    expected=spec.expected,
                    rationale=spec.rationale,
                )
            )

    def summary_by_status(self, statuses: dict[str, Status]) -> dict[str, int]:
        counts: dict[str, int] = {}
        for rule_id, status in statuses.items():
            if rule_id not in self._specs:
                continue
            counts[status.value] = counts.get(status.value, 0) + 1
        return counts


_DEFAULT: RuleRegistry | None = None


def default_registry() -> RuleRegistry:
    """Construit (une seule fois) le registre des regles du projet."""

    global _DEFAULT
    if _DEFAULT is None:
        from coenergy.quality.rules import RULE_SPECS

        registry = RuleRegistry(RULE_SPECS)
        _DEFAULT = registry
    return _DEFAULT


def reload_default_registry() -> RuleRegistry:
    global _DEFAULT
    _DEFAULT = None
    return default_registry()


__all__ = ["RuleRegistry", "default_registry", "reload_default_registry"]

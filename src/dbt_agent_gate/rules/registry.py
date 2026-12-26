"""Executable policies and the shared catalog of static and evaluation diagnostics."""

from dataclasses import dataclass
from typing import Any

from dbt_agent_gate.models.config import ConfigError, GateConfig, deep_merge_dicts
from dbt_agent_gate.models.diagnostics import Pillar, Severity

from .base import Rule, RuleMetadata
from .finops.checks import FINOPS_RULES
from .medallion.checks import MEDALLION_RULES
from .pii.checks import PII_RULES


@dataclass(frozen=True)
class ResolvedRuleConfig:
    enabled: bool
    severity: Severity
    params: dict[str, Any]


def _validate_param(meta: RuleMetadata, key: str, value: object) -> None:
    path = f"rules.{meta.rule_id}.params.{key}"
    if key not in meta.default_params:
        raise ConfigError(f"Unknown rule parameter {path}")
    default = meta.default_params[key]
    if not isinstance(value, type(default)):
        raise ConfigError(f"Invalid {path}. Expected {type(default).__name__}")
    if isinstance(value, list) and not all(isinstance(item, str) for item in value):
        raise ConfigError(f"Invalid {path}. Expected a list of strings")
    if key == "large_table_severity":
        _validate_severity(path, value)
    elif key == "layer_severities" and isinstance(value, dict):
        for layer, severity in value.items():
            if not isinstance(layer, str) or not layer.strip():
                raise ConfigError(f"Invalid {path}. Expected nonempty string layer names")
            _validate_severity(f"{path}.{layer}", severity)


def _validate_severity(path: str, value: object) -> None:
    if not isinstance(value, str) or value not in tuple(Severity):
        raise ConfigError(f"Invalid {path}. Expected one of {', '.join(Severity)}")


class RuleRegistry:
    def __init__(self) -> None:
        self._rules: dict[str, Rule] = {}
        self._metadata: dict[str, RuleMetadata] = {}

    def register(self, rule: Rule | RuleMetadata) -> None:
        meta = rule.metadata if isinstance(rule, Rule) else rule
        if meta.rule_id in self._metadata:
            raise ValueError(f"Duplicate rule {meta.rule_id}")
        self._metadata[meta.rule_id] = meta
        if isinstance(rule, Rule):
            self._rules[meta.rule_id] = rule

    def get_rule(self, rule_id: str) -> Rule:
        return self._rules[rule_id]

    def get_metadata(self, rule_id: str) -> RuleMetadata:
        return self._metadata[rule_id]

    def list_rules(
        self, pillar: Pillar | None = None, static_only: bool = False
    ) -> tuple[Rule, ...]:
        """Only executable rules are returned. Catalog-only IDs are in list_metadata."""
        return tuple(
            rule
            for rule in self._rules.values()
            if (pillar is None or rule.metadata.pillar == pillar)
            and (not static_only or rule.metadata.is_static)
        )

    def list_metadata(self, pillar: Pillar | None = None) -> tuple[RuleMetadata, ...]:
        return tuple(
            meta for meta in self._metadata.values() if pillar is None or meta.pillar == pillar
        )

    def validate_config(self, config: GateConfig) -> None:
        for rule_id, override in config.rules.items():
            if rule_id not in self._metadata:
                raise ConfigError(f"Unknown rule ID {rule_id!r}")
            for key, value in override.params.items():
                _validate_param(self._metadata[rule_id], key, value)

    def resolve_rule_config(self, rule_id: str, config: GateConfig) -> ResolvedRuleConfig:
        self.validate_config(config)
        if rule_id not in self._metadata:
            raise ConfigError(f"Unknown rule ID {rule_id!r}")
        return self._resolve(self._metadata[rule_id], config)

    def resolve_configs(self, config: GateConfig) -> dict[str, ResolvedRuleConfig]:
        self.validate_config(config)
        return {key: self._resolve(meta, config) for key, meta in self._metadata.items()}

    @staticmethod
    def _resolve(meta: RuleMetadata, config: GateConfig) -> ResolvedRuleConfig:
        override = config.rules.get(meta.rule_id)
        return ResolvedRuleConfig(
            enabled=override is None or override.enabled is not False,
            severity=(override.severity if override else None) or meta.default_severity,
            params=deep_merge_dicts(meta.default_params, override.params if override else {}),
        )


_EVALS = (
    ("Metric Tolerance Drift", "Compare the metric inputs and the expected tolerance."),
    (
        "Grain Uniqueness or Row-Count Invariant Violation",
        "Check row counts and duplicate grain keys.",
    ),
    ("Golden Rowset Snapshot Divergence", "Compare the output rows with the golden fixture."),
    (
        "Cross-Model Conservation Invariant Violation",
        "Reconcile totals on both sides of the assertion.",
    ),
    (
        "Baseline vs Candidate Manifest Drift",
        "Review changed schema, grain and metrics against the baseline.",
    ),
    (
        "Snowflake-to-DuckDB Transpilation or Execution Error",
        "Check SQL compatibility and fixture schemas.",
    ),
)


def build_default_registry() -> RuleRegistry:
    registry = RuleRegistry()
    for rule in (*MEDALLION_RULES, *PII_RULES, *FINOPS_RULES):
        registry.register(rule)
    for number, (name, remediation) in enumerate(_EVALS, 1):
        registry.register(
            RuleMetadata(
                f"EVAL-{number:03}",
                name,
                Pillar.EVAL,
                Severity.ERROR,
                name,
                remediation,
                is_static=False,
            )
        )
    return registry

"""Deterministic JSON reporters for gate reports, PII lineage, and rules."""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

from dbt_agent_gate.models.artifacts import normalize_snowflake_identifier
from dbt_agent_gate.models.diagnostics import GateReport
from dbt_agent_gate.rules.base import RuleMetadata
from dbt_agent_gate.sql.lineage import ColumnPiiStatus, ModelLineage


def filter_lineage_columns(
    model_lineage: ModelLineage,
    column_filter: str | None = None,
) -> list[ColumnPiiStatus]:
    """Return sorted columns, filtered case-insensitively or Snowflake-normalized."""
    columns = sorted(
        model_lineage.columns.values(),
        key=lambda col: (col.column.casefold(), col.column),
    )
    if column_filter is None or not column_filter.strip():
        return columns

    normalized = normalize_snowflake_identifier(column_filter)
    exact = [col for col in columns if col.column == normalized]
    if exact:
        return exact

    target_folded = normalized.casefold()
    raw_folded = column_filter.strip().casefold()
    return [
        col
        for col in columns
        if col.column.casefold() in (target_folded, raw_folded)
        or normalize_snowflake_identifier(col.column).casefold() == target_folded
    ]


def render_json(report: GateReport, *, indent: int = 2) -> str:
    """Serialize a GateReport to deterministic, key-sorted JSON."""
    payload = report.model_dump(mode="json")
    return json.dumps(payload, indent=indent, sort_keys=True, allow_nan=False) + "\n"


def render_lineage_json(
    model_lineage: ModelLineage,
    *,
    column_filter: str | None = None,
    indent: int = 2,
) -> str:
    """Serialize a ModelLineage to deterministic JSON with optional column filtering."""
    filtered = filter_lineage_columns(model_lineage, column_filter)
    payload: dict[str, Any] = {
        "model_id": model_lineage.model_id,
        "relation": model_lineage.relation,
        "columns": [
            {
                "column": col.column,
                "is_pii": col.is_pii,
                "is_masked": col.is_masked,
                "has_pii_metadata": col.has_pii_metadata,
                "classification": col.classification,
                "upstream_was_masked": col.upstream_was_masked,
                "wildcard_unverified": col.wildcard_unverified,
                "expression": col.expression,
                "hops": [hop.model_dump(mode="json") for hop in col.lineage_trace],
            }
            for col in filtered
        ],
    }
    return json.dumps(payload, indent=indent, sort_keys=True, default=str) + "\n"


def render_rules_json(rules: Sequence[RuleMetadata], *, indent: int = 2) -> str:
    """Serialize rule catalog metadata to deterministic JSON."""
    ordered = sorted(rules, key=lambda rule: rule.rule_id)
    payload: dict[str, Any] = {
        "rules": [
            {
                "id": rule.rule_id,
                "name": rule.name,
                "pillar": rule.pillar.value,
                "default_severity": rule.default_severity.value,
                "supports_check_sql": rule.supports_check_sql,
                "supports_check_sql_with_manifest": rule.supports_check_sql_with_manifest,
                "is_static": rule.is_static,
                "description": rule.description,
                "remediation": rule.remediation_template,
            }
            for rule in ordered
        ]
    }
    return json.dumps(payload, indent=indent, sort_keys=True, default=str) + "\n"

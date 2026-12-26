"""Snowflake scan, pruning, join and materialization policies."""

from collections import Counter
from collections.abc import Mapping
from typing import Any

from dbt_agent_gate.models.artifacts import ModelNode
from dbt_agent_gate.models.config import ConfigError, FinOpsConfig
from dbt_agent_gate.models.diagnostics import Finding, Pillar, Severity
from dbt_agent_gate.rules.base import Rule, RuleContext, RuleMetadata
from dbt_agent_gate.sql.ast import (
    JoinInfo,
    StarRef,
    find_distinct_unions,
    find_joins,
    find_non_sargable_predicates,
    find_redundant_top_level_order_by,
    find_star_projections,
    has_incremental_filter,
)


def _parse_severity(value: object, *, rule_id: str, param: str) -> Severity:
    if isinstance(value, str):
        try:
            return Severity(value)
        except ValueError as exc:
            raise ConfigError(
                f"Invalid severity {value!r} for {rule_id} param '{param}'. "
                f"Expected one of: {', '.join(s.value for s in Severity)}"
            ) from exc
    raise ConfigError(
        f"Invalid severity {value!r} for {rule_id} param '{param}'. "
        f"Expected one of: {', '.join(s.value for s in Severity)}"
    )


def is_large_table(model: ModelNode, finops: FinOpsConfig) -> bool:
    stats = model.stats
    tags = {tag.casefold() for tag in model.tags}
    tier = str(model.meta.get(finops.large_table_meta_key, "")).casefold()
    return (
        (stats.row_count is not None and stats.row_count >= finops.large_table_row_threshold)
        or (stats.bytes is not None and stats.bytes >= finops.large_table_bytes_threshold)
        or any(tag.casefold() in tags for tag in finops.large_table_tags)
        or any(tier == value.casefold() for value in finops.large_table_meta_values)
    )


class IncrementalFilter(Rule):
    metadata = RuleMetadata(
        "FINOPS-001",
        "Incremental Model Missing Incremental Filter Predicate",
        Pillar.FINOPS,
        Severity.ERROR,
        "Incremental runs must narrow the source scan.",
        "In '{model}', use is_incremental() to filter by the latest time in {{{{ this }}}}.",
        supports_check_sql=True,
    )

    def evaluate(
        self, context: RuleContext, effective_severity: Severity, params: Mapping[str, Any]
    ) -> list[Finding]:
        findings = []
        for model in context.models:
            cfg = model.config
            if cfg.materialized != "incremental" or (
                cfg.incremental_strategy == "microbatch" and cfg.event_time
            ):
                continue
            sql = context.sql[model.unique_id]
            if any(
                parsed.parse_warnings or not parsed.expressions
                for parsed in (sql.full_refresh, sql.incremental)
                if parsed is not None
            ):
                continue
            if not sql.rendered.has_is_incremental_call:
                message = "Incremental model has no is_incremental() call."
            elif sql.incremental is None or not has_incremental_filter(
                sql.full_refresh, sql.incremental
            ):
                message = "is_incremental() introduces no additional filter or limit."
            else:
                continue
            findings.append(self.build_finding(model, effective_severity, message))
        return findings


class MergeScope(Rule):
    metadata = RuleMetadata(
        "FINOPS-002",
        "Unscoped Incremental Merge",
        Pillar.FINOPS,
        Severity.WARNING,
        "Limit target scans on merges and require bounded clustering keys on large tables.",
        "On '{model}', {fix} to enable micro-partition pruning.",
        default_params={"large_table_severity": "error"},
    )

    def evaluate(
        self, context: RuleContext, effective_severity: Severity, params: Mapping[str, Any]
    ) -> list[Finding]:
        override = context.config.rules.get(self.metadata.rule_id)
        explicit_large = override is not None and "large_table_severity" in override.params
        parsed_large = _parse_severity(
            params["large_table_severity"],
            rule_id=self.metadata.rule_id,
            param="large_table_severity",
        )
        large_severity = (
            parsed_large
            if explicit_large
            else (Severity.ERROR if effective_severity == Severity.WARNING else effective_severity)
        )
        findings = []
        limit = context.config.finops.max_cluster_keys
        for model in context.models:
            cfg = model.config
            if cfg.materialized != "incremental" or not (
                cfg.incremental_strategy == "merge"
                or (cfg.incremental_strategy is None and cfg.unique_key)
            ):
                continue
            large = is_large_table(model, context.config.finops)
            severity = large_severity if large else effective_severity
            if not cfg.incremental_predicates:
                findings.append(
                    self.build_finding(
                        model,
                        severity,
                        "Merge is missing incremental_predicates.",
                        fix="define incremental_predicates on DBT_INTERNAL_DEST",
                    )
                )
            if large and not 1 <= len(cfg.cluster_by) <= limit:
                message = (
                    f"Large merge has {len(cfg.cluster_by)} cluster_by keys (maximum {limit})."
                    if cfg.cluster_by
                    else "Large merge is missing cluster_by."
                )
                findings.append(
                    self.build_finding(
                        model,
                        severity,
                        message,
                        fix=f"set cluster_by to between 1 and {limit} keys",
                    )
                )
        return findings


class StarProjection(Rule):
    metadata = RuleMetadata(
        "FINOPS-003",
        "SELECT * in Downstream Models",
        Pillar.FINOPS,
        Severity.ERROR,
        "Wildcard projections increase scanned columns and permit silent schema drift.",
        "Replace SELECT * in '{model}' with the explicit columns required downstream.",
        supports_check_sql=True,
        default_params={
            "allow_ephemeral": True,
            "allow_in_layers": ["staging"],
            "check_ctes": False,
            "layer_severities": {"intermediate": "warning"},
        },
    )

    def evaluate(
        self, context: RuleContext, effective_severity: Severity, params: Mapping[str, Any]
    ) -> list[Finding]:
        override = context.config.rules.get(self.metadata.rule_id)
        raw_layers = params["layer_severities"]
        if not isinstance(raw_layers, Mapping):
            raise ConfigError(
                f"Invalid layer_severities for {self.metadata.rule_id}: expected a mapping"
            )
        merged_layers = {
            layer: _parse_severity(
                value, rule_id=self.metadata.rule_id, param=f"layer_severities.{layer}"
            )
            for layer, value in raw_layers.items()
        }
        raw_explicit = override.params.get("layer_severities") if override is not None else None
        explicit_layers = (
            {layer: merged_layers[layer] for layer in raw_explicit if layer in merged_layers}
            if isinstance(raw_explicit, Mapping)
            else {}
        )
        findings = []
        for model in context.models:
            if model.layer in params["allow_in_layers"] or (
                params["allow_ephemeral"] and model.config.materialized == "ephemeral"
            ):
                continue
            if model.layer in explicit_layers:
                severity = explicit_layers[model.layer]
            elif effective_severity == Severity.ERROR:
                severity = merged_layers.get(model.layer, effective_severity)
            else:
                severity = effective_severity
            seen: set[tuple[StarRef, int]] = set()
            emitted = 0
            for query in context.sql[model.unique_id].queries():
                per_star: Counter[StarRef] = Counter()
                for star in find_star_projections(
                    query, include_ctes=bool(params["check_ctes"]), raw_sql=model.raw_code
                ):
                    key = (star, per_star[star])
                    per_star[star] += 1
                    if key in seen:
                        continue
                    seen.add(key)
                    findings.append(
                        self.build_finding(
                            model,
                            severity,
                            f"SELECT * projects all columns in {model.layer}.",
                            line=star.line,
                            discriminator=f"{star.qualifier}:{emitted}",
                        )
                    )
                    emitted += 1
        return findings


class NonSargablePredicate(Rule):
    metadata = RuleMetadata(
        "FINOPS-004",
        "Non-Sargable Predicate Defeating Micro-Partition Pruning",
        Pillar.FINOPS,
        Severity.WARNING,
        "Functions on filtered columns can prevent Snowflake partition pruning.",
        "Move {function} off '{column}' and compare the bare column to fixed bounds.",
        supports_check_sql=True,
        default_params={"flag_join_functions": False},
    )

    def evaluate(
        self, context: RuleContext, effective_severity: Severity, params: Mapping[str, Any]
    ) -> list[Finding]:
        findings = []
        sensitive = set(context.config.finops.sargable_sensitive_functions)
        for model in context.models:
            sql = context.sql[model.unique_id]
            seen: set[tuple[str, str, int]] = set()
            for query in sql.queries():
                for ref in find_non_sargable_predicates(
                    query,
                    sensitive,
                    flag_join_functions=bool(params["flag_join_functions"]),
                    raw_sql=model.raw_code,
                ):
                    key = (ref.column, ref.function, ref.line)
                    if key in seen:
                        continue
                    seen.add(key)
                    column = model.columns.get(ref.column)
                    findings.append(
                        self.build_finding(
                            model,
                            effective_severity,
                            f"{ref.function} on {ref.column} may block pruning.",
                            line=ref.line,
                            column=ref.column,
                            function=ref.function,
                            matches_cluster_key=ref.column in sql.cluster_columns,
                            column_data_type=column.data_type if column else None,
                        )
                    )
        return findings


def _unbounded(join: JoinInfo, flag_natural: bool) -> bool:
    if join.is_lateral_flatten:
        return False
    if join.is_cross:
        return not join.target_is_scalar_cte
    if join.is_comma_join:
        return not join.has_correlating_where
    if join.is_natural:
        return flag_natural
    if join.has_tautological_on:
        return not join.target_is_scalar_cte
    return not join.has_on and not join.has_using


class UnboundedJoin(Rule):
    metadata = RuleMetadata(
        "FINOPS-005",
        "Unbounded CROSS JOIN or Join Missing Predicate",
        Pillar.FINOPS,
        Severity.ERROR,
        "Unbounded joins can multiply rows and cause warehouse spilling.",
        "Add ON for '{target}' or suppress an intentional product with a reason.",
        supports_check_sql=True,
        default_params={"flag_natural_join": True},
    )

    def evaluate(
        self, context: RuleContext, effective_severity: Severity, params: Mapping[str, Any]
    ) -> list[Finding]:
        findings = []
        for model in context.models:
            seen: set[JoinInfo] = set()
            for query in context.sql[model.unique_id].queries():
                for join in find_joins(query, raw_sql=model.raw_code):
                    if join in seen or not _unbounded(join, params["flag_natural_join"]):
                        continue
                    seen.add(join)
                    kind = "CROSS JOIN" if join.is_cross else "JOIN"
                    reason = (
                        "uses an always-true join predicate"
                        if join.has_tautological_on
                        else "lacks an explicit predicate"
                    )
                    findings.append(
                        self.build_finding(
                            model,
                            effective_severity,
                            f"{kind} to {join.target_name} {reason}.",
                            line=join.line,
                            target=join.target_name,
                        )
                    )
        return findings


class RedundantOrder(Rule):
    metadata = RuleMetadata(
        "FINOPS-006",
        "Redundant ORDER BY Without LIMIT in Materialized Model",
        Pillar.FINOPS,
        Severity.WARNING,
        "Materialized output does not guarantee ordering for later queries.",
        "Remove the top-level ORDER BY from '{model}' or add LIMIT for a bounded result.",
        supports_check_sql=True,
    )

    def evaluate(
        self, context: RuleContext, effective_severity: Severity, params: Mapping[str, Any]
    ) -> list[Finding]:
        findings = []
        for model in context.models:
            if model.config.materialized not in (
                "table",
                "view",
                "incremental",
                "materialized_view",
            ):
                continue
            seen: set[int] = set()
            for query in context.sql[model.unique_id].queries():
                for order in find_redundant_top_level_order_by(query, raw_sql=model.raw_code):
                    if order.line in seen:
                        continue
                    seen.add(order.line)
                    findings.append(
                        self.build_finding(
                            model,
                            effective_severity,
                            "Top-level ORDER BY without LIMIT.",
                            line=order.line,
                        )
                    )
        return findings


class DistinctUnion(Rule):
    metadata = RuleMetadata(
        "FINOPS-007",
        "UNION Instead of UNION ALL",
        Pillar.FINOPS,
        Severity.WARNING,
        "Distinct unions require global duplicate elimination.",
        "Use UNION ALL in '{model}' unless global deduplication is required.",
        supports_check_sql=True,
    )

    def evaluate(
        self, context: RuleContext, effective_severity: Severity, params: Mapping[str, Any]
    ) -> list[Finding]:
        findings = []
        for model in context.models:
            seen: set[tuple[int, int]] = set()
            emitted = 0
            for query in context.sql[model.unique_id].queries():
                per_line: Counter[int] = Counter()
                for union in find_distinct_unions(query, raw_sql=model.raw_code):
                    key = (union.line, per_line[union.line])
                    per_line[union.line] += 1
                    if key in seen:
                        continue
                    seen.add(key)
                    findings.append(
                        self.build_finding(
                            model,
                            effective_severity,
                            "UNION performs global deduplication.",
                            line=union.line,
                            discriminator=str(emitted),
                        )
                    )
                    emitted += 1
        return findings


class ForcedRefresh(Rule):
    metadata = RuleMetadata(
        "FINOPS-008",
        "Forced Full Refresh on Incremental or Large Model",
        Pillar.FINOPS,
        Severity.ERROR,
        "Persisted full refresh can rebuild large tables on every run.",
        "Remove full_refresh: true from '{model}' and rebuild with --full-refresh as needed.",
    )

    def evaluate(
        self, context: RuleContext, effective_severity: Severity, params: Mapping[str, Any]
    ) -> list[Finding]:
        return [
            self.build_finding(model, effective_severity, "full_refresh: true forces a rebuild.")
            for model in context.models
            if model.config.full_refresh is True
            and (
                model.config.materialized == "incremental"
                or is_large_table(model, context.config.finops)
            )
        ]


FINOPS_RULES = (
    IncrementalFilter(),
    MergeScope(),
    StarProjection(),
    NonSargablePredicate(),
    UnboundedJoin(),
    RedundantOrder(),
    DistinctUnion(),
    ForcedRefresh(),
)

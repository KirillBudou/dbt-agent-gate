"""Run-local SQL analysis shared by the static rules."""

from abc import ABC, abstractmethod
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from functools import cache, cached_property
from typing import Any

from sqlglot import exp

from dbt_agent_gate.artifacts.loader import LoadedProject
from dbt_agent_gate.models.artifacts import (
    DbtProjectGraph,
    ModelNode,
    SourceNode,
    normalize_snowflake_identifier,
)
from dbt_agent_gate.models.diagnostics import (
    Finding,
    LineageHop,
    Location,
    Pillar,
    Severity,
    compute_finding_fingerprint,
)
from dbt_agent_gate.models.diagnostics import relative_path as relative_path
from dbt_agent_gate.sql.ast import (
    ParsedSql,
    extract_expression_columns,
    extract_sql_snippet,
    find_expression_line,
    parse_snowflake_sql,
)
from dbt_agent_gate.sql.jinja import RenderedSql, render_model_sql, select_analysis_sql
from dbt_agent_gate.sql.lineage import ProjectLineage, _has_render_stubs, trace_project_lineage
from dbt_agent_gate.sql.suppressions import SuppressionMap, parse_suppressions


@dataclass(frozen=True)
class RuleMetadata:
    rule_id: str
    name: str
    pillar: Pillar
    default_severity: Severity
    description: str
    remediation_template: str
    supports_check_sql: bool = False
    is_static: bool = True
    default_params: dict[str, Any] = field(default_factory=dict)
    supports_check_sql_with_manifest: bool = False


@dataclass(frozen=True)
class ModelSql:
    rendered: RenderedSql
    analysis: ParsedSql
    sentinel: ParsedSql
    full_refresh: ParsedSql
    incremental: ParsedSql | None
    incremental_sentinel: ParsedSql | None
    suppressions: SuppressionMap
    cluster_columns: frozenset[str]

    @classmethod
    def prepare(cls, model: ModelNode, graph: DbtProjectGraph, allow_wildcard: bool) -> "ModelSql":
        # Keep metadata-only models in the graph without rendering their source as SQL.
        raw = model.raw_code if model.is_sql else ""
        rendered = render_model_sql(raw, graph=graph, model=model)

        # Multiple variants often have identical text, especially for plain SQL.
        @cache
        def parse(sql: str) -> ParsedSql:
            return parse_snowflake_sql(sql, raw_sql=raw)

        return cls(
            rendered=rendered,
            analysis=parse(select_analysis_sql(model, rendered, graph=graph)),
            sentinel=parse(rendered.sentinel_sql),
            full_refresh=parse(rendered.full_refresh_sql),
            incremental=parse(rendered.incremental_sql)
            if rendered.incremental_sql is not None
            else None,
            incremental_sentinel=parse(rendered.incremental_sentinel_sql)
            if rendered.incremental_sentinel_sql is not None
            else None,
            suppressions=parse_suppressions(raw, allow_wildcard_ignore=allow_wildcard),
            cluster_columns=frozenset(
                col for key in model.config.cluster_by for col in extract_expression_columns(key)
            ),
        )

    @property
    def parse_failed(self) -> bool:
        # A valid compiled query can rescue an incomplete offline render.
        # Sentinel variants are synthetic and never decide the gate.
        if self.analysis.parse_failed:
            return True
        if self.analysis.sql != self.full_refresh.sql and self.analysis.expressions:
            return False
        return (
            self.rendered.parse_failed
            or self.full_refresh.parse_failed
            or (self.incremental is not None and self.incremental.parse_failed)
        )

    @staticmethod
    def _projections_for(parsed: ParsedSql | None) -> dict[str, exp.Expr]:
        """Map normalized output names to source expressions for one query variant."""
        outputs: dict[str, exp.Expr] = {}
        query = parsed.primary if parsed else None
        if isinstance(query, exp.Selectable):
            for item in query.selects:
                if item.is_star:
                    outputs.setdefault("*", item)
                elif isinstance(item, (exp.Alias, exp.Column)):
                    identifier = item.args["alias"] if isinstance(item, exp.Alias) else item.this
                    name = normalize_snowflake_identifier(
                        identifier.sql("snowflake", comments=False)
                    )
                    outputs.setdefault(name, item)
        return outputs

    @cached_property
    def _projection_maps(self) -> dict[str, dict[str, exp.Expr]]:
        return {
            "analysis": self._projections_for(self.analysis),
            "full_refresh": self._projections_for(self.full_refresh),
            "incremental": self._projections_for(self.incremental),
        }

    @cached_property
    def projections(self) -> dict[str, exp.Expr]:
        maps = self._projection_maps
        return maps["incremental"] | maps["full_refresh"] | maps["analysis"]

    def projection_line(self, column: str, *, branch: str | None = None) -> int:
        order = ["analysis", "full_refresh", "incremental"]
        if branch in ("incremental", "full_refresh"):
            order.remove(branch)
            order.insert(0, branch)
        for variant in order:
            projections = self._projection_maps[variant]
            item = projections.get(column, projections.get("*"))
            if item is not None:
                return find_expression_line(item, self.rendered.raw_code)
        return 1

    def sentinel_queries(self) -> Iterator[exp.Expr]:
        yield from self.sentinel.expressions
        delta = self.incremental_sentinel
        if delta is not None and delta is not self.sentinel:
            yield from delta.expressions

    def queries(self) -> Iterator[exp.Expr]:
        base, delta = self.analysis, self.incremental
        if self.rendered.has_is_incremental_call and delta is not None:
            if (
                self.full_refresh.primary is not None
                and delta.primary is not None
                and not _has_render_stubs(self.rendered)
            ):
                yield self.full_refresh.primary
                if delta is not self.full_refresh:
                    yield delta.primary
                return
            seen: list[ParsedSql] = []
            for parsed in (base, self.full_refresh, delta):
                if parsed.primary is not None and not any(parsed is prev for prev in seen):
                    seen.append(parsed)
                    yield parsed.primary
            return
        if base.primary is not None:
            yield base.primary
        if delta is not None and delta is not base and delta.primary is not None:
            yield delta.primary

    def warnings(self) -> Iterator[str]:
        yield from self.rendered.warnings
        yield from self.suppressions.warnings
        for parsed in (
            self.analysis,
            self.full_refresh,
            self.sentinel,
            self.incremental,
            self.incremental_sentinel,
        ):
            if parsed is not None:
                yield from parsed.parse_warnings


@dataclass(frozen=True)
class RuleContext(LoadedProject):
    check_sql: bool = False
    has_manifest_graph: bool = False

    @cached_property
    def models(self) -> tuple[ModelNode, ...]:
        return tuple(self.graph.models[uid] for uid in self.selected_model_ids)

    @cached_property
    def sql(self) -> dict[str, ModelSql]:
        return {
            m.unique_id: ModelSql.prepare(m, self.graph, self.config.allow_wildcard_ignore)
            for m in self.models
        }

    @cached_property
    def project_lineage(self) -> ProjectLineage:
        return trace_project_lineage(self.graph, self.mapping_schema, self.config.pii)


class Rule(ABC):
    metadata: RuleMetadata

    @abstractmethod
    def evaluate(
        self, context: RuleContext, effective_severity: Severity, params: Mapping[str, Any]
    ) -> list[Finding]:
        """Return unsuppressed findings for the selected resources."""

    def build_finding(
        self,
        node: ModelNode | SourceNode,
        severity: Severity,
        message: str,
        *,
        line: int = 1,
        lineage_trace: tuple[LineageHop, ...] = (),
        discriminator: str = "",
        **details: Any,
    ) -> Finding:
        rule = self.metadata
        path = relative_path(node.original_file_path)
        location = Location(file_path=path, start_line=line) if path else None
        raw = node.raw_code if isinstance(node, ModelNode) else ""
        return Finding(
            rule_id=rule.rule_id,
            rule_name=rule.name,
            pillar=rule.pillar,
            severity=severity,
            model_id=node.unique_id,
            model_name=node.name,
            message=message,
            remediation=rule.remediation_template.format(model=node.name, **details),
            location=location,
            sql_snippet=extract_sql_snippet(raw, line) if raw and location else None,
            lineage_trace=lineage_trace,
            metadata=details,
            fingerprint=compute_finding_fingerprint(
                rule.rule_id,
                node.unique_id,
                path or None,
                line if location else None,
                discriminator or message,
            ),
        )

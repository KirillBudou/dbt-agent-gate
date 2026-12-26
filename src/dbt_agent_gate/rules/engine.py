"""Run selected static checks and assemble a deterministic gate report."""

from collections import Counter
from collections.abc import Sequence
from copy import deepcopy
from time import perf_counter

from sqlglot.schema import MappingSchema

from dbt_agent_gate import __version__
from dbt_agent_gate.artifacts.loader import LoadedProject
from dbt_agent_gate.artifacts.schema_builder import _table, build_mapping_schema
from dbt_agent_gate.models.artifacts import (
    DbtProjectGraph,
    ModelConfig,
    ModelNode,
    normalized_relation_parts,
)
from dbt_agent_gate.models.config import ConfigError, GateConfig, load_config
from dbt_agent_gate.models.diagnostics import (
    Finding,
    GateReport,
    GateSummary,
    Pillar,
    Severity,
    gate_passed,
    sort_findings,
)
from dbt_agent_gate.sql.jinja import render_model_sql

from .base import RuleContext, relative_path
from .registry import RuleRegistry, build_default_registry

MATERIALIZATIONS = (
    "table",
    "view",
    "incremental",
    "ephemeral",
    "materialized_view",
    "dynamic_table",
)


def _resolve_ref(
    graph: DbtProjectGraph, name: str, package: str | None = None, version: str | None = None
) -> ModelNode | None:
    # Match render_model_sql's version selection and local-package preference.
    candidates = [
        m
        for m in graph.models.values()
        if m.name == name and (package is None or m.package_name == package)
    ]
    if version is not None:
        candidates = [m for m in candidates if m.version is not None and str(m.version) == version]
    else:
        candidates = [
            m
            for m in candidates
            if m.version is None
            or (m.latest_version is not None and str(m.version) == str(m.latest_version))
        ] or candidates
    return min(
        candidates, key=lambda m: (m.package_name != graph.project_name, m.unique_id), default=None
    )


def _graft_draft(graph: DbtProjectGraph, model: ModelNode) -> DbtProjectGraph:
    rendered = render_model_sql(model.raw_code, graph=graph, model=model)
    parents = {
        parent.unique_id
        for ref in rendered.ref_calls
        if (parent := _resolve_ref(graph, ref.model, ref.package, ref.version)) is not None
    }
    for call in rendered.source_calls:
        for source in graph.sources.values():
            if (source.source_name, source.name) == (call.source_name, call.table_name):
                parents.add(source.unique_id)
                break

    uid = model.unique_id
    parents.discard(uid)
    dependencies = tuple(sorted(parents))
    model = model.model_copy(update={"depends_on_nodes": dependencies})
    children = graph.child_map.copy()
    children.setdefault(uid, ())
    for key in parents | set(graph.parent_map.get(uid, ())):
        edges = set(children.get(key, ()))
        if key in parents:
            edges.add(uid)
        else:
            edges.discard(uid)
        children[key] = tuple(sorted(edges))
    return graph.model_copy(
        update={
            "models": graph.models | {uid: model},
            "parent_map": graph.parent_map | {uid: dependencies},
            "child_map": children,
            "relation_index": graph.relation_index | {model.fqn: uid},
        }
    )


def _draft_schema(
    graph: DbtProjectGraph, model: ModelNode, supplied: MappingSchema | None
) -> MappingSchema:
    inferred = build_mapping_schema(graph)
    if supplied is None or supplied.depth() != inferred.depth():
        return inferred
    # Keep caller-provided upstream types without retaining the old draft's outputs.
    parts = normalized_relation_parts(model.database, model.schema_name, model.alias)
    table = _table(parts, inferred.depth())
    columns = inferred.column_names(table, normalize=False)
    if not columns:
        return inferred  # MappingSchema.add_table keeps stale columns on an empty update.
    schema = deepcopy(supplied)
    schema.add_table(table, dict.fromkeys(columns, "UNKNOWN"), normalize=False)
    return schema


class RuleEngine:
    def __init__(self, registry: RuleRegistry | None = None) -> None:
        self.registry = registry or build_default_registry()

    def evaluate_project(
        self, loaded: LoadedProject, *, packs: Sequence[str] | None = None
    ) -> GateReport:
        return self._evaluate(
            RuleContext(
                graph=loaded.graph,
                config=loaded.config,
                selected_model_ids=loaded.selected_model_ids,
                selected_source_ids=loaded.selected_source_ids,
                mapping_schema=loaded.mapping_schema,
            ),
            packs,
        )

    def evaluate_sql(
        self,
        sql: str,
        *,
        config: GateConfig | None = None,
        model_name: str = "draft_model",
        file_path: str = "draft_model.sql",
        layer: str = "marts",
        materialized: str = "table",
        packs: Sequence[str] | None = None,
        graph: DbtProjectGraph | None = None,
        mapping_schema: MappingSchema | None = None,
    ) -> GateReport:
        materialized = materialized.strip().lower()
        if materialized not in MATERIALIZATIONS:
            raise ConfigError(
                f"Invalid materialized value {materialized!r}. "
                f"Choose from {', '.join(MATERIALIZATIONS)}"
            )
        has_manifest = graph is not None
        package = graph.project_name if graph is not None else "check_sql"
        existing = _resolve_ref(graph, model_name, package) if graph is not None else None
        if existing is not None and existing.resource_type != "model":
            existing = None
        uid = existing.unique_id if existing else f"model.{package}.{model_name}"
        model = ModelNode(
            unique_id=uid,
            package_name=package,
            name=model_name,
            alias=existing.alias if existing else model_name,
            database=existing.database if existing else None,
            schema_name=existing.schema_name if existing else "",
            version=existing.version if existing else None,
            latest_version=existing.latest_version if existing else None,
            original_file_path=relative_path(file_path) or "draft_model.sql",
            raw_code=sql,
            layer=layer,
            config=ModelConfig(materialized=materialized),
        )
        if graph is None:
            graph = DbtProjectGraph(
                dbt_schema_version="",
                dbt_version="",
                project_name=model.package_name,
                models={uid: model},
                sources={},
                tests={},
                exposures={},
                parent_map={uid: ()},
                child_map={uid: ()},
                relation_index={model.fqn: uid},
            )
            schema = MappingSchema(dialect="snowflake")
        else:
            graph = _graft_draft(graph, model)
            schema = _draft_schema(graph, model, mapping_schema)
        return self._evaluate(
            RuleContext(
                graph=graph,
                config=config or load_config(),
                selected_model_ids=(uid,),
                mapping_schema=schema,
                has_manifest_graph=has_manifest,
                check_sql=True,
            ),
            packs,
        )

    def _evaluate(self, context: RuleContext, packs: Sequence[str] | None) -> GateReport:
        start = perf_counter()
        config = context.config
        rule_configs = self.registry.resolve_configs(config)
        allowed = {p.value for p in Pillar if p != Pillar.EVAL}
        selected = allowed if packs is None else {pack.casefold() for pack in packs}
        if unknown := selected - allowed:
            raise ConfigError(f"Unknown static pack(s): {', '.join(sorted(unknown))}")

        warnings = list(context.graph.warnings)
        for uid, sql in context.sql.items():
            warnings.extend(f"{uid}: {warning}" for warning in sql.warnings())

        lineage_warnings: tuple[str, ...] = ()
        active: list[Finding] = []
        suppressed: list[Finding] = []
        for rule in self.registry.list_rules(static_only=True):
            meta = rule.metadata
            if meta.pillar not in selected:
                continue
            if context.check_sql and not (
                meta.supports_check_sql
                or (context.has_manifest_graph and meta.supports_check_sql_with_manifest)
            ):
                continue
            resolved = rule_configs[meta.rule_id]
            if not resolved.enabled:
                continue
            if meta.pillar == Pillar.PII and (not context.check_sql or context.has_manifest_graph):
                lineage_warnings = context.project_lineage.warnings
            for finding in rule.evaluate(context, resolved.severity, resolved.params):
                model_sql = context.sql.get(finding.model_id or "")
                # Line zero cannot match a line directive, only an ignore-file.
                line = finding.location.start_line if finding.location else 0
                matches = model_sql.suppressions.matches(finding.rule_id, line) if model_sql else ()
                if not matches:
                    active.append(finding)
                elif config.require_suppression_reason:
                    reasoned = next((m for m in matches if (m.reason or "").strip()), None)
                    if reasoned is not None:
                        suppressed.append(
                            finding.model_copy(
                                update={"suppressed": True, "suppression_reason": reasoned.reason}
                            )
                        )
                    else:
                        first = matches[0]
                        warnings.append(
                            f"{finding.model_id}: Line {first.directive.line}: suppression of "
                            f'{finding.rule_id} requires reason="..."'
                        )
                        active.append(finding)
                else:
                    match = matches[0]
                    suppressed.append(
                        finding.model_copy(
                            update={"suppressed": True, "suppression_reason": match.reason}
                        )
                    )

        counts = Counter(f.severity for f in active)
        by_pillar = {p: {s.value: 0 for s in Severity} for p in Pillar}
        for finding in active:
            by_pillar[finding.pillar][finding.severity.value] += 1
        parse_errors = sum(sql.parse_failed for sql in context.sql.values())
        summary = GateSummary(
            passed=gate_passed(active, config.fail_on, parse_errors),
            parse_error_count=parse_errors,
            fail_on=config.fail_on,
            models_scanned=len(context.models),
            sources_scanned=len(context.selected_source_ids)
            if context.selected_source_ids is not None
            else len(context.graph.sources),
            evals_executed=0,
            error_count=counts[Severity.ERROR],
            warning_count=counts[Severity.WARNING],
            info_count=counts[Severity.INFO],
            suppressed_count=len(suppressed),
            by_pillar=by_pillar,
            duration_ms=(perf_counter() - start) * 1000,
        )
        return GateReport(
            tool_version=__version__,
            project_name=context.graph.project_name,
            summary=summary,
            findings=sort_findings(active),
            suppressed_findings=sort_findings(suppressed),
            parse_warnings=tuple(dict.fromkeys((*warnings, *lineage_warnings))),
        )

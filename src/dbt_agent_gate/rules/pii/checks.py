"""PII propagation, masking, classification and clustering checks."""

import re
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from itertools import chain, pairwise
from typing import Any

from sqlglot import TokenType, exp

from dbt_agent_gate.artifacts.loader import eligible_source
from dbt_agent_gate.models.artifacts import (
    DbtProjectGraph,
    ModelNode,
    SourceNode,
    normalize_snowflake_identifier,
)
from dbt_agent_gate.models.config import PiiConfig
from dbt_agent_gate.models.diagnostics import Finding, Pillar, Severity
from dbt_agent_gate.rules.base import Rule, RuleContext, RuleMetadata
from dbt_agent_gate.sql.ast import _tokens, find_expression_line
from dbt_agent_gate.sql.jinja import render_model_sql
from dbt_agent_gate.sql.lineage import (
    _AGGREGATES,
    _SAFE,
    ColumnPiiStatus,
    _function,
    active_hook_masking_targets,
    has_pii_metadata,
    is_column_masked,
    is_governance_hook_target,
)


def _columns(context: RuleContext, model: ModelNode) -> dict[str, ColumnPiiStatus]:
    lineage = context.project_lineage.models[model.unique_id]
    # Unverified wildcard columns can also be present in the regular projection map.
    return lineage.columns | lineage.wildcard_pii_columns


def _active(status: ColumnPiiStatus) -> bool:
    return status.is_pii and status.classification not in _SAFE


def _branch_suffix(status: ColumnPiiStatus) -> str:
    return f" (in {status.branch} branch)" if status.branch else ""


class DroppedProtection(Rule):
    metadata = RuleMetadata(
        "PII-001",
        "PII Tag / Masking Lineage Dropped Downstream",
        Pillar.PII,
        Severity.ERROR,
        "Downstream PII must retain classification and required masking.",
        "Declare {missing} for '{column}' in schema.yml or hash it. Lineage: {trace}.",
        supports_check_sql_with_manifest=True,
        default_params={
            "require_tag_propagation": True,
            "masking_required_layers": ["intermediate", "marts"],
        },
    )

    def evaluate(
        self, context: RuleContext, effective_severity: Severity, params: Mapping[str, Any]
    ) -> list[Finding]:
        findings = []
        for model in context.models:
            for status in _columns(context, model).values():
                if not _active(status) or (
                    len(status.lineage_trace) <= 1 and not status.wildcard_unverified
                ):
                    continue
                missing = []
                if params["require_tag_propagation"] and not status.has_pii_metadata:
                    missing.append("PII metadata")
                if not status.is_masked and (
                    status.upstream_was_masked or model.layer in params["masking_required_layers"]
                ):
                    missing.append("a Snowflake masking policy")
                if missing:
                    details = " and ".join(missing)
                    trace = " -> ".join(
                        f"{hop.relation}.{hop.column}" for hop in status.lineage_trace
                    )
                    findings.append(
                        self.build_finding(
                            model,
                            effective_severity,
                            f"Inherited column {status.column} lacks {details}"
                            f"{_branch_suffix(status)}.",
                            line=context.sql[model.unique_id].projection_line(
                                status.column, branch=status.branch
                            ),
                            lineage_trace=status.lineage_trace,
                            column=status.column,
                            trace=trace,
                            missing=details,
                            **({"branch": status.branch} if status.branch else {}),
                        )
                    )
        return findings


class UnmaskedExposure(Rule):
    metadata = RuleMetadata(
        "PII-002",
        "Unmasked PII Exposed in Marts or BI Exposures",
        Pillar.PII,
        Severity.ERROR,
        "PII in marts and direct exposure inputs must be masked.",
        "Attach a masking policy to '{column}' in '{model}', hash it or remove it.",
        supports_check_sql_with_manifest=True,
        default_params={"target_layers": ["marts"], "exclude_schemas": []},
    )

    def evaluate(
        self, context: RuleContext, effective_severity: Severity, params: Mapping[str, Any]
    ) -> list[Finding]:
        exposed = {uid for e in context.graph.exposures.values() for uid in e.depends_on_nodes}
        excluded = {s.casefold() for s in params["exclude_schemas"]}
        return [
            self.build_finding(
                model,
                effective_severity,
                f"Exposed PII column {status.column} is unmasked{_branch_suffix(status)}.",
                line=context.sql[model.unique_id].projection_line(
                    status.column, branch=status.branch
                ),
                lineage_trace=status.lineage_trace,
                column=status.column,
                **({"branch": status.branch} if status.branch else {}),
            )
            for model in context.models
            if (model.layer in params["target_layers"] or model.unique_id in exposed)
            and model.schema_name.casefold() not in excluded
            for status in _columns(context, model).values()
            if _active(status) and not status.is_masked
        ]


def _has_model_wide_macro(model: ModelNode, graph: DbtProjectGraph, pii: PiiConfig) -> bool:
    macros = {name.casefold() for name in pii.masking_hook_macros}
    for hook in model.config.post_hooks:
        rendered = render_model_sql(hook.sql, graph=graph, model=model)
        if not rendered.full_refresh_sql:
            continue
        if any(
            name.casefold() in macros or any(part in macros for part in name.casefold().split("."))
            for name in rendered.executed_macro_calls
        ):
            return True
        tokens = _tokens(rendered.full_refresh_sql)
        # SQLGlot packs the argument of a Snowflake CALL into a single string token.
        calls = (
            _tokens(arg.text)
            for command, arg in pairwise(tokens)
            if command.token_type == TokenType.COMMAND and command.text.upper() == "CALL"
        )
        for statement in chain((tokens,), calls):
            if any(
                t.text.casefold() in macros and following.token_type == TokenType.L_PAREN
                for t, following in pairwise(statement)
            ):
                return True
    return False


class RefreshProtection(Rule):
    metadata = RuleMetadata(
        "PII-003",
        "Snowflake Full-Refresh Masking / Tag Strip Risk",
        Pillar.PII,
        Severity.WARNING,
        "CREATE OR REPLACE can strip policies, tags or grants from governed relations.",
        "Set copy_grants: true on '{model}'. Without grants, tables, incrementals and secure "
        "views can also reapply protection to every governed column via post-hook.",
        default_params={"check_views": True},
    )

    def evaluate(
        self, context: RuleContext, effective_severity: Severity, params: Mapping[str, Any]
    ) -> list[Finding]:
        findings = []
        pii = context.config.pii
        for model in context.models:
            cfg = model.config
            view = cfg.materialized == "view"
            if cfg.copy_grants or not (
                cfg.materialized in ("table", "incremental") or (view and params["check_views"])
            ):
                continue
            if not cfg.grants:
                governed_cols = {
                    key
                    for key, status in _columns(context, model).items()
                    if status.is_pii or status.is_masked
                } | {
                    key
                    for key, col in model.columns.items()
                    if has_pii_metadata(col, pii) or is_column_masked(model, key, pii)
                }
                if not governed_cols:
                    continue
                if not view or cfg.secure:
                    if _has_model_wide_macro(model, context.graph, pii):
                        continue
                    active_targets = active_hook_masking_targets(model, context.graph)
                    protected_cols = {
                        col
                        for col, kind, target in active_targets
                        if is_governance_hook_target(kind, target, pii)
                    }
                    if governed_cols.issubset(protected_cols):
                        continue
            findings.append(
                self.build_finding(
                    model,
                    effective_severity,
                    "Full refresh risks losing masking policies, tags or grants.",
                )
            )
        return findings


def _protected(
    item: exp.Expr,
    safe_functions: set[str],
    protected_column: Callable[[exp.Column], bool] | None = None,
) -> bool:
    """A hash or count protects only its own inputs, never a raw sibling branch."""
    found = False
    pending = [item]
    while pending:
        node = pending.pop()
        if isinstance(node, exp.Func) and _function(node) in safe_functions:
            found = True
        elif isinstance(node, exp.Star):
            return False
        elif isinstance(node, exp.Window):
            pending.append(node.this)
        elif isinstance(node, (exp.If, exp.Case)):
            # Conditions choose the output branch, they are not returned values.
            pending.extend(child for child in node.iter_expressions() if child is not node.this)
        elif isinstance(node, exp.Column):
            if protected_column is not None and protected_column(node):
                found = True
            else:
                return False
        else:
            pending.extend(node.iter_expressions())
    return found


@dataclass(frozen=True)
class _CteColumns:
    protected: frozenset[str] = frozenset()
    unprotected: frozenset[str] = frozenset()
    has_unknown: bool = False


def _select_source_map(
    select: exp.Select, cte_map: Mapping[str, _CteColumns]
) -> tuple[dict[str, str | None], bool]:
    alias_to_cte: dict[str, str | None] = {}
    has_unknown_source = False
    from_ = select.args.get("from_")
    sources: list[exp.Expr] = [from_.this] if from_ and from_.this else []
    sources.extend(j.this for j in select.args.get("joins") or () if j.this)
    if not sources:
        return alias_to_cte, True
    for src in sources:
        alias_expr = src.args.get("alias")
        alias = (
            normalize_snowflake_identifier(alias_expr.this.sql("snowflake", comments=False))
            if isinstance(alias_expr, exp.TableAlias) and alias_expr.this is not None
            else None
        )
        if (
            isinstance(src, exp.Table)
            and not src.db
            and not src.catalog
            and isinstance(src.this, exp.Identifier)
        ):
            table_name = normalize_snowflake_identifier(src.this.sql("snowflake", comments=False))
            key = alias or table_name
            if table_name in cte_map:
                alias_to_cte[key] = table_name
            else:
                alias_to_cte[key] = None
                has_unknown_source = True
        else:
            has_unknown_source = True
            if alias:
                alias_to_cte[alias] = None
    return alias_to_cte, has_unknown_source


def _make_protected_column_checker(
    select: exp.Select, cte_map: Mapping[str, _CteColumns]
) -> Callable[[exp.Column], bool]:
    alias_to_cte, has_unknown_source = _select_source_map(select, cte_map)
    referenced_ctes = tuple(cte_map[name] for name in alias_to_cte.values() if name is not None)

    def is_protected(col: exp.Column) -> bool:
        if col.find_ancestor(exp.Select) is not select:
            return False
        col_name = normalize_snowflake_identifier(col.this.sql("snowflake", comments=False))
        if col.table:
            qualifier = normalize_snowflake_identifier(
                col.args["table"].sql("snowflake", comments=False)
            )
            cte_name = alias_to_cte.get(qualifier)
            return cte_name is not None and col_name in cte_map[cte_name].protected
        if has_unknown_source or not referenced_ctes:
            return False
        if any(col_name in info.unprotected or info.has_unknown for info in referenced_ctes):
            return False
        return any(col_name in info.protected for info in referenced_ctes)

    return is_protected


def _collect_cte_map(
    query: exp.Expr, safe: set[str], outer_ctes: Mapping[str, _CteColumns]
) -> dict[str, _CteColumns]:
    cte_map = dict(outer_ctes)
    if isinstance(query, exp.Query):
        for cte in query.ctes:
            alias_expr = cte.args.get("alias")
            if not isinstance(alias_expr, exp.TableAlias) or alias_expr.this is None:
                continue
            cte_name = normalize_snowflake_identifier(
                alias_expr.this.sql("snowflake", comments=False)
            )
            cte_map[cte_name] = _analyze_cte_query(cte.this, safe, cte_map)
    return cte_map


def _output_name(item: exp.Expr) -> str:
    # SQLGlot's output_name alone loses the case sensitivity of quoted identifiers.
    identifier = item.args.get("alias") if isinstance(item, exp.Alias) else item.this
    if isinstance(identifier, exp.Identifier) and identifier.quoted:
        return identifier.sql("snowflake", comments=False)
    return item.output_name


def _iter_select_arms(
    root: exp.Selectable, safe: set[str], outer_ctes: Mapping[str, _CteColumns]
) -> Iterator[tuple[exp.Select, list[str], Mapping[str, _CteColumns]]]:
    root_ctes = _collect_cte_map(root, safe, outer_ctes)
    # A positional UNION gets its output names from the left arm, but any
    # arm can leak a raw value. BY NAME keeps each projection's own name.
    pending: list[tuple[exp.Selectable, list[str], Mapping[str, _CteColumns]]] = [
        (root, [_output_name(item) for item in root.selects], root_ctes)
    ]
    while pending:
        query, outputs, cte_map = pending.pop()
        local_ctes = _collect_cte_map(query, safe, cte_map) if query is not root else cte_map
        if isinstance(query, exp.Subquery) and isinstance(query.this, exp.Selectable):
            pending.append((query.this, outputs, local_ctes))
            continue
        if isinstance(query, exp.SetOperation):
            right = query.expression
            right_names = (
                [_output_name(item) for item in right.selects]
                if query.args.get("by_name")
                else outputs
            )
            pending.extend(((right, right_names, local_ctes), (query.this, outputs, local_ctes)))
            continue
        if isinstance(query, exp.Select):
            yield query, outputs, local_ctes


def _analyze_cte_query(
    query: exp.Expr, safe: set[str], outer_ctes: Mapping[str, _CteColumns]
) -> _CteColumns:
    while isinstance(query, exp.Subquery) and isinstance(query.this, exp.Selectable):
        query = query.this
    if not isinstance(query, exp.Selectable):
        return _CteColumns(has_unknown=True)
    protected: set[str] = set()
    unprotected: set[str] = set()
    has_unknown = False
    for arm, outputs, cte_map in _iter_select_arms(query, safe, outer_ctes):
        alias_to_cte, has_unknown_source = _select_source_map(arm, cte_map)
        checker = _make_protected_column_checker(arm, cte_map)
        for name, item in zip(outputs, arm.selects, strict=False):
            if item.is_star:
                star = item.this if isinstance(item, exp.Column) else item
                if isinstance(query, exp.SetOperation) or (
                    star.args.get("except_") or star.args.get("rename") or star.args.get("ilike")
                ):
                    has_unknown = True
                    continue
                if isinstance(item, exp.Column) and item.table:
                    qualifier = normalize_snowflake_identifier(
                        item.args["table"].sql("snowflake", comments=False)
                    )
                    cte_names: tuple[str | None, ...] = (alias_to_cte.get(qualifier),)
                elif has_unknown_source:
                    has_unknown = True
                    continue
                else:
                    cte_names = tuple(alias_to_cte.values())
                for cte_name in cte_names:
                    if cte_name is None:
                        has_unknown = True
                    else:
                        info = cte_map[cte_name]
                        protected.update(info.protected)
                        unprotected.update(info.unprotected)
                        has_unknown = has_unknown or info.has_unknown
                continue
            if not name:
                continue
            norm = normalize_snowflake_identifier(name)
            if _protected(item, safe, checker):
                protected.add(norm)
            else:
                unprotected.add(norm)
    return _CteColumns(
        protected=(
            frozenset()
            if has_unknown and isinstance(query, exp.SetOperation)
            else frozenset(protected - unprotected)
        ),
        unprotected=frozenset(unprotected),
        has_unknown=has_unknown,
    )


def _protected_outputs(
    context: RuleContext, model: ModelNode, statuses: dict[str, ColumnPiiStatus]
) -> tuple[frozenset[str], dict[str, str]]:
    """Find protected outputs and the branch responsible for each one-sided leak."""
    sql = context.sql[model.unique_id]
    queries = tuple(sql.queries())
    safe = _AGGREGATES | {f.upper() for f in context.config.pii.anonymization_functions}
    infos = [_analyze_cte_query(query, safe, {}) for query in queries]
    all_protected = frozenset(key for info in infos for key in info.protected)
    protected = frozenset(
        key
        for key in all_protected
        if all(
            key not in info.unprotected and (key in info.protected or not info.has_unknown)
            for info in infos
        )
    )
    # A single lineage witness cannot establish protection across different projections.
    if len(queries) == 1:
        protected |= frozenset(k for k, s in statuses.items() if s.classification in _SAFE)
        # A single UNION may have lineage paths only for its protected arm.
        if isinstance(queries[0].unnest(), exp.SetOperation):
            protected -= infos[0].unprotected
    branches: dict[str, str] = {}
    if sql.incremental is not None and sql.incremental is not sql.full_refresh:
        full = delta = _CteColumns()
        for query, info in zip(queries, infos, strict=True):
            if query is sql.full_refresh.primary:
                full = info
            if query is sql.incremental.primary:
                delta = info
        branches.update(dict.fromkeys(delta.unprotected - full.unprotected, "incremental"))
        branches.update(dict.fromkeys(full.unprotected - delta.unprotected, "full_refresh"))
        for key in all_protected - protected:
            if key in full.protected and delta.has_unknown:
                branches[key] = "incremental"
            elif key in delta.protected and full.has_unknown:
                branches[key] = "full_refresh"
    return protected, branches


def _draft_columns(context: RuleContext, model: ModelNode) -> Iterator[tuple[str, int]]:
    safe = _AGGREGATES | {f.upper() for f in context.config.pii.anonymization_functions}
    reported: set[str] = set()
    for primary in context.sql[model.unique_id].queries():
        if not isinstance(primary, exp.Selectable):
            continue
        for query, outputs, cte_map in _iter_select_arms(primary, safe, {}):
            checker = _make_protected_column_checker(query, cte_map)
            for name, item in zip(outputs, query.selects, strict=False):
                if not name or item.is_star:
                    continue
                normalized = normalize_snowflake_identifier(name)
                if normalized not in reported and not _protected(item, safe, checker):
                    reported.add(normalized)
                    yield name, find_expression_line(item, model.raw_code)


def _candidates(context: RuleContext) -> Iterator[tuple[ModelNode | SourceNode, str, int]]:
    if context.check_sql:
        for model in context.models:
            statuses = _columns(context, model) if context.has_manifest_graph else {}
            protected = _protected_outputs(context, model, statuses)[0] if statuses else frozenset()
            for name, line in _draft_columns(context, model):
                key = normalize_snowflake_identifier(name)
                status = statuses.get(key)
                if key not in protected and not (status and (status.is_pii or status.is_masked)):
                    yield model, name, line
        return
    selected = set(context.selected_source_ids) if context.selected_source_ids is not None else None
    sources = (
        source
        for uid, source in context.graph.sources.items()
        if (selected is None or uid in selected)
        and eligible_source(source, context.graph, context.config)
    )
    for node in chain[ModelNode | SourceNode](sources, context.models):
        statuses = _columns(context, node) if isinstance(node, ModelNode) else {}
        protected, branches = (
            _protected_outputs(context, node, statuses)
            if isinstance(node, ModelNode)
            else (frozenset(), {})
        )
        for key, column in node.columns.items():
            if has_pii_metadata(column, context.config.pii) or column.meta.get("pii") is False:
                continue
            if key in protected:
                continue
            line = 1
            if isinstance(node, ModelNode):
                status = statuses.get(key)
                branch = branches.get(key, status.branch if status else None)
                line = context.sql[node.unique_id].projection_line(key, branch=branch)
            yield node, column.name, line

        if isinstance(node, ModelNode) and statuses.keys() - node.columns.keys():
            sql = context.sql[node.unique_id]
            for key, status in statuses.items():
                if (
                    key not in node.columns
                    and key not in protected
                    and not (status.is_pii or status.is_masked)
                ):
                    branch = branches.get(key, status.branch)
                    yield node, status.column, sql.projection_line(key, branch=branch)


class SuspectedPii(Rule):
    metadata = RuleMetadata(
        "PII-004",
        "Untagged Suspected PII Column",
        Pillar.PII,
        Severity.WARNING,
        "Sensitive-looking names require explicit classification.",
        "Tag and mask '{column}' or set meta: {{pii: false}} if non-sensitive.",
        supports_check_sql=True,
    )

    def evaluate(
        self, context: RuleContext, effective_severity: Severity, params: Mapping[str, Any]
    ) -> list[Finding]:
        pii = context.config.pii
        suffixes = tuple(s.casefold() for s in pii.heuristic_ignore_suffixes)
        prefixes = tuple(p.casefold() for p in pii.heuristic_ignore_prefixes)
        findings = []
        for node, name, line in _candidates(context):
            normalized = normalize_snowflake_identifier(name)
            column = node.columns.get(normalized)
            if column is not None:
                normalized = column.normalized_name
            folded = normalized.casefold()
            if folded.startswith(prefixes) or folded.endswith(suffixes):
                continue
            for pattern in pii.heuristic_column_patterns:
                if re.search(pattern, normalized, re.IGNORECASE):
                    findings.append(
                        self.build_finding(
                            node,
                            effective_severity,
                            f"Untagged column '{name}' matches PII pattern '{pattern}'.",
                            line=line,
                            column=name,
                            pattern=pattern,
                        )
                    )
                    break
        return findings


class PiiClustering(Rule):
    metadata = RuleMetadata(
        "PII-005",
        "Raw Unmasked PII Column in cluster_by Key",
        Pillar.PII,
        Severity.WARNING,
        "Sensitive clustering expressions can expose PII in warehouse metadata.",
        "Replace '{column}' in cluster_by on '{model}' with a surrogate key or timestamp.",
    )

    def evaluate(
        self, context: RuleContext, effective_severity: Severity, params: Mapping[str, Any]
    ) -> list[Finding]:
        findings = []
        for model in context.models:
            statuses = _columns(context, model)
            for key in sorted(context.sql[model.unique_id].cluster_columns):
                status = statuses.get(key)
                column = model.columns.get(key)
                if (status and _active(status)) or (
                    column and has_pii_metadata(column, context.config.pii)
                ):
                    findings.append(
                        self.build_finding(
                            model,
                            effective_severity,
                            f"cluster_by references PII column {key}.",
                            column=key,
                            lineage_trace=status.lineage_trace if status else (),
                        )
                    )
        return findings


PII_RULES = (
    DroppedProtection(),
    UnmaskedExposure(),
    RefreshProtection(),
    SuspectedPii(),
    PiiClustering(),
)

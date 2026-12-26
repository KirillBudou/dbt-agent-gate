"""Column-level PII provenance across the local dbt graph."""

import re
from collections.abc import Iterable, Iterator, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, field, replace
from fnmatch import fnmatchcase
from itertools import chain
from typing import Literal

from pydantic import BaseModel, ConfigDict
from sqlglot import exp, parse_one
from sqlglot.errors import SqlglotError
from sqlglot.lineage import Node, lineage
from sqlglot.optimizer.normalize_identifiers import normalize_identifiers
from sqlglot.optimizer.qualify import qualify
from sqlglot.optimizer.scope import Scope, build_scope, find_all_in_scope, traverse_scope
from sqlglot.schema import MappingSchema

from dbt_agent_gate.artifacts.schema_builder import _topological_order
from dbt_agent_gate.models.artifacts import (
    ColumnNode,
    DbtProjectGraph,
    ModelNode,
    SourceNode,
    format_relation_key,
    normalize_snowflake_identifier,
    normalized_relation_parts,
)
from dbt_agent_gate.models.config import PiiConfig
from dbt_agent_gate.models.diagnostics import LineageHop

from .ast import extract_hook_masking_targets, parse_snowflake_sql
from .jinja import RenderedSql, _rewrite_dbt_ctes, render_model_sql, select_analysis_sql

_Branch = Literal["full_refresh", "incremental"]
_Classification = Literal[
    "source_pii", "passthrough", "transformed_pii", "aggregated", "anonymized", "masked"
]
_SAFE = {"aggregated", "anonymized"}
_AGGREGATES = {"COUNT", "APPROX_COUNT_DISTINCT", "HLL", "GROUPING", "EXISTS"}
_TRACE_ERRORS = (SqlglotError, ValueError, KeyError, IndexError, RecursionError)


class ColumnPiiStatus(BaseModel):
    model_config = ConfigDict(frozen=True)

    node_id: str
    relation: str
    column: str
    is_pii: bool
    is_masked: bool
    has_pii_metadata: bool
    classification: _Classification | None
    upstream_was_masked: bool
    wildcard_unverified: bool = False
    lineage_trace: tuple[LineageHop, ...] = ()
    expression: str | None = None
    branch: _Branch | None = None


class ModelLineage(BaseModel):
    model_config = ConfigDict(frozen=True)

    model_id: str
    relation: str
    columns: dict[str, ColumnPiiStatus]
    wildcard_pii_columns: dict[str, ColumnPiiStatus]
    warnings: tuple[str, ...] = ()


class ProjectLineage(BaseModel):
    model_config = ConfigDict(frozen=True)

    sources: dict[str, dict[str, ColumnPiiStatus]]
    models: dict[str, ModelLineage]
    warnings: tuple[str, ...] = ()

    def get_model(self, model_id_or_name: str) -> ModelLineage | None:
        if model_id_or_name in self.models:
            return self.models[model_id_or_name]
        return next(
            (m for uid, m in self.models.items() if uid.split(".")[2:3] == [model_id_or_name]), None
        )


def _matches(value: object, allowed: object) -> bool:
    if isinstance(value, str) and isinstance(allowed, str):
        return value.casefold() == allowed.casefold()
    return type(value) is type(allowed) and value == allowed


def has_pii_metadata(column: ColumnNode, pii_config: PiiConfig) -> bool:
    tags = {tag.casefold() for tag in column.tags}
    if any(tag.casefold() in tags for tag in pii_config.pii_tags):
        return True
    for key, allowed in pii_config.pii_meta_keys.items():
        if key in column.meta:
            value = column.meta[key]
            if (not allowed and value) or any(_matches(value, v) for v in allowed):
                return True
    return False


def is_column_masked(
    node: ModelNode | SourceNode,
    column_name: str,
    pii_config: PiiConfig,
    *,
    hook_masked_columns: AbstractSet[str] = frozenset(),
) -> bool:
    name = (
        column_name
        if column_name in node.columns or column_name in hook_masked_columns
        else normalize_snowflake_identifier(column_name)
    )
    if name in hook_masked_columns:
        return True
    column = node.columns.get(name)
    if not column:
        return False
    tags = {tag.casefold() for tag in column.tags}
    return bool(
        column.policy_tags
        or any(column.meta.get(k) for k in pii_config.masking_meta_keys)
        or any(tag.casefold() in tags for tag in pii_config.masking_tags)
    )


@dataclass(frozen=True)
class _Path:
    origin: ColumnPiiStatus
    kind: _Classification = "passthrough"
    unverified: bool = False
    # Keep wildcard evidence through CTEs, even if SQLGlot finds an explicit sibling.
    nested_star: bool = field(default=False, compare=False)


@dataclass(frozen=True)
class _Output:
    expression: exp.Expr
    paths: tuple[_Path, ...]
    missing_from_schema: bool = False
    safe_star_only: bool = False

    @classmethod
    def combine(cls, items: Sequence["_Output"]) -> "_Output":
        return cls(
            items[0].expression,
            tuple(path for item in items for path in item.paths),
            safe_star_only=all(item.safe_star_only for item in items),
        )


def _function(func: exp.Func) -> str:
    if isinstance(func, exp.Anonymous):
        return func.name.upper()
    if isinstance(func, exp.SHA):
        return "SHA1"
    if isinstance(func, exp.ApproxDistinct):
        return "APPROX_COUNT_DISTINCT"
    return func.sql_name().upper()


def _protection(expression: exp.Expr, leaf: exp.Expr, hashes: set[str]) -> _Classification | None:
    """Check only the functions enclosing this input within its projection."""
    kind: _Classification | None = None
    current: exp.Expr | None = leaf
    while current is not None:
        if isinstance(current, exp.Func):
            name = _function(current)
            if name in _AGGREGATES:
                return "aggregated"
            if name in hashes:
                kind = "anonymized"
        if current is expression:
            break
        current = current.parent
    return kind


def _through(path: _Path, expression: exp.Expr, leaf: exp.Expr, hashes: set[str]) -> _Path:
    kind = path.kind
    if kind != "aggregated":
        kind = _protection(expression, leaf, hashes) or kind
    if kind == "passthrough" and not isinstance(expression.unalias().unnest(), exp.Column):
        kind = "transformed_pii"
    return _Path(path.origin, kind, path.unverified, path.nested_star or isinstance(leaf, exp.Star))


def _status(
    node: ModelNode | SourceNode,
    name: str,
    config: PiiConfig,
    hooks: AbstractSet[str],
    output: _Output | None = None,
    branch: _Branch | None = None,
) -> ColumnPiiStatus:
    column = node.columns.get(name)
    metadata = column is not None and has_pii_metadata(column, config)
    masked = is_column_masked(node, format_relation_key((name,)), config, hook_masked_columns=hooks)
    paths = output.paths if output else ()
    leaks = [p for p in paths if p.kind not in _SAFE]
    active = bool(leaks or metadata)
    expression = output.expression.sql("snowflake", comments=False) if output else None
    kind: _Classification | None = None
    trace: tuple[LineageHop, ...] = ()
    if active and masked:
        kind = "masked"
    elif leaks:
        kind = (
            "transformed_pii" if any(p.kind == "transformed_pii" for p in leaks) else "passthrough"
        )
    elif metadata:
        kind = "source_pii"
    elif paths:
        kind = "aggregated" if any(p.kind == "aggregated" for p in paths) else "anonymized"
    elif output and output.safe_star_only:
        # COUNT(*) and HASH(*) stay safe even without a known source column.
        expr = output.expression.unalias().unnest()
        kind = _protection(expr, expr, {f.upper() for f in config.anonymization_functions})
    if kind:
        if paths:
            # A single trace represents the strongest evidence, independent of set iteration.
            witness = min(
                leaks or paths,
                key=lambda p: (
                    p.kind != kind,
                    not p.origin.is_masked,
                    p.origin.node_id,
                    p.origin.column,
                ),
            )
            trace = witness.origin.lineage_trace
        trace = (
            *trace,
            LineageHop(
                node_id=node.unique_id,
                relation=node.fqn,
                column=name,
                classification=kind,
                expression=expression,
            ),
        )
    return ColumnPiiStatus(
        node_id=node.unique_id,
        relation=node.fqn,
        column=name,
        is_pii=active,
        is_masked=masked,
        has_pii_metadata=metadata,
        classification=kind,
        upstream_was_masked=any(p.origin.is_masked for p in leaks),
        wildcard_unverified=any(p.unverified for p in leaks),
        lineage_trace=trace,
        expression=expression,
        branch=branch,
    )


def _merge_variants(variants: list[ColumnPiiStatus]) -> ColumnPiiStatus:
    if len(variants) == 1 and variants[0].branch is None:
        return variants[0]
    active = [s for s in variants if s.is_pii and s.classification not in _SAFE]
    if not active:
        return variants[0].model_copy(update={"branch": None})
    # Stable ties follow query order. Compiled fallback evidence has no branch of its own.
    winner = min(
        active,
        key=lambda s: (s.is_masked, s.classification not in ("passthrough", "transformed_pii")),
    )
    branches = [
        s.branch for s in active if s.branch is not None and s.is_masked == winner.is_masked
    ]
    return winner.model_copy(
        update={
            "branch": branches[0] if len(branches) == 1 else None,
            "upstream_was_masked": any(s.upstream_was_masked for s in active),
            "wildcard_unverified": any(s.wildcard_unverified for s in active),
        }
    )


def _like(name: str, pattern: str) -> bool:
    # ILIKE has only two pattern characters. Quote fnmatch's extra metacharacters.
    glob = pattern.upper().translate(
        str.maketrans({"*": "[*]", "?": "[?]", "[": "[[]", "%": "*", "_": "?"})
    )
    return fnmatchcase(name.upper(), glob)


def _expand_star(
    star: exp.Star, sources: dict[str, dict[str, _Output]], incomplete_sources: set[str]
) -> tuple[list[tuple[str, _Output]], bool]:
    qualifier = star.parent.table if isinstance(star.parent, exp.Column) else ""
    aliases = [qualifier] if qualifier else list(sources)
    incomplete = not aliases or any(a not in sources or a in incomplete_sources for a in aliases)
    excluded = {c.name for c in star.args.get("except_") or ()}
    pattern = star.args.get("ilike")
    columns = [
        (name, origin)
        for alias in aliases
        for name, origin in sources.get(alias, {}).items()
        if name not in excluded and (not pattern or _like(name, pattern.name))
    ]
    return columns, incomplete


def hook_targets_model(
    table_relation: str | None, model: ModelNode, graph: DbtProjectGraph
) -> bool:
    if not table_relation:
        return False
    if table_relation == model.fqn:
        return True
    resolved = graph.relation_index.get(table_relation)
    if resolved is not None:
        return resolved == model.unique_id
    try:
        parsed = parse_one(table_relation, into=exp.Table, read="snowflake")
    except SqlglotError:
        return False
    parts = normalized_relation_parts(*(p.sql("snowflake", comments=False) for p in parsed.parts))
    node_parts = normalized_relation_parts(model.database, model.schema_name, model.alias)
    if not parts or len(parts) > len(node_parts) or node_parts[-len(parts) :] != parts:
        return False
    matches = [
        candidate.unique_id
        for candidate in chain[ModelNode | SourceNode](
            graph.models.values(), graph.sources.values()
        )
        if (
            cand_parts := normalized_relation_parts(
                candidate.database,
                candidate.schema_name,
                candidate.alias if isinstance(candidate, ModelNode) else candidate.identifier,
            )
        )
        and len(parts) <= len(cand_parts)
        and cand_parts[-len(parts) :] == parts
    ]
    return matches == [model.unique_id]


def active_hook_masking_targets(
    model: ModelNode, graph: DbtProjectGraph, *, incremental: bool = False
) -> set[tuple[str, str, str]]:
    """Replay hooks in order, tracking each tag independently of the masking policy."""
    active_targets: set[tuple[str, str, str]] = set()
    for hook in model.config.post_hooks:
        rendered = render_model_sql(hook.sql, graph=graph, model=model)
        hook_sql = (
            rendered.incremental_sql
            if incremental and rendered.incremental_sql is not None
            else rendered.full_refresh_sql
        )
        if not hook_sql.strip():
            if rendered.has_is_incremental_call:
                continue
            hook_sql = hook.sql
        for target in extract_hook_masking_targets(hook_sql):
            if not hook_targets_model(target.table_relation, model, graph):
                continue
            key = (
                target.column,
                target.kind,
                "" if target.kind == "masking_policy" else target.target_name,
            )
            if target.action == "set":
                active_targets.add(key)
            else:
                active_targets.discard(key)
    return active_targets


_TAG_PART = re.compile(r'\s*("(?:[^"]|"")*"|[a-zA-Z_][a-zA-Z_0-9$]*)\s*')


def _tag_parts(name: str) -> tuple[str, ...]:
    # A normalized quoted keyword (e.g. "WHERE") is not a parseable bare table.
    parts = []
    pos = 0
    while match := _TAG_PART.match(name, pos):
        parts.append(normalize_snowflake_identifier(match[1]))
        pos = match.end()
        if pos == len(name):
            return tuple(parts)
        if name[pos] != ".":
            break
        pos += 1
    return ()


def _matches_tag_list(target_name: str, allowed_tags: Iterable[str]) -> bool:
    target = _tag_parts(target_name)
    return any(target[-len(parts) :] == parts for tag in allowed_tags if (parts := _tag_parts(tag)))


def is_masking_hook_target(kind: str, target_name: str, pii_config: PiiConfig) -> bool:
    if kind != "tag":
        return kind == "masking_policy"
    return _matches_tag_list(target_name, pii_config.masking_tags)


def is_governance_hook_target(kind: str, target_name: str, pii_config: PiiConfig) -> bool:
    if kind != "tag":
        return kind == "masking_policy"
    return _matches_tag_list(target_name, (*pii_config.masking_tags, *pii_config.pii_tags))


_JINJA_BLOCK = re.compile(r"\{\{.*?\}\}|\{%.*?%\}", re.DOTALL)
_STUB_CONTEXT = re.compile(r"\b(?:target|flags|execute)\b")


def _has_render_stubs(rendered: RenderedSql) -> bool:
    # var(), env_var() and stubbed dbt context can change a branch without a SQL placeholder.
    return (
        bool(rendered.warnings)
        or "__dbt_stub_" in rendered.full_refresh_sql + (rendered.incremental_sql or "")
        or any(call.name in ("var", "env_var") for call in rendered.macro_calls)
        or any(_STUB_CONTEXT.search(block) for block in _JINJA_BLOCK.findall(rendered.raw_code))
    )


class _Tracer:
    def __init__(self, graph: DbtProjectGraph, schema: MappingSchema, config: PiiConfig) -> None:
        self.graph = graph
        self.schema = schema
        self.config = config
        self.hashes = {name.upper() for name in config.anonymization_functions}
        self.known: dict[str, dict[str, ColumnPiiStatus]] = {}
        self.warnings: list[str] = []

    def _resolve(self, table: exp.Table) -> Iterator[str]:
        parts = tuple(p.name for p in table.parts)
        relation = format_relation_key(parts)
        uid = self.graph.relation_index.get(relation)
        if uid:
            yield uid
            return
        # M1 omits ambiguous suffixes. Keep all matching origins conservatively.
        candidates = []
        for node in chain[ModelNode | SourceNode](
            self.graph.sources.values(), self.graph.models.values()
        ):
            name = node.alias if isinstance(node, ModelNode) else node.identifier
            if (
                normalized_relation_parts(node.database, node.schema_name, name)[-len(parts) :]
                == parts
            ):
                candidates.append(node.unique_id)
        if candidates:
            self.warnings.append(f"Ambiguous relation {relation}: {', '.join(sorted(candidates))}")
            yield from sorted(candidates)

    def _table(self, table: exp.Table) -> dict[str, _Output]:
        try:
            names = self.schema.column_names(table)
        except _TRACE_ERRORS as exc:
            self.warnings.append(str(exc))
            names = []
        result = {name: _Output(exp.column(name), ()) for name in names}
        for uid in self._resolve(table):
            for name, status in self.known.get(uid, {}).items():
                if status.is_pii:
                    previous = result.get(name)
                    paths = previous.paths if previous else ()
                    result[name] = _Output(
                        exp.column(name), (*paths, _Path(status)), name not in names
                    )
        return result

    def _scope_outputs(self, query: exp.Expr) -> dict[str, _Output]:
        """Independent bottom-up scope trace for unresolved lineage nodes and partial stars."""
        outputs: dict[Scope, dict[str, _Output]] = {}
        incomplete_scopes: set[Scope] = set()
        # Only top-level stars can change the positions of a UNION arm's outputs.
        incomplete_star_scopes: set[Scope] = set()
        result: dict[str, _Output] = {}
        for scope in traverse_scope(query):
            result = outputs[scope] = {}
            if scope.set_operation_scopes:
                arms = [outputs[s] for s in scope.set_operation_scopes]
                by_name = bool(scope.expression.args.get("by_name"))
                incomplete = [s in incomplete_star_scopes for s in scope.set_operation_scopes]
                if any(s in incomplete_scopes for s in scope.set_operation_scopes):
                    incomplete_scopes.add(scope)
                if any(incomplete):
                    incomplete_star_scopes.add(scope)
                if by_name or all(incomplete):
                    for name in dict.fromkeys(n for arm in arms for n in arm):
                        matching = [arm[name] for arm in arms if name in arm]
                        result[name] = _Output.combine(matching)
                else:
                    complete_arms = [
                        arm for arm, inc in zip(arms, incomplete, strict=True) if not inc
                    ]
                    base = complete_arms[0]
                    unknown_positions = any(incomplete)
                    for name, pair in zip(
                        base,
                        zip(*(arm.values() for arm in complete_arms), strict=False),
                        strict=False,
                    ):
                        combined = _Output.combine(pair)
                        # An unresolved arm may contribute a raw value at any position.
                        if unknown_positions and combined.safe_star_only:
                            combined = replace(combined, safe_star_only=False)
                        result[name] = combined
                    for arm, inc in zip(arms, incomplete, strict=True):
                        if not inc:
                            continue
                        for name, item in arm.items():
                            prior = result.get(name)
                            marked = tuple(replace(p, unverified=True) for p in item.paths)
                            if prior is not None:
                                result[name] = _Output(prior.expression, prior.paths + marked)
                            elif any(p.origin.is_pii for p in marked):
                                result[name] = _Output(item.expression, marked)
                continue
            if not isinstance(scope.expression, exp.Select):
                continue
            sources = {}
            incomplete_sources: set[str] = set()
            for alias, (_, src) in scope.selected_sources.items():
                if isinstance(src, Scope):
                    base_cols = outputs.get(src, {})
                    parent = src.expression.parent
                    if isinstance(parent, (exp.CTE, exp.Subquery)):
                        alias_expr = parent.args.get("alias")
                        if isinstance(alias_expr, exp.TableAlias) and alias_expr.columns:
                            names = iter(col.name for col in alias_expr.columns)
                            base_cols = {next(names, name): col for name, col in base_cols.items()}
                    if src in incomplete_scopes:
                        incomplete_sources.add(alias)
                    pivots = parent.args.get("pivots") if isinstance(parent, exp.Subquery) else None
                elif isinstance(src, exp.Table):
                    base_cols = self._table(src)
                    pivots = src.args.get("pivots")
                else:
                    base_cols = {}
                    pivots = None
                if not base_cols or any(col.missing_from_schema for col in base_cols.values()):
                    incomplete_sources.add(alias)
                sources[alias] = self._apply_pivots(base_cols, pivots) if pivots else base_cols
            subquery_map = {
                sub.expression.parent: sub
                for sub in scope.subquery_scopes
                if isinstance(sub.expression.parent, exp.Subquery)
            }
            for item in scope.expression.expressions:
                star = item.this if isinstance(item, exp.Column) else item
                if isinstance(star, exp.Star):
                    expanded, partial = _expand_star(star, sources, incomplete_sources)
                    if partial:
                        incomplete_scopes.add(scope)
                        incomplete_star_scopes.add(scope)
                    rename = {c.this.name: c.alias for c in star.args.get("rename") or ()}
                    replaced = {c.alias: c for c in star.args.get("replace") or () if c.alias}
                    for name, origin in expanded:
                        output_name = rename.get(name, name)
                        prior = result.get(output_name)
                        if name in replaced:
                            rep_item = replaced[name]
                            rep_paths: list[_Path] = []
                            for col in find_all_in_scope(rep_item, exp.Column):
                                if isinstance(col.this, exp.Star) or col.find_ancestor(exp.Star):
                                    continue
                                for alias, cols in sources.items():
                                    if (not col.table or col.table == alias) and col.name in cols:
                                        rep_paths.extend(
                                            _through(p, rep_item, col, self.hashes)
                                            for p in cols[col.name].paths
                                        )
                            result[output_name] = _Output(
                                rep_item, (prior.paths if prior else ()) + tuple(rep_paths)
                            )
                            continue
                        star_paths = tuple(
                            replace(p, unverified=True) if origin.missing_from_schema else p
                            for p in origin.paths
                        )
                        result[output_name] = _Output(
                            item, (prior.paths if prior else ()) + star_paths
                        )
                    continue
                output_name = item.output_name or f"_COL_{len(result)}"
                paths: list[_Path] = []
                for col in find_all_in_scope(item, exp.Column):
                    if isinstance(col.this, exp.Star) or col.find_ancestor(exp.Star):
                        continue
                    for alias, cols in sources.items():
                        if (not col.table or col.table == alias) and col.name in cols:
                            paths.extend(
                                _through(p, item, col, self.hashes) for p in cols[col.name].paths
                            )
                for nested in find_all_in_scope(item, exp.Star, exp.Subquery):
                    if isinstance(nested, exp.Star):
                        expanded, partial = _expand_star(nested, sources, incomplete_sources)
                    elif isinstance(nested, exp.Subquery) and (
                        sub_scope := subquery_map.get(nested)
                    ):
                        expanded = list(outputs.get(sub_scope, {}).items())
                        partial = sub_scope in incomplete_scopes
                    else:
                        continue
                    unverified = partial and not _protection(item, nested, self.hashes)
                    if unverified:
                        self.warnings.append(
                            f"Incomplete wildcard expansion in {output_name} "
                            f"({item.sql('snowflake', comments=False)})"
                        )
                        incomplete_scopes.add(scope)
                    for _, origin in expanded:
                        for p in origin.paths:
                            path = (
                                replace(p, unverified=True)
                                if origin.missing_from_schema or unverified
                                else p
                            )
                            paths.append(_through(path, item, nested, self.hashes))
                expr = item.unalias().unnest()
                safe_star_only = (
                    not paths
                    and isinstance(expr, exp.Func)
                    and any(arg.is_star for arg in expr.iter_expressions())
                    and bool(_protection(expr, expr, self.hashes))
                )
                result[output_name] = _Output(item, tuple(paths), safe_star_only=safe_star_only)
        return result

    def _apply_pivots(
        self, base_cols: dict[str, _Output], pivots: list[exp.Pivot]
    ) -> dict[str, _Output]:
        pivoted = dict(base_cols)
        for pivot in pivots:
            consumed = {
                col.name
                for field in pivot.args.get("fields") or ()
                for col in field.find_all(exp.Column)
            }
            agg_paths: list[_Path] = []
            for expr in pivot.expressions:
                for col in expr.find_all(exp.Column):
                    consumed.add(col.name)
                    if col.name in pivoted:
                        agg_paths.extend(
                            _through(p, expr, col, self.hashes) for p in pivoted[col.name].paths
                        )
            for name in consumed:
                pivoted.pop(name, None)
            for pivot_col in pivot.args.get("columns") or ():
                pivoted[pivot_col.name] = _Output(pivot, tuple(agg_paths))
        return pivoted

    def _pivot_expressions(
        self, source: exp.Expr, child_name: str
    ) -> list[tuple[exp.Expr, exp.Column]]:
        if not isinstance(source, exp.Select):
            return []
        col_name = child_name.rsplit(".", 1)[-1]
        matched: list[tuple[exp.Expr, exp.Column]] = []
        from_ = source.args.get("from_")
        nodes = [from_.this] if from_ and from_.this else []
        nodes.extend(j.this for j in source.args.get("joins") or () if j.this)
        for node in nodes:
            for pivot in node.args.get("pivots") or ():
                for expr in pivot.expressions:
                    for col in expr.find_all(exp.Column):
                        if col.name == col_name:
                            matched.append((expr, col))
        return matched

    def _paths(self, node: Node) -> Iterator[_Path]:
        if isinstance(node.expression, exp.Table):
            if node.name != "*":
                name = parse_one(node.name, into=exp.Column, read="snowflake").name
                for uid in self._resolve(node.expression):
                    status = self.known.get(uid, {}).get(name)
                    if status and status.is_pii:
                        yield _Path(status)
            return
        for child in node.downstream:
            # A set-operation root repeats the first arm's select as its expression.
            if isinstance(node.source, exp.SetOperation):
                yield from self._paths(child)
                continue
            # Inside a CTE, SQLGlot links the consumer directly to numbered
            # UNION arms. Resolve their output name from the leftmost SELECT.
            reference = child.name
            parent = child.source.parent
            while isinstance(parent, exp.Subquery):
                parent = parent.parent
            if reference.isdecimal() and isinstance(parent, exp.SetOperation):
                union = parent
                parent = union.parent
                while isinstance(parent, (exp.SetOperation, exp.Subquery)):
                    if isinstance(parent, exp.SetOperation):
                        union = parent
                    parent = parent.parent
                name = union.selects[int(reference)].alias_or_name
                relation = child.reference_node_name
                if isinstance(node.source, exp.Select):
                    relation = next(
                        (
                            t.alias_or_name
                            for t in node.source.find_all(exp.Table)
                            if t.name == relation
                        ),
                        relation,
                    )
                reference = f"{relation}.{name}"
            columns = [
                c
                for c in node.expression.find_all(exp.Column)
                if reference in (c.sql(comments=False), f"{c.table}.{c.name}", c.name)
            ]
            if columns:
                # SQLGlot can link EXCLUDE identifiers as if they were projected inputs.
                columns = [c for c in columns if not c.is_star and not c.find_ancestor(exp.Star)]
                if not columns:
                    continue
            for path in self._paths(child):
                if not columns:
                    if isinstance(node.expression.unalias(), exp.Exists):
                        yield _Path(path.origin, "aggregated")
                    elif pivot_hits := self._pivot_expressions(node.source, reference):
                        for pivot_expr, pivot_col in pivot_hits:
                            yield _through(path, pivot_expr, pivot_col, self.hashes)
                    else:
                        yield path
                for col in columns:
                    yield _through(path, node.expression, col, self.hashes)

    def _trace(self, query: exp.Expr) -> dict[str, _Output]:
        normalize_identifiers(query, dialect="snowflake")
        fallback = self._scope_outputs(query)
        # SQLGlot can link later pivot outputs straight to the first aggregate,
        # skipping the intervening transformations traced by _apply_pivots.
        chained_pivot = any(
            len(src.args.get("pivots") or ()) > 1 for src in query.find_all(exp.Table, exp.Subquery)
        )
        has_by_name_union = any(u.args.get("by_name") for u in query.find_all(exp.Union))
        has_incomplete_union = any(query.find_all(exp.Union)) and any(
            any(p.unverified for p in out.paths) for out in fallback.values()
        )
        if has_by_name_union or has_incomplete_union:
            return fallback
        try:
            qualified = qualify(
                query.copy(),
                dialect="snowflake",
                schema=self.schema,
                validate_qualify_columns=False,
                identify=False,
            )
            scope = build_scope(qualified)
        except _TRACE_ERRORS as exc:
            self.warnings.append(f"Qualification fallback: {exc}")
            scope = None
        result = {}
        if scope and isinstance(scope.expression, exp.Selectable):
            for item in scope.expression.selects:
                if item.is_star:
                    continue
                name = item.alias_or_name
                try:
                    tree = lineage(
                        format_relation_key((name,)),
                        qualified,
                        dialect="snowflake",
                        schema=self.schema,
                        scope=scope,
                        copy=False,
                        trim_selects=False,
                    )
                    paths = tuple(self._paths(tree))
                except _TRACE_ERRORS as exc:
                    self.warnings.append(f"Lineage fallback for {name}: {exc}")
                    paths = ()
                alternative = fallback.get(name)
                if alternative:
                    if not paths or (chained_pivot and alternative.paths):
                        paths = alternative.paths
                    elif any(p.nested_star for p in alternative.paths) or (
                        not alternative.expression.is_star
                        and any(find_all_in_scope(alternative.expression, exp.Star, exp.Subquery))
                    ):
                        paths = tuple(dict.fromkeys((*paths, *alternative.paths)))
                    else:
                        paths += tuple(p for p in alternative.paths if p.unverified)
                result[name] = _Output(
                    item, paths, safe_star_only=bool(alternative and alternative.safe_star_only)
                )
        for name, output in fallback.items():
            if name not in result:
                if output.expression.is_star:
                    output = _Output(
                        output.expression,
                        tuple(replace(p, unverified=True) for p in output.paths),
                    )
                result[name] = output
        return result

    def _queries(self, node: ModelNode) -> Iterator[tuple[_Branch | None, exp.Expr]]:
        if not node.is_sql:
            return
        rendered = render_model_sql(node.raw_code, graph=self.graph, model=node)
        self.warnings.extend(rendered.warnings)

        def parse(sql: str) -> exp.Expr | None:
            parsed = parse_snowflake_sql(sql, raw_sql=node.raw_code)
            self.warnings.extend(parsed.parse_warnings)
            return parsed.primary

        full, delta = rendered.full_refresh_sql, rendered.incremental_sql
        yielded_sql: set[str] = set()
        if rendered.has_is_incremental_call and delta is not None:
            refresh = parse(full)
            incremental = parse(delta) if delta != full else None
            if refresh is not None:
                yielded_sql.add(full)
                yield "full_refresh" if delta != full else None, refresh
            if incremental is not None:
                yielded_sql.add(delta)
                yield "incremental", incremental
            incomplete_render = (
                refresh is None
                or (delta != full and incremental is None)
                or _has_render_stubs(rendered)
            )
            if not incomplete_render:
                return
        candidates = [select_analysis_sql(node, rendered, graph=self.graph)]
        if delta is not None and node.compiled_code and node.compiled_code.strip():
            candidates.append(_rewrite_dbt_ctes(node.compiled_code, self.graph, model=node))
        for sql in candidates:
            if sql not in yielded_sql and (query := parse(sql)) is not None:
                yielded_sql.add(sql)
                yield None, query

    def model(self, node: ModelNode) -> ModelLineage:
        self.warnings = []

        def masked_columns(*, incremental: bool) -> set[str]:
            targets = active_hook_masking_targets(node, self.graph, incremental=incremental)
            return {
                col
                for col, kind, target in targets
                if is_masking_hook_target(kind, target, self.config)
            }

        full_hooks = masked_columns(incremental=False)
        inc_hooks = masked_columns(incremental=True)
        shared_hooks = full_hooks & inc_hooks
        conditional_hooks = full_hooks ^ inc_hooks
        columns = {name: _status(node, name, self.config, shared_hooks) for name in node.columns}
        variants: dict[str, list[ColumnPiiStatus]] = {}
        for branch, query in self._queries(node):
            hooks = inc_hooks if branch == "incremental" else full_hooks
            try:
                for name, output in self._trace(query).items():
                    statuses = variants.setdefault(name, [])
                    if (
                        branch is None
                        and node.config.materialized == "incremental"
                        and name in conditional_hooks
                    ):
                        # A shared SELECT can still have two different post-hook outcomes.
                        statuses.append(
                            _status(node, name, self.config, full_hooks, output, "full_refresh")
                        )
                        statuses.append(
                            _status(node, name, self.config, inc_hooks, output, "incremental")
                        )
                    else:
                        statuses.append(_status(node, name, self.config, hooks, output, branch))
            except _TRACE_ERRORS as exc:
                self.warnings.append(f"Unable to resolve query scopes: {exc}")
        for name, statuses in variants.items():
            columns[name] = _merge_variants(statuses)
        self.known[node.unique_id] = columns
        return ModelLineage(
            model_id=node.unique_id,
            relation=node.fqn,
            columns=columns,
            wildcard_pii_columns={k: v for k, v in columns.items() if v.wildcard_unverified},
            warnings=tuple(dict.fromkeys(self.warnings)),
        )


def trace_project_lineage(
    graph: DbtProjectGraph, schema: MappingSchema, pii_config: PiiConfig
) -> ProjectLineage:
    tracer = _Tracer(graph, schema, pii_config)
    for node in chain[ModelNode | SourceNode](graph.sources.values(), graph.models.values()):
        tracer.known[node.unique_id] = {
            name: _status(node, name, pii_config, frozenset()) for name in node.columns
        }
    sources = {uid: tracer.known[uid] for uid in graph.sources}
    models = {uid: tracer.model(graph.models[uid]) for uid in _topological_order(graph)}
    return ProjectLineage(
        sources=sources,
        models=models,
        warnings=tuple(f"{uid}: {w}" for uid, m in models.items() for w in m.warnings),
    )

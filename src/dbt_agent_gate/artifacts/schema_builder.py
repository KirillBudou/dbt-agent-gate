"""Build a Snowflake schema, inferring missing projections from upstream relations."""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Iterator
from heapq import heapify, heappop, heappush
from itertools import chain
from typing import TYPE_CHECKING

import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError
from sqlglot.optimizer.normalize_identifiers import normalize_identifiers
from sqlglot.optimizer.scope import Scope, traverse_scope
from sqlglot.schema import MappingSchema

from dbt_agent_gate.models.artifacts import (
    DbtProjectGraph,
    ModelNode,
    SourceNode,
    format_relation_key,
    normalized_relation_parts,
)

if TYPE_CHECKING:
    from dbt_agent_gate.sql.jinja import RenderedSql


def _topological_order(graph: DbtProjectGraph) -> Iterator[str]:
    children: dict[str, list[str]] = defaultdict(list)
    indegree: dict[str, int] = {}
    for uid, node in graph.models.items():
        parents = {p for p in graph.parent_map.get(uid, node.depends_on_nodes) if p in graph.models}
        indegree[uid] = len(parents)
        for parent in parents:
            children[parent].append(uid)
    ready = [uid for uid, degree in indegree.items() if not degree]
    heapify(ready)
    while ready:
        uid = heappop(ready)
        yield uid
        for child in children[uid]:
            indegree[child] -= 1
            if not indegree[child]:
                heappush(ready, child)
    # Malformed cycles still allow explicit projections to be recovered.
    yield from sorted(uid for uid, degree in indegree.items() if degree)


def _project(
    scope: Scope,
    outputs: dict[Scope, tuple[str, ...]],
    known: dict[str, dict[str, str]],
    index: dict[str, str],
) -> tuple[str, ...]:
    if scope.outer_columns:
        return tuple(scope.outer_columns)
    if scope.set_operation_scopes:
        return outputs.get(scope.set_operation_scopes[0], ())
    if not isinstance(scope.expression, exp.Select):
        return ()

    columns: list[str] = []
    for projection in scope.expression.expressions:
        star = projection.this if isinstance(projection, exp.Column) else projection
        if not isinstance(star, exp.Star):
            if projection.output_name:
                columns.append(projection.output_name)
            continue
        qualifier = projection.table if isinstance(projection, exp.Column) else ""
        ilike = star.args.get("ilike")
        pattern = None
        if isinstance(ilike, exp.Literal) and ilike.is_string:
            wildcard = re.escape(ilike.name).replace("%", ".*").replace("_", ".")
            pattern = re.compile(wildcard, re.IGNORECASE | re.DOTALL)
        excluded = {col.name for col in star.args.get("except_") or ()}
        renamed = {alias.this.name: alias.alias for alias in star.args.get("rename") or ()}
        for alias, (_, source) in scope.selected_sources.items():
            if qualifier and qualifier != alias:
                continue
            if isinstance(source, Scope):
                names = outputs.get(source, ())
            elif isinstance(source, exp.Table):
                relation = format_relation_key(tuple(part.name for part in source.parts))
                uid = index.get(relation)
                if not uid:
                    continue
                names = tuple(known.get(uid, {}))
            else:
                continue
            columns.extend(
                renamed.get(name, name)
                for name in names
                if name not in excluded and (pattern is None or pattern.fullmatch(name))
            )
    return tuple(columns)


def _infer(
    node: ModelNode,
    known: dict[str, dict[str, str]],
    index: dict[str, str],
    graph: DbtProjectGraph,
    rendered_cache: dict[str, RenderedSql],
) -> dict[str, str]:
    # sql.lineage imports our topological traversal during package initialization.
    from dbt_agent_gate.sql.jinja import (
        needs_analysis_render,
        render_model_sql,
        select_analysis_sql,
    )

    rendered = rendered_cache.get(node.unique_id)
    if rendered is None and node.raw_code.strip() and needs_analysis_render(node, graph):
        rendered = render_model_sql(node.raw_code, graph=graph, model=node)
        rendered_cache[node.unique_id] = rendered
    sql = select_analysis_sql(node, rendered, graph=graph)
    if not sql.strip():
        return {}
    try:
        query = sqlglot.parse_one(sql, read="snowflake")
        normalize_identifiers(query, dialect="snowflake")
        outputs: dict[Scope, tuple[str, ...]] = {}
        names: tuple[str, ...] = ()
        for scope in traverse_scope(query):
            names = outputs[scope] = _project(scope, outputs, known, index)
        return dict.fromkeys(names, "UNKNOWN")
    except (SqlglotError, ValueError, RecursionError):
        # Inference is best effort. Keep the relation even when the SQL cannot be analyzed.
        return {}


def _table(parts: tuple[str, ...], depth: int) -> exp.Table:
    # MappingSchema fixes its depth from the first relation. Empty identifiers pad
    # missing levels so a schema name can safely coincide with a database name.
    padded = ("",) * (depth - len(parts)) + parts
    return exp.Table(
        **{
            arg: exp.Identifier(this=part, quoted=True)
            for arg, part in zip(("this", "db", "catalog")[:depth], reversed(padded), strict=True)
        }
    )


def build_mapping_schema(
    graph: DbtProjectGraph,
    *,
    infer_ast_projections: bool = True,
    rendered_cache: dict[str, RenderedSql] | None = None,
) -> MappingSchema:
    if rendered_cache is None:
        rendered_cache = {}
    schema = MappingSchema(dialect="snowflake", normalize=True)
    relations: dict[str, tuple[str, ...]] = {}
    known: dict[str, dict[str, str]] = {}
    for node in chain[SourceNode | ModelNode](graph.sources.values(), graph.models.values()):
        name = node.alias if isinstance(node, ModelNode) else node.identifier
        relations[node.unique_id] = normalized_relation_parts(node.database, node.schema_name, name)
        # SELECT * follows physical order. Keep declaration order for unindexed columns.
        columns = sorted(
            node.columns.values(),
            key=lambda col: (col.index is None, col.index if col.index is not None else 0),
        )
        known[node.unique_id] = {col.normalized_name: col.data_type or "UNKNOWN" for col in columns}
    if infer_ast_projections:
        for uid in _topological_order(graph):
            model = graph.models[uid]
            if model.is_sql and not any(col.index is not None for col in model.columns.values()):
                # Projection order comes first. Declared types win without moving matching keys.
                known[uid] = (
                    _infer(model, known, graph.relation_index, graph, rendered_cache) | known[uid]
                )

    depth = max(map(len, relations.values()), default=1)
    counts = Counter(relations.values())
    for uid, parts in relations.items():
        # The names have already been normalized. A second pass would fold quoted case.
        if parts and counts[parts] == 1:
            schema.add_table(_table(parts, depth), known[uid], normalize=False)
    return schema

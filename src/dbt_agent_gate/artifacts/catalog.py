"""Physical column metadata and Snowflake statistics from dbt catalog.json."""

import math
from pathlib import Path
from typing import Any, TypeVar

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from dbt_agent_gate.models.artifacts import (
    ColumnNode,
    DbtProjectGraph,
    ModelNode,
    SourceNode,
    TableStats,
    normalize_snowflake_identifier,
)

from .manifest import ArtifactParseError, _mapping, _read_json, _validate_artifact_schema


class CatalogColumnEntry(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    data_type: str | None = None
    index: int | None = None


class CatalogTableEntry(BaseModel):
    model_config = ConfigDict(frozen=True)

    columns: dict[str, CatalogColumnEntry] = Field(default_factory=dict)
    stats: TableStats = Field(default_factory=TableStats)


class CatalogPayload(BaseModel):
    model_config = ConfigDict(frozen=True)

    nodes: dict[str, CatalogTableEntry] = Field(default_factory=dict)
    sources: dict[str, CatalogTableEntry] = Field(default_factory=dict)


def _stats(raw: dict[str, Any]) -> TableStats:
    values: dict[str, int] = {}
    for key, stat in raw.items():
        name = key.lower()
        if (
            name not in ("row_count", "bytes")
            or not isinstance(stat, dict)
            or stat.get("include") is not True
        ):
            continue
        value = stat.get("value")
        if isinstance(value, bool):
            continue
        if isinstance(value, int) or (
            isinstance(value, float) and math.isfinite(value) and value.is_integer()
        ):
            values[name] = int(value)
    return TableStats(
        row_count=values.get("row_count"), bytes=values.get("bytes"), has_stats=bool(values)
    )


def _tables(raw: dict[str, Any]) -> dict[str, CatalogTableEntry]:
    tables = {}
    for uid, entry in raw.items():
        table = _mapping(entry, uid)
        columns = {}
        for key, data in _mapping(table.get("columns", {}), f"{uid}.columns").items():
            column = _mapping(data, f"{uid}.columns.{key}")
            name = column.get("name") or key
            parsed = CatalogColumnEntry(
                name=name, data_type=column.get("type"), index=column.get("index")
            )
            # Snowflake reports quoted mixed-case names without the outer quotes.
            normalized = (
                parsed.name
                if parsed.name != parsed.name.upper()
                else normalize_snowflake_identifier(parsed.name)
            )
            columns[normalized] = parsed
        stats = _stats(_mapping(table.get("stats", {}), f"{uid}.stats"))
        tables[uid] = CatalogTableEntry(columns=columns, stats=stats)
    return tables


def parse_catalog_data(raw: dict[str, Any]) -> CatalogPayload:
    _mapping(raw, "catalog")
    metadata = _mapping(raw.get("metadata") or {}, "metadata")
    _validate_artifact_schema(metadata.get("dbt_schema_version"), "catalog")
    if "nodes" not in raw and "sources" not in raw:
        raise ArtifactParseError("Expected catalog.nodes or catalog.sources")
    try:
        return CatalogPayload(
            nodes=_tables(_mapping(raw.get("nodes", {}), "catalog.nodes")),
            sources=_tables(_mapping(raw.get("sources", {}), "catalog.sources")),
        )
    except ValidationError as exc:
        raise ArtifactParseError(f"Invalid catalog data: {exc}") from exc


def parse_catalog(path: Path) -> CatalogPayload:
    return parse_catalog_data(_read_json(path))


_Relation = TypeVar("_Relation", ModelNode, SourceNode)


def _enrich(node: _Relation, table: CatalogTableEntry | None) -> _Relation:
    if table is None:
        return node
    columns = node.columns.copy()
    for catalog_key, physical in table.columns.items():
        key = physical.name
        if key not in node.columns:
            folded = normalize_snowflake_identifier(key)
            key = folded if folded in node.columns else catalog_key
        column = columns.get(key) or ColumnNode(name=physical.name, normalized_name=key)
        columns[key] = column.model_copy(
            update={
                "data_type": physical.data_type or column.data_type,
                "index": physical.index if physical.index is not None else column.index,
            }
        )
    return node.model_copy(update={"columns": columns, "stats": table.stats})


def merge_catalog(graph: DbtProjectGraph, catalog: CatalogPayload) -> DbtProjectGraph:
    models = {uid: _enrich(node, catalog.nodes.get(uid)) for uid, node in graph.models.items()}
    sources = {uid: _enrich(node, catalog.sources.get(uid)) for uid, node in graph.sources.items()}
    return graph.model_copy(update={"models": models, "sources": sources, "has_catalog": True})

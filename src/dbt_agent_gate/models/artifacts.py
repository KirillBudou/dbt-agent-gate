"""Normalized dbt resources and Snowflake identifiers."""

import posixpath
import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


def normalize_snowflake_identifier(name: str) -> str:
    name = name.strip()
    if len(name) >= 2 and name[0] == name[-1] == '"':
        return name[1:-1].replace('""', '"')
    return name.upper()


def normalize_posix_path(path: str) -> str:
    path = re.sub(r"/+", "/", path.replace("\\", "/"))
    path = posixpath.normpath(path)
    return "" if path == "." else path


def normalize_patch_path(patch_path: str | None) -> str | None:
    if patch_path is None:
        return None
    return normalize_posix_path(re.sub(r"^[^/:]+://", "", patch_path))


def normalized_relation_parts(*parts: str | None) -> tuple[str, ...]:
    """Keep quoted dots inside an identifier when resolving qualified names."""
    normalized = (normalize_snowflake_identifier(part) for part in parts if part)
    return tuple(part for part in normalized if part)


def format_relation_key(parts: tuple[str, ...]) -> str:
    """Quote normalized identifiers when folding or splitting would change their meaning."""
    return ".".join(
        part if re.fullmatch(r"[A-Z_][A-Z0-9_$]*", part) else '"' + part.replace('"', '""') + '"'
        for part in parts
    )


class ColumnNode(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    normalized_name: str
    data_type: str | None = None
    description: str = ""
    tags: frozenset[str] = frozenset()
    meta: dict[str, Any] = Field(default_factory=dict)
    policy_tags: tuple[str, ...] = ()
    index: int | None = None

    @model_validator(mode="before")
    @classmethod
    def fill_normalized_name(cls, data: Any) -> Any:
        if (
            isinstance(data, dict)
            and "normalized_name" not in data
            and isinstance(data.get("name"), str)
        ):
            return {**data, "normalized_name": normalize_snowflake_identifier(data["name"])}
        return data


class HookSpec(BaseModel):
    model_config = ConfigDict(frozen=True)

    sql: str
    transaction: bool = True


class TableStats(BaseModel):
    model_config = ConfigDict(frozen=True)

    row_count: int | None = None
    bytes: int | None = None
    has_stats: bool = False


class SourceNode(BaseModel):
    model_config = ConfigDict(frozen=True)

    unique_id: str
    package_name: str
    source_name: str
    name: str
    identifier: str
    database: str | None = None
    schema_name: str = ""
    original_file_path: str = ""
    tags: frozenset[str] = frozenset()
    meta: dict[str, Any] = Field(default_factory=dict)
    columns: dict[str, ColumnNode] = Field(default_factory=dict)
    stats: TableStats = Field(default_factory=TableStats)

    @property
    def fqn(self) -> str:
        return format_relation_key(
            normalized_relation_parts(self.database, self.schema_name, self.identifier)
        )


class ModelConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    enabled: bool = True
    materialized: str = "view"
    event_time: str | None = None
    incremental_strategy: str | None = None
    unique_key: tuple[str, ...] = ()
    incremental_predicates: tuple[str, ...] = ()
    cluster_by: tuple[str, ...] = ()
    on_schema_change: str | None = None
    full_refresh: bool | None = None
    copy_grants: bool = False
    secure: bool = False
    transient: bool | None = None
    contract_enforced: bool = False
    post_hooks: tuple[HookSpec, ...] = ()
    pre_hooks: tuple[HookSpec, ...] = ()
    grants: dict[str, tuple[str, ...]] = Field(default_factory=dict)
    snowflake_warehouse: str | None = None


class ModelNode(BaseModel):
    model_config = ConfigDict(frozen=True)

    unique_id: str
    resource_type: Literal["model", "seed", "snapshot"] = "model"
    package_name: str
    name: str
    alias: str
    version: int | str | None = None
    latest_version: int | str | None = None
    database: str | None = None
    schema_name: str = ""
    original_file_path: str
    patch_path: str | None = None
    language: str = "sql"
    raw_code: str = ""
    compiled_code: str | None = None
    depends_on_nodes: tuple[str, ...] = ()
    tags: frozenset[str] = frozenset()
    meta: dict[str, Any] = Field(default_factory=dict)
    config: ModelConfig = Field(default_factory=ModelConfig)
    columns: dict[str, ColumnNode] = Field(default_factory=dict)
    stats: TableStats = Field(default_factory=TableStats)
    layer: str = "unknown"

    @property
    def is_sql(self) -> bool:
        return self.language.lower() == "sql"

    @property
    def fqn(self) -> str:
        return format_relation_key(
            normalized_relation_parts(self.database, self.schema_name, self.alias)
        )


class TestNode(BaseModel):
    # Avoid a generated **kwargs parameter colliding with the dbt kwargs field.
    model_config = ConfigDict(frozen=True, extra="forbid")

    unique_id: str
    name: str
    test_type: str
    column_name: str | None = None
    attached_node: str | None = None
    depends_on_nodes: tuple[str, ...] = ()
    kwargs: dict[str, Any] = Field(default_factory=dict)


class ExposureNode(BaseModel):
    model_config = ConfigDict(frozen=True)

    unique_id: str
    name: str
    exposure_type: str = "dashboard"
    maturity: str | None = None
    depends_on_nodes: tuple[str, ...] = ()
    tags: frozenset[str] = frozenset()
    meta: dict[str, Any] = Field(default_factory=dict)


class DbtProjectGraph(BaseModel):
    model_config = ConfigDict(frozen=True)

    dbt_schema_version: str
    dbt_version: str
    project_name: str
    adapter_type: str = "snowflake"
    has_catalog: bool = False
    models: dict[str, ModelNode]
    sources: dict[str, SourceNode]
    tests: dict[str, TestNode]
    exposures: dict[str, ExposureNode]
    parent_map: dict[str, tuple[str, ...]]
    child_map: dict[str, tuple[str, ...]]
    relation_index: dict[str, str]
    warnings: tuple[str, ...] = ()

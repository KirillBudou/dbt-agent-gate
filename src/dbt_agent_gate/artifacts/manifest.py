"""Tolerant normalization of dbt manifests into the offline project graph."""

import json
import re
from collections.abc import Iterable, Iterator
from itertools import chain
from pathlib import Path
from typing import Any, Literal

import sqlglot
from pydantic import ValidationError
from sqlglot import exp
from sqlglot.errors import SqlglotError

from dbt_agent_gate.models.artifacts import (
    ColumnNode,
    DbtProjectGraph,
    ExposureNode,
    HookSpec,
    ModelConfig,
    ModelNode,
    SourceNode,
    TestNode,
    format_relation_key,
    normalize_patch_path,
    normalize_posix_path,
    normalize_snowflake_identifier,
    normalized_relation_parts,
)
from dbt_agent_gate.models.config import LayerConfig

_Record = dict[str, Any]


class ArtifactParseError(Exception):
    """A dbt artifact could not be read or normalized."""


def _read_json(path: Path) -> _Record:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ArtifactParseError(f"Cannot read JSON artifact {path}: {exc}") from exc
    return _mapping(raw, str(path))


def _mapping(value: object, field: str) -> _Record:
    if not isinstance(value, dict):
        raise ArtifactParseError(f"Expected a JSON object for {field}")
    return value


def _strings(value: Any) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        return (value,)
    if isinstance(value, (tuple, list)) and all(isinstance(v, str) for v in value):
        return tuple(value)
    raise ArtifactParseError("Expected a string or list of strings")


def _validate_artifact_schema(version: object, expected: Literal["manifest", "catalog"]) -> None:
    if not isinstance(version, str):
        return
    schema = version.strip().lower()
    match = re.search(r"(?:^|/)dbt/([^/]+)/", schema) or re.match(
        r"(manifest|catalog|run[-_]results|sources|semantic[-_]manifest)(?:/|$)", schema
    )
    if not match or match[1] == expected:
        return
    artifact = match[1]
    if artifact == "catalog":
        hint = "Pass catalog.json with --catalog alongside --manifest."
    elif artifact == "manifest":
        hint = "Pass manifest.json with --manifest and a valid catalog.json with --catalog."
    else:
        hint = f"Pass a valid {expected}.json with --{expected}."
    raise ArtifactParseError(
        f"Expected a dbt {expected} artifact, got {artifact} schema {version!r}. {hint}"
    )


def _version_warnings(version: str) -> tuple[str, ...]:
    match = re.search(r"(?:^|/)v(\d+)(?:\.json)?$", version)
    if match and int(match[1]) >= 10:
        if int(match[1]) <= 12:
            return ()
        return (f"Newer manifest v{match[1]} than supported v10-v12. Parsing defensively.",)
    return (f"Old or unknown manifest version {version!r}. Trying raw_sql/compiled_sql fallback.",)


def _annotations(obj: _Record) -> _Record:
    config = obj.get("config") or {}
    return {
        "tags": frozenset(_strings(obj.get("tags"))) | frozenset(_strings(config.get("tags"))),
        "meta": {**(config.get("meta") or {}), **(obj.get("meta") or {})},
    }


def _columns(obj: _Record) -> dict[str, ColumnNode]:
    columns = {}
    for key, col in _mapping(obj.get("columns") or {}, "columns").items():
        _mapping(col, f"columns.{key}")
        name = col.get("name") or key
        quoted = len(name) >= 2 and name[0] == name[-1] == '"'
        normalized = (
            name
            if col.get("quote") is True and not quoted
            else normalize_snowflake_identifier(name)
        )
        column = ColumnNode.model_validate(
            {
                "name": name,
                "normalized_name": normalized,
                "data_type": col.get("data_type"),
                "description": col.get("description") or "",
                "policy_tags": _strings(col.get("policy_tags")),
                **_annotations(col),
            }
        )
        columns[column.normalized_name] = column
    return columns


def _hook_list(entries: object) -> list[HookSpec]:
    if not entries:
        return []
    return [
        HookSpec(sql=entry) if isinstance(entry, str) else HookSpec.model_validate(entry)
        for entry in (entries if isinstance(entries, list) else [entries])
    ]


def _hooks(config: _Record, kind: str) -> tuple[HookSpec, ...]:
    primary = _hook_list(config.get(f"{kind}-hook"))
    secondary = _hook_list(config.get(f"{kind}_hook"))
    primary_keys = [(hook.sql, hook.transaction) for hook in primary]
    merged = list(primary)
    pos = 0
    for hook in secondary:
        key = (hook.sql, hook.transaction)
        try:
            pos = primary_keys.index(key, pos) + 1
        except ValueError:
            # After appending, no earlier primary hook can mirror a later operation.
            merged.append(hook)
            pos = len(primary_keys)
    return tuple(merged)


def _model_config(node: _Record) -> ModelConfig:
    config = node.get("config") or {}
    predicates = (
        *_strings(node.get("incremental_predicates")),
        *_strings(config.get("incremental_predicates")),
    )
    return ModelConfig(
        materialized=config.get("materialized") or "view",
        incremental_strategy=config.get("incremental_strategy"),
        event_time=config.get("event_time") or node.get("event_time"),
        unique_key=_strings(config.get("unique_key")),
        incremental_predicates=tuple(dict.fromkeys(predicates)),
        cluster_by=_strings(config.get("cluster_by")),
        on_schema_change=config.get("on_schema_change"),
        full_refresh=config.get("full_refresh"),
        copy_grants=config.get("copy_grants") or False,
        secure=config.get("secure") or False,
        transient=config.get("transient"),
        contract_enforced=(
            (config.get("contract") or {}).get("enforced")
            or (node.get("contract") or {}).get("enforced")
            or False
        ),
        post_hooks=_hooks(config, "post"),
        pre_hooks=_hooks(config, "pre"),
        grants={key: _strings(value) for key, value in (config.get("grants") or {}).items()},
        snowflake_warehouse=config.get("snowflake_warehouse"),
    )


def _dependencies(node: _Record) -> tuple[str, ...]:
    return _strings((node.get("depends_on") or {}).get("nodes"))


def _apply_relation_quotes(fields: _Record, physical: str, relation_name: object) -> None:
    """Trust rendered quoting only when every component identifies the same relation."""
    if not isinstance(relation_name, str) or '"' not in relation_name:
        return
    try:
        table = sqlglot.parse_one(relation_name, read="snowflake", into=exp.Table)
    except (SqlglotError, ValueError):
        return
    if not isinstance(table, exp.Table) or table.alias:
        return
    keys = [key for key in ("database", "schema_name", physical) if fields[key]]
    parts = table.parts
    if len(keys) != len(parts):
        return
    for key, part in zip(keys, parts, strict=True):
        if not isinstance(part, exp.Identifier) or (
            normalize_snowflake_identifier(fields[key]).casefold() != part.name.casefold()
        ):
            return
    for key, part in zip(keys, parts, strict=True):
        if part.args.get("quoted"):
            fields[key] = part.sql(dialect="snowflake")


def _relation(uid: str, node: _Record, project: str, physical: str) -> _Record:
    name = node.get("name") or uid.rsplit(".", 1)[-1]
    fields = {
        "unique_id": uid,
        "name": name,
        physical: node.get(physical) or name,
        "package_name": node.get("package_name") or project,
        "database": node.get("database"),
        "schema_name": node.get("schema") or "",
        "original_file_path": normalize_posix_path(node.get("original_file_path") or ""),
        "columns": _columns(node),
        **_annotations(node),
    }
    _apply_relation_quotes(fields, physical, node.get("relation_name"))
    return fields


def _model(uid: str, node: _Record, project: str, layers: LayerConfig) -> ModelNode:
    fields = _relation(uid, node, project, "alias")
    for key in ("version", "latest_version"):
        value = node.get(key)
        if isinstance(value, (int, str)) and not isinstance(value, bool):
            fields[key] = value
    resource = node.get("resource_type") or uid.partition(".")[0]
    return ModelNode(
        **fields,
        resource_type=resource,
        patch_path=normalize_patch_path(node.get("patch_path")),
        language=node.get("language", "sql"),
        raw_code=node.get("raw_code") or node.get("raw_sql") or "",
        compiled_code=node.get("compiled_code") or node.get("compiled_sql") or None,
        depends_on_nodes=_dependencies(node),
        config=_model_config(node),
        layer=layers.resolve_layer(
            fields["original_file_path"], fields["name"], fields["tags"], resource
        ),
    )


def _test(uid: str, node: _Record) -> TestNode:
    metadata = node.get("test_metadata") or {}
    kwargs = metadata.get("kwargs") or {}
    parents = _dependencies(node)
    attached = node.get("attached_node")
    test_type = metadata.get("name") or "singular"
    if test_type != "singular":
        if metadata.get("namespace"):
            test_type = f"{metadata['namespace']}.{test_type}"
        if not attached and len(parents) == 1:
            attached = parents[0]
    return TestNode(
        unique_id=uid,
        name=node.get("name") or uid.rsplit(".", 1)[-1],
        test_type=test_type,
        column_name=node.get("column_name") or kwargs.get("column_name"),
        attached_node=attached,
        depends_on_nodes=parents,
        kwargs=kwargs,
    )


def _relation_index(relations: Iterable[ModelNode | SourceNode]) -> dict[str, str]:
    index: dict[str, str] = {}
    ambiguous: set[str] = set()
    for node in relations:
        name = node.alias if isinstance(node, ModelNode) else node.identifier
        parts = normalized_relation_parts(node.database, node.schema_name, name)
        for start in range(len(parts)):
            key = format_relation_key(parts[start:])
            if key in index:
                ambiguous.add(key)
            else:
                index[key] = node.unique_id
    return {key: uid for key, uid in index.items() if key not in ambiguous}


def _enabled(raw: _Record, section: str, disabled: set[str]) -> Iterator[tuple[str, _Record]]:
    entries = _mapping(raw.get(section, {}), section)
    for uid, entry in entries.items():
        node = _mapping(entry, f"{section}.{uid}")
        if (node.get("config") or {}).get("enabled") is False:
            disabled.add(uid)
        else:
            yield uid, node


def _edges(raw: _Record, key: str, disabled: set[str]) -> dict[str, tuple[str, ...]]:
    return {
        uid: tuple(link for link in _strings(links) if link not in disabled)
        for uid, links in _mapping(raw[key], key).items()
        if uid not in disabled
    }


def _project_name(raw_project: object, relations: Iterable[_Record], warnings: list[str]) -> str:
    if raw_project is not None and not isinstance(raw_project, str):
        raise ArtifactParseError("Expected a string for manifest metadata.project_name")
    project = (raw_project or "").strip()
    if project:
        return project
    named_packages = {
        name for node in relations if isinstance(name := node.get("package_name"), str) and name
    }
    if len(named_packages) > 1:
        raise ArtifactParseError(
            "Manifest metadata.project_name is missing and multiple packages are present "
            f"({', '.join(sorted(named_packages))}). Set metadata.project_name in the manifest."
        )
    if named_packages:
        project = next(iter(named_packages))
        warnings.append(
            f"Manifest metadata.project_name is missing; inferred root package {project!r}."
        )
    return project


def _parse(raw: _Record, layers: LayerConfig) -> DbtProjectGraph:
    metadata = _mapping(raw.get("metadata") or {}, "metadata")
    version = metadata.get("dbt_schema_version") or "unknown"
    _validate_artifact_schema(version, "manifest")
    _mapping(raw.get("nodes"), "manifest.nodes")
    warnings = list(_version_warnings(version))
    disabled: set[str] = set()
    model_records: dict[str, _Record] = {}
    tests: dict[str, TestNode] = {}
    sources: dict[str, SourceNode] = {}
    exposures: dict[str, ExposureNode] = {}
    for uid, node in _enabled(raw, "nodes", disabled):
        kind = node.get("resource_type") or uid.partition(".")[0]
        if kind in ("model", "seed", "snapshot"):
            model_records[uid] = node
        elif kind == "test":
            tests[uid] = _test(uid, node)
    source_records = dict(_enabled(raw, "sources", disabled))
    project = _project_name(
        metadata.get("project_name"),
        chain(model_records.values(), source_records.values()),
        warnings,
    )
    models = {uid: _model(uid, node, project, layers) for uid, node in model_records.items()}
    for uid, node in source_records.items():
        fields = _relation(uid, node, project, "identifier")
        sources[uid] = SourceNode(
            **fields,
            source_name=node.get("source_name") or "",
        )
    for uid, node in _enabled(raw, "exposures", disabled):
        exposures[uid] = ExposureNode(
            unique_id=uid,
            name=node.get("name") or uid.rsplit(".", 1)[-1],
            exposure_type=node.get("type") or "dashboard",
            maturity=node.get("maturity"),
            depends_on_nodes=_dependencies(node),
            **_annotations(node),
        )

    if raw.get("parent_map") is not None:
        parents = _edges(raw, "parent_map", disabled)
    else:
        parents = {uid: () for uid in sources}
        for resource in chain[ModelNode | TestNode | ExposureNode](
            models.values(), tests.values(), exposures.values()
        ):
            parents[resource.unique_id] = tuple(
                uid for uid in resource.depends_on_nodes if uid not in disabled
            )
    if raw.get("child_map") is not None:
        children = _edges(raw, "child_map", disabled)
    else:
        downstream: dict[str, list[str]] = {uid: [] for uid in parents}
        for child, upstream in parents.items():
            for parent in upstream:
                downstream.setdefault(parent, []).append(child)
        children = {uid: tuple(sorted(ids)) for uid, ids in downstream.items()}

    return DbtProjectGraph(
        dbt_schema_version=version,
        dbt_version=metadata.get("dbt_version") or "unknown",
        project_name=project,
        adapter_type=metadata.get("adapter_type") or "snowflake",
        models=models,
        sources=sources,
        tests=tests,
        exposures=exposures,
        parent_map=parents,
        child_map=children,
        relation_index=_relation_index(chain(models.values(), sources.values())),
        warnings=tuple(warnings),
    )


def parse_manifest_data(
    raw: dict[str, Any], *, layer_config: LayerConfig | None = None
) -> DbtProjectGraph:
    _mapping(raw, "manifest")
    try:
        return _parse(raw, layer_config or LayerConfig())
    except (ValidationError, TypeError, AttributeError) as exc:
        raise ArtifactParseError(f"Invalid manifest data: {exc}") from exc


def parse_manifest(path: Path, *, layer_config: LayerConfig | None = None) -> DbtProjectGraph:
    return parse_manifest_data(_read_json(path), layer_config=layer_config)

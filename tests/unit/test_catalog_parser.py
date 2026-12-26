"""Snowflake catalog enrichment and SQLGlot projection inference."""

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from sqlglot import exp
from sqlglot.lineage import lineage
from sqlglot.schema import MappingSchema

from dbt_agent_gate.artifacts.catalog import (
    CatalogPayload,
    merge_catalog,
    parse_catalog,
    parse_catalog_data,
)
from dbt_agent_gate.artifacts.loader import ProjectLoader
from dbt_agent_gate.artifacts.manifest import ArtifactParseError, parse_manifest_data
from dbt_agent_gate.artifacts.schema_builder import build_mapping_schema
from dbt_agent_gate.models.artifacts import DbtProjectGraph, TableStats
from dbt_agent_gate.sql.jinja import RenderedSql

pytestmark = pytest.mark.unit

SOURCE = "source.shop.raw.orders"
MART = "model.shop.fct_orders"
ProjectBuilder = Callable[[dict[str, dict[str, Any]]], DbtProjectGraph]


@pytest.fixture
def catalog(catalog_dir: Path) -> CatalogPayload:
    return parse_catalog(catalog_dir / "catalog_v1_snowflake.json")


def test_merge_preserves_declared_columns(
    v11_graph: DbtProjectGraph, catalog: CatalogPayload
) -> None:
    physical = catalog.nodes[MART].columns["ORDER_ID"]
    assert (physical.data_type, physical.index) == ("NUMBER(38,0)", 2)
    merged = merge_catalog(v11_graph, catalog)
    assert merged.has_catalog and not v11_graph.has_catalog
    original = v11_graph.models[MART].columns
    assert original["ORDER_ID"].data_type == "INT" and "ORDERED_AT" not in original
    columns = merged.models[MART].columns
    key = columns["ORDER_ID"]
    assert key.data_type == "NUMBER(38,0)" and key.index == 2
    assert key.description == "Synthetic order key"
    assert key.meta == {"primary": True} and key.tags == {"key"}
    assert key.policy_tags == ("internal",)
    assert columns["ORDERED_AT"].index == 1
    assert columns["ORDERED_AT"].data_type == "TIMESTAMP_NTZ"
    assert columns["AMOUNT"] == original["AMOUNT"]
    source = merged.sources[SOURCE].columns
    assert source["ORDER_ID"].data_type == "NUMBER"
    assert source["ORDER_ID"].description == "Raw order key"
    assert source["ORDER_ID"].tags == {"raw_key"} and source["ORDER_ID"].meta == {"key": True}
    assert source["ORDERED_AT"].index == 4
    assert "ORDERED_AT" not in v11_graph.sources[SOURCE].columns


def test_catalog_stats(v11_graph: DbtProjectGraph, catalog: CatalogPayload) -> None:
    graph = merge_catalog(v11_graph, catalog)
    assert graph.models[MART].stats == TableStats(
        row_count=12_000_000, bytes=2_147_483_648, has_stats=True
    )
    assert graph.sources[SOURCE].stats == TableStats(row_count=0, has_stats=True)
    assert graph.models["seed.shop.currency"].stats == TableStats()


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (12.0, TableStats(bytes=12, has_stats=True)),
        (12.9, TableStats()),
        (float("inf"), TableStats()),
        ("2048", TableStats()),
        (True, TableStats()),
        (None, TableStats()),
    ],
)
def test_only_numeric_included_stats(value: object, expected: TableStats) -> None:
    stats = {
        "ByTeS": {"include": True, "value": value},
        "ROW_COUNT": {"value": 100, "include": "false"},
        "unknown": {"include": True, "value": 42},
    }
    catalog = parse_catalog_data({"nodes": {MART: {"stats": stats}}})
    assert catalog.nodes[MART].stats == expected


@pytest.mark.parametrize(
    "raw",
    [
        [],
        {},
        {"sources": []},
        {"nodes": {MART: {"columns": []}}},
        {"nodes": {MART: {"columns": {"id": {"index": "bad"}}}}},
    ],
)
def test_invalid_catalog_structure(raw: Any) -> None:
    with pytest.raises(ArtifactParseError):
        parse_catalog_data(raw)


@pytest.mark.parametrize("name", ["missing.json", "catalog_malformed.json"])
def test_catalog_errors(catalog_dir: Path, name: str) -> None:
    with pytest.raises(ArtifactParseError, match=name):
        parse_catalog(catalog_dir / name)


def test_optional_catalog_and_project_schema(manifest_dir: Path, catalog_dir: Path) -> None:
    manifest = manifest_dir / "manifest_v11.json"
    project = ProjectLoader.load(manifest, catalog_path=None)
    assert not project.graph.has_catalog
    assert "ORDERED_AT" not in project.mapping_schema.column_names("raw.order_feed")
    with pytest.raises(ArtifactParseError, match="missing"):
        ProjectLoader.load(manifest, catalog_path=catalog_dir / "missing.json")
    loaded = ProjectLoader.load(manifest, catalog_path=catalog_dir / "catalog_v1_snowflake.json")
    assert loaded.graph.has_catalog
    schema = loaded.mapping_schema
    assert isinstance(schema, MappingSchema)
    assert schema.column_names("warehouse.marts.fct_orders") == ["ORDERED_AT", "ORDER_ID", "AMOUNT"]
    assert schema.column_names("raw.order_feed") == [
        "ORDER_ID",
        "AMOUNT",
        "CURRENCY_CODE",
        "ORDERED_AT",
    ]
    assert schema.column_names("core.int_orders") == schema.column_names("raw.order_feed")
    assert schema.get_column_type("raw.order_feed", "order_id") == exp.DataType.build(
        "NUMBER", dialect="snowflake"
    )


def test_mixed_relation_depths_and_case(build_project: ProjectBuilder) -> None:
    # The two-part schema name collides with the three-part database name.
    graph = build_project(
        {
            "short": {"database": None, "schema": "warehouse", "columns": {"short_id": {}}},
            "long": {"columns": {"long_id": {"data_type": "VARCHAR"}}},
            "quoted": {"alias": '"Mixed"', "columns": {'"OrderKey"': {}}},
        }
    )
    schema = build_mapping_schema(graph)
    assert schema.column_names("warehouse.short") == ["SHORT_ID"]
    assert schema.column_names("warehouse.stage.long") == ["LONG_ID"]
    assert schema.column_names("stage.long") == ["LONG_ID"]
    assert schema.column_names('warehouse.stage."Mixed"') == ["OrderKey"]
    assert schema.column_names("warehouse.stage.mixed") == []


def test_ast_projection_in_dependency_order(build_project: ProjectBuilder) -> None:
    graph = build_project(
        {
            "a_final": {
                "depends_on": {"nodes": ["model.shop.y_rollup"]},
                "raw_code": "select *, 1 as final_flag from y_rollup",
            },
            "y_rollup": {
                "depends_on": {"nodes": ["model.shop.z_stage"]},
                "raw_code": "select 'ignore' as wrong",
                "compiled_code": (
                    "with base as (select * from warehouse.stage.z_stage), "
                    "renamed as (select * exclude (debug, scratch) "
                    "rename (id as order_id) from base) "
                    'select r.*, r.amount as "AmountCopy" from renamed r'
                ),
            },
            "z_stage": {
                "depends_on": {"nodes": ["model.shop.feed"]},
                "raw_code": "select f.*, 1 as debug, 2 as scratch from stage.feed f",
            },
            "feed": {"columns": {"id": {}, "amount": {}}},
        }
    )
    schema = build_mapping_schema(graph)
    assert schema.column_names("z_stage") == ["ID", "AMOUNT", "DEBUG", "SCRATCH"]
    assert schema.column_names("y_rollup") == ["ORDER_ID", "AMOUNT", "AmountCopy"]
    assert schema.column_names("a_final") == ["ORDER_ID", "AMOUNT", "AmountCopy", "FINAL_FLAG"]
    assert not graph.models["model.shop.a_final"].columns
    declared = build_mapping_schema(graph, infer_ast_projections=False)
    assert declared.column_names("a_final") == []
    assert declared.column_names("feed") == ["ID", "AMOUNT"]


def test_star_requires_unambiguous_relation(build_project: ProjectBuilder) -> None:
    graph = build_project(
        {
            "left_feed": {"alias": "feed", "columns": {"left_id": {}}},
            "right_feed": {"database": "other", "alias": "feed", "columns": {"right_id": {}}},
            "unresolved": {"raw_code": "select *, 1 as marker from stage.feed"},
            "resolved": {
                "raw_code": "select r.* from warehouse.stage.feed l join other.stage.feed r on true"
            },
        }
    )
    schema = build_mapping_schema(graph)
    assert schema.column_names("unresolved") == ["MARKER"]
    assert schema.column_names("resolved") == ["RIGHT_ID"]


def test_parse_failures_and_jinja_do_not_abort_inference(build_project: ProjectBuilder) -> None:
    graph = build_project(
        {
            "broken": {"raw_code": "select ( from"},
            "jinja": {"raw_code": "select {{ expression }} as fake"},
            "malformed": {"raw_code": "select {{ ref('t') as id"},
            "block": {"raw_code": "{% if flag %} select 1 as fake {% endif %}"},
            "valid": {
                "raw_code": "with t (key_col) as (select 1) select * from t union all select 2"
            },
            "declared": {"raw_code": "select 1 as ignored", "columns": {"kept": {}}},
        }
    )
    schema = build_mapping_schema(graph)
    for name in ("broken", "malformed", "block"):
        assert schema.column_names(name) == []
    assert schema.column_names("jinja") == ["FAKE"]
    assert schema.column_names("valid") == ["KEY_COL"]
    assert schema.column_names("declared") == ["IGNORED", "KEPT"]


def test_parse_only_star_inference_follows_refs(build_project: ProjectBuilder) -> None:
    graph = build_project(
        {
            "downstream": {
                "raw_code": "select * from {{ ref('stg_a') }}",
                "compiled_code": "",
                "depends_on": {"nodes": ["model.shop.stg_a"]},
            },
            "stg_a": {
                "raw_code": "select *, 2 as amount from {{ ref('upstream') }}",
                "depends_on": {"nodes": ["model.shop.upstream"]},
            },
            "upstream": {"raw_code": "select 1 as id"},
        }
    )
    cache: dict[str, RenderedSql] = {}
    schema = build_mapping_schema(graph, rendered_cache=cache)
    assert schema.column_names("downstream") == ["ID", "AMOUNT"]
    assert list(cache) == ["model.shop.upstream", "model.shop.stg_a", "model.shop.downstream"]
    old = cache.copy()
    build_mapping_schema(graph, rendered_cache=cache)
    assert all(cache[uid] is value for uid, value in old.items())


def test_unindexed_columns_preserve_declaration_order(build_project: ProjectBuilder) -> None:
    graph = build_project({"feed": {"columns": {"z": {}, "a": {}, "m": {}}}})
    assert not graph.has_catalog
    assert build_mapping_schema(graph).column_names("feed") == ["Z", "A", "M"]


def test_partial_declarations_expand_downstream_lineage(build_project: ProjectBuilder) -> None:
    query = "select * from warehouse.stage.upstream"
    graph = build_project(
        {
            "downstream": {"raw_code": query, "depends_on": {"nodes": ["model.shop.upstream"]}},
            "upstream": {
                "raw_code": "select id, new_id from raw.feed",
                "columns": {"extra": {}, "id": {"data_type": "VARCHAR"}},
            },
        }
    )
    schema = build_mapping_schema(graph)
    assert schema.column_names("upstream") == ["ID", "NEW_ID", "EXTRA"]
    assert schema.column_names("downstream") == ["ID", "NEW_ID", "EXTRA"]
    assert schema.get_column_type("upstream", "id") == exp.DataType.build(
        "VARCHAR", dialect="snowflake"
    )
    trace = lineage("NEW_ID", query, schema=schema, dialect="snowflake")
    assert [node.name for node in trace.walk()] == ["NEW_ID", "UPSTREAM.NEW_ID"]


def test_indexed_catalog_prevents_projection_inference(build_project: ProjectBuilder) -> None:
    graph = build_project(
        {"feed": {"raw_code": "select 1 as unexpected", "columns": {"extra": {}}}}
    )
    catalog = parse_catalog_data(
        {"nodes": {"model.shop.feed": {"columns": {"PHYSICAL": {"index": 1}}}}}
    )
    schema = build_mapping_schema(merge_catalog(graph, catalog))
    assert schema.column_names("feed") == ["PHYSICAL", "EXTRA"]


@pytest.mark.parametrize(
    ("sql", "expected"),
    [
        ("select * ilike 'FOO%' from feed", ["FOO", "FOO_1", "FooBar", "FOO.2", "FOOX2"]),
        ("select * ilike 'foo_2' from feed", ["FOO.2", "FOOX2"]),
        ("select * ilike 'foo.2' from feed", ["FOO.2"]),
        ("select * ilike '%bar' from feed", ["FooBar"]),
    ],
)
def test_star_ilike(build_project: ProjectBuilder, sql: str, expected: list[str]) -> None:
    graph = build_project(
        {
            "feed": {
                "columns": {
                    "foo": {},
                    "foo_1": {},
                    '"FooBar"': {},
                    '"FOO.2"': {},
                    "xfoo": {},
                    "xfooX2x": {},
                    "fooX2": {},
                }
            },
            "filtered": {"raw_code": sql},
        }
    )
    assert build_mapping_schema(graph).column_names("filtered") == expected


def test_dotted_relations_do_not_collide(build_project: ProjectBuilder) -> None:
    graph = build_project(
        {
            "one": {
                "database": "db",
                "schema": '"S.T"',
                "alias": "u",
                "columns": {"first_col": {}},
            },
            "two": {
                "database": "db",
                "schema": "s",
                "alias": '"T.U"',
                "columns": {"second_col": {}},
            },
            "read_one": {"raw_code": 'select * from db."S.T".u'},
            "read_two": {"raw_code": 'select * from db.s."T.U"'},
        }
    )
    assert graph.relation_index['DB."S.T".U'] == "model.shop.one"
    assert graph.relation_index['DB.S."T.U"'] == "model.shop.two"
    schema = build_mapping_schema(graph)
    assert schema.column_names("read_one") == ["FIRST_COL"]
    assert schema.column_names("read_two") == ["SECOND_COL"]


def test_duplicate_physical_tables_are_not_resolved(build_project: ProjectBuilder) -> None:
    graph = build_project(
        {
            "one": {"alias": "dup", "columns": {"first_col": {}}},
            "two": {"alias": "dup", "columns": {"second_col": {}}},
            "consumer": {"raw_code": "select * from warehouse.stage.dup"},
        }
    )
    assert "WAREHOUSE.STAGE.DUP" not in graph.relation_index
    schema = build_mapping_schema(graph)
    assert schema.column_names("warehouse.stage.dup") == []
    assert schema.column_names("consumer") == []


def test_relation_name_quotes_for_models_and_sources() -> None:
    graph = parse_manifest_data(
        {
            "sources": {
                SOURCE: {
                    "database": "db",
                    "schema": "raw",
                    "identifier": "orders",
                    "relation_name": '"Db"."Raw"."Orders"',
                    "columns": {"order_id": {}},
                }
            },
            "nodes": {
                MART: {
                    "database": "DB",
                    "schema": "stage",
                    "alias": "sales",
                    "relation_name": 'db."Stage"."Sales"',
                    "raw_code": 'select * from "Db"."Raw"."Orders"',
                    "depends_on": {"nodes": [SOURCE]},
                },
                "model.shop.final": {
                    "raw_code": 'select * from db."Stage"."Sales"',
                    "depends_on": {"nodes": [MART]},
                },
            },
        }
    )
    assert graph.sources[SOURCE].fqn == '"Db"."Raw"."Orders"'
    assert graph.models[MART].fqn == 'DB."Stage"."Sales"'
    assert graph.relation_index['"Raw"."Orders"'] == SOURCE
    assert graph.relation_index['DB."Stage"."Sales"'] == MART
    schema = build_mapping_schema(graph)
    for name in ('"Db"."Raw"."Orders"', 'DB."Stage"."Sales"', "final"):
        assert schema.column_names(name) == ["ORDER_ID"]


def test_quoted_column_catalog_match(build_project: ProjectBuilder) -> None:
    graph = build_project(
        {
            "items": {
                "columns": {
                    "ItemKey": {"quote": True, "description": "Synthetic key", "tags": ["key"]},
                    '"OtherKey"': {"quote": True},
                    "amount": {},
                }
            }
        }
    )
    uid = "model.shop.items"
    assert set(graph.models[uid].columns) == {"ItemKey", "OtherKey", "AMOUNT"}
    catalog = parse_catalog_data(
        {
            "nodes": {
                uid: {
                    "columns": {
                        "ItemKey": {"type": "VARCHAR", "index": 1},
                        "OtherKey": {"type": "INT", "index": 2},
                        "amount": {"type": "NUMBER", "index": 3},
                        "CatalogOnly": {"index": 4},
                    }
                }
            }
        }
    )
    assert "ItemKey" in catalog.nodes[uid].columns
    merged = merge_catalog(graph, catalog)
    columns = merged.models[uid].columns
    assert set(columns) == {"ItemKey", "OtherKey", "AMOUNT", "CatalogOnly"}
    key = columns["ItemKey"]
    assert (key.index, key.data_type) == (1, "VARCHAR")
    assert key.description == "Synthetic key" and key.tags == {"key"}
    assert columns["AMOUNT"].data_type == "NUMBER"
    assert build_mapping_schema(merged).column_names("items") == [
        "ItemKey",
        "OtherKey",
        "AMOUNT",
        "CatalogOnly",
    ]

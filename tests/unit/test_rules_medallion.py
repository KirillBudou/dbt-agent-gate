"""Medallion checks against synthetic manifest edges and both Jinja branches."""

from typing import Any

import pytest

from dbt_agent_gate.artifacts.loader import LoadedProject
from dbt_agent_gate.artifacts.manifest import parse_manifest_data
from dbt_agent_gate.artifacts.schema_builder import build_mapping_schema
from dbt_agent_gate.models.config import GateConfig, RuleOverride
from dbt_agent_gate.models.diagnostics import Finding
from dbt_agent_gate.rules import RuleEngine

pytestmark = pytest.mark.unit
MODEL = "model.shop.output"
SOURCE = "source.shop.raw.events"
UPSTREAM = "model.shop.upstream"


def check(
    rule: str,
    *,
    layer: str = "marts",
    parents: tuple[str, ...] = (),
    nodes: dict[str, Any] | None = None,
    params: dict[str, Any] | None = None,
    **fields: Any,
) -> list[Finding]:
    graph = parse_manifest_data(
        {
            "metadata": {"project_name": "shop", "dbt_schema_version": "v12"},
            "nodes": {
                MODEL: {"original_file_path": f"models/{layer}/output.sql", **fields},
                **(nodes or {}),
            },
            "sources": {SOURCE: {"source_name": "raw"}},
            "parent_map": {MODEL: parents},
        }
    )
    config = GateConfig(rules={rule: RuleOverride(params=params or {})})
    loaded = LoadedProject(graph, config, (MODEL,), build_mapping_schema(graph))
    report = RuleEngine().evaluate_project(loaded, packs=["medallion"])
    return [f for f in report.findings if f.rule_id == rule]


@pytest.mark.parametrize("rule", ["MED-001", "MED-002"])
def test_direct_source_location(rule: str) -> None:
    sql = (
        "select id\nfrom {{ source('raw', 'users') }}\njoin {{ source('raw', 'events') }} using(id)"
    )
    (finding,) = check(rule, parents=(SOURCE,), raw_code=sql)
    assert finding.location and finding.location.start_line == 3
    assert finding.sql_snippet and "events" in finding.sql_snippet
    assert SOURCE in finding.remediation


def test_source_allowed_in_staging() -> None:
    assert not check("MED-001", layer="staging", parents=(SOURCE,))


@pytest.mark.parametrize("resource", ["seed", "snapshot"])
def test_source_resource_exemption(resource: str) -> None:
    assert not check("MED-001", resource_type=resource, parents=(SOURCE,))


def test_source_override_and_fallback() -> None:
    (finding,) = check("MED-001", parents=(SOURCE,))
    assert finding.location and finding.location.start_line == 1
    assert not check("MED-001", parents=(SOURCE,), params={"allowed_source_layers": ["marts"]})


def test_backward_edge_matching_ref_package() -> None:
    (finding,) = check(
        "MED-002",
        layer="staging",
        parents=(UPSTREAM,),
        nodes={UPSTREAM: {"tags": ["marts"]}},
        raw_code="select id from {{ ref('vendor', 'upstream') }}\n"
        "join {{ ref('shop','upstream') }} using(id)",
    )
    assert finding.location and finding.location.start_line == 2
    assert "marts" in finding.message


def test_valid_matrix_and_ignored_operations() -> None:
    assert not check(
        "MED-002",
        layer="staging",
        parents=(SOURCE, "seed.shop.codes", "test.shop.id", "operation.shop.run"),
        nodes={"seed.shop.codes": {}},
    )
    assert not check("MED-002", layer="other", parents=(SOURCE,))


def test_unknown_upstream_is_opt_in() -> None:
    assert not check("MED-002", parents=(UPSTREAM,), nodes={UPSTREAM: {}})
    (finding,) = check(
        "MED-002", parents=(UPSTREAM,), nodes={UPSTREAM: {}}, params={"strict_unknown_layers": True}
    )
    assert "unknown" in finding.message


def test_physical_table_incremental_branch_and_deduplication() -> None:
    sql = """select id from raw.db.events
    {% if is_incremental() %}
    join raw.db.delta using (id)
    {% endif %}"""
    matches = check("MED-003", raw_code=sql)
    assert [(f.metadata["table"], f.location.start_line) for f in matches if f.location] == [
        ("RAW.DB.EVENTS", 1),
        ("RAW.DB.DELTA", 3),
    ]


def test_compiled_ref_is_not_physical() -> None:
    assert not check(
        "MED-003",
        raw_code="select id from {{ ref('upstream') }}",
        compiled_code="select id from warehouse.stage.upstream",
    )


@pytest.mark.parametrize(
    "sql",
    [
        "with x as (select 1 as id) select id from x",
        "select id from {{ source('raw', 'events') }} join {{ this }} using(id)",
        "select table_name from db.information_schema.tables",
        "select seq4() from table(generator(rowcount => 3))",
        "select id from raw.db.allowed",
    ],
)
def test_table_exceptions(sql: str) -> None:
    assert not check("MED-003", raw_code=sql, params={"allow_tables": ["raw.db.allowed"]})


def test_missing_mart_contract() -> None:
    (finding,) = check("MED-004")
    assert all(term in finding.message for term in ("contract", "unique", "not_null"))


@pytest.mark.parametrize(
    "unique",
    [
        "unique",
        "unique_combination_of_columns",
        "dbt_expectations.expect_compound_columns_to_be_unique",
        "team_key",
    ],
)
def test_contract_with_attached_and_dependency_tests(unique: str) -> None:
    nodes = {
        "test.shop.u": {"test_metadata": {"name": unique}, "attached_node": MODEL},
        "test.shop.n": {
            "test_metadata": {"name": "not_null"},
            "depends_on": {"nodes": [MODEL, UPSTREAM]},
        },
    }
    params = {"unique_test_types": [unique]} if unique == "team_key" else {}
    assert not check("MED-004", nodes=nodes, config={"contract": {"enforced": True}}, params=params)


def test_ephemeral_and_tagged_contracts() -> None:
    assert not check("MED-004", config={"materialized": "ephemeral"})
    (finding,) = check(
        "MED-004", layer="staging", tags=["contract_required"], params={"require_pk_tests": False}
    )
    assert "contract" in finding.message and "unique" not in finding.message
    assert not check("MED-004", params={"require_contract": False, "require_pk_tests": False})


def test_staging_hygiene_both_violations() -> None:
    results = check(
        "MED-005",
        layer="staging",
        parents=(SOURCE, "source.shop.raw.other"),
        config={"materialized": "table"},
    )
    assert len(results) == 2 and len({f.fingerprint for f in results}) == 2


def test_single_source_view() -> None:
    assert not check("MED-005", layer="staging", parents=(SOURCE,))


@pytest.mark.parametrize("allowed", [MODEL, "output"])
def test_staging_shards(allowed: str) -> None:
    assert not check(
        "MED-005",
        layer="staging",
        parents=(SOURCE, "source.shop.raw.other"),
        params={"allow_multi_source_models": [allowed]},
    )


def test_tables_in_later_statements() -> None:
    (finding,) = check("MED-003", raw_code="select 1;\nselect id from other_table")
    assert finding.location and finding.location.start_line == 2


def test_unknown_jinja_relation_macro_not_flagged_as_physical_table() -> None:
    assert not check("MED-003", raw_code="select id from {{ custom_relation_macro() }}")
    assert not check("MED-003", raw_code="select id from {{ custom_db_macro() }}.raw.events")


def test_mart_contract_credits_only_attached_node_when_present() -> None:
    nodes = {
        UPSTREAM: {"original_file_path": "models/intermediate/upstream.sql"},
        "test.shop.u_other": {
            "test_metadata": {"name": "unique"},
            "attached_node": UPSTREAM,
            "depends_on": {"nodes": [UPSTREAM, MODEL]},
        },
        "test.shop.n_other": {
            "test_metadata": {"name": "not_null"},
            "attached_node": UPSTREAM,
            "depends_on": {"nodes": [UPSTREAM, MODEL]},
        },
    }
    (finding,) = check("MED-004", nodes=nodes, config={"contract": {"enforced": True}})
    assert "unique" in finding.message and "not_null" in finding.message

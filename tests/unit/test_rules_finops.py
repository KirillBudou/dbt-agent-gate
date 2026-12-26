"""Synthetic Snowflake cost checks using the project and draft entry points."""

from typing import Any

import pytest

from dbt_agent_gate.artifacts.catalog import merge_catalog, parse_catalog_data
from dbt_agent_gate.artifacts.loader import LoadedProject
from dbt_agent_gate.artifacts.manifest import parse_manifest_data
from dbt_agent_gate.artifacts.schema_builder import build_mapping_schema
from dbt_agent_gate.models.config import ConfigError, GateConfig, RuleOverride, load_config
from dbt_agent_gate.models.diagnostics import Finding, Severity
from dbt_agent_gate.rules import RuleEngine

pytestmark = pytest.mark.unit

UID = "model.shop.fct_orders"
STANDARD = load_config()
ENGINE = RuleEngine()


def project(
    rule: str,
    *,
    raw_code: str = "select 1",
    materialized: str = "incremental",
    config: GateConfig = STANDARD,
    stats: dict[str, int] | None = None,
    fields: dict[str, Any] | None = None,
    **settings: Any,
) -> list[Finding]:
    graph = parse_manifest_data(
        {
            "metadata": {"project_name": "shop", "dbt_schema_version": "v12"},
            "nodes": {
                UID: {
                    "raw_code": raw_code,
                    "original_file_path": "orders.sql",
                    "config": {"materialized": materialized, **settings},
                    **(fields or {}),
                }
            },
        }
    )
    if stats:
        entries = {k: {"value": v, "include": True} for k, v in stats.items()}
        graph = merge_catalog(graph, parse_catalog_data({"nodes": {UID: {"stats": entries}}}))
    loaded = LoadedProject(graph, config, (UID,), build_mapping_schema(graph))
    return [
        f for f in ENGINE.evaluate_project(loaded, packs=["finops"]).findings if f.rule_id == rule
    ]


def draft(rule: str, sql: str, **kwargs: Any) -> list[Finding]:
    report = ENGINE.evaluate_sql(
        sql, packs=["finops"], config=kwargs.pop("config", STANDARD), **kwargs
    )
    assert not report.parse_warnings
    return [f for f in report.findings if f.rule_id == rule]


@pytest.mark.parametrize("block", ["", "{% if is_incremental() %} -- TODO\n{% endif %}"])
def test_missing_incremental_filter(block: str) -> None:
    assert draft("FINOPS-001", f"select 1 {block}", materialized="incremental")


def test_incremental_filter_survives_compilation() -> None:
    sql = "select id from t {% if is_incremental() %} where id > 5 {% endif %}"
    assert not project("FINOPS-001", raw_code=sql, fields={"compiled_code": "select id from t"})


def test_microbatch_requires_event_time() -> None:
    assert not project("FINOPS-001", incremental_strategy="microbatch", event_time="event_ts")
    assert project("FINOPS-001", incremental_strategy="microbatch")


def test_implicit_merge_warning() -> None:
    (finding,) = project("FINOPS-002", unique_key="id")
    assert finding.severity == Severity.WARNING and "incremental_predicates" in finding.message


def test_scoped_merge_and_append() -> None:
    assert not project(
        "FINOPS-002",
        incremental_strategy="merge",
        tags=["ledger"],
        cluster_by="ts",
        incremental_predicates="DBT_INTERNAL_DEST.ts > current_date()",
    )
    assert not project("FINOPS-002", incremental_strategy="append", unique_key="id")
    assert not project("FINOPS-002", materialized="table", incremental_strategy="merge")


@pytest.mark.parametrize(
    "kwargs",
    [
        {"tags": ["LeDgEr"]},
        {"meta": {"table_size_tier": "XLARGE"}},
        {"stats": {"row_count": 10_000_000}},
        {"stats": {"bytes": 1_073_741_824}},
    ],
)
def test_large_merge_escalates_despite_standard_warning(kwargs: dict[str, Any]) -> None:
    results = project("FINOPS-002", incremental_strategy="merge", **kwargs)
    assert len(results) == 2 and all(f.severity == Severity.ERROR for f in results)
    assert any("cluster_by" in f.message for f in results)
    assert any("incremental_predicates" in f.message for f in results)


def test_excess_cluster_keys_and_severity_override() -> None:
    config = GateConfig(rules={"FINOPS-002": RuleOverride(params={"large_table_severity": "info"})})
    (finding,) = project(
        "FINOPS-002",
        config=config,
        tags=["ledger"],
        unique_key="id",
        cluster_by=list("abcde"),
        incremental_predicates=["recent"],
    )
    assert finding.severity == Severity.INFO and "maximum 4" in finding.message


@pytest.mark.parametrize(
    ("layer", "severity"), [("intermediate", Severity.WARNING), ("marts", Severity.ERROR)]
)
def test_star_layer_severity(layer: str, severity: Severity) -> None:
    (finding,) = draft("FINOPS-003", "select t.* from t", layer=layer)
    assert finding.severity == severity


def test_star_overrides() -> None:
    for override in (
        RuleOverride(severity=Severity.INFO),
        RuleOverride(params={"layer_severities": {"intermediate": "info"}}),
    ):
        config = GateConfig(rules={"FINOPS-003": override})
        (finding,) = draft("FINOPS-003", "select * from t", layer="intermediate", config=config)
        assert finding.severity == Severity.INFO


def test_explicit_projection_and_count() -> None:
    assert not draft("FINOPS-003", "select id, count(*) from t group by id")


def test_star_exemptions_and_strict_cte() -> None:
    assert not draft("FINOPS-003", "select * from t", layer="staging")
    assert not draft("FINOPS-003", "select * from t", materialized="ephemeral")
    sql = "with c as (select * from t) select id from c"
    assert not draft("FINOPS-003", sql)
    assert draft("FINOPS-003", sql, config=load_config(preset="strict"))


def test_non_sargable_evidence_and_branch_deduplication() -> None:
    sql = """select ts from t where year(ts) = 2026
    {% if is_incremental() %}and lower(state) = 'new'{% endif %}"""
    results = project(
        "FINOPS-004",
        raw_code=sql,
        cluster_by="to_date(ts)",
        fields={"columns": {"ts": {"data_type": "TIMESTAMP_NTZ"}}},
    )
    assert [f.metadata["function"] for f in results] == ["YEAR", "LOWER"]
    assert results[0].metadata["matches_cluster_key"]
    assert results[0].metadata["column_data_type"] == "TIMESTAMP_NTZ"
    assert not results[1].metadata["matches_cluster_key"]


def test_prunable_range() -> None:
    assert not draft("FINOPS-004", "select id from t where ts >= current_date()")


def test_join_function_guards() -> None:
    sql = "select a.id from a join b on date_trunc('day',a.ts) = date_trunc('day',b.ts)"
    assert not draft("FINOPS-004", sql)
    config = GateConfig(rules={"FINOPS-004": RuleOverride(params={"flag_join_functions": True})})
    assert draft("FINOPS-004", "select a.id from a join b on year(a.ts) = 2026", config=config)
    one_side = "select a.id from a join b on date_trunc('day', a.ts) = b.day_date"
    assert not draft("FINOPS-004", one_side)
    (finding,) = draft("FINOPS-004", one_side, config=config)
    assert finding.metadata["function"] == "DATE_TRUNC"


@pytest.mark.parametrize(
    "sql",
    [
        "select a.id from a cross join b",
        "select a.id from a, b",
        "select a.id from a left join b",
        "select a.id from a natural join b",
    ],
)
def test_unbounded_join(sql: str) -> None:
    (finding,) = draft("FINOPS-005", sql)
    assert "lacks an explicit predicate" in finding.message


@pytest.mark.parametrize(
    "clause",
    [
        "join b on 1=1",
        "join b on true",
        "left join b on 1=1",
        "right join b on true",
        "full outer join b on 'a'='a'",
        "join b on not false",
        "join b on not (1=0)",
        "join b on not (2<1)",
        "join b on not (1!=1)",
        "join b on not ('a' != 'a')",
        "join b on not (a.id=b.id and false)",
        "join b on not (1=0 or 2<1)",
        "join b on null is null",
        "join b on not (null is not null)",
        "join b on 1 between 0 and 2",
        "join b on not (1 between 2 and 3)",
        "join b on (1=1 and true)",
        "join b on a.id = b.id or 1=1",
    ],
)
def test_always_true_join_predicate(clause: str) -> None:
    sql = "select a.id from a\nCLAUSE".replace("CLAUSE", clause)
    (finding,) = draft("FINOPS-005", sql)
    assert finding.message == "JOIN to B uses an always-true join predicate."
    assert finding.location and finding.location.start_line == 2


@pytest.mark.parametrize(
    "sql",
    [
        "select a.id from a join b using(id)",
        "select a.id from a join b on a.id=b.id",
        "select a.id from a join b on a.id=b.id and 1=1",
        "select a.id from a join b on not (1=1)",
        "select a.id from a join b on not (a.id=b.id or false)",
        "select a.id from a join b on null is not null",
        "select a.id from a join b on 1 between 2 and 3",
        "select a.id from a join b on a.id between 0 and 2",
        "select a.id from a join b on not (a.id between 0 and 2)",
        "select a.id from a join b on not (1e38 + 1 != 1e38)",
        "select a.id from a join b on 1e38 + 1 between 0 and 1e38",
        "select a.id from a left join b on a.id=b.id",
        "with scalar_cte as (select 1 as n) select a.id from a left join scalar_cte on 1=1",
        "select a.id from a asof join b match_condition (a.ts >= b.ts) on true",
        "select a.id from a, b where a.id=b.id",
        "select a.id from a, lateral flatten(input => a.items) f",
        "with total as (select max(id) as n from b) select id from a cross join total",
    ],
)
def test_join_guards(sql: str) -> None:
    assert not draft("FINOPS-005", sql)


def test_natural_join_override_and_delta_joins() -> None:
    config = GateConfig(rules={"FINOPS-005": RuleOverride(params={"flag_natural_join": False})})
    assert not draft("FINOPS-005", "select id from a natural join b", config=config)
    sql = "select a.id from a cross join b {% if is_incremental() %}cross join c{% endif %}"
    assert len(draft("FINOPS-005", sql)) == 2


@pytest.mark.parametrize("materialized", ["view", "table", "incremental", "materialized_view"])
def test_unbounded_sort(materialized: str) -> None:
    assert draft("FINOPS-006", "select id from t order by id", materialized=materialized)


def test_limited_result() -> None:
    assert not draft("FINOPS-006", "select id from t order by id limit 10")


def test_nested_sort_and_ephemeral() -> None:
    assert not draft("FINOPS-006", "select row_number() over (order by id) as n from t")
    assert not draft("FINOPS-006", "select id from t order by id", materialized="ephemeral")


def test_distinct_union() -> None:
    assert draft("FINOPS-007", "select 1 union select 2")


def test_union_all() -> None:
    assert not draft("FINOPS-007", "select 1 union all select 2")


def test_nested_union_only_flags_distinct_arm() -> None:
    sql = "with x as (select 1 as id union distinct select 2) select id from x union all select 3"
    assert len(draft("FINOPS-007", sql)) == 1


def test_incremental_full_refresh() -> None:
    assert project("FINOPS-008", full_refresh=True)


def test_normal_incremental_run() -> None:
    assert not project("FINOPS-008", full_refresh=False, tags=["high_volume"])


def test_full_refresh_large_table_only() -> None:
    assert project("FINOPS-008", materialized="table", full_refresh=True, tags=["ledger"])
    assert not project(
        "FINOPS-008", materialized="table", full_refresh=True, stats={"row_count": 999}
    )


def test_merge_scope_honors_user_severity_override_on_large_table() -> None:
    info_cfg = GateConfig(rules={"FINOPS-002": RuleOverride(severity=Severity.INFO)})
    results = project("FINOPS-002", config=info_cfg, incremental_strategy="merge", tags=["ledger"])
    assert len(results) == 2 and all(f.severity == Severity.INFO for f in results)

    mixed_cfg = GateConfig(
        rules={
            "FINOPS-002": RuleOverride(
                severity=Severity.INFO, params={"large_table_severity": "warning"}
            )
        }
    )
    large_results = project(
        "FINOPS-002", config=mixed_cfg, incremental_strategy="merge", tags=["ledger"]
    )
    assert len(large_results) == 2 and all(f.severity == Severity.WARNING for f in large_results)
    (small_finding,) = project("FINOPS-002", config=mixed_cfg, incremental_strategy="merge")
    assert small_finding.severity == Severity.INFO


def test_star_projection_exists_and_explicit_layer_severities() -> None:
    for sql in (
        "select a.id from a where exists (select * from b where b.id = a.id)",
        "select a.id from a where not exists (select b.* from b where b.id = a.id)",
    ):
        assert not draft("FINOPS-003", sql, config=load_config(preset="strict"))

    explicit_cfg = GateConfig(
        rules={
            "FINOPS-003": RuleOverride(
                severity=Severity.INFO, params={"layer_severities": {"marts": "warning"}}
            )
        }
    )
    (mart_finding,) = draft("FINOPS-003", "select * from t", layer="marts", config=explicit_cfg)
    assert mart_finding.severity == Severity.WARNING
    (int_finding,) = draft(
        "FINOPS-003", "select * from t", layer="intermediate", config=explicit_cfg
    )
    assert int_finding.severity == Severity.INFO

    escalated_cfg = GateConfig(
        rules={
            "FINOPS-003": RuleOverride(
                severity=Severity.WARNING, params={"layer_severities": {"marts": "error"}}
            )
        }
    )
    (escalated,) = draft("FINOPS-003", "select * from t", layer="marts", config=escalated_cfg)
    assert escalated.severity == Severity.ERROR


@pytest.mark.parametrize(
    "sql",
    [
        "select a.id, f.value from a, table(flatten(input => a.items)) f",
        "select a.id, f.value from a, lateral table(flatten(input => a.items)) f",
        "select a.id from a asof join b match_condition (a.ts >= b.ts)",
        "select a.id from a asof join b match_condition (a.ts >= b.ts) on a.id = b.id",
    ],
)
def test_snowflake_table_flatten_and_asof_join_guards(sql: str) -> None:
    assert not draft("FINOPS-005", sql)


def test_incremental_branch_checks_survive_compiled_code() -> None:
    star_sql = """select id from {{ ref('a') }}
    {% if is_incremental() %}
    union all select * from {{ ref('b') }}
    {% endif %}"""
    star_findings = project(
        "FINOPS-003",
        raw_code=star_sql,
        fields={
            "compiled_code": "select id from db.sch.a",
            "original_file_path": "models/marts/o.sql",
        },
    )
    assert len(star_findings) == 1 and star_findings[0].location
    assert star_findings[0].location.start_line == 3

    shared_star = """select * from {{ ref('a') }}
    {% if is_incremental() %}
    where id > 5
    {% endif %}"""
    assert (
        len(
            project(
                "FINOPS-003",
                raw_code=shared_star,
                fields={
                    "compiled_code": "select * from db.sch.a",
                    "original_file_path": "models/marts/o.sql",
                },
            )
        )
        == 1
    )

    order_sql = """select id from {{ ref('a') }}
    {% if is_incremental() %}
    where id > 5
    order by id
    {% endif %}"""
    order_findings = project(
        "FINOPS-006",
        raw_code=order_sql,
        fields={"compiled_code": "select id from db.sch.a"},
    )
    assert len(order_findings) == 1 and order_findings[0].location
    assert order_findings[0].location.start_line == 4

    shared_order = """select id from {{ ref('a') }}
    {% if is_incremental() %}
    where id > 5
    {% endif %}
    order by id"""
    assert (
        len(
            project(
                "FINOPS-006",
                raw_code=shared_order,
                fields={"compiled_code": "select id from db.sch.a order by id"},
            )
        )
        == 1
    )

    union_sql = """select id from {{ ref('a') }}
    {% if is_incremental() %}
    union
    select id from {{ ref('b') }}
    {% endif %}"""
    union_findings = project(
        "FINOPS-007",
        raw_code=union_sql,
        fields={"compiled_code": "select id from db.sch.a"},
    )
    assert len(union_findings) == 1 and union_findings[0].location
    assert union_findings[0].location.start_line == 3

    shared_union = """select id from {{ ref('a') }}
    union
    select id from {{ ref('b') }}
    {% if is_incremental() %}
    where id > 5
    {% endif %}"""
    assert (
        len(
            project(
                "FINOPS-007",
                raw_code=shared_union,
                fields={"compiled_code": "select id from db.sch.a union select id from db.sch.b"},
            )
        )
        == 1
    )


def test_invalid_severity_params_raise_config_error() -> None:
    bad_merge = GateConfig(
        rules={"FINOPS-002": RuleOverride(params={"large_table_severity": "critical"})}
    )
    with pytest.raises(ConfigError, match="large_table_severity"):
        project("FINOPS-002", config=bad_merge, incremental_strategy="merge", tags=["ledger"])

    bad_layer = GateConfig(
        rules={"FINOPS-003": RuleOverride(params={"layer_severities": {"marts": "critical"}})}
    )
    with pytest.raises(ConfigError, match="layer_severities"):
        draft("FINOPS-003", "select * from t", config=bad_layer)

    bad_mapping = GateConfig(
        rules={"FINOPS-003": RuleOverride(params={"layer_severities": "invalid"})}
    )
    with pytest.raises(ConfigError, match="layer_severities"):
        draft("FINOPS-003", "select * from t", config=bad_mapping)

    bad_non_string = GateConfig(
        rules={"FINOPS-002": RuleOverride(params={"large_table_severity": 123})}
    )
    with pytest.raises(ConfigError, match="large_table_severity"):
        project("FINOPS-002", config=bad_non_string, incremental_strategy="merge")


@pytest.mark.parametrize(
    "clause",
    [
        "WHERE created_at::DATE = '2026-01-01'",
        "WHERE DATE(created_at) = '2026-01-01'",
        "WHERE SUBSTR(email, 1, 3) = 'abc'",
        "CROSS JOIN {{ ref('stg_fx') }}",
        "LEFT JOIN {{ source('raw', 'fx') }}",
    ],
)
def test_inline_ignore_after_jinja_expansion(clause: str) -> None:
    rule = "FINOPS-004" if clause.startswith("WHERE") else "FINOPS-005"
    raw = "SELECT id\nFROM {{ ref('orders') }}\n" + f"-- dbt-agent-gate: ignore[{rule}]\n{clause}"
    report = ENGINE.evaluate_sql(raw, packs=["finops"])
    assert not report.findings and not report.parse_warnings
    (finding,) = report.suppressed_findings
    assert finding.rule_id == rule and finding.location and finding.location.start_line == 4


def test_identical_predicates_in_opposite_branches_keep_separate_suppressions() -> None:
    raw = """select id from t
{% if is_incremental() %}
-- dbt-agent-gate: ignore[FINOPS-004]
WHERE DATE(created_at) = '2026-01-01'
{% else %}
WHERE DATE(created_at) = '2026-01-01'
{% endif %}"""
    report = ENGINE.evaluate_sql(raw, packs=["finops"], materialized="incremental")
    assert not report.parse_warnings
    (active,) = [f for f in report.findings if f.rule_id == "FINOPS-004"]
    (suppressed,) = report.suppressed_findings
    assert active.location and active.location.start_line == 6
    assert suppressed.rule_id == "FINOPS-004"
    assert suppressed.location and suppressed.location.start_line == 4

    # Same invariant when compiled_code is populated in the manifest from either branch.
    for compiled in (
        "select id from db.sch.t\nWHERE DATE(created_at) = '2026-01-01'",
        "select id from db.sch.t\n-- dbt-agent-gate: ignore[FINOPS-004]\n"
        "WHERE DATE(created_at) = '2026-01-01'",
    ):
        graph = parse_manifest_data(
            {
                "metadata": {"dbt_schema_version": "v12", "project_name": "shop"},
                "nodes": {
                    UID: {
                        "database": "db",
                        "schema": "marts",
                        "original_file_path": "models/marts/target.sql",
                        "raw_code": raw,
                        "compiled_code": compiled,
                        "config": {"materialized": "incremental"},
                    }
                },
            }
        )
        loaded = LoadedProject(graph, GateConfig(), (UID,), build_mapping_schema(graph))
        proj_report = ENGINE.evaluate_project(loaded, packs=["finops"])
        (proj_active,) = [f for f in proj_report.findings if f.rule_id == "FINOPS-004"]
        (proj_suppressed,) = [
            f for f in proj_report.suppressed_findings if f.rule_id == "FINOPS-004"
        ]
        assert proj_active.location and proj_active.location.start_line == 6
        assert proj_suppressed.location and proj_suppressed.location.start_line == 4


@pytest.mark.parametrize(
    "clause",
    [
        "where true",
        "where 2 = 1 + 1",
        "where 1 + 1 = 2",
        "where 3 > 1",
        "where 0 <> 1",
        "where -(4 - 1) * 2 < -5",
        "where 0.1 + 0.2 >= 0.3",
        "where (1 + 2) <= 3",
        "left join (select id from dim where active = 1) d on t.id = d.id",
        "right join (select id from dim where active = 1) d on t.id = d.id",
        "full join (select id from dim where active = 1) d on t.id = d.id",
        "where not false",
        "where 'a' = 'a'",
        "where 1=1 and 2=2",
        "where (1=1 or ts > 5)",
        "having true",
        "inner join w on 1=1",
        "left join w on t.ts > w.ts",
        "right join w using(id)",
        "full join w using(id)",
        "cross join w",
    ],
)
def test_incremental_tautologies_and_nonrestricting_joins(clause: str) -> None:
    raw = "select t.id from t {% if is_incremental() %}CLAUSE{% endif %}".replace("CLAUSE", clause)
    assert draft("FINOPS-001", raw, materialized="incremental")


def test_filter_in_cte_only_used_by_outer_join_is_not_incremental() -> None:
    raw = """with d as (select id from dim where active = 1)
    select t.id from t
    {% if is_incremental() %}left join d on t.id = d.id{% endif %}"""
    assert draft("FINOPS-001", raw, materialized="incremental")


def test_left_join_does_not_turn_an_existing_filter_into_a_new_one() -> None:
    raw = """select t.id from t
    {% if is_incremental() %}left join w on t.id = w.id{% endif %}
    where t.active"""
    assert draft("FINOPS-001", raw, materialized="incremental")


@pytest.mark.parametrize(
    "clause",
    [
        "group by t.id having max(t.ts) > 5",
        "where 1 + 1 > 2",
        "where 2 = t.id + 1",
        "inner join (select max(ts) as max_ts from {{ this }}) w on t.ts > w.max_ts",
        "semi join w on t.id = w.id",
        "join w using(id)",
        "natural join w",
    ],
)
def test_incremental_restricting_clauses(clause: str) -> None:
    raw = "select t.id from t {% if is_incremental() %}CLAUSE{% endif %}".replace("CLAUSE", clause)
    assert not draft("FINOPS-001", raw, materialized="incremental")


@pytest.mark.parametrize(
    "raw",
    [
        "select (",
        "{% if is_incremental() %}select ({% else %}select 1{% endif %}",
        "{% if is_incremental() %}select 1{% else %}select ({% endif %}",
        "{% if is_incremental() %}select 1{% endif %}",
        "{% if not is_incremental() %}select 1{% endif %}",
    ],
)
def test_indeterminate_incremental_filter_does_not_report(raw: str) -> None:
    assert not project("FINOPS-001", raw_code=raw)


@pytest.mark.parametrize(
    ("sql", "flagged"),
    [
        ("(select * from t order by id) limit 10", False),
        ("(select * from t) order by id", True),
        ("((select * from t order by id))", True),
        ("(select * from t order by id limit 10) order by id", True),
    ],
)
def test_outer_grouping_limit_applies_only_inward(sql: str, flagged: bool) -> None:
    assert bool(draft("FINOPS-006", sql)) == flagged


@pytest.mark.parametrize("raw", ["select id from {{ ref('stg_a') }}", ""])
def test_mart_does_not_inherit_ephemeral_finops_violations(raw: str) -> None:
    parent = "model.shop.stg_a"
    upstream = "select * from events cross join fx where year(ts)=2026 union select * from archive"
    graph = parse_manifest_data(
        {
            "nodes": {
                parent: {"config": {"materialized": "ephemeral"}, "raw_code": upstream},
                UID: {
                    "original_file_path": "models/marts/fct_orders.sql",
                    "raw_code": raw,
                    "compiled_code": (
                        "with __dbt__cte__stg_a as (PARENT) select id from __dbt__cte__stg_a"
                    ).replace("PARENT", upstream),
                    "depends_on": {"nodes": [parent]},
                },
            },
        }
    )
    loaded = LoadedProject(graph, load_config(preset="strict"), (UID,), build_mapping_schema(graph))
    report = ENGINE.evaluate_project(loaded, packs=["finops"])
    assert not report.findings, report.findings


def test_unbounded_join_exempts_scalar_derived_table_and_float_literals() -> None:
    assert not draft(
        "FINOPS-005",
        "select a.id, totals.n from a join (select count(*) as n from b) as totals on true",
    )
    assert not draft("FINOPS-005", "select a.id from a join b on 1e16 + 1 > 1e16")

from pathlib import Path

import pytest

from dbt_agent_gate.artifacts.manifest import parse_manifest_data
from dbt_agent_gate.sql import (
    MacroCall,
    RefCall,
    SourceCall,
    has_incremental_filter,
    parse_snowflake_sql,
    render_model_sql,
    select_analysis_sql,
)

FIXTURES = Path(__file__).parents[1] / "fixtures/sql"


def test_incremental_and_line_preservation() -> None:
    raw = (FIXTURES / "incremental.sql").read_text()
    model = parse_manifest_data(
        {
            "nodes": {
                "model.test.customers": {
                    "raw_code": raw,
                    "compiled_code": "select customer_id, updated_at from STG_CUSTOMERS",
                }
            }
        }
    ).models["model.test.customers"]
    rendered = render_model_sql(raw, model=model)
    assert not rendered.warnings
    assert rendered.ref_calls == (RefCall(None, "stg_customers", 8),)
    assert rendered.has_is_incremental_call and rendered.incremental_sql
    assert rendered.incremental_sql.splitlines()[9].startswith("where updated_at")
    assert rendered.incremental_sql.endswith("\n")
    assert "where" not in rendered.full_refresh_sql
    assert rendered.full_refresh_sql.splitlines()[6] == "select customer_id, updated_at"
    assert select_analysis_sql(model, rendered) == model.compiled_code
    assert has_incremental_filter(
        parse_snowflake_sql(rendered.full_refresh_sql),
        parse_snowflake_sql(rendered.incremental_sql),
    )
    blank = model.model_copy(update={"compiled_code": "   "})
    assert (
        select_analysis_sql(blank)
        == select_analysis_sql(blank, rendered)
        == rendered.full_refresh_sql
    )


def test_comments_and_literals() -> None:
    raw = "{# is_incremental() #}\nselect 'is_incremental()', {{\n var('number', 0)\n}}"
    result = render_model_sql(raw)
    assert not result.has_is_incremental_call and result.incremental_sql is None
    assert result.full_refresh_sql == "\nselect 'is_incremental()', 0"
    assert (
        render_model_sql("{% raw %}{{ config() }}{% endraw %}").full_refresh_sql == "{{ config() }}"
    )


def test_graph_and_sentinels() -> None:
    graph = parse_manifest_data(
        {
            "metadata": {"project_name": "app"},
            "nodes": {
                "model.ext.orders": {"package_name": "ext", "alias": "external"},
                "model.app.orders": {
                    "database": "db",
                    "schema": "stage",
                    "alias": '"Orders.v1"',
                    "version": 1,
                },
            },
            "sources": {
                "source.app.raw.orders": {
                    "source_name": "raw",
                    "identifier": "physical",
                    "schema": "kyc",
                }
            },
        }
    )
    sql = """select {{ this.schema }}, {{ this.name }}, {{ this.include(database=False) }}
from {{ ref('orders', v=1) }}
join {{ ref('ext','orders') }}
join {{ source('raw','orders') }}
join {{ this }}"""
    rendered = render_model_sql(sql, graph=graph, model=graph.models["model.app.orders"])
    assert rendered.ref_calls == (RefCall(None, "orders", 2, "1"), RefCall("ext", "orders", 3))
    assert rendered.source_calls == (SourceCall("raw", "orders", 4),)
    assert rendered.full_refresh_sql.splitlines() == [
        'select stage, "Orders.v1", STAGE."Orders.v1"',
        'from DB.STAGE."Orders.v1"',
        "join EXTERNAL",
        "join KYC.PHYSICAL",
        'join DB.STAGE."Orders.v1"',
    ]
    assert "__DBT_REF__.__DBT_REF__.ORDERS" in rendered.sentinel_sql
    assert "__DBT_SOURCE__.RAW.ORDERS" in rendered.sentinel_sql
    assert '__DBT_THIS__.__DBT_THIS__."Orders.v1"' in rendered.sentinel_sql
    assert "RAW_DB.RAW.ORDERS" in render_model_sql(sql).full_refresh_sql
    fallback = render_model_sql("{{ ref(var('x','unknown')) }}", graph=graph)
    assert not fallback.ref_calls and fallback.full_refresh_sql == "ANALYTICS_DB.PUBLIC.UNKNOWN"


def test_safe_stubs() -> None:
    sql = """{{ config(materialized='view') }}{{ log('hi') }}\
{{ var('a',0) }}|{{ var('b',False) }}|{{ var('c','') }}|{{ env_var('x',0) }}
{{ var('key') }} {{ env_var('PATH') }} {{ target.name }} {{ target.type }}
{{ adapter.quote('a"b') }} {{ adapter.get_relation() }} {{ execute }} {{ flags.FULL_REFRESH }}
{% if absent %}bad{% endif %}{% for x in missing %}bad{% endfor %}{{ this }}"""
    result = render_model_sql(sql)
    assert result.full_refresh_sql.splitlines() == [
        "0|False||0",
        "__dbt_var_key__ __dbt_env_PATH__ ci snowflake",
        '"a""b" None False False',
        "ANALYTICS_DB.PUBLIC.THIS_MODEL",
    ]
    assert not result.warnings


def test_dotted_unknown_macros() -> None:
    result = render_model_sql((FIXTURES / "unknown.sql").read_text())
    assert len(result.warnings) == 2
    assert MacroCall("dbt_utils.generate_surrogate_key", 1) in result.macro_calls
    assert "__dbt_stub_dbt_utils_generate_surrogate_key__" in result.full_refresh_sql
    assert parse_snowflake_sql(result.full_refresh_sql).primary is not None


def test_executed_macros_only_include_full_refresh_calls() -> None:
    rendered = render_model_sql(
        "{% if is_incremental() %}{{ skipped() }}"
        "{% else %}{{ pkg.apply_snowflake_tags() }}{% endif %}"
    )
    assert rendered.executed_macro_calls == ("pkg.apply_snowflake_tags",)


def test_bounded_globals_and_undefined_call_behavior() -> None:
    sql = """{% set ns = namespace(x=1) %}{% set ns.x = 2 %}{{ ns.x }}
{% set sep = joiner(',') %}{% for i in range(1, 4) %}{{ sep() }}{{ i }}{% endfor %}
{{ dict(k=3).k }} {{ cycler('a', 'b').next() }} {{ lipsum is defined }}
{% if missing() %}bad{% endif %}{% for c in missing() %}bad{% endfor %}{{ missing() }}"""
    result = render_model_sql(sql)
    assert result.full_refresh_sql.splitlines() == [
        "2",
        "1,2,3",
        "3 a False",
        "__dbt_stub_missing__",
    ]
    assert result.warnings == ("Unknown Jinja macro or variable: missing",)
    assert render_model_sql("{{ missing().attr }}").full_refresh_sql == "__dbt_stub_missing_attr__"
    assert render_model_sql("{{ range(20000,0,-2)|length }}").full_refresh_sql == "10000"
    for stop in (10_001, 10**100):
        limited = render_model_sql("{{ range(" + str(stop) + ") }}")
        assert not limited.full_refresh_sql
        assert limited.warnings == ("ValueError: range() exceeds offline render limit",)


def test_versioned_relations_and_properties() -> None:
    graph = parse_manifest_data(
        {
            "metadata": {"project_name": "shop"},
            "nodes": {
                "model.shop.t.v1": {
                    "name": "t",
                    "version": 1,
                    "latest_version": "2",
                    "alias": "old",
                },
                "model.shop.t.v2": {
                    "name": "t",
                    "version": "2",
                    "latest_version": 2,
                    "database": "db",
                    "schema": "stage",
                    "alias": "current_t",
                },
                "model.ext.t": {"package_name": "ext", "version": True, "latest_version": []},
            },
            "sources": {
                "source.shop.raw.t": {
                    "source_name": "raw",
                    "database": "wh",
                    "schema": "landing",
                    "identifier": "events",
                }
            },
        }
    )
    assert graph.models["model.shop.t.v1"].version == 1
    assert graph.models["model.shop.t.v2"].version == "2"
    assert graph.models["model.ext.t"].version is graph.models["model.ext.t"].latest_version is None
    sql = """{{ ref('t', version='1') }} {{ ref('t', v=2) }} {{ ref('t', v=3) }}
{% set r = ref('t') %}{{ r.include(database=False) }} {{ r.database }} {{ r.schema }} {{ r.name }}
{% set s = source('raw','t') -%}
{{ s }} {{ s.include(database=False) }} {{ s.schema }} {{ s.identifier }}"""
    result = render_model_sql(sql, graph=graph)
    assert not result.warnings
    assert result.full_refresh_sql.splitlines() == [
        "OLD DB.STAGE.CURRENT_T ANALYTICS_DB.PUBLIC.T",
        "STAGE.CURRENT_T db stage current_t",
        "WH.LANDING.EVENTS LANDING.EVENTS landing events",
    ]
    assert [r.version for r in result.ref_calls] == ["1", "2", "3", None]
    assert "__DBT_REF__.__DBT_REF__.T" in result.sentinel_sql
    assert result.sentinel_sql.count("__DBT_SOURCE__.RAW.T") == 2


@pytest.mark.parametrize("marker", ["", "-"])
def test_snapshot_tags_keep_lexer_boundaries_and_source_lines(marker: str) -> None:
    raw = """{# {% snapshot ignored %} #}
{%@ snapshot
    history @%}
select '{{ "{% endsnapshot %}" }}', '{% raw %}{% snapshot literal %}{% endraw %}'
from {{ ref('stg_a') }}
{%@ endsnapshot @%}
""".replace("@", marker)
    result = render_model_sql(raw)
    assert not result.warnings and result.raw_code == raw
    assert result.full_refresh_sql.count("\n") == raw.count("\n")
    assert result.full_refresh_sql.splitlines()[3:5] == [
        "select '{% endsnapshot %}', '{% snapshot literal %}'",
        "from ANALYTICS_DB.PUBLIC.STG_A",
    ]
    assert result.ref_calls == (RefCall(None, "stg_a", 5),)


def test_snapshot_tag_inside_sql_literal_is_data() -> None:
    raw = (
        "{% snapshot s %}\nselect '{% snapshot text %}', $$ {% endsnapshot %} $$\n{% endsnapshot %}"
    )
    assert render_model_sql(raw).full_refresh_sql == (
        "\nselect '{% snapshot text %}', $$ {% endsnapshot %} $$\n"
    )


@pytest.mark.parametrize(
    ("sql", "error"),
    [
        ("{{ ''.__class__.__mro__[1].__subclasses__() }}", "SecurityError"),
        ((FIXTURES / "malformed.sql").read_text(), "TemplateSyntaxError"),
        ("{{ missing + 1 }}", "UndefinedError"),
        ("{{ 1/0 }}", "ZeroDivisionError"),
    ],
)
def test_sandbox_and_errors(sql: str, error: str) -> None:
    result = render_model_sql(sql)
    assert not result.full_refresh_sql and error in result.warnings[0]


def test_incremental_sentinel_and_isolated_flags() -> None:
    sql = """select id from {{ ref('stg_orders') }}
{% if is_incremental() %}
where ts > (select max(ts) from {{ this.include(database=False, schema=False) }})
and id in (select id from PROD_DB.RAW.HARDCODED_TBL)
{% endif %}"""
    rendered = render_model_sql(sql)
    assert rendered.incremental_sentinel_sql is not None
    assert "__DBT_REF__.__DBT_REF__.STG_ORDERS" in rendered.incremental_sentinel_sql
    assert "__DBT_THIS__.__DBT_THIS__.THIS_MODEL" in rendered.incremental_sentinel_sql
    assert "PROD_DB.RAW.HARDCODED_TBL" in rendered.incremental_sentinel_sql
    assert "PROD_DB.RAW.HARDCODED_TBL" not in rendered.sentinel_sql
    # Immutable flags cannot leak mutations across passes.
    mutating = "{% if flags.update is defined %}{% endif %}{{ flags.FULL_REFRESH }}"
    assert render_model_sql(mutating).full_refresh_sql == "False"
    # Empty multiline expression raises TemplateSyntaxError cleanly, not IndexError.
    empty_expr = render_model_sql("{{\n}}")
    assert empty_expr.warnings and not empty_expr.full_refresh_sql


def test_analysis_uses_graph_or_cte_identifiers_but_ignores_literals() -> None:
    graph = parse_manifest_data(
        {
            "nodes": {
                "model.shop.stg": {"config": {"materialized": "ephemeral"}, "alias": "physical"},
                "model.shop.mart": {
                    "raw_code": "select id from {{ ref('stg') }}",
                    "compiled_code": "select 1 as id",
                    "depends_on": {"nodes": ["model.shop.stg"]},
                },
                "model.shop.other": {
                    "raw_code": "select 2 as id",
                    "compiled_code": "select id from __DBT__CTE__STG",
                },
            },
        }
    )
    assert select_analysis_sql(graph.models["model.shop.mart"], graph=graph) == (
        "select id from PHYSICAL"
    )
    other = graph.models["model.shop.other"]
    assert select_analysis_sql(other, graph=graph) == "select 2 as id"
    compiled = "select '__dbt__cte__stg' as txt from foo__dbt__cte__t -- __dbt__cte__stg"
    literal = other.model_copy(update={"compiled_code": compiled})
    assert select_analysis_sql(literal, graph=graph) == compiled

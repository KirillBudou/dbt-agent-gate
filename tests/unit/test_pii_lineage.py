from pathlib import Path
from typing import Any

import pytest
from sqlglot.errors import SqlglotError
from sqlglot.schema import MappingSchema

from dbt_agent_gate.artifacts.manifest import parse_manifest_data
from dbt_agent_gate.artifacts.schema_builder import build_mapping_schema
from dbt_agent_gate.models.artifacts import ColumnNode, DbtProjectGraph
from dbt_agent_gate.models.config import PiiConfig
from dbt_agent_gate.sql import (
    ModelLineage,
    has_pii_metadata,
    is_column_masked,
    trace_project_lineage,
)
from dbt_agent_gate.sql.ast import parse_snowflake_sql
from dbt_agent_gate.sql.lineage import _tag_parts, _Tracer

FIXTURES = Path(__file__).parents[1] / "fixtures/sql"
SOURCE = "source.app.raw_kyc.customers"
PII = PiiConfig()


def graph_for(nodes: dict[str, dict[str, Any]], *, ambiguous: bool = False) -> DbtProjectGraph:
    source = {
        "source_name": "raw_kyc",
        "database": "raw",
        "schema": "kyc",
        "columns": {
            "id": {},
            "email": {"tags": ["PII"]},
            "flag": {},
            "Mix.ed": {"quote": True, "meta": {"pii": True}},
        },
    }
    sources = {SOURCE: source}
    if ambiguous:
        sources["source.app.other.customers"] = {**source, "database": "external"}
    return parse_manifest_data(
        {
            "metadata": {"project_name": "app"},
            "nodes": {
                f"model.app.{name}": {"schema": "stage", "database": "analytics", **fields}
                for name, fields in nodes.items()
            },
            "sources": sources,
        }
    )


def trace(
    sql: str,
    *,
    pii_config: PiiConfig = PII,
    empty: bool = False,
    ambiguous: bool = False,
    **fields: Any,
) -> ModelLineage:
    graph = graph_for({"output": {"raw_code": sql, **fields}}, ambiguous=ambiguous)
    schema = MappingSchema(dialect="snowflake") if empty else build_mapping_schema(graph)
    return trace_project_lineage(graph, schema, pii_config).models["model.app.output"]


def test_three_hops_and_mask_drop() -> None:
    graph = graph_for(
        {
            "dim_customers": {
                "raw_code": "select lower(customer_email) as email_lower "
                "from {{ ref('int_customers') }}",
                "depends_on": {"nodes": ["model.app.int_customers"]},
            },
            "int_customers": {
                "raw_code": "select email as customer_email from {{ ref('stg_kyc_customers') }}",
                "depends_on": {"nodes": ["model.app.stg_kyc_customers"]},
                "config": {
                    "post-hook": "alter table {{ this }} modify column "
                    "customer_email set masking policy m"
                },
            },
            "stg_kyc_customers": {
                "raw_code": "select email from {{ source('raw_kyc','customers') }}",
                "depends_on": {"nodes": [SOURCE]},
            },
        }
    )
    project = trace_project_lineage(graph, build_mapping_schema(graph), PII)
    assert not project.warnings
    assert project.sources[SOURCE]["EMAIL"].has_pii_metadata
    intermediate = project.get_model("int_customers")
    assert intermediate and intermediate == project.get_model("model.app.int_customers")
    assert project.get_model("missing") is None
    protected = intermediate.columns["CUSTOMER_EMAIL"]
    assert protected.is_pii and protected.is_masked and protected.classification == "masked"
    status = project.models["model.app.dim_customers"].columns["EMAIL_LOWER"]
    assert status.is_pii and not status.is_masked and status.upstream_was_masked
    assert [(h.column, h.classification) for h in status.lineage_trace] == [
        ("EMAIL", "source_pii"),
        ("EMAIL", "passthrough"),
        ("CUSTOMER_EMAIL", "masked"),
        ("EMAIL_LOWER", "transformed_pii"),
    ]


@pytest.mark.parametrize(
    ("full", "incremental", "branch", "classification"),
    [
        ("sha2(email)", "email", "incremental", "passthrough"),
        ("email", "sha2(email)", "full_refresh", "passthrough"),
        ("email", "email", None, "passthrough"),
        ("sha2(email)", "hash(email)", None, "anonymized"),
    ],
)
def test_incremental_lineage(
    full: str, incremental: str, branch: str | None, classification: str
) -> None:
    sql = (
        "select {% if is_incremental() %}DELTA{% else %}FULL{% endif %} as contact "
        "from raw.kyc.customers {% if is_incremental() %}where id > 5{% endif %}"
    )
    model = trace(
        sql.replace("DELTA", incremental).replace("FULL", full),
        compiled_code="select hash(email) as contact from raw.kyc.customers",
    )
    assert not model.warnings
    status = model.columns["CONTACT"]
    assert status.branch == branch
    assert status.classification == classification
    assert status.is_pii == (classification == "passthrough")


def test_incremental_only_column_propagates_to_downstream_model() -> None:
    graph = graph_for(
        {
            "stg": {
                "raw_code": "select id {% if is_incremental() %}, email as contact{% endif %} "
                "from raw.kyc.customers",
            },
            "dim": {
                "raw_code": "select contact from {{ ref('stg') }}",
                "depends_on": {"nodes": ["model.app.stg"]},
            },
        }
    )
    project = trace_project_lineage(graph, build_mapping_schema(graph), PII)
    assert project.models["model.app.stg"].columns["CONTACT"].branch == "incremental"
    contact = project.models["model.app.dim"].columns["CONTACT"]
    assert contact.is_pii and contact.branch is None
    assert [hop.column for hop in contact.lineage_trace] == ["EMAIL", "CONTACT", "CONTACT"]


def test_unclean_incremental_render_keeps_compiled_evidence() -> None:
    model = trace(
        "select hash(email) as contact, {{ unknown_macro() }} as ignored from raw.kyc.customers "
        "{% if is_incremental() %}where id > 5{% endif %}",
        compiled_code="select email as contact from raw.kyc.customers",
    )
    assert model.warnings
    contact = model.columns["CONTACT"]
    assert contact.is_pii and contact.branch is None


@pytest.mark.parametrize(
    "projection",
    [
        "({{ missing_macro() }}",
        "{{ var('contact_column') }}",
        "{{ var('contact_column', 'hash(email)') }}",
    ],
)
def test_incomplete_incremental_branch_keeps_compiled_sql(projection: str) -> None:
    model = trace(
        "select {% if is_incremental() %}DELTA{% else %}hash(email){% endif %} "
        "as contact from raw.kyc.customers".replace("DELTA", projection),
        compiled_code="select email as contact from raw.kyc.customers",
    )
    status = model.columns["CONTACT"]
    assert status.is_pii and status.branch is None
    assert status.lineage_trace[0].column == "EMAIL"


def test_incomplete_render_checks_compiled_sql_even_when_analysis_prefers_render() -> None:
    model = trace(
        "select {{ var('column') }} as contact from raw.kyc.customers "
        "{% if is_incremental() %}where id > 1{% endif %}",
        compiled_code="with __dbt__cte__users as (select email from raw.kyc.customers) "
        "select email as contact from __dbt__cte__users",
    )
    assert model.columns["CONTACT"].is_pii


def test_clean_render_ignores_var_text_outside_jinja() -> None:
    model = trace(
        "select hash(email) as contact, 'var(' as label from raw.kyc.customers "
        "{% if is_incremental() %}where id > 1{% endif %} -- var('unused')",
        compiled_code="select email as contact from raw.kyc.customers",
    )
    assert not model.columns["CONTACT"].is_pii


def test_one_parseable_branch_keeps_its_label() -> None:
    model = trace(
        "select {% if is_incremental() %}({% else %}email{% endif %} as contact "
        "from raw.kyc.customers"
    )
    assert model.warnings
    assert model.columns["CONTACT"].is_pii and model.columns["CONTACT"].branch == "full_refresh"


@pytest.mark.parametrize(
    ("condition", "leak"),
    [("not is_incremental()", "incremental"), ("is_incremental()", "full_refresh")],
)
def test_branch_specific_masking_hooks(condition: str, leak: str) -> None:
    hook = (
        "{% if " + condition + " %}alter table {{ this }} modify column email "
        "set masking policy m{% endif %}"
    )
    model = trace(
        "select email from raw.kyc.customers {% if is_incremental() %}where id > 1{% endif %}",
        config={"post-hook": hook},
    )
    assert model.columns["EMAIL"].branch == leak
    assert not model.columns["EMAIL"].is_masked
    shared = trace(
        "select email from raw.kyc.customers",
        config={"materialized": "incremental", "post-hook": hook},
    )
    assert shared.columns["EMAIL"].branch == leak
    assert not shared.columns["EMAIL"].is_masked
    metadata_only = trace(
        "select id from raw.kyc.customers",
        columns={"email": {"tags": ["pii"]}},
        config={"post-hook": hook},
    )
    assert not metadata_only.columns["EMAIL"].is_masked


def test_multi_cte() -> None:
    model = trace((FIXTURES / "pii_ctes.sql").read_text())
    assert not model.warnings
    assert not model.columns["EMAIL_HASH"].is_pii
    assert model.columns["EMAIL_HASH"].classification == "anonymized"
    assert model.columns["EMAIL_LOWER"].classification == "transformed_pii"
    assert not model.columns["FLAG"].is_pii


@pytest.mark.parametrize(
    "function",
    [
        "md5(email)",
        "sha1(email)",
        "hash(email)",
        "sha2_hex(email,256)",
        "case when flag then hash(email) else md5(email) end",
    ],
)
def test_anonymized(function: str) -> None:
    result = trace("select FN as x from raw.kyc.customers".replace("FN", function))
    assert result.columns["X"].classification == "anonymized"
    assert not result.columns["X"].is_pii


@pytest.mark.parametrize(
    "function",
    [
        "count(distinct email)",
        "approx_count_distinct(email)",
        "hll(email)",
        "grouping(email)",
        "concat(count(email),hash(email))",
    ],
)
def test_aggregates(function: str) -> None:
    result = trace("select FN as x from raw.kyc.customers".replace("FN", function))
    assert result.columns["X"].classification == "aggregated"
    assert not result.columns["X"].is_pii


@pytest.mark.parametrize(
    "function",
    [
        "min(email)",
        "max(email)",
        "any_value(email)",
        "array_agg(email)",
        "listagg(email)",
        "object_agg(id,email)",
        "mode(email)",
        "first_value(email) over(order by id)",
        "last_value(email) over(order by id)",
        "coalesce(email,'unknown')",
        "lower(trim(email))",
        "iff(flag,email,sha2(email,256))",
        "case when flag then sha2(email,256) else email end",
        "concat(sha2(email,256), email)",
        "cast(email as varchar)",
        "substr(email,1,3)",
        "concat(count(email),email)",
        "split_part(email,'@',1)",
    ],
)
def test_leaks(function: str) -> None:
    result = trace("select FN as x from raw.kyc.customers".replace("FN", function))
    assert result.columns["X"].classification == "transformed_pii"
    assert result.columns["X"].is_pii


def test_custom_functions_and_quoted_alias() -> None:
    config = PiiConfig(anonymization_functions=("custom_mask",))
    model = trace(
        'select custom_mask(email) as digest, md5(email) as d, "Mix.ed" as "case.Out" '
        "from raw.kyc.customers",
        pii_config=config,
    )
    assert model.columns["DIGEST"].classification == "anonymized"
    assert model.columns["D"].is_pii
    assert model.columns["case.Out"].is_pii
    assert model.columns["case.Out"].lineage_trace[0].column == "Mix.ed"


def test_exists() -> None:
    status = trace("select exists(select email from raw.kyc.customers) as found").columns["FOUND"]
    assert status.classification == "aggregated"


@pytest.mark.parametrize("operator", ["union", "union all"])
def test_all_union_branches(operator: str) -> None:
    sql = """select sha2(email,256) as digest from raw.kyc.customers
           OP select email from raw.kyc.customers""".replace("OP", operator)
    assert trace(sql).columns["DIGEST"].is_pii
    assert not trace(sql.replace("select email", "select md5(email)")).columns["DIGEST"].is_pii


def test_star_expansion() -> None:
    model = trace("select * from raw.kyc.customers")
    assert model.columns["EMAIL"].is_pii and not model.wildcard_pii_columns
    assert model.columns["Mix.ed"].is_pii
    assert not model.columns["ID"].is_pii
    excluded = trace("select * exclude (email) from raw.kyc.customers")
    assert "EMAIL" not in excluded.columns
    model = trace(
        "with t as (select * from raw.kyc.customers) "
        "select t.* rename (email as contact_email) from t"
    )
    assert model.columns["CONTACT_EMAIL"].is_pii and "EMAIL" not in model.columns
    assert not model.wildcard_pii_columns
    model = trace("select * ilike '%mai_' from raw.kyc.customers")
    assert set(model.columns) == {"EMAIL"} and model.columns["EMAIL"].is_pii


@pytest.mark.parametrize(
    ("table", "empty"),
    [("raw.kyc.customers", True), ("raw.kyc.customers", False), ("unknown_table", False)],
)
def test_safe_nested_stars(table: str, empty: bool) -> None:
    model = trace("select count(*) as n, hash(*) as h from T".replace("T", table), empty=empty)
    assert not model.warnings and not model.wildcard_pii_columns
    for key, kind in (("N", "aggregated"), ("H", "anonymized")):
        assert model.columns[key].classification == kind
        assert not model.columns[key].is_pii


@pytest.mark.parametrize("star", ["*", "u.*"])
def test_mixed_wildcard_keeps_both_origins(star: str) -> None:
    graph = graph_for({})
    schema = build_mapping_schema(graph)
    tracer = _Tracer(graph, schema, PII)
    tracer.known = trace_project_lineage(graph, schema, PII).sources
    sql = (
        "with u as (select email from raw.kyc.customers), "
        'v as (select "Mix.ed" as other_pii from raw.kyc.customers) '
        "select object_construct('k', other_pii, 'rest', object_construct(STAR)) as payload "
        "from u cross join v"
    ).replace("STAR", star)
    query = parse_snowflake_sql(sql, raw_sql=sql).primary
    assert query is not None
    paths = tracer._trace(query)["PAYLOAD"].paths
    assert sorted(p.origin.column for p in paths) == ["EMAIL", "Mix.ed"]
    assert all(p.kind == "transformed_pii" for p in paths)


def test_cte_keeps_wildcard_alongside_hashed_explicit_input() -> None:
    model = trace(
        "with u as (select object_construct('k', hash(email), 'rest', object_construct(*)) "
        "as payload from raw.kyc.customers) select payload from u"
    )
    assert not model.warnings
    assert model.columns["PAYLOAD"].classification == "transformed_pii"


@pytest.mark.parametrize(
    "sql",
    [
        "with u(id, email) as (select email, id from raw.kyc.customers) "
        "select object_construct(* exclude email) as payload from u",
        "select object_construct(* exclude email) as payload "
        "from (select email, id from raw.kyc.customers) as u(id, email)",
        "select object_construct(* exclude key_id) as payload "
        "from (select id, email from raw.kyc.customers) as u(key_id)",
    ],
)
def test_wildcard_respects_positional_source_aliases(sql: str) -> None:
    status = trace(sql).columns["PAYLOAD"]
    assert status.is_pii and status.lineage_trace[0].column == "EMAIL"


@pytest.mark.parametrize("empty", [True, False])
def test_scalar_subquery_wildcard(empty: bool) -> None:
    model = trace(
        "select (select object_construct(*) from raw.kyc.customers limit 1) as payload",
        empty=empty,
    )
    status = model.columns["PAYLOAD"]
    assert status.is_pii and status.classification == "transformed_pii"
    assert status.wildcard_unverified is empty
    assert any("Incomplete wildcard expansion in PAYLOAD" in w for w in model.warnings) is empty


def test_scalar_wildcard_preserves_sibling_and_enclosing_protection() -> None:
    model = trace(
        "select object_construct('k', hash(email), 'v', "
        "(select object_construct(*) from raw.kyc.customers limit 1)) as payload, "
        "hash((select object_construct(*) from raw.kyc.customers limit 1)) as digest "
        "from raw.kyc.customers"
    )
    assert model.columns["PAYLOAD"].is_pii
    assert model.columns["DIGEST"].classification == "anonymized"


def test_downstream_wildcard_incomplete_despite_known_projection() -> None:
    model = trace(
        "select object_construct(*) as payload from (select 1 as id, * from unknown_table)"
    )
    assert any("Incomplete wildcard expansion in PAYLOAD" in w for w in model.warnings)


def test_nested_star_does_not_change_union_positions() -> None:
    model = trace(
        "select id as payload from raw.kyc.customers union all "
        "select object_construct(*) as other_name from raw.kyc.customers",
        empty=True,
    )
    assert set(model.columns) == {"PAYLOAD"}
    assert model.columns["PAYLOAD"].is_pii and model.columns["PAYLOAD"].wildcard_unverified


@pytest.mark.parametrize("function", ["count", "hash"])
def test_no_path_union_requires_protection_in_every_arm(function: str) -> None:
    sql = "select FUNC(*) as ssn from a union all select ssn from b".replace("FUNC", function)
    assert trace(sql).columns["SSN"].classification is None
    assert trace(sql.replace("select ssn", "select *")).columns["SSN"].classification is None
    safe = trace(sql.replace("select ssn", "select count(*)"))
    assert safe.columns["SSN"].classification in {"aggregated", "anonymized"}


@pytest.mark.parametrize(
    ("sql", "empty"),
    [
        ("select object_construct(*) as payload from raw.kyc.customers", True),
        (
            "with u as (select * from raw.kyc.customers) "
            "select object_construct(u.*) as payload from u",
            True,
        ),
        (
            "select object_construct(*) as payload from raw.kyc.customers cross join unknown_table",
            False,
        ),
    ],
)
def test_incomplete_nested_wildcard(sql: str, empty: bool) -> None:
    model = trace(sql, empty=empty)
    assert any("Incomplete wildcard expansion in PAYLOAD" in w for w in model.warnings)
    assert model.wildcard_pii_columns["PAYLOAD"].wildcard_unverified


def test_nested_wildcard_only_checks_matching_sources() -> None:
    model = trace(
        "select object_construct(u.* ilike '%mai_') as payload, "
        "object_construct(u.* ilike 'id') as ids from raw.kyc.customers u cross join unknown_table"
    )
    assert not model.warnings
    assert model.columns["PAYLOAD"].lineage_trace[0].column == "EMAIL"
    assert not model.columns["IDS"].is_pii
    missing = trace("select object_construct(z.*) as payload from raw.kyc.customers u")
    assert any("Incomplete wildcard expansion in PAYLOAD" in w for w in missing.warnings)


def test_missing_schema_star_and_cte_projection() -> None:
    model = trace("select c.* rename (email as contact) from raw.kyc.customers c", empty=True)
    assert model.wildcard_pii_columns["CONTACT"].is_pii
    assert model.columns["CONTACT"].wildcard_unverified
    assert "EMAIL" not in model.columns
    model = trace("select * exclude (email) from raw.kyc.customers", empty=True)
    assert "EMAIL" not in model.columns
    model = trace("with t as (select * from raw.kyc.customers) select id from t", empty=True)
    assert not model.wildcard_pii_columns
    graph = graph_for(
        {
            "stg": {"raw_code": "select email from {{ source('raw_kyc','customers') }}"},
            "dim": {
                "raw_code": "select * from {{ ref('stg') }}",
                "depends_on": {"nodes": ["model.app.stg"]},
            },
        }
    )
    project = trace_project_lineage(
        graph, build_mapping_schema(graph, infer_ast_projections=False), PII
    )
    assert project.models["model.app.dim"].wildcard_pii_columns["EMAIL"].is_pii
    inferred = trace_project_lineage(graph, build_mapping_schema(graph), PII)
    email = inferred.models["model.app.dim"].columns["EMAIL"]
    assert email.is_pii and not email.wildcard_unverified


@pytest.mark.parametrize("raw", ["select contact from {{ ref('stg') }}", ""])
def test_ephemeral_metadata_survives_compilation(raw: str) -> None:
    graph = graph_for(
        {
            "stg": {
                "raw_code": "select id as contact from raw.kyc.customers",
                "depends_on": {"nodes": [SOURCE]},
                "alias": "stage_contacts",
                "columns": {"contact": {"meta": {"pii": True}}},
                "config": {
                    "materialized": "ephemeral",
                    "post-hook": (
                        "alter table {{ this }} modify column contact set masking policy m"
                    ),
                },
            },
            "dim": {
                "raw_code": raw,
                "compiled_code": (
                    "with __dbt__cte__stg as (select id as contact from raw.kyc.customers), "
                    "keep as (select contact from __DBT__CTE__STG) select contact from keep"
                ),
                "depends_on": {"nodes": ["model.app.stg"]},
            },
        }
    )
    result = trace_project_lineage(graph, build_mapping_schema(graph), PII)
    assert not result.warnings
    contact = result.models["model.app.dim"].columns["CONTACT"]
    assert contact.is_pii and contact.upstream_was_masked
    assert contact.lineage_trace[-2].node_id == "model.app.stg"


def test_config_metadata() -> None:
    assert not has_pii_metadata(ColumnNode(name="id", normalized_name="ID", meta={"pii": 1}), PII)
    assert has_pii_metadata(
        ColumnNode(name="id", normalized_name="ID", meta={"classification": "ReSTRICTED"}), PII
    )
    assert has_pii_metadata(
        ColumnNode(name="id", normalized_name="ID", meta={"special": "yes"}),
        PiiConfig(pii_meta_keys={"special": ()}),
    )
    assert not has_pii_metadata(
        ColumnNode(name="id", normalized_name="ID", meta={"special": False}),
        PiiConfig(pii_meta_keys={"special": ()}),
    )
    graph = graph_for(
        {
            "seed": {
                "columns": {
                    "a": {"policy_tags": ["privacy"]},
                    "b": {"meta": {"masking_policy": "m"}},
                    "c": {"tags": ["Masked"]},
                    "d": {"meta": {"masking_policy": ""}},
                    "e": {"tags": ["pii"]},
                }
            }
        }
    )
    node = graph.models["model.app.seed"]
    assert all(is_column_masked(node, name, PII) for name in ("a", "b", "c"))
    assert not is_column_masked(node, "D", PII)
    seed = trace_project_lineage(graph, build_mapping_schema(graph), PII).models[node.unique_id]
    assert seed.columns["E"].classification == "source_pii"


def test_macro_only_and_compiled_priority() -> None:
    result = trace(
        "select hash(email) as email from raw.kyc.customers",
        compiled_code="select email from raw.kyc.customers",
        config={"post_hook": "{{ apply_snowflake_tags() }}"},
    )
    assert result.columns["EMAIL"].is_pii and not result.columns["EMAIL"].is_masked


def test_exotic_and_ambiguous() -> None:
    model = trace(
        "select c.email, f.value as v from raw.kyc.customers c, lateral flatten(input=>c.id) f"
    )
    assert model.columns["EMAIL"].is_pii
    model = trace("select email from customers", ambiguous=True)
    assert model.columns["EMAIL"].is_pii and model.warnings
    assert trace("select (").warnings


def test_scope_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    def unsupported(*args: object, **kwargs: object) -> None:
        raise SqlglotError("unsupported projection")

    monkeypatch.setattr("dbt_agent_gate.sql.lineage.lineage", unsupported)
    model = trace((FIXTURES / "pii_ctes.sql").read_text())
    assert model.warnings
    assert model.columns["EMAIL_HASH"].classification == "anonymized"
    assert model.columns["EMAIL_LOWER"].is_pii


def test_hash_above_positional_union() -> None:
    sql = """with combined as (
        select email as contact from raw.kyc.customers
        union all select sha2(email,256) from raw.kyc.customers
    ) select sha2(c.contact,256) as digest, c.contact as raw_value from combined c"""
    model = trace(sql)
    assert model.columns["DIGEST"].classification == "anonymized"
    assert model.columns["RAW_VALUE"].is_pii


def test_partial_star_and_qualified_scopes() -> None:
    sql = """select c.* from raw.kyc.customers c join other t on c.id=t.id"""
    graph = graph_for({"output": {"raw_code": sql}})
    schema = MappingSchema({"RAW": {"KYC": {"CUSTOMERS": {"ID": "INT"}}}}, dialect="snowflake")
    model = trace_project_lineage(graph, schema, PII).models["model.app.output"]
    assert model.wildcard_pii_columns["EMAIL"].wildcard_unverified
    model = trace('select "EMAIL", "Mix.ed" from raw.kyc.customers')
    assert model.columns["EMAIL"].is_pii and model.columns["Mix.ed"].is_pii


def test_qualification_failure_only_marks_stars(monkeypatch: pytest.MonkeyPatch) -> None:
    def unsupported(*args: object, **kwargs: object) -> None:
        raise SqlglotError("ambiguous suffix")

    monkeypatch.setattr("dbt_agent_gate.sql.lineage.qualify", unsupported)
    model = trace("select email from raw.kyc.customers")
    assert model.warnings and model.columns["EMAIL"].is_pii
    assert not model.wildcard_pii_columns
    model = trace("select * from raw.kyc.customers")
    assert model.wildcard_pii_columns["EMAIL"].is_pii


def test_hook_target_scoping_and_unset() -> None:
    graph = graph_for(
        {
            "other": {"raw_code": "select email from {{ source('raw_kyc', 'customers') }}"},
            "wrong_target": {
                "raw_code": "select email from {{ source('raw_kyc', 'customers') }}",
                "config": {
                    "post-hook": (
                        "alter table {{ ref('other') }} modify column email set masking policy m"
                    )
                },
            },
            "unset_after_set": {
                "raw_code": "select email from {{ source('raw_kyc', 'customers') }}",
                "config": {
                    "post-hook": [
                        "alter table {{ this }} modify column email set masking policy m",
                        "alter table {{ this }} modify column email unset masking policy",
                    ]
                },
            },
            "numeric_policy": {
                "raw_code": "select email from {{ source('raw_kyc', 'customers') }}",
                "config": {
                    "post-hook": "alter table {{ this }} modify column email set masking policy 123"
                },
            },
        }
    )
    project = trace_project_lineage(graph, build_mapping_schema(graph), PII)
    for name in ("wrong_target", "unset_after_set", "numeric_policy"):
        col = project.models[f"model.app.{name}"].columns["EMAIL"]
        assert col.is_pii and not col.is_masked, name


def test_union_by_name_and_incomplete_positional_union() -> None:
    by_name = trace(
        "select sha2(email, 256) as a, id as b from raw.kyc.customers "
        "union all by name "
        "select id as b, email as a from raw.kyc.customers"
    )
    assert by_name.columns["A"].is_pii
    assert not by_name.columns["B"].is_pii

    incomplete = trace(
        "select id, email from raw.kyc.customers union all select * from raw.kyc.customers",
        empty=True,
    )
    assert not incomplete.columns["ID"].is_pii
    assert incomplete.columns["EMAIL"].is_pii


def test_pivot_and_default_pii_spec_extras() -> None:
    pivoted_count = trace(
        "select * from (select id, email, flag from raw.kyc.customers) "
        "pivot(count(email) for flag in ('a', 'b'))"
    )
    assert not pivoted_count.columns["'a'"].is_pii
    assert pivoted_count.columns["'a'"].classification == "aggregated"

    pivoted_max = trace(
        "select * from (select id, email, flag from raw.kyc.customers) "
        "pivot(max(email) for flag in ('a', 'b'))"
    )
    assert pivoted_max.columns["'a'"].is_pii

    assert has_pii_metadata(
        ColumnNode(name="c", normalized_name="C", meta={"gdpr_category": "contact"}), PII
    )
    masked_fn = trace("select mask_pii(email) as m from raw.kyc.customers")
    assert (
        not masked_fn.columns["M"].is_pii and masked_fn.columns["M"].classification == "anonymized"
    )


@pytest.mark.parametrize("nested", [False, True])
def test_parenthesized_union_in_cte(nested: bool) -> None:
    arm = "(select id, email from raw.kyc.customers)"
    union = f"{arm} union all {arm}"
    if nested:
        union = f"({union}) union all {arm}"
    model = trace(
        " ".join(("with u as (", union, ") select sha2(email, 256) as email_hash from u"))
    )
    assert model.columns["EMAIL_HASH"].classification == "anonymized"
    assert not model.columns["EMAIL_HASH"].is_pii


def test_pivot_consumes_aggregate_and_for_columns() -> None:
    model = trace("select * from raw.kyc.customers pivot(count(email) for flag in ('a', 'b'))")
    assert set(model.columns) == {"ID", "Mix.ed", "'a'", "'b'"}
    for key in ("'a'", "'b'"):
        assert model.columns[key].classification == "aggregated"
        assert not model.columns[key].is_pii


@pytest.mark.parametrize(
    ("name", "parts"),
    [
        ('"WHERE"', ("WHERE",)),
        ("WHERE", ("WHERE",)),
        ("GOV.SELECT", ("GOV", "SELECT")),
        ('gov."Select"', ("GOV", "Select")),
        ("governance.masked", ("GOVERNANCE", "MASKED")),
        ('"a.b"."c"', ("a.b", "c")),
        ('"a"".b"."c"', ('a".b', "c")),
        ("", ()),
    ],
)
def test_masking_tag_parts(name: str, parts: tuple[str, ...]) -> None:
    assert _tag_parts(name) == parts


def test_unset_tag_preserves_masking_policy() -> None:
    model = trace(
        "select email from raw.kyc.customers",
        config={
            "post-hook": [
                "alter table {{ this }} modify column email set masking policy mask_email",
                "alter table {{ this }} modify column email unset tag (gov.pii)",
            ]
        },
    )
    assert model.columns["EMAIL"].is_masked
    assert model.columns["EMAIL"].classification == "masked"


def test_chained_pivot_reads_previous_aggregate() -> None:
    model = trace(
        "select * from raw.kyc.customers pivot(max(email) for flag in ('a', 'b')) "
        """pivot(count("'a'") for id in (1, 2))"""
    )
    assert set(model.columns) == {"Mix.ed", "'b'", "1", "2"}
    assert model.columns["'b'"].is_pii
    assert model.columns["1"].classification == model.columns["2"].classification == "aggregated"


def test_star_replace_with_hash_does_not_leak_raw_pii() -> None:
    model = trace("select * replace (sha2(email) as email) from raw.kyc.customers")
    assert not model.columns["EMAIL"].is_pii
    assert model.columns["EMAIL"].classification == "anonymized"


def test_target_context_retains_compiled_sql_evidence() -> None:
    model = trace(
        "select {% if target.name == 'prod' %}email{% else %}sha2(email){% endif %} as contact "
        "from raw.kyc.customers {% if is_incremental() %}where id > 5{% endif %}",
        compiled_code="select email as contact from raw.kyc.customers",
    )
    assert model.columns["CONTACT"].is_pii
    assert model.columns["CONTACT"].classification == "passthrough"

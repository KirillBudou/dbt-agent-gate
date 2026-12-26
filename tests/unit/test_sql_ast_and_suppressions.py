from pathlib import Path

import pytest
from sqlglot import exp

from dbt_agent_gate.models.config import FinOpsConfig
from dbt_agent_gate.sql import (
    HookMaskingTarget,
    extract_cte_names,
    extract_expression_columns,
    extract_hook_masking_targets,
    extract_predicates,
    extract_sql_snippet,
    extract_table_references,
    find_distinct_unions,
    find_expression_line,
    find_joins,
    find_non_sargable_predicates,
    find_redundant_top_level_order_by,
    find_star_projections,
    has_incremental_filter,
    parse_snowflake_sql,
    parse_suppressions,
    render_model_sql,
)

FIXTURES = Path(__file__).parents[1] / "fixtures/sql"


def query(sql: str) -> exp.Expr:
    parsed = parse_snowflake_sql(sql)
    assert parsed.primary is not None, parsed.parse_warnings
    return parsed.primary


def test_snowflake_scopes() -> None:
    sql = (FIXTURES / "snowflake.sql").read_text()
    expr = query(sql)
    assert len(extract_predicates(expr)) == 1
    (outer,) = find_star_projections(expr, raw_sql=sql)
    assert outer.is_outermost and outer.qualifier == "E" and outer.line == 4
    stars = find_star_projections(expr, include_ctes=True, raw_sql=sql)
    assert len(stars) == 2 and stars[1].in_cte and stars[1].line == 2
    (lateral,) = find_joins(expr, raw_sql=sql)
    assert lateral.is_lateral_flatten and not lateral.is_comma_join
    assert not find_redundant_top_level_order_by(expr)
    nested = query("select count(*), count(t.*) from (select * from a) t")
    assert not find_star_projections(nested)
    (star,) = find_star_projections(nested, include_ctes=True)
    assert star.in_subquery and not star.is_outermost


def test_recursive_ctes_and_tables() -> None:
    sql = """with recursive tree(n) as (
    select id from db.raw.tree
    union all select n+1 from tree where n<5
)
select * from tree t
cross join __DBT_REF__.__DBT_REF__.orders
cross join __DBT_SOURCE__.raw.customers
cross join __DBT_THIS__.__DBT_THIS__.m
cross join db.information_schema.tables
cross join snowflake.account_usage.query_history
cross join table(generator(rowcount=>10))
cross join (values (1)) v
cross join "db.dot".raw."MiXeD" as "Alias" """
    expr = query(sql)
    assert extract_cte_names(expr) == {"TREE"}
    tables = extract_table_references(expr, raw_sql=sql)
    assert len(tables) == 9
    assert {t.line for t in tables if t.is_cte} == {3, 5}
    assert {t.sentinel_kind for t in tables if t.is_sentinel} == {"ref", "source", "this"}
    assert sum(t.is_system for t in tables) == 2
    physical = [t for t in tables if not (t.is_system or t.is_cte or t.is_sentinel)]
    assert {t.fqn for t in physical} == {"DB.RAW.TREE", '"db.dot".RAW."MiXeD"'}
    assert any(t.parts == ("db.dot", "RAW", "MiXeD") and t.alias == "Alias" for t in physical)


def test_lines_and_parse_failure() -> None:
    sql = "-- select * from fake\nselect '*', 'raw.t',\n *\nfrom raw.t\ncross join b\norder by ts"
    expr = query(sql)
    assert find_star_projections(expr, raw_sql=sql)[0].line == 3
    assert extract_table_references(expr, raw_sql=sql)[0].line == 4
    assert find_joins(expr, raw_sql=sql)[0].line == 5
    assert find_redundant_top_level_order_by(expr, raw_sql=sql)[0].line == 6
    assert extract_sql_snippet(sql, 4) == " *\nfrom raw.t\ncross join b"
    table = expr.find(exp.Table)
    assert table and find_expression_line(table, "-- raw.t\nselect 'raw.t'\nfrom RAW.T", sql) == 3
    assert find_expression_line(table, "select 1", sql) == 1
    assert find_expression_line(exp.Star(), "select 1") == 1
    assert find_expression_line(table, "'unterminated") == 4
    assert not parse_snowflake_sql("").primary
    assert parse_snowflake_sql("select (").parse_warnings
    assert len(parse_snowflake_sql("select 1;select 2;").expressions) == 2


@pytest.mark.parametrize(
    ("projection", "scalar"),
    [
        ("max(id) + 1, 42 from t", True),
        ("id from t limit 1", True),
        ("id from t", False),
        ("max(id) from t group by id", False),
        ("max(id)+id from t", False),
        ("sum(n) over() from t", False),
    ],
)
def test_scalar_cte(projection: str, scalar: bool) -> None:
    sql = "with totals as (select PROJ) select * from t cross join totals s cross join u".replace(
        "PROJ", projection
    )
    first, second = find_joins(query(sql))
    assert first.is_cross and first.target_is_scalar_cte == scalar
    assert second.is_cross and not second.target_is_scalar_cte


@pytest.mark.parametrize(
    ("where", "linked"),
    [
        ("", False),
        (" where b.n>0", False),
        (" where a.i=b.id and b.n>0", True),
        (" where x.id=b.id", False),
        (" where exists (select 1 from x where a.id=b.id)", False),
    ],
)
def test_comma_joins(where: str, linked: bool) -> None:
    sql = "select * from t a, u bWHERE".replace("WHERE", where)
    (join,) = find_joins(query(sql), raw_sql=sql)
    assert join.is_comma_join and join.has_correlating_where == linked


def test_explicit_joins() -> None:
    sql = (
        "select * from a left join b inner join c natural join d "
        "join e using (id) join f on f.id=a.id"
    )
    left, inner, natural, using, on = find_joins(query(sql))
    assert left.side == "LEFT" and inner.kind == "INNER"
    assert not any(j.has_on or j.has_using for j in (left, inner))
    assert natural.is_natural and not natural.is_comma_join
    assert using.has_using and on.has_on
    assert not any(j.has_tautological_on for j in (left, inner, natural, using, on))


@pytest.mark.parametrize(
    ("clause", "tautological"),
    [
        ("join b on 1=1", True),
        ("left join b on true", True),
        ("right join b on not false", True),
        ("full outer join b on 'a'='a'", True),
        ("join b on (1=1 and true)", True),
        ("join b on a.id = b.id or 1=1", True),
        ("join b on a.id = b.id and 1=1", False),
        ("join b on false", False),
        ("asof join b match_condition (a.ts >= b.ts) on true", False),
        ("asof join b match_condition (1 >= 1) on true", True),
    ],
)
def test_join_tautology_requires_all_predicates(clause: str, tautological: bool) -> None:
    sql = "select a.id from a CLAUSE".replace("CLAUSE", clause)
    (join,) = find_joins(query(sql))
    assert join.has_on and not join.is_comma_join
    assert join.has_tautological_on is tautological


@pytest.mark.parametrize(
    ("extra", "added"),
    [
        ("where id>1", True),
        ("qualify row_number() over(order by id)=1", True),
        ("limit 1", True),
        ("-- TODO", False),
    ],
)
def test_incremental(extra: str, added: bool) -> None:
    rendered = render_model_sql(
        "select id from m {% if is_incremental() %}EXTRA{% endif %}".replace("EXTRA", extra)
    )
    assert rendered.incremental_sql
    assert (
        has_incremental_filter(
            parse_snowflake_sql(rendered.full_refresh_sql),
            parse_snowflake_sql(rendered.incremental_sql),
        )
        == added
    )
    assert not has_incremental_filter(
        parse_snowflake_sql("select * from t where x=1 and y=2"),
        parse_snowflake_sql("select * from t where Y=2 AND X=1 /*ok*/"),
    )


def test_functions_and_comparisons() -> None:
    sql = """select a.id from a join b
on date_trunc('day',a.ts)=date_trunc('day',b.ts) and upper(b.country)='US'
where date_trunc('day',ts)>='2026-01-01'
and year(d)=2026
and cast(ts as date)=current_date()
and lower(status)='paid'
and try_cast(amount as number) between 1 and 2
and to_date(ts) in ('2026-01-02')
and 3=month(d)
and status='a' and ts>current_date()
and substr(a.id,1)=(select 'x')
and my_udf(code)=1"""
    expr = query(sql)
    sensitive = set(FinOpsConfig().sargable_sensitive_functions) | {"MY_UDF"}
    found = find_non_sargable_predicates(expr, sensitive, raw_sql=sql)
    assert {(r.column, r.function, r.line) for r in found} == {
        ("TS", "DATE_TRUNC", 3),
        ("D", "YEAR", 4),
        ("TS", "CAST", 5),
        ("STATUS", "LOWER", 6),
        ("AMOUNT", "TRY_CAST", 7),
        ("TS", "TO_DATE", 8),
        ("D", "MONTH", 9),
        ("ID", "SUBSTR", 11),
        ("CODE", "MY_UDF", 12),
    }
    joined = find_non_sargable_predicates(expr, sensitive, raw_sql=sql, flag_join_functions=True)
    assert [r.function for r in joined if r.clause == "on"] == ["DATE_TRUNC", "DATE_TRUNC", "UPPER"]
    assert extract_expression_columns("DATE_TRUNC('day', created_at)") == ("CREATED_AT",)
    assert extract_expression_columns('lower("my.col")') == ("my.col",)
    assert not extract_expression_columns("bad(")


def test_order_and_union() -> None:
    for sql in [
        "select * from t order by 1 limit 10",
        "select listagg(a) within group(order by x) from t",
        "select row_number() over(order by a) from t",
        "select * from (select * from t order by id)",
    ]:
        assert not find_redundant_top_level_order_by(query(sql))
    sql = "select 1\nunion\nselect 2\nunion all\nselect 3"
    (union,) = find_distinct_unions(query(sql), raw_sql=sql)
    assert union.line == 2


def test_mixed_object_construct_wildcard_is_invalid() -> None:
    parsed = parse_snowflake_sql("select object_construct('k', 1, *) from t")
    assert parsed.parse_failed and parsed.parse_warnings and not parsed.expressions


def test_multi_tag_hook_targets_stop_at_column_boundaries() -> None:
    sql = """alter table t modify (
        column email set tag governance.other = '1', governance.masked = 'true',
        column phone unset tag (governance.other, governance.masked),
        address set tag "WHERE" = 'x', gov."SELECT" = 'y',
        id unset tag single_tag
    )"""
    assert extract_hook_masking_targets(sql) == (
        HookMaskingTarget("EMAIL", "tag", "GOVERNANCE.OTHER", "set", "T"),
        HookMaskingTarget("EMAIL", "tag", "GOVERNANCE.MASKED", "set", "T"),
        HookMaskingTarget("PHONE", "tag", "GOVERNANCE.OTHER", "unset", "T"),
        HookMaskingTarget("PHONE", "tag", "GOVERNANCE.MASKED", "unset", "T"),
        HookMaskingTarget("ADDRESS", "tag", "WHERE", "set", "T"),
        HookMaskingTarget("ADDRESS", "tag", "GOV.SELECT", "set", "T"),
        HookMaskingTarget("ID", "tag", "SINGLE_TAG", "unset", "T"),
    )


def test_hook_targets(caplog: pytest.LogCaptureFixture) -> None:
    sql = """alter table {{ this }} modify column email set masking policy governance.email_policy;
    alter view v alter column phone set tag privacy.level = 'secret';
    alter table if exists db.s.t modify (
        column "MiX" set masking policy p, column id set tag t='y'
    );
    alter table db.s.t modify column "MiX" unset masking policy;
    alter table db.s.t modify column id unset tag (t);
    alter table db.s.t modify column bad set masking policy 123;
    alter table t modify foo set default 1;
    alter table t set tag table_tag='x';
    select 'alter table t modify x set tag t=1'"""
    assert extract_hook_masking_targets(sql) == (
        HookMaskingTarget("EMAIL", "masking_policy", "GOVERNANCE.EMAIL_POLICY"),
        HookMaskingTarget("PHONE", "tag", "PRIVACY.LEVEL", table_relation="V"),
        HookMaskingTarget("MiX", "masking_policy", "P", table_relation="DB.S.T"),
        HookMaskingTarget("ID", "tag", "T", table_relation="DB.S.T"),
        HookMaskingTarget("MiX", "masking_policy", "", action="unset", table_relation="DB.S.T"),
        HookMaskingTarget("ID", "tag", "T", action="unset", table_relation="DB.S.T"),
    )
    assert not caplog.records


def test_directives() -> None:
    suppressions = parse_suppressions((FIXTURES / "suppressions.sql").read_text())
    assert not suppressions.warnings
    file_match = suppressions.match("med-003", 42)
    assert file_match and file_match.reason == "Fixture relations"
    assert suppressions.match("MED-005", 1)
    wide = suppressions.match("finops-003", 8)
    assert wide and wide.reason == "Wide export" and wide.directive.line == 2
    assert suppressions.match("PII-001", 8) and suppressions.match("pii-002", 8)
    assert suppressions.match("FINOPS-005", 9)
    assert not suppressions.match("FINOPS-005", 10) and not suppressions.match("PII-001", 7)


@pytest.mark.parametrize("wildcard", ["*", "all"])
def test_wildcards(wildcard: str) -> None:
    sql = f"-- dbt-agent-gate: ignore[{wildcard}]\nselect 1\n-- dbt-agent-gate: ignore[]"
    blocked = parse_suppressions(sql)
    assert len(blocked.warnings) == 2 and blocked.directives[0].is_wildcard
    assert blocked.match("FINOPS-004", 2) is None
    allowed = parse_suppressions(sql, allow_wildcard_ignore=True)
    assert allowed.match("FINOPS-004", 2) and not allowed.match("MED-001", 3)


def test_comment_scanner() -> None:
    fake = "-- dbt-agent-gate: ignore-file[FAKE]"
    sql = f"""select '{fake}', "a""{fake}", 'x''{fake}', $$ {fake}
    {fake} $$, 'a\\'{fake}'
    /* {fake}
    {fake} */
    -- dbt-agent-gate: ignore[PII-001]
    /* still not sql */ -- comment
    select 1"""
    parsed = parse_suppressions(sql)
    assert len(parsed.directives) == 1 and parsed.match("pii-001", 7)


def test_repeated_tokens_after_compilation() -> None:
    raw = """with t as (select * from {{ ref('events') }})
    select *
    from t
    -- ignored *
    {{ config(materialized='table',tags=['something quite long']) }}"""
    compiled = "with t as (select * from db.logs.events) select * from t"
    expr = parse_snowflake_sql(compiled, raw_sql=raw).primary
    assert expr
    assert [star.line for star in find_star_projections(expr, include_ctes=True)] == [2, 1]
    assert len(extract_predicates(query("select 1 where a=1 and (b=2 and c=3)"))) == 3
    test = query("select id from t where date(ts)=current_date() and to_date(t.d)=current_date()")
    assert {r.function for r in find_non_sargable_predicates(test, {"DATE", "TO_DATE"})} == {
        "DATE",
        "TO_DATE",
    }
    assert not extract_hook_masking_targets("alter table t modify email set tag privacy")


def test_lexical_cte_and_comparison_scope() -> None:
    sql = """with orders as (
        select * from orders
    ),
    enriched as (select * from orders)
    select * from enriched"""
    tables = extract_table_references(query(sql))
    assert {ref.line for ref in tables if not ref.is_cte} == {2}
    assert {ref.line for ref in tables if ref.is_cte} == {4, 5}
    sql = "select * from a,b where b.id=(select max(a.id) from other a)"
    (join,) = find_joins(query(sql))
    assert not join.has_correlating_where


def test_verification_regressions() -> None:
    # Scalar CTE edge cases: FETCH FIRST 1 ROW, PERCENT, literal with/without FROM.
    for proj, expected in [
        ("id from t fetch first 1 row only", True),
        ("id from t fetch first 1 percent rows only", False),
        ("1", True),
        ("1 from t", False),
    ]:
        sql_cte = "with c as (select PROJ) select * from a cross join c cross join b".replace(
            "PROJ", proj
        )
        first, _ = find_joins(query(sql_cte))
        assert first.target_is_scalar_cte is expected, proj

    # Non-flatten LATERAL subquery must not be treated as LATERAL FLATTEN.
    (lat,) = find_joins(query("select * from a, lateral (select * from b) l"))
    assert not lat.is_lateral_flatten

    # Disjunctive OR in WHERE does not bound a comma join.
    (comma_or,) = find_joins(query("select * from a, b where a.id = b.id or a.flag = 1"))
    assert comma_or.is_comma_join and not comma_or.has_correlating_where

    # Unused CTE filter does not satisfy incremental filter; reused predicate on new source does.
    unused_full = parse_snowflake_sql("with dead as (select 1 from x) select id from orders")
    unused_inc = parse_snowflake_sql(
        "with dead as (select 1 from x where ts > 1) select id from orders"
    )
    assert not has_incremental_filter(unused_full, unused_inc)
    reused_full = parse_snowflake_sql(
        "with a as (select id from s1 where ts > '2026-01-01') select id from s2 join a using (id)"
    )
    reused_inc = parse_snowflake_sql(
        "with a as (select id from s1 where ts > '2026-01-01') "
        "select id from s2 join a using (id) where ts > '2026-01-01'"
    )
    assert has_incremental_filter(reused_full, reused_inc)

    # Non-sargable predicate against uncorrelated scalar subquery constant.
    subq_sql = "select * from t where date_trunc('day', ts) >= (select max(day) from calendar)"
    subq_found = find_non_sargable_predicates(query(subq_sql), {"DATE_TRUNC"}, raw_sql=subq_sql)
    assert [(r.column, r.function) for r in subq_found] == [("TS", "DATE_TRUNC")]

    # Parenthesized outer query still caught for SELECT * and redundant ORDER BY.
    paren = query("(select * from t order by id)")
    assert len(find_star_projections(paren)) == 1
    assert len(find_redundant_top_level_order_by(paren)) == 1

    # Macro-generated LOWER does not latch onto an unrelated raw LOWER on another line.
    raw = "select id\n, lower(other_col) as o\nfrom t\nwhere {{ my_filter_macro() }}"
    compiled = "select id, lower(other_col) as o from t where lower(status) = 'paid'"
    parsed_macro = parse_snowflake_sql(compiled, raw_sql=raw)
    assert parsed_macro.primary is not None
    macro_found = find_non_sargable_predicates(parsed_macro.primary, {"LOWER"}, raw_sql=raw)
    assert [(r.column, r.line) for r in macro_found] == [("STATUS", 1)]

    # Jinja {# ... #} comment cannot trigger SQL suppressions.
    jinja_comment = "{#\n-- dbt-agent-gate: ignore-file[MED-001]\n#}\nselect 1"
    sup = parse_suppressions(jinja_comment)
    assert not sup.directives and sup.match("MED-001", 4) is None

    # EXISTS (SELECT * ...) is skipped even when include_ctes=True, while FROM subqueries are kept.
    assert not find_star_projections(
        query("select a.id from a where exists (select * from b where b.id = a.id)"),
        include_ctes=True,
    )
    assert not find_star_projections(
        query("select a.id from a where exists (select * from b union all select * from c)"),
        include_ctes=True,
    )
    assert (
        len(
            find_star_projections(
                query("select a.id from a where exists (select 1 from (select * from b) x)"),
                include_ctes=True,
            )
        )
        == 1
    )

    # Unknown Jinja macro stub tables are marked as macro_stub sentinels.
    (stub_ref,) = extract_table_references(query("select id from __dbt_stub_custom_rel__"))
    assert stub_ref.is_sentinel and stub_ref.sentinel_kind == "macro_stub"

    # TABLE(FLATTEN(...)) and ASOF JOIN ... MATCH_CONDITION (...) AST recognition.
    (tbl_flatten,) = find_joins(query("select a.id from a, table(flatten(input => a.items)) f"))
    assert tbl_flatten.is_lateral_flatten and not tbl_flatten.is_comma_join
    (lat_tbl_flatten,) = find_joins(
        query("select a.id from a, lateral table(flatten(input => a.items)) f")
    )
    assert lat_tbl_flatten.is_lateral_flatten and not lat_tbl_flatten.is_comma_join
    (asof_join,) = find_joins(
        query("select a.id from a asof join b match_condition (a.ts >= b.ts)")
    )
    assert asof_join.has_on and not asof_join.is_comma_join

    # SuppressionMap.matches returns all matching directives while match stays backwards-compatible.
    multi = parse_suppressions(
        "-- dbt-agent-gate: ignore-file[MED-003]\n"
        '-- dbt-agent-gate: ignore[MED-003] reason="approved"\n'
        "select id from raw.t"
    )
    all_matches = multi.matches("MED-003", 3)
    assert len(all_matches) == 2
    assert all_matches[0].reason is None and all_matches[1].reason == "approved"
    assert multi.match("MED-003", 3) == all_matches[0]


@pytest.mark.parametrize(
    ("sql", "expected"),
    [("((select * from a))", 1), ("(select * from a) union all (select * from b)", 2)],
)
def test_parenthesized_top_level_stars(sql: str, expected: int) -> None:
    stars = find_star_projections(query(sql))
    assert len(stars) == expected
    assert all(star.is_outermost and not star.in_subquery for star in stars)


def test_repeated_join_lines_survive_relation_expansion() -> None:
    raw = """select * from {{ ref('orders') }}
    left join {{ ref('a') }} a
      on a.id = id
    left join {{ source('r','b') }} b
      on b.id = id"""
    parsed = parse_snowflake_sql(render_model_sql(raw).full_refresh_sql, raw_sql=raw)
    assert parsed.primary is not None
    assert [join.line for join in find_joins(parsed.primary)] == [2, 4]


def test_compiled_function_names_align_to_raw_arguments() -> None:
    raw = """select id
from {{ ref('orders') }}
where created_at::date = '2026-01-01'
and date(created_at) = '2026-01-01'
and substr(email, 1, 3) = 'abc'"""
    compiled = (
        "select id from db.public.orders where cast(created_at as date) = '2026-01-01' "
        "and to_date(created_at) = '2026-01-01' and substring(email, 1, 3) = 'abc'"
    )
    expr = parse_snowflake_sql(compiled, raw_sql=raw).primary
    assert expr is not None
    hits = find_non_sargable_predicates(expr, {"CAST", "TO_DATE", "SUBSTRING"})
    assert {hit.function: hit.line for hit in hits} == {"CAST": 3, "TO_DATE": 4, "SUBSTRING": 5}


def test_unparenthesized_unset_tag_list_extracts_all_tags() -> None:
    sql = (
        "alter table db.s.t modify ("
        "column email unset tag governance.other, governance.masked, "
        "column phone set masking policy mask_phone)"
    )
    targets = extract_hook_masking_targets(sql)
    assert [(t.column, t.kind, t.target_name, t.action) for t in targets] == [
        ("EMAIL", "tag", "GOVERNANCE.OTHER", "unset"),
        ("EMAIL", "tag", "GOVERNANCE.MASKED", "unset"),
        ("PHONE", "masking_policy", "MASK_PHONE", "set"),
    ]

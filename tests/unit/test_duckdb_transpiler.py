"""Execute transpiled SQL against the actual DuckDB engine."""

import hashlib
from collections.abc import Iterator
from datetime import date, datetime
from decimal import Decimal

import duckdb
import pytest

from dbt_agent_gate.evals.fixtures import ensure_namespace
from dbt_agent_gate.evals.transpiler import (
    TranspilationError,
    format_duckdb_relation,
    normalize_duckdb_identifier,
    register_snowflake_compat_macros,
    transpile_snowflake_to_duckdb,
)


@pytest.fixture
def conn() -> Iterator[duckdb.DuckDBPyConnection]:
    with duckdb.connect(":memory:") as session:
        register_snowflake_compat_macros(session)
        yield session


def test_scalar_compatibility(conn: duckdb.DuckDBPyConnection) -> None:
    sql = """SELECT IFF(TRUE, 5, 9), NVL(NULL, 7), NVL2(42, 1, 0),
        ZEROIFNULL(NULL), DIV0(3,0), DIV0(5,2), DIV0(5,NULL), DIV0(NULL,2),
        DIV0NULL(5,0), DIV0NULL(NULL,0), DIV0NULL(NULL,2), DIV0NULL(5,NULL),
        EQUAL_NULL(NULL,NULL), EQUAL_NULL(1,NULL), DIV0NULL(DIV0(8,2), 2)"""
    expected = [(5, 7, 1, 0, 0.0, 2.5, None, None, 0.0, None, None, 0.0, True, False, 2.0)]
    assert conn.execute(sql).fetchall() == expected
    assert conn.execute(transpile_snowflake_to_duckdb(sql)).fetchall() == expected


def test_cte_skips_table_normalization(conn: duckdb.DuckDBPyConnection) -> None:
    ensure_namespace(conn, "FINTECH_RAW", "RAW_STRIPE")
    conn.execute("CREATE TABLE fintech_raw.raw_stripe.payments AS SELECT 10 AS amount")
    query = """WITH payments AS (
        SELECT amount FROM FINTECH_RAW.RAW_STRIPE.PAYMENTS
    )
    SELECT amount FROM payments"""
    transpiled = transpile_snowflake_to_duckdb(query)
    assert '"fintech_raw"."raw_stripe"."payments"' in transpiled
    assert 'FROM "payments"' not in transpiled
    assert conn.execute(transpiled).fetchone() == (10,)


def test_casts_and_dates(conn: duckdb.DuckDBPyConnection) -> None:
    sql = """select '12.51'::NUMERIC(18,2), TRY_TO_DECIMAL('abc'),
        TRY_TO_DECIMAL('17',3), TRY_TO_DECIMAL('2.51', 18, 2),
        TRY_TO_NUMBER('7'), TRY_TO_NUMBER('100',2), TRY_TO_NUMBER('3.42', 6,2),
        DATEADD(day, 2, '2026-01-30'::DATE), DATE_TRUNC('month','2026-02-05'::DATE)"""
    assert conn.execute(transpile_snowflake_to_duckdb(sql)).fetchone() == (
        Decimal("12.51"),
        None,
        17,
        Decimal("2.51"),
        7,
        None,
        Decimal("3.42"),
        datetime(2026, 2, 1),
        date(2026, 2, 1),
    )


@pytest.mark.parametrize(
    "table", ["FINTECH_RAW.RAW_STRIPE.PAYMENTS", '"FINTECH_RAW"."RAW_STRIPE"."PAYMENTS"']
)
def test_cte_qualify_hash_and_catalog(conn: duckdb.DuckDBPyConnection, table: str) -> None:
    ensure_namespace(conn, "FINTECH_RAW", "RAW_STRIPE")
    ensure_namespace(conn, '"Fintech_raw"', "raw_stripe")
    conn.execute("""CREATE TABLE fintech_raw.raw_stripe.payments AS
        SELECT * FROM (VALUES (1,1,'old@example.invalid'), (1,2,'new@example.invalid'))
        AS t(id, revision, email)""")
    query = f"""WITH Latest AS (
        SELECT * FROM {table}
        QUALIFY ROW_NUMBER() OVER (PARTITION BY id ORDER BY revision DESC) = 1
        )
        SELECT SHA2(email, 256), SHA2_HEX(email, 256), SHA2(revision, 256) FROM Latest;
        -- trailing comment"""  # noqa: S608
    digest = hashlib.sha256(b"new@example.invalid").hexdigest()
    assert conn.execute(transpile_snowflake_to_duckdb(query)).fetchone() == (
        digest,
        digest,
        hashlib.sha256(b"2").hexdigest(),
    )


def test_literal_suffix_markers_are_escaped() -> None:
    assert normalize_duckdb_identifier('"Orders"') == "orders__sf_b7e8acdd"
    assert normalize_duckdb_identifier("orders__sf_b7e8acdd") == "orders__sf__b7e8acdd"
    assert normalize_duckdb_identifier('"A__SF_B__SF_C"') == "a__sf__b__sf__c"
    assert normalize_duckdb_identifier('"A__sf_B"').startswith("a__sf__b__sf_")


def test_quote_identifiers() -> None:
    assert normalize_duckdb_identifier(' "Ab""C" ') == 'ab"c__sf_d0e7ad67'
    assert normalize_duckdb_identifier('"Sample"') == "sample__sf_95a2f1ed"
    assert normalize_duckdb_identifier('"sample"') == "sample__sf_af2bdbe1"
    assert (
        normalize_duckdb_identifier('"SAMPLE"') == normalize_duckdb_identifier("Sample") == "sample"
    )
    assert format_duckdb_relation("memory", "STG", 'a"b') == '"stg"."a""b"'
    assert format_duckdb_relation(None, None, "ORDER") == '"order"'
    assert format_duckdb_relation("FIN", None, "T") == '"fin"."main"."t"'


@pytest.mark.parametrize(
    ("sql", "reason"),
    [
        (
            "SELECT * FROM t CHANGES(INFORMATION => DEFAULT) AT(TIMESTAMP => '2020-01-01')",
            "CHANGES",
        ),
        ("SELECT * FROM t AT(TIMESTAMP => '2020-01-01')", "AT"),
        ("SELECT * FROM t CONNECT BY PRIOR id = pid", "CONNECT BY"),
        (
            "SELECT * FROM t MATCH_RECOGNIZE (ORDER BY id PATTERN (A) DEFINE A AS id>1)",
            "MATCH_RECOGNIZE",
        ),
        ("SELECT * FROM t CLUSTER BY id", "CLUSTER BY"),
        ("select sha2(1,512)", "256"),
        ("", ""),
        ("SELECT * FROM (", ""),
        ("select 1; select 2", "single"),
        ("SET threads = 8", "single"),
    ],
)
def test_unsupported(sql: str, reason: str) -> None:
    with pytest.raises(TranspilationError) as error:
        transpile_snowflake_to_duckdb(sql)
    assert error.value.sql_snippet == sql
    assert reason in error.value.reason

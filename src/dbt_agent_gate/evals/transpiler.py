"""Translate one Snowflake query into SQL for an isolated DuckDB session."""

import hashlib

import duckdb
from sqlglot import exp
from sqlglot.errors import ErrorLevel, SqlglotError

from dbt_agent_gate.models.artifacts import normalize_snowflake_identifier
from dbt_agent_gate.sql.ast import parse_snowflake_sql


class TranspilationError(Exception):
    def __init__(self, reason: str, sql_snippet: str | None = None) -> None:
        super().__init__(reason)
        self.reason = reason
        self.sql_snippet = sql_snippet


def normalize_duckdb_identifier(name: str) -> str:
    canonical = normalize_snowflake_identifier(name)
    escaped = canonical.lower().replace("__sf_", "__sf__")
    if canonical == canonical.upper():
        return escaped
    suffix = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:8]
    return f"{escaped}__sf_{suffix}"


def quote_identifier(name: str) -> str:
    return '"' + normalize_duckdb_identifier(name).replace('"', '""') + '"'


def quote_column(name: str) -> str:
    # Projection labels remain visible in snapshots and do not use relation suffixes.
    return '"' + normalize_snowflake_identifier(name).lower().replace('"', '""') + '"'


def format_duckdb_relation(
    database: str | None, schema: str | None, name: str, *, before_transpilation: bool = False
) -> str:
    parts: list[str] = []
    if database and normalize_duckdb_identifier(database) != "memory":
        parts.extend((database, schema or "main"))
    elif schema:
        parts.append(schema)
    parts.append(name)
    if before_transpilation:
        # Assertion placeholders enter the Snowflake parser before DuckDB encoding.
        return ".".join(
            exp.to_identifier(normalize_snowflake_identifier(part), quoted=True).sql("snowflake")
            for part in parts
        )
    return ".".join(quote_identifier(part) for part in parts)


def register_snowflake_compat_macros(conn: duckdb.DuckDBPyConnection) -> None:
    conn.execute("""
        CREATE OR REPLACE MACRO div0(a, b) AS
            CASE WHEN a IS NULL OR b IS NULL THEN NULL
                 WHEN b = 0 THEN 0.0 ELSE CAST(a AS DOUBLE) / CAST(b AS DOUBLE) END;
        CREATE OR REPLACE MACRO div0null(a, b) AS
            CASE WHEN a IS NULL THEN NULL
                 WHEN b = 0 OR b IS NULL THEN 0.0 ELSE CAST(a AS DOUBLE) / CAST(b AS DOUBLE) END;
        CREATE OR REPLACE MACRO zeroifnull(x) AS coalesce(x, 0);
        CREATE OR REPLACE MACRO nvl(a, b) AS coalesce(a, b);
        CREATE OR REPLACE MACRO nvl2(cond, a, b) AS CASE WHEN cond IS NOT NULL THEN a ELSE b END;
        CREATE OR REPLACE MACRO equal_null(a, b) AS (a IS NOT DISTINCT FROM b);
        CREATE OR REPLACE MACRO iff(cond, a, b) AS CASE WHEN cond THEN a ELSE b END;
        CREATE OR REPLACE MACRO try_to_decimal(x) AS TRY_CAST(x AS DECIMAL(38,0));
        CREATE OR REPLACE MACRO try_to_number(x) AS TRY_CAST(x AS DECIMAL(38,0));
    """)


_UNSUPPORTED: dict[type, str] = {
    exp.Changes: "CHANGES",
    exp.HistoricalData: "AT/BEFORE (time travel)",
    exp.Connect: "CONNECT BY",
    exp.MatchRecognize: "MATCH_RECOGNIZE",
    exp.Cluster: "CLUSTER BY",
}


def transpile_snowflake_to_duckdb(sql: str) -> str:
    try:
        parsed = parse_snowflake_sql(sql)
        if parsed.parse_failed:
            raise TranspilationError(parsed.parse_warnings[0], sql)
        statements = [s for s in parsed.expressions if not isinstance(s, exp.Semicolon)]
        if len(statements) != 1 or not isinstance(statements[0], exp.Query):
            raise TranspilationError("Expected a single SELECT query", sql)
        expr = statements[0]

        nodes = list(expr.walk())
        ctes = {
            normalize_duckdb_identifier(node.args["alias"].this.sql("snowflake", comments=False))
            for node in nodes
            if isinstance(node, exp.CTE)
        }
        for node in nodes:
            if type(node) in _UNSUPPORTED:
                raise TranspilationError(
                    f"Unsupported Snowflake clause: {_UNSUPPORTED[type(node)]}", sql
                )
        # Work inside out so a rewritten function retains any nested rewrites.
        for node in reversed(nodes):
            if isinstance(node, exp.Identifier):
                parent = node.parent
                # Keep column labels intact. Encode relation qualifiers, aliases and
                # CTE names together with their references.
                table = isinstance(parent, exp.Table)
                qualifier = isinstance(parent, exp.Column) and node.arg_key != "this"
                alias = isinstance(parent, exp.TableAlias) and node.arg_key == "this"
                if not (table or qualifier or alias):
                    continue
                name = normalize_duckdb_identifier(node.sql("snowflake", comments=False))
                if (
                    isinstance(parent, exp.Table)
                    and (parent.db or parent.catalog or name not in ctes)
                ) or name != node.name.lower():
                    node.replace(exp.to_identifier(name, quoted=True))
            elif isinstance(node, exp.SHA2):
                if node.text("length") not in ("", "256"):
                    raise TranspilationError("Only SHA2 with 256 bits is supported", sql)
                node.replace(exp.func("SHA256", exp.cast(node.this, "VARCHAR")))
            elif isinstance(node, exp.If) and "start" in node.meta:
                # SQLGlot expands both DIV0 variants to CASE, with different NULL semantics.
                function = sql[node.meta["start"] : node.meta["end"] + 1].upper()
                division = node.args.get("false")
                if function in ("DIV0", "DIV0NULL") and isinstance(division, exp.Div):
                    node.replace(
                        exp.Anonymous(
                            this=function, expressions=[division.this, division.expression]
                        )
                    )
        # SQLGlot emits TRY_CAST AS DECIMAL(p,s) for safe ToNumber nodes of all arities.
        return expr.sql(dialect="duckdb", pretty=True, unsupported_level=ErrorLevel.RAISE)
    except (SqlglotError, ValueError, RecursionError) as exc:
        raise TranspilationError(str(exc), sql) from exc

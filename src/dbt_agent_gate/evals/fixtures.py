"""Read declared local data before disabling DuckDB external access."""

import re
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath
from threading import Event, Thread
from time import monotonic
from typing import Any

import duckdb

from dbt_agent_gate.models.eval_spec import (
    CsvFixtureSpec,
    FixtureSpec,
    InlineFixtureSpec,
    ParquetFixtureSpec,
)

from .transpiler import (
    format_duckdb_relation,
    normalize_duckdb_identifier,
    quote_column,
    quote_identifier,
)


@dataclass(frozen=True)
class TimedConnection:
    """Apply a fresh deadline to each fixture, model or assertion query."""

    connection: duckdb.DuckDBPyConnection
    timeout: float

    def execute(self, query: str, parameters: object = None) -> duckdb.DuckDBPyConnection:
        done = Event()
        timed_out = Event()
        deadline = monotonic() + self.timeout

        def watch() -> None:
            if done.wait(max(0.0, deadline - monotonic())):
                return
            timed_out.set()
            # DuckDB clears an early interrupt when it starts a statement.
            while not done.is_set():
                self.connection.interrupt()
                if done.wait(0.005):
                    break

        watcher = Thread(target=watch, daemon=True)
        watcher.start()
        message = f"DuckDB query exceeded timeout of {self.timeout:g}s"
        try:
            result = self.connection.execute(query, parameters)
            finished = monotonic()
        except duckdb.InterruptException as exc:
            raise duckdb.InterruptException(message) from exc
        finally:
            done.set()
            watcher.join()
        if timed_out.is_set() or finished >= deadline:
            raise duckdb.InterruptException(message)
        return result

    def sqltype(self, declaration: str) -> object:
        return self.connection.sqltype(declaration)


EvalConnection = duckdb.DuckDBPyConnection | TimedConnection


def resolve_contained_path(
    rel_path: str | Path,
    *,
    base_dir: Path,
    root_dir: Path,
    label: str = "path",
) -> Path:
    raw = Path(rel_path)
    if raw.is_absolute() or bool(PureWindowsPath(str(rel_path)).anchor):
        raise ValueError(f"Absolute {label} is not allowed: {rel_path}")
    root = root_dir.resolve()
    candidate = (base_dir.resolve() / raw).resolve()
    if not candidate.is_relative_to(root):
        raise ValueError(f"{label} escapes suite directory: {rel_path}")
    return candidate


def ensure_namespace(conn: EvalConnection, database: str | None, schema: str | None) -> None:
    prefix = ""
    if database and normalize_duckdb_identifier(database) != "memory":
        catalog = quote_identifier(database)
        conn.execute(f"ATTACH IF NOT EXISTS ':memory:' AS {catalog}")
        prefix = catalog + "."
    if schema:
        conn.execute(f"CREATE SCHEMA IF NOT EXISTS {prefix}{quote_identifier(schema)}")


def _type(conn: EvalConnection, declaration: str) -> str:
    # This is the only fixture input interpolated as SQL syntax rather than an identifier.
    name = declaration.strip().upper()
    if not re.fullmatch(r"[A-Z][A-Z0-9_ ]*(?:\(\s*\d+\s*(?:,\s*\d+\s*)?\))?", name):
        raise ValueError(f"Invalid fixture type: {declaration}")
    name = re.sub(r"^NUMBER\b", "DECIMAL", name)
    if name in ("DECIMAL", "NUMERIC"):
        name += "(38,0)"
    return str(conn.sqltype(name))


def _inline(spec: InlineFixtureSpec) -> tuple[str, list[Any]]:
    rows = [{quote_column(k): v for k, v in row.items()} for row in spec.rows]
    columns = dict.fromkeys(k for row in rows for k in row)
    columns.update(dict.fromkeys(quote_column(k) for k in spec.types))
    if not columns:
        raise ValueError("Empty inline fixture requires column types")
    names = ", ".join(columns)
    placeholders = "(" + ", ".join("?" for _ in columns) + ")"
    values = ", ".join(placeholders for _ in rows) or placeholders
    params = [row.get(k) for row in rows for k in columns] or [None] * len(columns)
    where = "" if rows else " WHERE FALSE"
    return f"(VALUES {values}) AS data({names}){where}", params


def _file_source_query(
    path: Path,
    *,
    fmt: str,
    types: dict[str, str],
    delimiter: str = ",",
    header: bool = True,
) -> tuple[str, list[Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing fixture file: {path}")
    params: list[Any] = [str(path)]
    if fmt == "csv":
        # Apply types during parsing so string identifiers retain leading zeros.
        params.extend([delimiter, header])
        options = ""
        if types:
            options = ", types=?"
            params.append(types)
            if not header:
                options += ", names=?"
                params.append(list(types))
        return f"SELECT * FROM read_csv_auto(?, delim=?, header=?{options})", params  # noqa: S608
    source = "read_parquet(?)" if fmt == "parquet" else "read_json_auto(?)"
    casts = ", ".join(
        f"CAST({quote_column(name)} AS {dtype}) AS {quote_column(name)}"
        for name, dtype in types.items()
    )
    replace = f" REPLACE ({casts})" if casts else ""
    return f"SELECT *{replace} FROM {source}", params  # noqa: S608


def _fixture_query(
    conn: EvalConnection,
    spec: FixtureSpec,
    base_dir: Path,
    *,
    root_dir: Path | None = None,
) -> tuple[str, list[Any]]:
    types = {name: _type(conn, value) for name, value in spec.types.items()}
    if isinstance(spec, InlineFixtureSpec):
        source, params = _inline(spec)
        casts = ", ".join(
            f"CAST({quote_column(name)} AS {dtype}) AS {quote_column(name)}"
            for name, dtype in types.items()
        )
        replace = f" REPLACE ({casts})" if casts else ""
        return f"SELECT *{replace} FROM {source}", params  # noqa: S608

    path = resolve_contained_path(
        spec.path,
        base_dir=base_dir,
        root_dir=root_dir or base_dir,
        label="Fixture path",
    )
    if isinstance(spec, CsvFixtureSpec):
        return _file_source_query(
            path, fmt="csv", types=types, delimiter=spec.delimiter, header=spec.header
        )
    fmt = "parquet" if isinstance(spec, ParquetFixtureSpec) else "json"
    return _file_source_query(path, fmt=fmt, types=types)


def load_fixture_into_duckdb(
    conn: EvalConnection,
    *,
    database: str | None,
    schema: str | None,
    table_name: str,
    spec: FixtureSpec,
    fixtures_base_dir: Path,
    suite_root: Path | None = None,
) -> int:
    ensure_namespace(conn, database, schema)
    relation = format_duckdb_relation(database, schema, table_name)
    query, params = _fixture_query(conn, spec, fixtures_base_dir, root_dir=suite_root)
    result = conn.execute(f"CREATE OR REPLACE TABLE {relation} AS {query}", params)
    return int(result.fetchall()[0][0])


Snapshot = tuple[tuple[str, ...], list[dict[str, Any]]]


def fetch_snapshot(result: duckdb.DuckDBPyConnection) -> Snapshot:
    columns = tuple(col[0] for col in result.description)
    return columns, [dict(zip(columns, row, strict=True)) for row in result.fetchall()]


def read_snapshot(
    conn: EvalConnection,
    path: Path | str,
    *,
    base_dir: Path | None = None,
    root_dir: Path | None = None,
) -> Snapshot:
    if base_dir is not None:
        resolved = resolve_contained_path(
            path,
            base_dir=base_dir,
            root_dir=root_dir or base_dir,
            label="Snapshot path",
        )
    else:
        resolved = Path(path).resolve()
        if root_dir is not None and not resolved.is_relative_to(root_dir.resolve()):
            raise ValueError(f"Snapshot path escapes suite directory: {path}")
    match resolved.suffix.lower():
        case ".csv":
            fmt = "csv"
        case ".parquet":
            fmt = "parquet"
        case ".json" | ".jsonl":
            fmt = "json"
        case _:
            raise ValueError(f"Unsupported snapshot format: {resolved.suffix}")
    query, params = _file_source_query(resolved, fmt=fmt, types={})
    return fetch_snapshot(conn.execute(query, params))

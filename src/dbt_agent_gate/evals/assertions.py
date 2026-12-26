"""Deterministic offline evaluations over materialized model relations."""

import math
import re
from collections import Counter
from datetime import date, datetime
from decimal import Decimal, localcontext
from itertools import zip_longest
from pathlib import Path
from typing import Any

import duckdb
from pydantic import BaseModel, ConfigDict, Field, field_serializer

from dbt_agent_gate.models.artifacts import ModelNode, SourceNode
from dbt_agent_gate.models.diagnostics import (
    Finding,
    Location,
    Pillar,
    Severity,
    compute_finding_fingerprint,
    json_safe,
    relative_path,
)
from dbt_agent_gate.models.eval_spec import (
    AssertionSpec,
    BaselineDiffAssertion,
    ConservationAssertion,
    GrainInvariantAssertion,
    MetricToleranceAssertion,
    RowsetSnapshotAssertion,
)

from .fixtures import EvalConnection, Snapshot, fetch_snapshot, read_snapshot
from .transpiler import (
    TranspilationError,
    format_duckdb_relation,
    quote_column,
    transpile_snowflake_to_duckdb,
)


class EvalCaseResult(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    assertion_id: str
    assertion_type: str
    rule_id: str
    passed: bool
    model_id: str | None = None
    description: str = ""
    expected: Any = None
    actual: Any = None
    delta: dict[str, Any] = Field(default_factory=dict)
    finding: Finding | None = None
    duration_ms: float = 0.0

    _serialize_values = field_serializer("expected", "actual", "delta", when_used="json")(json_safe)


class EvalRunResult(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    suite_name: str
    evals_executed: int
    evals_passed: int
    evals_failed: int
    results: tuple[EvalCaseResult, ...]
    findings: tuple[Finding, ...]
    metric_deltas: dict[str, Any] = Field(default_factory=dict)
    duration_ms: float = 0.0

    _serialize_metrics = field_serializer("metric_deltas", when_used="json")(json_safe)


_RULES = {
    "metric_tolerance": (
        "EVAL-001",
        "Metric Tolerance Drift",
        "Check join fanout, filters and units against the expected metric.",
    ),
    "grain_invariant": (
        "EVAL-002",
        "Grain Uniqueness or Row-Count Invariant Violation",
        "Deduplicate join inputs and check null keys and filters at the declared grain.",
    ),
    "rowset_snapshot": (
        "EVAL-003",
        "Golden Rowset Snapshot Divergence",
        "Inspect the missing and extra rows and restore the expected projection and grain.",
    ),
    "conservation": (
        "EVAL-004",
        "Cross-Model Conservation Invariant Violation",
        "Reconcile both aggregates and check for dropped or duplicated rows across joins.",
    ),
    "baseline_diff": (
        "EVAL-005",
        "Baseline vs Candidate Manifest Drift",
        "Review candidate projections, joins and aggregates against the baseline manifest.",
    ),
    "execution": (
        "EVAL-006",
        "Snowflake-to-DuckDB Transpilation or Execution Error",
        "Check the SQL and dependencies, or mock the failing upstream node with a local fixture.",
    ),
}


def relation(model: ModelNode) -> str:
    return format_duckdb_relation(model.database, model.schema_name, model.alias)


def _finding(
    kind: str,
    assertion_id: str,
    model: ModelNode | SourceNode | None,
    message: str,
    metadata: dict[str, Any],
    sql: str | None = None,
) -> Finding:
    rule, name, hint = _RULES[kind]
    uid = model.unique_id if model else None
    path = relative_path(model.original_file_path) if model else None
    return Finding(
        rule_id=rule,
        rule_name=name,
        pillar=Pillar.EVAL,
        severity=Severity.ERROR,
        model_id=uid,
        model_name=model.name if model else None,
        location=Location(file_path=path) if path else None,
        message=f"{assertion_id}: {message}",
        remediation=hint,
        sql_snippet=sql,
        metadata={"assertion_id": assertion_id, **metadata},
        fingerprint=compute_finding_fingerprint(rule, uid, path, 1 if path else None, assertion_id),
    )


def build_execution_error_finding(
    *,
    assertion_id: str,
    model: ModelNode | SourceNode | None,
    reason: str,
    sql_snippet: str | None = None,
) -> Finding:
    return _finding("execution", assertion_id, model, reason, {"reason": reason}, sql_snippet)


def _result(
    case: AssertionSpec,
    model: ModelNode,
    passed: bool,
    expected: Any,
    actual: Any,
    delta: dict[str, Any],
    message: str,
) -> EvalCaseResult:
    finding = None
    if not passed:
        details = {"expected": expected, "actual": actual, **delta}
        finding = _finding(case.type, case.id, model, message, details)
    return EvalCaseResult(
        assertion_id=case.id,
        assertion_type=case.type,
        rule_id=_RULES[case.type][0],
        passed=passed,
        model_id=model.unique_id,
        description=case.description,
        expected=expected,
        actual=actual,
        delta=delta,
        finding=finding,
    )


_SQL_TEMPLATE_TOKEN = re.compile(
    r"(?P<string>'(?:''|[^'])*(?:'|$))"
    r"|(?P<line_comment>--[^\n]*)"
    r"|(?P<block_comment>/\*.*?(?:\*/|$))"
    r"|(?P<placeholder>\{\{\s*(?P<name>[A-Za-z_][A-Za-z0-9_]*)\s*\}\})",
    re.DOTALL,
)


def _substitute_sql_targets(query: str, targets: dict[str, ModelNode]) -> str:
    def replace(match: re.Match[str]) -> str:
        name = match.group("name")
        if name is not None and name in targets:
            model = targets[name]
            return format_duckdb_relation(
                model.database, model.schema_name, model.alias, before_transpilation=True
            )
        return match.group(0)

    return _SQL_TEMPLATE_TOKEN.sub(replace, query)


def _scalar(conn: EvalConnection, query: str, **targets: ModelNode) -> Any:
    query = _substitute_sql_targets(query, targets)
    sql = transpile_snowflake_to_duckdb(query)
    try:
        result = conn.execute(sql)
        rows = result.fetchmany(2)
    except duckdb.Error as exc:
        raise TranspilationError(str(exc), query) from exc
    if len(rows) > 1 or len(result.description) != 1:
        raise TranspilationError("Expected a single scalar value", query)
    return rows[0][0] if rows else None


def _metric_delta(value: Decimal) -> float | Decimal:
    as_float = float(value)
    return as_float if math.isfinite(as_float) and (value == 0 or as_float != 0.0) else value


def _compare(
    expected: Any,
    actual: Any,
    case: MetricToleranceAssertion | ConservationAssertion | BaselineDiffAssertion,
) -> tuple[bool, dict[str, Any]]:
    # Keep fixed-point financial values exact even at tolerance boundaries.
    if expected is None or actual is None:
        return False, {"abs_delta": None, "rel_delta_pct": None}
    with localcontext() as ctx:
        ctx.prec = 80
        a, b = Decimal(str(expected)), Decimal(str(actual))
        if not a.is_finite() or not b.is_finite():
            return False, {"abs_delta": None, "rel_delta_pct": None}
        scale = max(abs(a), abs(b)) if isinstance(case, ConservationAssertion) else abs(a)
        diff = abs(a - b)
        limit = max(Decimal(str(case.abs_tol)), Decimal(str(case.rel_tol)) * scale)
        return diff <= limit, {
            "abs_delta": _metric_delta(diff),
            "rel_delta_pct": _metric_delta(100 * diff / scale) if scale else None,
        }


def evaluate_metric_tolerance(
    conn: EvalConnection, case: MetricToleranceAssertion, model: ModelNode
) -> EvalCaseResult:
    actual = _scalar(conn, case.query, target=model)
    passed, delta = _compare(case.expected, actual, case)
    return _result(
        case,
        model,
        passed,
        case.expected,
        actual,
        delta,
        f"expected={case.expected}, actual={actual}, abs_delta={delta['abs_delta']}, "
        f"rel_delta_pct={delta['rel_delta_pct']}",
    )


def evaluate_conservation(
    conn: EvalConnection,
    case: ConservationAssertion,
    left: ModelNode,
    right: ModelNode,
) -> EvalCaseResult:
    a = _scalar(conn, case.left_query, left=left, right=right)
    b = _scalar(conn, case.right_query, left=left, right=right)
    passed, delta = _compare(a, b, case)
    delta.update(left=a, right=b)
    return _result(
        case,
        left,
        passed,
        a,
        b,
        delta,
        f"{left.name}={a}, {right.name}={b}, abs_delta={delta['abs_delta']}",
    )


def evaluate_grain_invariant(
    conn: EvalConnection,
    case: GrainInvariantAssertion,
    model: ModelNode,
) -> EvalCaseResult:
    table = relation(model)
    keys = [quote_column(k) for k in case.grain_columns]
    columns = ", ".join(keys)
    nulls = " OR ".join(f"{k} IS NULL" for k in keys)
    count, null_count = conn.execute(
        f"SELECT count(*), count(*) FILTER (WHERE {nulls}) FROM {table}"  # noqa: S608
    ).fetchall()[0]
    duplicates = conn.execute(
        f"SELECT {columns}, count(*) FROM {table} GROUP BY {columns} "  # noqa: S608
        f"HAVING count(*) > 1 ORDER BY count(*) DESC, {columns} LIMIT 10"
    ).fetchall()
    examples = [
        {"key": dict(zip(case.grain_columns, row[:-1], strict=True)), "count": row[-1]}
        for row in duplicates
    ]
    passed = (
        (case.expected_row_count is None or count == case.expected_row_count)
        and (case.min_rows is None or count >= case.min_rows)
        and (case.max_rows is None or count <= case.max_rows)
        and (case.allow_null_grain or not null_count)
        and not duplicates
    )
    bounds = case.model_dump(
        include={"expected_row_count", "min_rows", "max_rows"}, exclude_none=True
    )
    return _result(
        case,
        model,
        passed,
        bounds,
        count,
        {"row_count": count, "null_count": null_count, "duplicate_keys": examples},
        f"grain={case.grain_columns}, rows={count} (bounds={bounds}), "
        f"null keys={null_count}, duplicate keys={examples}",
    )


def _canonical(value: Any, decimals: int | None) -> Any:
    if isinstance(value, bool):
        return ("bool", value)
    if isinstance(value, int):
        return ("num", value)
    if isinstance(value, (float, Decimal)):
        number = Decimal(str(value))
        if not number.is_finite():
            return ("nonfinite", str(number))
        with localcontext() as ctx:
            ctx.prec = max(38, number.adjusted() + (decimals or 0) + 2)
            return ("num", round(number, decimals) if decimals is not None else number)
    if value is None:
        return ("null", None)
    if isinstance(value, datetime):
        return ("str", value.isoformat(sep=" "))
    if isinstance(value, date):
        return ("str", value.isoformat())
    if isinstance(value, str):
        return ("str", value)
    if isinstance(value, dict):
        items = [(_canonical(k, decimals), _canonical(v, decimals)) for k, v in value.items()]
        items.sort(key=lambda kv: (kv[0][0], str(kv[0][1])))
        return ("dict", tuple(items))
    if isinstance(value, (list, tuple)):
        return ("seq", tuple(_canonical(v, decimals) for v in value))
    if isinstance(value, (bytearray, memoryview)):
        return ("bytes", bytes(value))
    return (type(value).__name__, value)


def _unwrap(tagged: tuple[str, Any]) -> Any:
    tag, payload = tagged
    if tag == "seq":
        return [_unwrap(item) for item in payload]
    if tag == "dict":
        return {_unwrap(k): _unwrap(v) for k, v in payload}
    return payload


_Row = tuple[tuple[str, Any], ...]


def _normalize(snapshot: Snapshot, ignored: set[str], decimals: int | None) -> list[_Row]:
    return [
        tuple(
            sorted(
                (k.lower(), _canonical(v, decimals))
                for k, v in row.items()
                if k.lower() not in ignored
            )
        )
        for row in snapshot[1]
    ]


def _read_rows(conn: EvalConnection, model: ModelNode) -> Snapshot:
    result = conn.execute(f"SELECT * FROM {relation(model)}")  # noqa: S608
    return fetch_snapshot(result)


def _row_diff(
    expected: list[_Row], actual: list[_Row], cap: int, ordered: bool = False
) -> dict[str, Any]:
    if ordered:
        pairs = [(a, b) for a, b in zip_longest(expected, actual) if a != b]
        missing = [a for a, _ in pairs if a is not None]
        extra = [b for _, b in pairs if b is not None]
    else:
        before, after = Counter(expected), Counter(actual)
        missing = sorted((before - after).elements(), key=repr)
        extra = sorted((after - before).elements(), key=repr)
    # Share the sample budget between removed and added rows.
    missing_cap = min(len(missing), max((cap + 1) // 2, cap - len(extra)))
    return {
        "missing_count": len(missing),
        "extra_count": len(extra),
        "missing_rows": [{k: _unwrap(v) for k, v in r} for r in missing[:missing_cap]],
        "extra_rows": [{k: _unwrap(v) for k, v in r} for r in extra[: cap - missing_cap]],
    }


def evaluate_rowset_snapshot(
    conn: EvalConnection,
    case: RowsetSnapshotAssertion,
    model: ModelNode,
    snapshot: Snapshot | None = None,
    *,
    fixtures_base_dir: Path = Path("."),
    suite_root: Path | None = None,
) -> EvalCaseResult:
    if snapshot is None and case.expected_file is not None:
        snapshot = read_snapshot(
            conn,
            case.expected_file,
            base_dir=fixtures_base_dir,
            root_dir=suite_root or fixtures_base_dir,
        )
    actual = _read_rows(conn, model)
    if snapshot is None:
        rows = list(case.expected_rows or ())
        # An empty inline snapshot declares no schema.
        columns = tuple(dict.fromkeys(k for row in rows for k in row)) or actual[0]
        snapshot = columns, rows
    ignored = {k.lower() for k in case.ignore_columns}
    before = {k.lower() for k in snapshot[0]} - ignored
    after = {k.lower() for k in actual[0]} - ignored
    if before != after:
        delta = {"missing_columns": sorted(before - after), "extra_columns": sorted(after - before)}
        return _result(
            case,
            model,
            False,
            sorted(before),
            sorted(after),
            delta,
            f"Snapshot schema mismatch: {delta}",
        )
    delta = _row_diff(
        _normalize(snapshot, ignored, case.float_decimals),
        _normalize(actual, ignored, case.float_decimals),
        case.max_diff_rows,
        case.order_sensitive,
    )
    passed = not (delta["missing_count"] or delta["extra_count"])
    return _result(
        case,
        model,
        passed,
        len(snapshot[1]),
        len(actual[1]),
        delta,
        f"Missing rows ({delta['missing_count']}): {delta['missing_rows']}, "
        f"extra rows ({delta['extra_count']}): {delta['extra_rows']}",
    )


def _schema(conn: EvalConnection, model: ModelNode, ignored: set[str]) -> dict[str, str]:
    result = conn.execute(f"SELECT * FROM {relation(model)} LIMIT 0")  # noqa: S608
    return {c[0].lower(): str(c[1]) for c in result.description if c[0].lower() not in ignored}


# DuckDB reports canonical physical type names in cursor.description.
_NUMERIC = {
    "TINYINT",
    "SMALLINT",
    "INTEGER",
    "BIGINT",
    "HUGEINT",
    "UTINYINT",
    "USMALLINT",
    "UINTEGER",
    "UBIGINT",
    "UHUGEINT",
    "DECIMAL",
    "FLOAT",
    "DOUBLE",
    "BIGNUM",
}


def _totals(
    conn: EvalConnection,
    model: ModelNode,
    grain: list[str],
    metrics: list[str],
) -> tuple[int, int | None, dict[str, Any]]:
    columns = ", ".join(quote_column(c) for c in grain)
    distinct = f"count(DISTINCT row({columns}))" if columns else "NULL"
    aggregates = ["count(*)", distinct, *(f"sum({quote_column(k)})" for k in metrics)]
    sql = f"SELECT {', '.join(aggregates)} FROM {relation(model)}"  # noqa: S608
    count, unique, *values = conn.execute(sql).fetchall()[0]
    return count, unique, dict(zip(metrics, values, strict=True))


def evaluate_baseline_diff(
    baseline_conn: EvalConnection,
    candidate_conn: EvalConnection,
    case: BaselineDiffAssertion,
    baseline_model: ModelNode,
    candidate_model: ModelNode,
) -> EvalCaseResult:
    ignored = {k.lower() for k in case.ignore_columns}
    before = _schema(baseline_conn, baseline_model, ignored)
    after = _schema(candidate_conn, candidate_model, ignored)
    common = before.keys() & after.keys()
    changed = {k: (before[k], after[k]) for k in sorted(common) if before[k] != after[k]}
    delta: dict[str, Any] = {
        "added_columns": sorted(after.keys() - before.keys()),
        "removed_columns": sorted(before.keys() - after.keys()),
        "type_changed_columns": changed,
    }
    # A dropped metric or grain is schema drift, not a binder error.
    grain = [k for k in case.grain_columns if k.lower() not in ignored]
    metrics = [k for k in case.metric_columns if k.lower() not in ignored]
    missing = sorted(k for k in grain + metrics if k.lower() not in common)
    if missing:
        delta["missing_configured_columns"] = missing
    if any(k in missing for k in grain):
        grain = []
    metrics = [k for k in metrics if k not in missing]
    non_numeric = [
        k
        for k in metrics
        if any(schema[k.lower()].partition("(")[0] not in _NUMERIC for schema in (before, after))
    ]
    if non_numeric:
        delta["non_numeric_metrics"] = non_numeric
        metrics = [k for k in metrics if k not in non_numeric]
    rows_a, unique_a, sums_a = _totals(baseline_conn, baseline_model, grain, metrics)
    rows_b, unique_b, sums_b = _totals(candidate_conn, candidate_model, grain, metrics)
    delta["row_count_delta"] = rows_b - rows_a
    delta["row_counts"] = (rows_a, rows_b)
    if unique_a is not None and unique_b is not None:
        delta["distinct_grain_counts"] = (unique_a, unique_b)
        delta["duplicate_row_delta"] = (rows_b - unique_b) - (rows_a - unique_a)
    passed = (
        before == after
        and not missing
        and not non_numeric
        and rows_a == rows_b
        and unique_a == unique_b
    )
    metric_deltas = {}
    for k in metrics:
        a, b = sums_a[k], sums_b[k]
        ok, diff = _compare(a, b, case)
        if a is None and b is None:
            ok = True
        metric_deltas[k] = {"baseline": a, "candidate": b, "passed": ok, **diff}
        passed = passed and ok
    delta["metric_deltas"] = metric_deltas
    if case.compare_rowset:
        diff = _row_diff(
            _normalize(_read_rows(baseline_conn, baseline_model), ignored, case.float_decimals),
            _normalize(_read_rows(candidate_conn, candidate_model), ignored, case.float_decimals),
            case.max_diff_rows,
        )
        delta.update(diff)
        passed = passed and not (diff["missing_count"] or diff["extra_count"])
    changes = [f"rows {rows_a} -> {rows_b}"]
    if grain:
        changes.append(f"distinct keys {unique_a} -> {unique_b}")
    for key in (
        "added_columns",
        "removed_columns",
        "type_changed_columns",
        "missing_configured_columns",
        "non_numeric_metrics",
    ):
        if delta.get(key):
            changes.append(f"{key.replace('_', ' ')}={delta[key]}")
    for k, metric in metric_deltas.items():
        if not metric["passed"]:
            changes.append(f"SUM({k}) {metric['baseline']} -> {metric['candidate']}")
    if case.compare_rowset:
        changes.append(f"missing rows={delta['missing_count']}, extra rows={delta['extra_count']}")
    return _result(case, candidate_model, passed, rows_a, rows_b, delta, ", ".join(changes))

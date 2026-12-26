"""End-to-end offline evals, including the fanout regression and isolated failures."""

import json
from decimal import Decimal
from itertools import permutations
from pathlib import Path
from threading import Event
from time import perf_counter
from typing import Any
from unittest.mock import Mock

import duckdb
import pytest
from pydantic import ValidationError

from dbt_agent_gate.artifacts.manifest import parse_manifest_data
from dbt_agent_gate.artifacts.schema_builder import build_mapping_schema
from dbt_agent_gate.evals.assertions import evaluate_rowset_snapshot
from dbt_agent_gate.evals.fixtures import TimedConnection, load_fixture_into_duckdb, read_snapshot
from dbt_agent_gate.evals.runner import DuckDBEvalRunner, eval_result_to_gate_report
from dbt_agent_gate.models.artifacts import DbtProjectGraph
from dbt_agent_gate.models.config import PiiConfig
from dbt_agent_gate.models.diagnostics import (
    Pillar,
    Severity,
    compute_finding_fingerprint,
    sort_findings,
)
from dbt_agent_gate.models.eval_spec import (
    CsvFixtureSpec,
    EvalConfigError,
    EvalSuite,
    InlineFixtureSpec,
    MetricToleranceAssertion,
    ParquetFixtureSpec,
    RowsetSnapshotAssertion,
    load_eval_suite,
)
from dbt_agent_gate.reporters.json_reporter import render_json
from dbt_agent_gate.sql.lineage import trace_project_lineage

BASE = Path(__file__).parents[1] / "fixtures" / "evals"
MART = "model.shop.mart"
INT = "model.shop.int_payments"
STG = "model.shop.stg_payments"
PAYMENTS = "source.shop.stripe.payments"
HISTORY = "source.shop.kyc.history"


@pytest.fixture
def suite() -> EvalSuite:
    return load_eval_suite(BASE / "finance.yml")


def _graph(
    *,
    fanout: bool = False,
    projection: str = "p.payment_id, p.amount, h.revision",
    staging: str | None = None,
) -> DbtProjectGraph:
    def model(uid: str, sql: str, *parents: str) -> dict[str, Any]:
        return {
            "database": "FINTECH",
            "schema": "analytics",
            "original_file_path": f"models/{uid.split('.')[-1]}.sql",
            "depends_on": {"nodes": parents},
            "raw_code": sql,
        }

    mart = (
        "WITH history AS (SELECT * FROM {{ source('kyc','history') }} "  # noqa: S608
        + (
            ""
            if fanout
            else "QUALIFY row_number() OVER (PARTITION BY customer_id ORDER BY revision DESC)=1"
        )
        + ") SELECT "
        + projection
        + " FROM {{ ref('int_payments') }} AS p JOIN history h USING (customer_id)"
    )
    return parse_manifest_data(
        {
            "metadata": {"project_name": "shop", "dbt_schema_version": "v12"},
            "sources": {
                PAYMENTS: {
                    "database": "FINTECH_RAW",
                    "schema": "RAW_STRIPE",
                    "source_name": "stripe",
                    "original_file_path": "models/sources.yml",
                },
                HISTORY: {
                    "database": "FINTECH_RAW",
                    "schema": "RAW_KYC",
                    "source_name": "kyc",
                    "identifier": "CUSTOMERS",
                },
            },
            "nodes": {
                STG: {
                    **model(STG, "select invalid", PAYMENTS),
                    "schema": "staging",
                    "compiled_code": staging or 'SELECT * FROM "FINTECH_RAW".RAW_STRIPE.PAYMENTS',
                },
                INT: {
                    **model(
                        INT,
                        "select * from {{ ref('stg_payments') }} "
                        "{% if is_incremental() %}where false{% endif %}",
                        STG,
                    ),
                    "compiled_code": "  ",
                    "alias": "paid",
                },
                MART: model(MART, mart, INT, HISTORY),
            },
        }
    )


def _single(sql: str = "SELECT 1 AS id") -> DbtProjectGraph:
    return parse_manifest_data(
        {
            "metadata": {"project_name": "shop"},
            "nodes": {
                MART: {"raw_code": sql, "original_file_path": "models/mart.sql"},
            },
        }
    )


def _suite(*cases: dict[str, Any], **options: Any) -> EvalSuite:
    return EvalSuite.model_validate(
        {
            "name": "unit",
            "assertions": [{"id": str(i), "model": "mart", **case} for i, case in enumerate(cases)],
            **options,
        }
    )


def _metric(query: str, expected: float = 1, **options: Any) -> dict[str, Any]:
    return {"type": "metric_tolerance", "query": query, "expected": expected, **options}


def test_clean_dag_and_skipped_baseline(suite: EvalSuite) -> None:
    result = DuckDBEvalRunner().run(_graph(), suite, suite_dir=BASE)
    assert result.evals_passed == result.evals_executed == 4, result.findings
    assert not result.findings
    assert result.results[0].actual == 30.75
    assert result.results[0].description == "Total settled payments"
    assert eval_result_to_gate_report(result, project_name="shop").summary.passed
    skipped = DuckDBEvalRunner().run(
        _graph(), suite, suite_dir=BASE, select=["drift"], strict_select=True
    )
    assert skipped.evals_executed == skipped.evals_failed == 0


@pytest.mark.parametrize("select", [[], [""], [" "], ["total", "missing"], [STG]])
def test_explicit_eval_selectors_must_match(suite: EvalSuite, select: list[str]) -> None:
    with pytest.raises(EvalConfigError, match="selector"):
        DuckDBEvalRunner().run(_graph(), suite, suite_dir=BASE, select=select, strict_select=True)


@pytest.mark.parametrize("fixture", [False, True])
def test_distinct_case_sensitive_relations(fixture: bool) -> None:
    graph = parse_manifest_data(
        {
            "metadata": {"project_name": "shop"},
            "nodes": {
                STG: {
                    "database": "Shop",
                    "schema": "Raw",
                    "alias": "Sample",
                    "relation_name": '"Shop"."Raw"."Sample"',
                    "raw_code": "select 1 as id",
                },
                INT: {
                    "database": '"Shop"',
                    "schema": '"Raw"',
                    "alias": "SAMPLE",
                    "raw_code": "select 2 as id",
                },
                MART: {
                    "depends_on": {"nodes": [STG, INT]},
                    "raw_code": (
                        'select "Sample".id * 10 + p.id as result '
                        "from {{ ref('stg_payments') }} cross join {{ ref('int_payments') }} as p"
                    ),
                },
            },
        }
    )
    suite = _suite(
        _metric("select id from {{ target }}", 1, model=STG),
        _metric("select id from {{ target }}", 2, model=INT),
        _metric('select id from "Shop"."Raw"."SAMPLE"', 2, model=INT),
        _metric("select result from {{ target }}", 12),
        fixtures={STG: {"format": "inline", "rows": [{"id": 1}]}} if fixture else {},
    )
    result = DuckDBEvalRunner().run(
        graph, suite, suite_dir=BASE, select=[STG, INT, MART], strict_select=True
    )
    assert result.evals_passed == 4, result.findings
    assert [r.actual for r in result.results] == [1, 2, 2, 12]


def test_literal_suffix_and_quoted_model_do_not_overwrite_each_other() -> None:
    graph = parse_manifest_data(
        {
            "nodes": {
                STG: {"alias": '"Orders"', "raw_code": "select 1 as id"},
                MART: {"alias": "orders__sf_b7e8acdd", "raw_code": "select 2 as id"},
            }
        }
    )
    suite = _suite(
        _metric("select id from {{ target }}", 1, model=STG),
        _metric("select id from orders__sf_b7e8acdd", 2, model=MART),
    )
    result = DuckDBEvalRunner().run(graph, suite, suite_dir=BASE)
    assert [case.actual for case in result.results] == [1, 2], result.findings


def test_duckdb_collision_guard_includes_fixture_and_default_schema() -> None:
    graph = parse_manifest_data(
        {
            "nodes": {
                STG: {"alias": "orders", "schema": "main"},
                MART: {
                    "alias": "orders",
                    "raw_code": "select 2 as id",
                    "depends_on": {"nodes": [STG]},
                },
            }
        }
    )
    suite = _suite(
        _metric("select id from {{ target }}", 2, model=MART),
        fixtures={STG: {"format": "inline", "rows": [{"id": 1}]}},
    )
    with pytest.raises(EvalConfigError, match=r"DuckDB relation collision.*MAIN\.ORDERS") as error:
        DuckDBEvalRunner().run(graph, suite, suite_dir=BASE)
    assert str(error.value) == (
        f'DuckDB relation collision: {MART} (ORDERS), {STG} (MAIN.ORDERS) map to "main"."orders"'
    )


def test_same_fqn_collision_precedes_assertions_in_either_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    shared = {"schema": "main", "alias": "orders"}
    graph = parse_manifest_data(
        {
            "nodes": {
                STG: {**shared, "raw_code": "select 1 as id"},
                MART: {**shared, "raw_code": "select 2 as id"},
            }
        }
    )
    evaluate = Mock()
    monkeypatch.setattr("dbt_agent_gate.evals.runner._evaluate", evaluate)
    cases = [_metric("select id from {{ target }}", model=uid, id=uid) for uid in (STG, MART)]
    for order in (cases, cases[::-1]):
        with pytest.raises(EvalConfigError) as error:
            DuckDBEvalRunner().run(graph, _suite(*order), suite_dir=BASE)
        assert str(error.value) == (
            f'DuckDB relation collision: {MART}, {STG} (MAIN.ORDERS) map to "main"."orders"'
        )
    evaluate.assert_not_called()


def test_collision_lists_all_owners_before_setup(monkeypatch: pytest.MonkeyPatch) -> None:
    owners = ("model.shop.a", "model.shop.b", "model.shop.c")
    shared = {"schema": "main", "alias": "orders", "raw_code": "select 1 as id"}
    graph = parse_manifest_data({"nodes": dict.fromkeys(owners, shared)})
    fixtures = {owners[0]: {"format": "inline", "rows": [{"id": 1}]}}
    load_fixture = Mock()
    ensure_namespace = Mock()
    monkeypatch.setattr("dbt_agent_gate.evals.runner.load_fixture_into_duckdb", load_fixture)
    monkeypatch.setattr("dbt_agent_gate.evals.runner.ensure_namespace", ensure_namespace)
    cases = [_metric("select id from {{ target }}", model=uid, id=uid) for uid in owners]
    for order in permutations(cases):
        with pytest.raises(EvalConfigError) as error:
            DuckDBEvalRunner().run(graph, _suite(*order, fixtures=fixtures), suite_dir=BASE)
        assert str(error.value) == (
            "DuckDB relation collision: model.shop.a, model.shop.b, model.shop.c "
            '(MAIN.ORDERS) map to "main"."orders"'
        )
    load_fixture.assert_not_called()
    ensure_namespace.assert_not_called()


def test_python_model_evaluation_requires_a_fixture() -> None:
    graph = parse_manifest_data(
        {"nodes": {MART: {"language": "python", "raw_code": "def model(dbt, session): pass"}}}
    )
    case = _metric("select id from {{ target }}", model=MART)
    runner = DuckDBEvalRunner()
    (error,) = runner.run(graph, _suite(case), suite_dir=BASE).findings
    assert error.rule_id == "EVAL-006" and "fixture for python model" in error.message
    mocked = _suite(case, fixtures={MART: {"format": "inline", "rows": [{"id": 1}]}})
    assert runner.run(graph, mocked, suite_dir=BASE).evals_passed == 1


def test_quoted_columns_retain_their_projection_labels() -> None:
    suite = _suite(
        _metric('select "Id" from {{ target }}'),
        {"type": "grain_invariant", "grain_columns": ['"Id"']},
        fixtures={MART: {"format": "inline", "rows": [{'"Id"': 1}]}},
    )
    result = DuckDBEvalRunner().run(_single(), suite, suite_dir=BASE)
    assert result.evals_passed == 2, result.findings


def test_binary_snapshot_and_duplicate_keys_are_json_safe() -> None:
    suite = _suite(
        {"type": "rowset_snapshot", "expected_rows": [{"id": b"\x00"}]},
        {"type": "grain_invariant", "grain_columns": ["id"]},
    )
    graph = _single("select from_hex('ff80') as id union all select from_hex('ff80')")
    result = DuckDBEvalRunner().run(graph, suite, suite_dir=BASE)
    report = eval_result_to_gate_report(result, project_name="shop")
    grain, snapshot = json.loads(render_json(report))["findings"]
    assert grain["rule_id"] == "EVAL-002"
    assert grain["metadata"]["duplicate_keys"] == [{"key": {"id": "0xff80"}, "count": 2}]
    assert snapshot["rule_id"] == "EVAL-003"
    assert snapshot["metadata"]["extra_rows"] == [{"id": "0xff80"}] * 2
    assert snapshot["metadata"]["missing_rows"] == [{"id": "0x00"}]
    assert (
        json.loads(result.model_dump_json())["results"][0]["delta"]["extra_rows"][0]["id"]
        == "0xff80"
    )


def test_tiny_deadline_cannot_be_lost_at_query_start() -> None:
    graph = _single("select sum(i * i) as total from generate_series(1, 10000000) t(i)")
    suite = _suite(_metric("select 1"), query_timeout_seconds=1e-6)
    result = DuckDBEvalRunner().run(graph, suite, suite_dir=BASE)
    (finding,) = result.findings
    assert finding.rule_id == "EVAL-006"
    assert "exceeded timeout" in finding.message
    assert finding.sql_snippet == graph.models[MART].raw_code


def test_watcher_retries_lost_interrupt_and_rejects_late_success() -> None:
    retried = Event()
    connection = Mock(spec=duckdb.DuckDBPyConnection)

    def interrupt() -> None:
        if connection.interrupt.call_count >= 2:
            retried.set()

    def execute(query: str, parameters: object) -> object:
        assert retried.wait(1), "the first interrupt was lost during startup"
        return connection

    connection.interrupt.side_effect = interrupt
    connection.execute.side_effect = execute
    with pytest.raises(duckdb.InterruptException, match="exceeded timeout"):
        TimedConnection(connection, 1e-6).execute("select 1")


@pytest.mark.parametrize("model_timeout", [False, True])
def test_query_deadline_interrupts_and_reports_execution_failure(model_timeout: bool) -> None:
    expensive = (
        "select sum(a.i * b.j) from generate_series(1, 100000) a(i) "
        "cross join generate_series(1, 100000) b(j)"
    )
    if model_timeout:
        runner = DuckDBEvalRunner(query_timeout_seconds=0.05)
        graph = _single(expensive)
        suite = _suite(_metric("select 1"))
    else:
        runner = DuckDBEvalRunner()
        graph = _single()
        suite = _suite(_metric(expensive), _metric("select 1"), query_timeout_seconds=0.05)
    start = perf_counter()
    result = runner.run(graph, suite, suite_dir=BASE)
    assert perf_counter() - start < 2
    (finding,) = result.findings
    assert finding.rule_id == "EVAL-006"
    assert finding.metadata["reason"] == "DuckDB query exceeded timeout of 0.05s"
    assert finding.sql_snippet == expensive
    if not model_timeout:
        assert result.results[1].passed


@pytest.mark.parametrize("timeout", [False, 0, -1, float("inf"), float("nan")])
def test_invalid_timeout(timeout: float) -> None:
    with pytest.raises(ValidationError, match="query_timeout_seconds"):
        _suite(query_timeout_seconds=timeout)
    with pytest.raises(EvalConfigError, match="query_timeout_seconds"):
        DuckDBEvalRunner(query_timeout_seconds=timeout)


def test_fanout(suite: EvalSuite) -> None:
    run = DuckDBEvalRunner().run(_graph(fanout=True), suite, suite_dir=BASE)
    assert run.evals_failed == 4
    assert run.findings == sort_findings(run.findings)
    assert [f.rule_id for f in run.findings] == ["EVAL-001", "EVAL-002", "EVAL-003", "EVAL-004"]
    for f in run.findings:
        assert f.pillar == Pillar.EVAL and f.severity == Severity.ERROR
        assert f.location and f.location.file_path == "models/mart.sql"
        assert f.fingerprint == compute_finding_fingerprint(
            f.rule_id, MART, "models/mart.sql", 1, f.metadata["assertion_id"]
        )
        assert f.remediation
    metric, grain, rows, balance = (f.metadata for f in run.findings)
    assert metric["actual"] == 51.25 and metric["expected"] == 30.75
    assert metric["abs_delta"] == 20.5 and metric["rel_delta_pct"] == pytest.approx(200 / 3)
    assert grain["duplicate_keys"] == [{"key": {"payment_id": "P2"}, "count": 2}]
    assert rows["extra_count"] == 1 and rows["extra_rows"][0]["payment_id"] == "P2"
    assert balance["left"] == 51.25 and balance["right"] == 30.75
    report = eval_result_to_gate_report(run, project_name="shop", fail_on=Severity.WARNING)
    assert report.summary.error_count == 4 and not report.summary.passed
    assert set(report.summary.by_pillar.keys()) == set(Pillar)
    assert report.summary.by_pillar[Pillar.EVAL] == {"error": 4, "warning": 0, "info": 0}
    for pillar in (Pillar.MEDALLION, Pillar.PII, Pillar.FINOPS):
        assert report.summary.by_pillar[pillar] == {"error": 0, "warning": 0, "info": 0}
    assert json.loads(report.model_dump_json())["summary"]["evals_executed"] == 4


def test_boundary_mock_and_selection(suite: EvalSuite) -> None:
    fixtures = {
        HISTORY: suite.fixtures[HISTORY],
        "int_payments": InlineFixtureSpec(
            format="inline",
            rows=(
                {"payment_id": "P1", "customer_id": "C1", "amount": 10.25},
                {"payment_id": "P2", "customer_id": "C2", "amount": 20.5},
            ),
        ),
        STG: CsvFixtureSpec(format="csv", path="unreachable.csv"),
    }
    suite = suite.model_copy(update={"fixtures": fixtures})
    run = DuckDBEvalRunner().run(_graph(), suite, suite_dir=BASE, select=[MART])
    assert run.evals_passed == 4, run.findings
    selected = DuckDBEvalRunner().run(_graph(), suite, suite_dir=BASE, select=[INT])
    assert [r.assertion_id for r in selected.results] == ["balanced"]


def test_baseline_drift(suite: EvalSuite) -> None:
    runner = DuckDBEvalRunner()
    same = runner.run(_graph(), suite, suite_dir=BASE, baseline_graph=_graph())
    assert same.evals_passed == 5, same.findings
    candidate = _graph(
        fanout=True, projection="p.payment_id, p.amount::DOUBLE AS amount, 'EUR' AS currency"
    )
    run = runner.run(candidate, suite, suite_dir=BASE, baseline_graph=_graph(), select=["drift"])
    assert [f.rule_id for f in run.findings] == ["EVAL-005"]
    diff = run.results[0].delta
    assert diff["added_columns"] == ["currency"]
    assert diff["removed_columns"] == ["revision"]
    assert diff["type_changed_columns"]["amount"] == ("DECIMAL(18,2)", "DOUBLE")
    assert diff["row_count_delta"] == 1 and diff["distinct_grain_counts"] == (2, 2)
    assert run.metric_deltas["drift"]["amount"]["abs_delta"] == 20.5
    assert diff["extra_count"] == 3 and diff["duplicate_row_delta"] == 1
    assert len(diff["extra_rows"]) + len(diff["missing_rows"]) == 1


def test_baseline_grain_and_tolerance() -> None:
    case = {
        "type": "baseline_diff",
        "grain_columns": ["id"],
        "metric_columns": ["amount"],
        "compare_rowset": False,
        "rel_tol": 0.01,
        "ignore_columns": ["IGNORED"],
    }
    suite = _suite(case)
    baseline = _single("select * from (values (1,50),(2,50)) as t(id,amount)")

    def compare(sql: str) -> bool:
        return (
            DuckDBEvalRunner()
            .run(_single(sql), suite, suite_dir=BASE, baseline_graph=baseline)
            .results[0]
            .passed
        )

    assert compare("select * from (values (1,50,2),(2,51,3)) as t(id,amount,ignored)")
    assert not compare("select * from (values (1,50),(2,52)) as t(id,amount)")
    assert not compare("select * from (values (1,50),(1,50)) as t(id,amount)")
    dropped = DuckDBEvalRunner().run(
        _single("select 1 as x"), suite, suite_dir=BASE, baseline_graph=baseline
    )
    assert dropped.findings[0].rule_id == "EVAL-005"
    assert dropped.results[0].delta["missing_configured_columns"] == ["amount", "id"]


def test_null_grain_and_bounds() -> None:
    grain = {"type": "grain_invariant", "grain_columns": ["id"]}
    allowed = {**grain, "allow_null_grain": True}
    suite = _suite(
        grain,
        allowed,
        {**allowed, "min_rows": 2},
        {**allowed, "max_rows": 0},
        {**allowed, "expected_row_count": 2},
    )
    result = DuckDBEvalRunner().run(_single("select NULL as id"), suite, suite_dir=BASE)
    assert [r.passed for r in result.results] == [False, True, False, False, False]
    assert result.findings[0].metadata["null_count"] == 1


def test_yaml_decimal_metric_detects_one_cent(tmp_path: Path) -> None:
    path = tmp_path / "metrics.yml"
    path.write_text(
        """name: cents
query_timeout_seconds: 30.0
assertions:
  - id: drift
    type: metric_tolerance
    model: mart
    query: SELECT amount FROM {{ target }}
    expected: 100000000000000.01
  - id: exact
    type: metric_tolerance
    model: mart
    query: SELECT amount FROM {{ target }}
    expected: 100000000000000.02
""",
        encoding="utf-8",
    )
    suite = load_eval_suite(path)
    assert isinstance(suite.query_timeout_seconds, float) and suite.query_timeout_seconds == 30.0
    assert EvalSuite.model_validate_json(suite.model_dump_json()) == suite
    graph = _single("SELECT 100000000000000.02::DECIMAL(19,2) AS amount")
    run = DuckDBEvalRunner().run(graph, suite, suite_dir=tmp_path)
    drift, exact = run.results
    assert isinstance(drift.expected, Decimal) and drift.expected == Decimal("100000000000000.01")
    assert drift.actual == Decimal("100000000000000.02")
    assert not drift.passed and exact.passed
    assert drift.delta["abs_delta"] == 0.01
    assert json.loads(run.model_dump_json())["findings"][0]["metadata"]["abs_delta"] == 0.01


def test_yaml_inline_numbers_round_trip_as_numbers(tmp_path: Path) -> None:
    path = tmp_path / "inline.yml"
    path.write_text(
        """name: inline
fixtures:
  mart:
    format: inline
    rows: [{amount: 1.25, code: 1e3}, {amount: 2.5, code: 1e-4}]
assertions:
  - id: snapshot
    type: rowset_snapshot
    model: mart
    expected_rows: [{amount: 1.25, code: 1e3}, {amount: 2.5, code: 1e-4}]
""",
        encoding="utf-8",
    )
    suite = load_eval_suite(path)
    assert EvalSuite.model_validate_json(suite.model_dump_json()) == suite
    rows = ({"amount": 1.25, "code": "1e3"}, {"amount": 2.5, "code": "1e-4"})
    fixture = suite.fixtures["mart"]
    (snapshot,) = suite.assertions
    assert isinstance(fixture, InlineFixtureSpec) and fixture.rows == rows
    assert isinstance(snapshot, RowsetSnapshotAssertion) and snapshot.expected_rows == rows


@pytest.mark.parametrize(
    ("scalar", "expected"),
    [
        ("1e-4", "0.0001"),
        ("1e3", "1000"),
        ("-.5", "-0.5"),
        ("1:02.123456789012345678", "62.123456789012345678"),
        ("-1:02:03.12345678901234567890123456789", "-3723.12345678901234567890123456789"),
    ],
)
def test_yaml_exact_decimal_metrics(tmp_path: Path, scalar: str, expected: str) -> None:
    path = tmp_path / "metrics.yml"
    path.write_text(
        f"""name: metrics
assertions:
  - id: exact
    type: metric_tolerance
    model: mart
    query: SELECT 1
    expected: {scalar}
    abs_tol: 1e-4
    rel_tol: 1.0e-4
""",
        encoding="utf-8",
    )
    (case,) = load_eval_suite(path).assertions
    assert isinstance(case, MetricToleranceAssertion)
    assert isinstance(case.expected, Decimal) and case.expected == Decimal(expected)
    assert case.abs_tol == case.rel_tol == Decimal("0.0001")


def test_extreme_decimal_deltas_and_overflow(tmp_path: Path) -> None:
    path = tmp_path / "large.yml"
    path.write_text(
        """name: large
assertions:
  - {id: huge, type: metric_tolerance, model: mart, query: SELECT 0, expected: 1e310}
  - {id: overflow, type: metric_tolerance, model: mart, query: SELECT 0, expected: 1e1000000}
  - {id: tiny, type: metric_tolerance, model: mart, query: SELECT 1, expected: 1e-310}
""",
        encoding="utf-8",
    )
    run = DuckDBEvalRunner().run(_single(), load_eval_suite(path), suite_dir=tmp_path)
    huge, overflow, tiny = run.results
    assert huge.delta["abs_delta"] == Decimal("1e310")
    assert isinstance(huge.delta["rel_delta_pct"], float)
    assert overflow.finding and overflow.finding.rule_id == "EVAL-006"
    assert "Overflow" in overflow.finding.message
    assert tiny.delta["rel_delta_pct"] == Decimal("1e312")
    metrics = json.loads(run.model_dump_json())["metric_deltas"]
    assert Decimal(metrics["huge"]["abs_delta"]) == Decimal("1e310")
    assert Decimal(metrics["tiny"]["rel_delta_pct"]) == Decimal("1e312")


@pytest.mark.parametrize(
    ("abs_tol", "rel_tol", "passed"),
    [
        ("+0.009_999_999_999_999_999_9", "0", False),
        ("0", "9.999999999999999999e-5", False),
        ("0.01", "0", True),
        ("0", "1e-4", True),
    ],
)
def test_yaml_decimal_tolerance_boundaries(
    tmp_path: Path, abs_tol: str, rel_tol: str, passed: bool
) -> None:
    path = tmp_path / "tolerance.yml"
    path.write_text(
        f"""name: tolerance
assertions:
  - id: total
    type: metric_tolerance
    model: mart
    query: SELECT 100.01
    expected: 100
    abs_tol: {abs_tol}
    rel_tol: {rel_tol}
""",
        encoding="utf-8",
    )
    suite = load_eval_suite(path)
    (case,) = suite.assertions
    assert isinstance(case, MetricToleranceAssertion)
    assert case.abs_tol == Decimal(abs_tol) and case.rel_tol == Decimal(rel_tol)
    assert EvalSuite.model_validate_json(suite.model_dump_json()) == suite
    result = DuckDBEvalRunner().run(_single(), suite, suite_dir=tmp_path)
    assert result.results[0].passed is passed


@pytest.mark.parametrize("timeout", ['"30.0"', "1e2", "true", ".inf"])
def test_yaml_timeout_rejects_invalid_values(tmp_path: Path, timeout: str) -> None:
    path = tmp_path / "timeout.yml"
    path.write_text(f"name: timeout\nquery_timeout_seconds: {timeout}", encoding="utf-8")
    with pytest.raises(EvalConfigError, match="query_timeout_seconds"):
        load_eval_suite(path)


@pytest.mark.parametrize("expected", [".nan", ".inf", "+.Inf", "-.INF", "true", '"not_a_number"'])
def test_yaml_expected_rejects_invalid_values(tmp_path: Path, expected: str) -> None:
    path = tmp_path / "invalid.yml"
    path.write_text(
        f"""name: invalid
assertions:
  - id: total
    type: metric_tolerance
    model: mart
    query: SELECT 1
    expected: {expected}
""",
        encoding="utf-8",
    )
    with pytest.raises(EvalConfigError, match="expected"):
        load_eval_suite(path)


def test_scalar_boundaries_and_invalid_queries() -> None:
    suite = _suite(
        _metric("SELECT 1.01", abs_tol=0.01),
        _metric("SELECT 101", 100, rel_tol=0.01),
        _metric("SELECT 1", 0),
        _metric("select NULL"),
        _metric("select 1 where false"),
        _metric("select 1,2"),
        _metric("select id from {{target}}"),
        _metric("select absent from {{ target }}"),
        _metric("select 'NaN'::DOUBLE"),
    )
    result = DuckDBEvalRunner().run(
        _single("select 1 id union all select 2"), suite, suite_dir=BASE
    )
    assert [r.passed for r in result.results[:2]] == [True, True]
    assert [f.rule_id for f in result.findings] == ["EVAL-001"] * 4 + ["EVAL-006"] * 3
    assert result.results[3].actual is result.results[4].actual is None


def test_inline_snapshot_order_schema_and_dates() -> None:
    snapshot = {"type": "rowset_snapshot", "ignore_columns": ["temp"]}
    rows = [
        {"id": i, "D": "2026-01-01", "ts": "2026-01-01 10:00:00", "amount": 2.12} for i in [2, 1]
    ]
    suite = _suite(
        {**snapshot, "expected_rows": rows},
        {**snapshot, "expected_rows": rows, "order_sensitive": True},
        {**snapshot, "expected_rows": [{"unknown": 1}]},
        {**snapshot, "expected_rows": rows, "float_decimals": None, "max_diff_rows": 0},
    )
    sql = """SELECT id, '2026-01-01'::DATE AS d, '2026-01-01 10:00:00'::TIMESTAMP AS ts,
        2.121::NUMERIC(18,3) AS amount, 1 AS TEMP FROM (values (1),(2)) t(id) ORDER BY id"""
    result = DuckDBEvalRunner().run(_single(sql), suite, suite_dir=BASE)
    passed, order, schema, exact = result.results
    assert passed.passed and not order.passed and not schema.passed and not exact.passed
    assert order.delta["missing_count"] == 2
    assert schema.delta["missing_columns"] == ["unknown"]
    assert exact.delta["extra_rows"] == [] and exact.delta["extra_count"] == 2


def test_execution_failure_propagates_only_downstream(suite: EvalSuite) -> None:
    sql = "SELECT * FROM t CHANGES(INFORMATION => DEFAULT)"
    # A separate model can run even though the mart's staging model cannot.
    graph = _graph(staging=sql)
    independent_model = graph.models[STG].model_copy(
        update={
            "unique_id": "model.shop.other",
            "name": "other",
            "alias": "other",
            "compiled_code": "select 3 as id",
            "depends_on_nodes": (),
        }
    )
    graph = graph.model_copy(
        update={"models": {**graph.models, "model.shop.other": independent_model}}
    )
    other = _suite(_metric("select id from {{target}}", 3, model="other")).assertions
    result = DuckDBEvalRunner().run(
        graph, suite.model_copy(update={"assertions": (*suite.assertions, *other)}), suite_dir=BASE
    )
    assert result.evals_failed == 4 and result.evals_passed == 1
    for finding in result.findings:
        assert finding.rule_id == "EVAL-006"
        assert finding.sql_snippet == sql
        assert finding.location and finding.location.file_path == "models/stg_payments.sql"
        assert "CHANGES" in finding.message


def test_error_paths_and_external_access(suite: EvalSuite) -> None:
    graph = _graph()
    runner = DuckDBEvalRunner()
    for changed, reason in (
        (graph.model_copy(update={"parent_map": {MART: (INT,), INT: (MART,)}}), "cycle"),
        (graph.model_copy(update={"parent_map": {MART: ("source.missing",)}}), "Missing fixture"),
        (_graph(staging="SELECT invalid_column"), "invalid_column"),
    ):
        result = runner.run(changed, suite, suite_dir=BASE, select=["total"])
        assert result.findings[0].rule_id == "EVAL-006"
        assert reason in result.findings[0].message
    for fixtures in ({}, {PAYMENTS: CsvFixtureSpec(format="csv", path="absent.csv")}):
        case = _suite(_metric("select 1", model=INT), fixtures=fixtures)
        failed = runner.run(graph, case, suite_dir=BASE)
        assert "Missing fixture" in failed.findings[0].message

    path = (BASE / "payments.csv").as_posix().replace("'", "''")
    read = f"SELECT COUNT(*) FROM read_csv_auto('{path}')"  # noqa: S608
    for model_sql, query in [(read, "select 1"), ("select 1", read)]:
        run = runner.run(_single(model_sql), _suite(_metric(query)), suite_dir=BASE)
        assert run.findings[0].rule_id == "EVAL-006"
        assert run.findings[0].sql_snippet == read
        assert "permission" in run.findings[0].message.lower()


def test_unresolved_models_and_bad_snapshot() -> None:
    graph = parse_manifest_data(
        {
            "nodes": {
                "model.one.mart": {"raw_code": "select 1"},
                "model.two.mart": {"raw_code": "select 2"},
            }
        }
    )
    invalid = _suite(
        _metric("select 1"),
        _metric("select 1", model="missing"),
        fixtures={"mart": {"format": "inline", "rows": [{"x": 1}]}},
    )
    result = DuckDBEvalRunner().run(graph, invalid, suite_dir=BASE)
    assert "Ambiguous" in result.findings[0].message and "Unknown" in result.findings[1].message
    snapshot = _suite({"type": "rowset_snapshot", "expected_file": "unknown.txt"})
    result = DuckDBEvalRunner().run(_single(), snapshot, suite_dir=BASE)
    assert "Unsupported snapshot" in result.findings[0].message


def test_parquet_and_json_golden_snapshots(tmp_path: Path) -> None:
    path = tmp_path / "data's.parquet"
    with duckdb.connect(":memory:") as conn:
        conn.execute("COPY (SELECT 1 AS id) TO ? (FORMAT PARQUET)", [str(path)])
        count = load_fixture_into_duckdb(
            conn,
            database="memory",
            schema=None,
            table_name="orders",
            spec=ParquetFixtureSpec(format="parquet", path=path.name, types={"id": "BIGINT"}),
            fixtures_base_dir=tmp_path,
        )
        assert count == 1
        assert conn.execute("select typeof(id) from orders").fetchone() == ("BIGINT",)
    (tmp_path / "rows.json").write_text('[{"id":1}]', encoding="utf-8")
    suite = _suite(
        {"type": "rowset_snapshot", "expected_file": path.name},
        {"type": "rowset_snapshot", "expected_file": "rows.json"},
        fixtures={"mart": {"format": "json", "path": "rows.json", "types": {"id": "NUMBER(18,0)"}}},
    )
    run = DuckDBEvalRunner().run(_single(), suite, suite_dir=tmp_path)
    assert run.evals_passed == 2, run.findings


def test_empty_typed_inline_and_csv(tmp_path: Path) -> None:
    with duckdb.connect(":memory:") as conn:

        def load(spec: InlineFixtureSpec | CsvFixtureSpec) -> int:
            return load_fixture_into_duckdb(
                conn,
                database=None,
                schema="RAW",
                table_name="t",
                spec=spec,
                fixtures_base_dir=tmp_path,
            )

        assert load(InlineFixtureSpec(format="inline", types={"id": "BIGINT", "a": "NUMERIC"})) == 0
        assert conn.execute("select * from raw.t").fetchall() == []
        assert str(conn.description[1][1]) == "DECIMAL(38,0)"
        with pytest.raises(ValueError, match="requires"):
            load(InlineFixtureSpec(format="inline"))
        with pytest.raises(ValueError, match="Invalid fixture type"):
            load(InlineFixtureSpec(format="inline", types={"x": "INT); SELECT 1; --"}))
        (tmp_path / "raw.csv").write_text("001|2026-01-01\n", encoding="utf-8")
        assert (
            load(
                CsvFixtureSpec(
                    format="csv",
                    path="raw.csv",
                    delimiter="|",
                    header=False,
                    types={"id": "VARCHAR", "d": "TIMESTAMP"},
                )
            )
            == 1
        )
        assert conn.execute("select id from raw.t").fetchone() == ("001",)


def test_suite_schema_and_yaml_errors(suite: EvalSuite, tmp_path: Path) -> None:
    schema = EvalSuite.model_json_schema()
    assert schema["properties"]["assertions"]["items"]["discriminator"]["propertyName"] == "type"
    assert (
        schema["properties"]["fixtures"]["additionalProperties"]["discriminator"]["propertyName"]
        == "format"
    )
    assert EvalSuite.model_validate_json(suite.model_dump_json()) == suite
    path = tmp_path / "bad.yml"
    with pytest.raises(EvalConfigError):
        load_eval_suite(path)
    for text in ["name: [", "name: ok\nversion: true", "name: bad\nextra: 1"]:
        path.write_text(text, encoding="utf-8")
        with pytest.raises(EvalConfigError, match=r"bad\.yml"):
            load_eval_suite(path)
    metric = _metric("select 1", id="duplicate")
    with pytest.raises(ValidationError, match="Duplicate"):
        _suite(metric, metric)


@pytest.mark.parametrize(
    "case",
    [
        _metric("select 1", abs_tol=-1),
        _metric("select 1", rel_tol=-1),
        {"type": "grain_invariant", "grain_columns": []},
        {"type": "grain_invariant", "grain_columns": ["id"], "min_rows": 3, "max_rows": 1},
        {"type": "grain_invariant", "grain_columns": ["id"], "max_rows": -1},
        {"type": "rowset_snapshot"},
        {"type": "rowset_snapshot", "expected_file": "a", "expected_rows": []},
    ],
)
def test_invalid_assertion(case: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        _suite(case)


def test_baseline_changed_to_text_and_empty_tables() -> None:
    suite = _suite({"type": "baseline_diff", "metric_columns": ["id"]})
    runner = DuckDBEvalRunner()
    change = runner.run(
        _single("select '1' as id"), suite, suite_dir=BASE, baseline_graph=_single()
    )
    assert change.findings[0].rule_id == "EVAL-005"
    assert change.results[0].delta["non_numeric_metrics"] == ["id"]
    empty = _single("select 1 id where false")
    same = runner.run(empty, suite, suite_dir=BASE, baseline_graph=empty)
    assert same.evals_passed == 1
    assert same.metric_deltas["0"]["id"]["baseline"] is None


def test_eager_upstream_runtime_error_and_independent_model(suite: EvalSuite) -> None:
    bad_sql = "SELECT CAST('bad' AS INTEGER) AS amount"
    graph = _graph(staging=bad_sql)
    other_model = graph.models[STG].model_copy(
        update={
            "unique_id": "model.shop.other",
            "name": "other",
            "alias": "other",
            "raw_code": "",
            "compiled_code": "SELECT 1 AS id",
            "depends_on_nodes": (),
        }
    )
    graph = graph.model_copy(update={"models": {**graph.models, "model.shop.other": other_model}})
    cases = _suite(
        _metric("SELECT COUNT(*) FROM {{ target }}"),
        _metric("SELECT COUNT(*) FROM {{ target }}", 1, model="other"),
        fixtures=suite.fixtures,
    )
    result = DuckDBEvalRunner().run(graph, cases, suite_dir=BASE)
    assert result.evals_failed == 1 and result.evals_passed == 1
    finding = result.findings[0]
    assert finding.rule_id == "EVAL-006"
    assert finding.model_id == STG
    assert finding.location and finding.location.file_path == "models/stg_payments.sql"
    assert finding.sql_snippet == bad_sql


def test_path_containment_rejects_traversal_absolute_and_symlinks(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    secret = outside / "secret.csv"
    secret.write_text("id\n999\n", encoding="utf-8")

    suite_dir = tmp_path / "suite"
    suite_dir.mkdir()
    (suite_dir / "valid.csv").write_text("id\n1\n", encoding="utf-8")
    link_file = suite_dir / "link.csv"
    link_file.symlink_to(secret)
    link_dir = suite_dir / "link_dir"
    link_dir.symlink_to(outside, target_is_directory=True)

    runner = DuckDBEvalRunner()
    for bad_dir in ("../outside", str(outside), "link_dir"):
        with pytest.raises(ValueError, match="fixtures_dir"):
            runner.run(
                _single(),
                _suite(_metric("SELECT 1"), fixtures_dir=bad_dir),
                suite_dir=suite_dir,
            )

    for bad_path in ("../outside/secret.csv", str(secret), "link.csv", "link_dir/secret.csv"):
        fixture_suite = _suite(
            _metric("SELECT id FROM {{ target }}", 1),
            fixtures={"mart": {"format": "csv", "path": bad_path}},
        )
        run = runner.run(_single(), fixture_suite, suite_dir=suite_dir)
        assert run.evals_failed == 1
        assert run.findings[0].rule_id == "EVAL-006"
        assert "Fixture path" in run.findings[0].message

        snap_suite = _suite({"type": "rowset_snapshot", "expected_file": bad_path})
        snap_run = runner.run(_single(), snap_suite, suite_dir=suite_dir)
        assert snap_run.evals_failed == 1
        assert snap_run.findings[0].rule_id == "EVAL-006"
        assert "Snapshot path" in snap_run.findings[0].message

    with duckdb.connect(":memory:") as conn:
        with pytest.raises(ValueError, match="escapes suite directory"):
            read_snapshot(conn, secret, root_dir=suite_dir)
        cols, rows = read_snapshot(conn, suite_dir / "valid.csv", root_dir=suite_dir)
        assert cols == ("id",) and rows == [{"id": 1}]

        graph = _single()
        conn.execute('CREATE TABLE "mart" AS SELECT 1 AS id')
        case = RowsetSnapshotAssertion(
            id="direct", type="rowset_snapshot", model="mart", expected_file="valid.csv"
        )
        res = evaluate_rowset_snapshot(
            conn, case, graph.models[MART], fixtures_base_dir=suite_dir, suite_root=suite_dir
        )
        assert res.passed
        bad_case = RowsetSnapshotAssertion(
            id="bad_direct", type="rowset_snapshot", model="mart", expected_file="link.csv"
        )
        with pytest.raises(ValueError, match="escapes suite directory"):
            evaluate_rowset_snapshot(
                conn,
                bad_case,
                graph.models[MART],
                fixtures_base_dir=suite_dir,
                suite_root=suite_dir,
            )


def test_mocked_ephemeral_overrides_compiled_cte_direct_and_transitive() -> None:
    eph1 = "model.shop.eph_base"
    eph2 = "model.shop.eph_mid"
    graph = parse_manifest_data(
        {
            "metadata": {"project_name": "shop"},
            "nodes": {
                eph1: {
                    "database": "FINTECH",
                    "schema": "analytics",
                    "original_file_path": "models/eph_base.sql",
                    "config": {"materialized": "ephemeral"},
                    "raw_code": "SELECT 999 AS amount",
                    "compiled_code": "SELECT 999 AS amount",
                },
                eph2: {
                    "database": "FINTECH",
                    "schema": "analytics",
                    "original_file_path": "models/eph_mid.sql",
                    "config": {"materialized": "ephemeral"},
                    "depends_on": {"nodes": [eph1]},
                    "raw_code": "SELECT amount * 2 AS amount FROM {{ ref('eph_base') }}",
                    "compiled_code": (
                        "WITH __dbt__cte__eph_base AS (SELECT 999 AS amount) "
                        "SELECT amount * 2 AS amount FROM __dbt__cte__eph_base"
                    ),
                },
                MART: {
                    "database": "FINTECH",
                    "schema": "analytics",
                    "original_file_path": "models/mart.sql",
                    "config": {"materialized": "table"},
                    "depends_on": {"nodes": [eph2]},
                    "raw_code": "SELECT amount + 1 AS amount FROM {{ ref('eph_mid') }}",
                    "compiled_code": (
                        "WITH __dbt__cte__eph_base AS (SELECT 999 AS amount), "
                        "__dbt__cte__eph_mid AS (SELECT amount * 2 AS amount "
                        "FROM __dbt__cte__eph_base) "
                        "SELECT amount + 1 AS amount FROM __dbt__cte__eph_mid"
                    ),
                },
            },
        }
    )
    suite = _suite(
        _metric("SELECT amount FROM {{ target }}", 21),
        fixtures={"eph_base": {"format": "inline", "rows": [{"amount": 10}]}},
    )
    run = DuckDBEvalRunner().run(graph, suite, suite_dir=BASE)
    assert run.evals_passed == 1, run.findings
    assert run.results[0].actual == 21


def test_incremental_compiled_sql_uses_full_refresh_rendering() -> None:
    graph = parse_manifest_data(
        {
            "metadata": {"project_name": "shop"},
            "nodes": {
                STG: {
                    "database": "FINTECH",
                    "schema": "staging",
                    "original_file_path": "models/stg_payments.sql",
                    "raw_code": "SELECT 10 AS amount",
                    "compiled_code": "SELECT 10 AS amount",
                },
                INT: {
                    "database": "FINTECH",
                    "schema": "analytics",
                    "original_file_path": "models/int_payments.sql",
                    "config": {"materialized": "incremental"},
                    "depends_on": {"nodes": [STG]},
                    "raw_code": (
                        "SELECT amount FROM {{ ref('stg_payments') }} "
                        "{% if is_incremental() %}WHERE amount > 999{% endif %}"
                    ),
                    "compiled_code": (
                        "SELECT amount FROM FINTECH.STAGING.STG_PAYMENTS WHERE amount > 999"
                    ),
                },
                MART: {
                    "database": "FINTECH",
                    "schema": "analytics",
                    "original_file_path": "models/mart.sql",
                    "depends_on": {"nodes": [INT]},
                    "raw_code": (
                        "SELECT amount FROM {{ ref('int_payments') }} "
                        "{% if is_incremental() %}WHERE FALSE{% endif %}"
                    ),
                    "compiled_code": (
                        "SELECT amount FROM FINTECH.ANALYTICS.INT_PAYMENTS WHERE FALSE"
                    ),
                },
            },
        }
    )
    suite = _suite(
        _metric("SELECT SUM(amount) FROM {{ target }}", 10, model="int_payments"),
        _metric("SELECT SUM(amount) FROM {{ target }}", 10, model="mart"),
    )
    run = DuckDBEvalRunner().run(graph, suite, suite_dir=BASE)
    assert run.evals_passed == 2, run.findings


def test_snapshot_bool_vs_int_nested_dicts_and_resilience() -> None:
    bool_suite = _suite(
        {"type": "rowset_snapshot", "expected_rows": [{"flag": True, "zero": False}]},
        {"type": "rowset_snapshot", "expected_rows": [{"flag": 1, "zero": 0}]},
    )
    bool_run = DuckDBEvalRunner().run(
        _single("SELECT TRUE AS flag, FALSE AS zero"), bool_suite, suite_dir=BASE
    )
    assert [r.passed for r in bool_run.results] == [True, False]
    assert bool_run.results[1].delta["missing_rows"] == [{"flag": 1, "zero": 0}]
    assert bool_run.results[1].delta["extra_rows"] == [{"flag": True, "zero": False}]

    nested_suite = _suite(
        {
            "type": "rowset_snapshot",
            "expected_rows": [
                {
                    "payload": {1: "one", "a": True},
                    "items": [1, None, float("nan")],
                    "raw": bytearray(b"hi"),
                }
            ],
        },
        {
            "type": "rowset_snapshot",
            "expected_rows": [
                {
                    "payload": {"a": 1, 1: "one"},
                    "items": [1, None, float("nan")],
                    "raw": bytearray(b"hi"),
                }
            ],
        },
        {
            "type": "rowset_snapshot",
            "expected_rows": [{"payload": {1, 2}, "items": [], "raw": b""}],
        },
        _metric("SELECT 1", 1),
    )
    nested_sql = "SELECT MAP {'a': true} AS payload, [1, NULL] AS items, '\\x68\\x69'::BLOB AS raw"
    nested_run = DuckDBEvalRunner().run(_single(nested_sql), nested_suite, suite_dir=BASE)
    # Mixed-key dicts compare safely without raising TypeError; unhashable set emits EVAL-006
    # without aborting the final assertion.
    assert nested_run.results[0].rule_id == "EVAL-003" and not nested_run.results[0].passed
    assert nested_run.results[1].rule_id == "EVAL-003" and not nested_run.results[1].passed
    assert nested_run.results[2].rule_id == "EVAL-006" and not nested_run.results[2].passed
    assert nested_run.results[3].passed
    assert (
        json.loads(eval_result_to_gate_report(nested_run, project_name="shop").model_dump_json())[
            "summary"
        ]["error_count"]
        == 3
    )


def test_sql_aware_template_substitution() -> None:
    graph = parse_manifest_data(
        {
            "metadata": {"project_name": "shop"},
            "nodes": {
                MART: {
                    "original_file_path": "models/mart.sql",
                    "compiled_code": (
                        "SELECT '{{ target }}' AS label, 'it''s {{ target }}' AS note, "
                        "'{{ left }}' AS left_lbl, '{{ right }}' AS right_lbl"
                    ),
                },
            },
        }
    )
    suite = EvalSuite.model_validate(
        {
            "name": "templates",
            "assertions": [
                {
                    "id": "target_lit",
                    "model": "mart",
                    **_metric(
                        "SELECT COUNT(*) FROM {{\n\t target \n}} "
                        "WHERE label = '{{ target }}' "
                        "-- comment {{ target }} don't break\n"
                        "/* block {{ target }} comment */ "
                        "AND note = 'it''s {{ target }}'",
                        1,
                    ),
                },
                {
                    "id": "unknown_lit",
                    "model": "mart",
                    **_metric("SELECT COUNT(*) FROM {{ target }} WHERE label = '{{ unknown }}'", 0),
                },
                {
                    "id": "conservation_lit",
                    "type": "conservation",
                    "left_model": "mart",
                    "left_query": (
                        "SELECT COUNT(*) FROM {{\n  left\n}} WHERE left_lbl = '{{ left }}'"
                    ),
                    "right_model": "mart",
                    "right_query": (
                        "SELECT COUNT(*) FROM {{\t right \t}} WHERE right_lbl = '{{ right }}'"
                    ),
                },
            ],
        }
    )
    run = DuckDBEvalRunner().run(graph, suite, suite_dir=BASE)
    assert run.evals_passed == 3, run.findings


@pytest.mark.parametrize(
    "payload",
    [
        {"name": "bad", "version": 1.0},
        {"name": "bad", "version": True},
        {"name": "bad", "fixtures": {"f": {"format": "csv", "path": "   "}}},
        {"name": "bad", "fixtures": {"f": {"format": "parquet", "path": ""}}},
        {
            "name": "bad",
            "assertions": [
                {
                    "id": "a",
                    "type": "metric_tolerance",
                    "model": "mart",
                    "query": "SELECT 1",
                    "expected": True,
                }
            ],
        },
        {
            "name": "bad",
            "assertions": [
                {
                    "id": "a",
                    "type": "metric_tolerance",
                    "model": "mart",
                    "query": "SELECT 1",
                    "expected": 1,
                    "abs_tol": True,
                }
            ],
        },
        {
            "name": "bad",
            "assertions": [
                {
                    "id": "a",
                    "type": "metric_tolerance",
                    "model": "mart",
                    "query": "SELECT 1",
                    "expected": 1,
                    "rel_tol": False,
                }
            ],
        },
        {
            "name": "bad",
            "assertions": [
                {
                    "id": "a",
                    "type": "grain_invariant",
                    "model": "mart",
                    "grain_columns": ["id"],
                    "expected_row_count": True,
                }
            ],
        },
        {
            "name": "bad",
            "assertions": [
                {
                    "id": "a",
                    "type": "grain_invariant",
                    "model": "mart",
                    "grain_columns": ["id"],
                    "min_rows": False,
                }
            ],
        },
        {
            "name": "bad",
            "assertions": [
                {
                    "id": "a",
                    "type": "grain_invariant",
                    "model": "mart",
                    "grain_columns": ["id"],
                    "max_rows": True,
                }
            ],
        },
        {
            "name": "bad",
            "assertions": [
                {
                    "id": "a",
                    "type": "grain_invariant",
                    "model": "mart",
                    "grain_columns": ["id"],
                    "expected_row_count": 1,
                    "min_rows": 2,
                }
            ],
        },
        {
            "name": "bad",
            "assertions": [
                {
                    "id": "a",
                    "type": "grain_invariant",
                    "model": "mart",
                    "grain_columns": ["id"],
                    "expected_row_count": 5,
                    "max_rows": 2,
                }
            ],
        },
        {
            "name": "bad",
            "assertions": [
                {
                    "id": "a",
                    "type": "rowset_snapshot",
                    "model": "mart",
                    "expected_rows": [],
                    "float_decimals": -1,
                }
            ],
        },
        {
            "name": "bad",
            "assertions": [
                {
                    "id": "a",
                    "type": "rowset_snapshot",
                    "model": "mart",
                    "expected_rows": [],
                    "float_decimals": True,
                }
            ],
        },
        {
            "name": "bad",
            "assertions": [
                {
                    "id": "a",
                    "type": "rowset_snapshot",
                    "model": "mart",
                    "expected_rows": [],
                    "max_diff_rows": False,
                }
            ],
        },
        {
            "name": "bad",
            "assertions": [
                {
                    "id": "a",
                    "type": "rowset_snapshot",
                    "model": "mart",
                    "expected_file": " \t\n ",
                }
            ],
        },
        {
            "name": "bad",
            "assertions": [
                {
                    "id": "a",
                    "type": "baseline_diff",
                    "model": "mart",
                    "float_decimals": -1,
                }
            ],
        },
    ],
)
def test_eval_spec_strict_validation_rejections(payload: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        EvalSuite.model_validate(payload)


def test_mocked_intermediate_without_source_fixtures() -> None:
    graph = _graph(staging="select * from missing")
    mart = graph.models[MART].model_copy(
        update={
            "raw_code": "SELECT * FROM {{ ref('int_payments') }}",
            "depends_on_nodes": (INT,),
        }
    )
    graph = graph.model_copy(
        update={
            "models": {**graph.models, MART: mart},
            "parent_map": {**graph.parent_map, MART: (INT,)},
        }
    )
    suite = _suite(
        _metric("SELECT SUM(amount) FROM {{ target }}", 7.25),
        fixtures={
            "int_payments": {
                "format": "inline",
                "rows": [{"amount": "7.25"}],
                "types": {"amount": "NUMERIC(18,2)"},
            }
        },
    )
    result = DuckDBEvalRunner().run(graph, suite, suite_dir=BASE)
    assert result.evals_passed == 1, result.findings


def test_compiled_only_ephemeral_collision_preserves_masked_lineage_and_eval() -> None:
    parent = "model.pkg_a.eph_a"
    graph = parse_manifest_data(
        {
            "metadata": {"project_name": "shop"},
            "nodes": {
                parent: {
                    "package_name": "pkg_a",
                    "schema": "stage_a",
                    "config": {"materialized": "ephemeral"},
                    "columns": {"contact": {"meta": {"pii": True, "masking_policy": "mask"}}},
                    "raw_code": "select 42 as contact",
                },
                "model.pkg_b.eph_a": {
                    "package_name": "pkg_b",
                    "schema": "stage_b",
                    "config": {"materialized": "ephemeral"},
                    "raw_code": "select 77 as contact",
                },
                MART: {
                    "depends_on": {"nodes": [parent]},
                    "compiled_code": (
                        "with __dbt__cte__eph_a as (select 999 as contact) "
                        "select contact from __dbt__cte__eph_a"
                    ),
                },
            },
        }
    )
    project = trace_project_lineage(graph, build_mapping_schema(graph), PiiConfig())
    contact = project.models[MART].columns["CONTACT"]
    assert contact.is_pii and contact.upstream_was_masked
    assert contact.lineage_trace[-2].node_id == parent
    suite = _suite(_metric("select contact from {{ target }}", 42))
    run = DuckDBEvalRunner().run(graph, suite, suite_dir=BASE)
    assert run.evals_passed == 1, run.findings


@pytest.mark.parametrize(
    ("compiled", "expected"),
    [
        (
            "with __dbt__cte__eph_a as (select 20 as id) "
            "select id + 1 as sk from __dbt__cte__eph_a",
            21,
        ),
        ("select id + 1 as sk from __dbt__cte__eph_a", 11),
    ],
)
def test_incremental_macro_with_unmocked_ephemeral(compiled: str, expected: int) -> None:
    parent = "model.shop.eph_a"
    graph = parse_manifest_data(
        {
            "nodes": {
                parent: {"config": {"materialized": "ephemeral"}, "raw_code": "select 10 as id"},
                MART: {
                    "config": {"materialized": "incremental"},
                    "depends_on": {"nodes": [parent]},
                    "raw_code": (
                        "select {{ dbt_utils.generate_surrogate_key(['id']) }} as sk "
                        "from {{ ref('eph_a') }}"
                    ),
                    "compiled_code": compiled,
                },
            }
        }
    )
    suite = _suite(_metric("select sk from {{ target }}", expected))
    run = DuckDBEvalRunner().run(graph, suite, suite_dir=BASE)
    assert run.evals_passed == 1, run.findings


@pytest.mark.parametrize("compiled_only", [False, True])
def test_unmocked_nested_ephemeral_references(compiled_only: bool) -> None:
    base = "model.shop.eph_a"
    mid = "model.shop.eph_b"
    graph = parse_manifest_data(
        {
            "nodes": {
                base: {
                    "config": {"materialized": "ephemeral"},
                    "raw_code": "select 10 as amount",
                    "alias": "a_alias",
                },
                mid: {
                    "config": {"materialized": "ephemeral"},
                    "depends_on": {"nodes": [base]},
                    "raw_code": ""
                    if compiled_only
                    else "select amount * 2 as amount from {{ ref('eph_a') }}",
                    "compiled_code": (
                        "select amount * 2 as amount from "
                        "(select __dbt__cte__eph_a.* from __dbt__cte__eph_a) a"
                    ),
                },
                MART: {
                    "depends_on": {"nodes": [mid]},
                    "raw_code": ""
                    if compiled_only
                    else "select amount + 1 as amount from {{ ref('eph_b') }}",
                    "compiled_code": (
                        "with __dbt__cte__eph_b as (select 999 as amount) "
                        "select amount + 1 as amount from __dbt__cte__eph_b"
                    ),
                },
            }
        }
    )
    suite = _suite(_metric("select amount from {{ target }}", 21))
    run = DuckDBEvalRunner().run(graph, suite, suite_dir=BASE)
    assert run.evals_passed == 1, run.findings


@pytest.mark.parametrize(
    ("raw", "compiled"),
    [
        ("select {{ dbt_utils.generate_surrogate_key(['id']) }} as id", "select 10 as id"),
        (
            "select {{ dbt_utils.generate_surrogate_key(['id']) }} as id "
            "{% if is_incremental() %}where id > 0{% endif %}",
            "with output as (select 10 as id) select id from output",
        ),
        (
            "select 0 as id {% if is_incremental() %}{{ missing() }}{% endif %}",
            "select 10 as id",
        ),
        ("select 10 as id", "select id from analytics.stage.output"),
        ("select 10 as id", "select id from stage.output"),
        ("select 10 as id", "select id from output"),
    ],
)
def test_incremental_macro_and_self_reference_selection(raw: str, compiled: str) -> None:
    graph = parse_manifest_data(
        {
            "nodes": {
                MART: {
                    "config": {"materialized": "incremental"},
                    "database": "analytics",
                    "schema": "stage",
                    "alias": "output",
                    "raw_code": raw,
                    "compiled_code": compiled,
                }
            }
        }
    )
    suite = _suite(_metric("select id from {{ target }}", 10))
    run = DuckDBEvalRunner().run(graph, suite, suite_dir=BASE)
    assert run.evals_passed == 1, run.findings


@pytest.mark.parametrize("path", ["../shared_pkg/models/m.sql", "/abs/path/models/m.sql"])
def test_eval_locations_and_fingerprints_are_relative(suite: EvalSuite, path: str) -> None:
    graph = _graph(fanout=True)
    graph.models[MART] = graph.models[MART].model_copy(update={"original_file_path": path})
    run = DuckDBEvalRunner().run(graph, suite, suite_dir=BASE)
    assert len(run.findings) == 4
    for finding in run.findings:
        assert finding.location and finding.location.file_path == "m.sql"
        assert finding.fingerprint == compute_finding_fingerprint(
            finding.rule_id, MART, "m.sql", 1, finding.metadata["assertion_id"]
        )


def test_inline_decimal_fixture_preserves_yaml_precision_and_roundtrip(tmp_path: Path) -> None:
    suite_path = tmp_path / "decimal_fixture.yml"
    suite_path.write_text(
        "\n".join(
            [
                "name: exact_inline_decimal",
                "fixtures:",
                f"  {MART}:",
                "    format: inline",
                "    types:",
                "      amount: DECIMAL(19,2)",
                "    rows:",
                "      - { amount: 100000000000000.01 }",
                "assertions:",
                "  - id: exact_amt",
                "    type: metric_tolerance",
                f"    model: {MART}",
                '    query: "select amount from {{ target }}"',
                "    expected: 100000000000000.01",
            ]
        ),
        encoding="utf-8",
    )
    loaded = load_eval_suite(suite_path)
    assert EvalSuite.model_validate_json(loaded.model_dump_json()) == loaded
    result = DuckDBEvalRunner().run(_single(), loaded, suite_dir=tmp_path)
    assert result.evals_passed == 1, result.findings

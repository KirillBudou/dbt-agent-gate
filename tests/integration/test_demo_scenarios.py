"""End-to-end integration tests for the bundled EU FinTech Ledger demo and example project."""

import csv
import datetime
import json
from pathlib import Path
from time import perf_counter

import pytest

from dbt_agent_gate.artifacts.loader import ProjectLoader
from dbt_agent_gate.demo import DemoRunOutput, DemoScenario, run_demo
from dbt_agent_gate.evals.runner import DuckDBEvalRunner, eval_result_to_gate_report
from dbt_agent_gate.models.config import ConfigError
from dbt_agent_gate.models.diagnostics import Pillar, Severity, merge_gate_reports
from dbt_agent_gate.models.eval_spec import load_eval_suite
from dbt_agent_gate.rules.engine import RuleEngine

pytestmark = pytest.mark.integration

REPO_ROOT = Path(__file__).resolve().parents[2]
EXAMPLE_DIR = REPO_ROOT / "examples" / "fintech_ledger"
DEMO_DATA_DIR = REPO_ROOT / "src" / "dbt_agent_gate" / "demo" / "data"


def test_mirrored_demo_files_are_byte_identical() -> None:
    expected = {
        Path("dbt-agent-gate.yml"),
        Path("evals/finance_golden.yml"),
        Path("evals/fixtures/golden_daily_net_revenue.csv"),
        Path("evals/fixtures/raw_kyc_customers.csv"),
        Path("evals/fixtures/raw_stripe_payments.csv"),
        Path("clean/manifest.json"),
        Path("clean/catalog.json"),
        Path("bad_agent_pr/manifest.json"),
        Path("bad_agent_pr/catalog.json"),
    }
    actual = {p.relative_to(DEMO_DATA_DIR) for p in DEMO_DATA_DIR.rglob("*") if p.is_file()}
    assert actual == expected
    for path in sorted(expected):
        root = (
            EXAMPLE_DIR / "fixtures" if path.parts[0] in {"clean", "bad_agent_pr"} else EXAMPLE_DIR
        )
        assert (DEMO_DATA_DIR / path).read_bytes() == (root / path).read_bytes(), path


def test_demo_clean_scenario_passes_fast() -> None:
    start = perf_counter()
    output = run_demo(DemoScenario.CLEAN)
    elapsed = perf_counter() - start

    assert isinstance(output, DemoRunOutput)
    assert output.scenario is DemoScenario.CLEAN
    assert output.has_catalog is True
    assert output.dbt_version == "1.10.4"
    assert output.report.project_name == "fintech_ledger"
    assert output.report.parse_warnings == ()
    assert output.report.summary.passed is True
    assert output.report.summary.error_count == 0
    assert output.report.summary.warning_count == 0
    assert output.report.summary.info_count == 0
    assert output.report.summary.evals_executed == 4
    assert output.eval_result.evals_executed == 4
    assert output.eval_result.evals_passed == 4
    assert output.eval_result.evals_failed == 0
    assert output.report.findings == ()
    assert elapsed < 2.0


def test_demo_bad_agent_pr_catches_all_four_pillars() -> None:
    start = perf_counter()
    output = run_demo("bad-agent-pr")
    elapsed = perf_counter() - start

    report = output.report
    assert output.scenario is DemoScenario.BAD_AGENT_PR
    assert output.has_catalog is True
    assert report.parse_warnings == ()
    assert report.summary.passed is False
    assert report.summary.evals_executed == 4
    assert output.eval_result.evals_passed == 0
    assert output.eval_result.evals_failed == 4
    assert elapsed < 2.0

    triggered_ids = {finding.rule_id for finding in report.findings}
    expected_ids = {
        "MED-001",
        "MED-002",
        "MED-003",
        "PII-001",
        "PII-002",
        "PII-004",
        "FINOPS-001",
        "FINOPS-002",
        "FINOPS-003",
        "FINOPS-004",
        "EVAL-001",
        "EVAL-002",
        "EVAL-003",
        "EVAL-004",
    }
    assert expected_ids.issubset(triggered_ids)

    for pillar in Pillar:
        pillar_counts = report.summary.by_pillar[pillar]
        assert sum(pillar_counts.values()) > 0, f"Expected findings for pillar {pillar.value}"

    # Verify 3-hop PII lineage trace for both PII-001 and PII-002.
    for rule_id in ("PII-001", "PII-002"):
        pii_findings = [f for f in report.findings if f.rule_id == rule_id]
        assert len(pii_findings) == 1
        hops = pii_findings[0].lineage_trace
        assert len(hops) == 3
        assert [h.node_id for h in hops] == [
            "source.fintech_ledger.raw_kyc.customers",
            "model.fintech_ledger.stg_kyc_customers",
            "model.fintech_ledger.dim_customers",
        ]
        assert [h.column for h in hops] == ["EMAIL", "EMAIL", "CUSTOMER_EMAIL"]
        assert hops[-1].classification == "transformed_pii"

    # Verify EVAL-001 net revenue fanout math (+41.88%).
    eval_001 = next(f for f in report.findings if f.rule_id == "EVAL-001")
    assert eval_001.metadata["assertion_id"] == "net_revenue_total"
    assert eval_001.metadata["expected"] == 2746.0
    assert eval_001.metadata["actual"] == 3896.0
    assert eval_001.metadata["abs_delta"] == 1150.0
    assert eval_001.metadata["rel_delta_pct"] == pytest.approx(41.88, abs=0.01)

    # Verify EVAL-002 detects the C-102 FR duplicate grain key and 4 rows.
    eval_002 = next(f for f in report.findings if f.rule_id == "EVAL-002")
    assert eval_002.metadata["row_count"] == 4
    assert eval_002.metadata["duplicate_keys"] == [
        {
            "key": {"revenue_date": datetime.date(2026, 1, 15), "country_code": "FR"},
            "count": 2,
        }
    ]

    # Verify EVAL-004 conservation breach (4024.0 vs 2828.0).
    eval_004 = next(f for f in report.findings if f.rule_id == "EVAL-004")
    assert eval_004.metadata["left"] == 4024.0
    assert eval_004.metadata["right"] == 2828.0

    # Verify FINOPS-002 escalates to ERROR via 45M-row catalog stats and ledger tag.
    finops_002 = [f for f in report.findings if f.rule_id == "FINOPS-002"]
    assert len(finops_002) == 2
    assert all(f.severity is Severity.ERROR for f in finops_002)
    assert all(f.model_name == "fct_ledger_entries" for f in finops_002)

    # Verify deterministic JSON serialization succeeds.
    serialized = json.loads(report.model_dump_json())
    assert serialized["summary"]["passed"] is False
    assert serialized["summary"]["evals_executed"] == 4


def test_demo_compare_scenario_triggers_eval_005_baseline_drift() -> None:
    output = run_demo(DemoScenario.COMPARE)

    assert output.scenario is DemoScenario.COMPARE
    assert output.report.summary.passed is False
    assert output.report.summary.evals_executed == 5
    assert output.eval_result.evals_executed == 5
    assert output.eval_result.evals_failed == 5

    eval_005_findings = [f for f in output.report.findings if f.rule_id == "EVAL-005"]
    assert len(eval_005_findings) == 1
    drift = eval_005_findings[0]
    assert drift.metadata["assertion_id"] == "pr_drift_guard"
    assert drift.metadata["row_counts"] == (3, 4)
    assert drift.metadata["row_count_delta"] == 1
    assert drift.metadata["distinct_grain_counts"] == (3, 3)

    metric_deltas = drift.metadata["metric_deltas"]
    assert metric_deltas["net_revenue_eur"]["baseline"] == 2746.0
    assert metric_deltas["net_revenue_eur"]["candidate"] == 3896.0
    assert metric_deltas["gross_revenue_eur"]["baseline"] == 2828.0
    assert metric_deltas["gross_revenue_eur"]["candidate"] == 4024.0
    assert metric_deltas["payment_count"]["baseline"] == 4
    assert metric_deltas["payment_count"]["candidate"] == 5


def test_demo_rejects_unknown_scenario() -> None:
    with pytest.raises(ConfigError, match="Unknown demo scenario"):
        run_demo("nonexistent-scenario")


def test_demo_runs_independent_of_working_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    output = run_demo(DemoScenario.CLEAN)
    assert output.report.summary.passed is True
    assert output.report.summary.evals_executed == 4


def test_standalone_example_project_mirrors_demo_and_evaluates_cleanly() -> None:
    config_path = EXAMPLE_DIR / "dbt-agent-gate.yml"
    suite_path = EXAMPLE_DIR / "evals" / "finance_golden.yml"
    clean_dir = EXAMPLE_DIR / "fixtures" / "clean"
    bad_dir = EXAMPLE_DIR / "fixtures" / "bad_agent_pr"

    # Check clean example artifacts end-to-end.
    clean_loaded = ProjectLoader.load(
        clean_dir / "manifest.json",
        catalog_path=clean_dir / "catalog.json",
        config_path=config_path,
    )
    clean_static = RuleEngine().evaluate_project(clean_loaded)
    suite = load_eval_suite(suite_path)
    clean_eval = DuckDBEvalRunner().run(clean_loaded.graph, suite, suite_dir=suite_path.parent)
    clean_report = merge_gate_reports(
        clean_static,
        eval_result_to_gate_report(clean_eval, project_name=clean_loaded.graph.project_name),
        fail_on=clean_loaded.config.fail_on,
    )
    assert clean_report.summary.passed is True
    assert clean_report.summary.error_count == 0
    assert clean_report.summary.warning_count == 0
    assert clean_eval.evals_passed == 4

    # Check bad_agent_pr example artifacts with clean baseline comparison.
    bad_loaded = ProjectLoader.load(
        bad_dir / "manifest.json",
        catalog_path=bad_dir / "catalog.json",
        config_path=config_path,
    )
    bad_static = RuleEngine().evaluate_project(bad_loaded)
    bad_eval = DuckDBEvalRunner().run(
        bad_loaded.graph,
        suite,
        suite_dir=suite_path.parent,
        baseline_graph=clean_loaded.graph,
    )
    bad_report = merge_gate_reports(
        bad_static,
        eval_result_to_gate_report(bad_eval, project_name=bad_loaded.graph.project_name),
        fail_on=bad_loaded.config.fail_on,
    )
    assert bad_report.summary.passed is False
    assert "EVAL-005" in {f.rule_id for f in bad_report.findings}
    assert "PII-001" in {f.rule_id for f in bad_report.findings}
    assert "FINOPS-002" in {f.rule_id for f in bad_report.findings}
    assert "MED-003" in {f.rule_id for f in bad_report.findings}

    # Verify every clean model's raw_code matches the standalone .sql file verbatim.
    for model in clean_loaded.graph.models.values():
        sql_path = EXAMPLE_DIR / model.original_file_path
        assert sql_path.is_file(), f"Missing standalone SQL model: {sql_path}"
        assert sql_path.read_text(encoding="utf-8") == model.raw_code


def test_fixture_csvs_contain_only_synthetic_non_pii_records() -> None:
    csv_roots = (
        DEMO_DATA_DIR / "evals" / "fixtures",
        EXAMPLE_DIR / "evals" / "fixtures",
    )
    for fixtures_dir in csv_roots:
        kyc_csv = fixtures_dir / "raw_kyc_customers.csv"
        assert kyc_csv.is_file()
        with kyc_csv.open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        assert len(rows) == 5
        for row in rows:
            assert row["email"].endswith("@example.invalid")
            assert "synthetic" in row["email"]
            assert row["iban"][2:20] == "000000000000000000"

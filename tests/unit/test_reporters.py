"""Unit tests for all dbt-agent-gate output reporters."""

from __future__ import annotations

import io
import json
from datetime import date, datetime, time
from decimal import Decimal
from pathlib import Path
from uuid import UUID

import pytest
from rich.console import Console

from dbt_agent_gate.evals.assertions import EvalCaseResult, EvalRunResult
from dbt_agent_gate.models.diagnostics import (
    Finding,
    GateReport,
    GateSummary,
    LineageHop,
    Location,
    Pillar,
    Severity,
    apply_fail_on,
    merge_gate_reports,
    normalize_path_prefix,
    prefix_relative_path,
)
from dbt_agent_gate.reporters import (
    build_sarif_log,
    render_github_annotations,
    render_json,
    render_lineage_json,
    render_lineage_tree,
    render_markdown,
    render_rules_json,
    render_rules_markdown,
    render_rules_table,
    render_sarif,
    render_terminal,
)
from dbt_agent_gate.reporters.markdown import DEFAULT_MAX_PR_CHARS, truncate_markdown
from dbt_agent_gate.rules.base import RuleMetadata
from dbt_agent_gate.rules.engine import RuleEngine
from dbt_agent_gate.rules.registry import build_default_registry
from dbt_agent_gate.sql.lineage import ColumnPiiStatus, ModelLineage

pytestmark = pytest.mark.unit


def test_parse_failures_survive_threshold_merge_and_reporting() -> None:
    report = RuleEngine().evaluate_sql("select (")
    changed = apply_fail_on(report, Severity.WARNING)
    assert not changed.summary.passed
    merged = merge_gate_reports(changed, report, fail_on=Severity.ERROR)
    assert not merged.summary.passed and merged.summary.parse_error_count == 2
    terminal = io.StringIO()
    render_terminal(merged, console=Console(file=terminal, width=120))
    for output in (terminal.getvalue(), render_markdown(merged)):
        assert "SQL/Jinja parse errors: 2" in output
        assert "No active policy violations" not in output
    annotation = render_github_annotations(merged)
    assert annotation.startswith("::error title=SQL/Jinja parse errors::2")
    assert len(annotation.splitlines()) == 1


def _empty_by_pillar() -> dict[Pillar, dict[str, int]]:
    return {pillar: {sev.value: 0 for sev in Severity} for pillar in Pillar}


def _make_passing_report() -> GateReport:
    summary = GateSummary(
        passed=True,
        fail_on=Severity.ERROR,
        models_scanned=8,
        sources_scanned=3,
        evals_executed=4,
        error_count=0,
        warning_count=0,
        info_count=0,
        suppressed_count=0,
        by_pillar=_empty_by_pillar(),
        duration_ms=18.4,
    )
    return GateReport(
        tool_version="0.1.0",
        project_name="eu_fintech_ledger",
        summary=summary,
        findings=(),
    )


def _make_failing_report() -> GateReport:
    pii_trace = (
        LineageHop(
            node_id="source.fintech.raw_kyc.customers",
            relation="RAW_DB.RAW_KYC.CUSTOMERS",
            column="EMAIL",
            classification="source_pii",
            expression=None,
        ),
        LineageHop(
            node_id="model.fintech.stg_kyc_customers",
            relation="ANALYTICS_DB.STG.STG_KYC_CUSTOMERS",
            column="EMAIL",
            classification="passthrough",
            expression="EMAIL",
        ),
        LineageHop(
            node_id="model.fintech.dim_customers",
            relation="ANALYTICS_DB.MARTS.DIM_CUSTOMERS",
            column="CUSTOMER_EMAIL",
            classification="transformed_pii",
            expression="LOWER(EMAIL)",
        ),
    )

    findings = (
        Finding(
            rule_id="MED-001",
            rule_name="No Direct Source Reference Outside Staging",
            pillar=Pillar.MEDALLION,
            severity=Severity.ERROR,
            message="marts model directly references source.fintech.raw_kyc.customers.",
            remediation="Route raw source through a staging model (stg_*).",
            model_id="model.fintech.fct_orders",
            model_name="fct_orders",
            location=Location(
                file_path="models/marts/fct_orders.sql",
                start_line=12,
                start_column=5,
                end_line=14,
                end_column=40,
            ),
            sql_snippet="SELECT *\nFROM {{ source('raw_kyc', 'customers') }}",
            fingerprint="med001fp12345678",
        ),
        Finding(
            rule_id="PII-001",
            rule_name="Unmasked PII Propagated Downstream",
            pillar=Pillar.PII,
            severity=Severity.ERROR,
            message="Column CUSTOMER_EMAIL propagates unmasked PII.",
            remediation="Apply a Snowflake masking policy or hash with SHA2.",
            model_id="model.fintech.dim_customers",
            model_name="dim_customers",
            location=Location(file_path="models/marts/dim_customers.sql", start_line=7),
            sql_snippet="SELECT LOWER(email) AS customer_email FROM stg_kyc_customers",
            lineage_trace=pii_trace,
            fingerprint="pii001fp12345678",
        ),
        Finding(
            rule_id="FINOPS-003",
            rule_name="SELECT * in Downstream Model",
            pillar=Pillar.FINOPS,
            severity=Severity.WARNING,
            message="Avoid SELECT * in mart models; also parses payload[0] | pipe\nnewline.",
            remediation="List explicit columns instead of SELECT *.",
            model_id="model.fintech.fct_orders",
            model_name="fct_orders",
            location=Location(file_path="models/marts/fct_orders.sql", start_line=3),
            sql_snippet="SELECT *, payload[0] AS first_item FROM stg_orders",
            fingerprint="fin003fp12345678",
        ),
        Finding(
            rule_id="FINOPS-006",
            rule_name="High-Cardinality Clustering Key",
            pillar=Pillar.FINOPS,
            severity=Severity.INFO,
            message="Clustering on uuid_col may cause excessive automatic reclustering.",
            remediation="Cluster on a low-cardinality date or tenant column.",
            model_id="model.fintech.fct_orders",
            model_name="fct_orders",
            location=Location(file_path="models/marts/fct_orders.sql", start_line=1),
            fingerprint="fin006fp12345678",
        ),
        Finding(
            rule_id="EVAL-001",
            rule_name="Metric Tolerance Drift",
            pillar=Pillar.EVAL,
            severity=Severity.ERROR,
            message="net_revenue_total: expected=1000.00, actual=1250.00, abs_delta=250.0",
            remediation="Check join fanout, filters and units against the expected metric.",
            model_id="model.fintech.fct_daily_net_revenue",
            model_name="fct_daily_net_revenue",
            location=Location(file_path="models/marts/fct_daily_net_revenue.sql", start_line=1),
            metadata={
                "assertion_id": "net_revenue_total",
                "expected": Decimal("1000.00"),
                "actual": Decimal("1250.00"),
                "abs_delta": 250.0,
                "rel_delta_pct": 25.0,
                "as_of": date(2026, 1, 15),
            },
            fingerprint="eval001fp1234567",
        ),
        Finding(
            rule_id="EVAL-002",
            rule_name="Grain Uniqueness or Row-Count Invariant Violation",
            pillar=Pillar.EVAL,
            severity=Severity.ERROR,
            message="orders_grain: duplicate keys detected",
            remediation="Deduplicate join inputs at the declared grain.",
            model_id="model.fintech.fct_orders",
            model_name="fct_orders",
            location=Location(file_path="models/marts/fct_orders.sql", start_line=1),
            metadata={
                "assertion_id": "orders_grain",
                "expected": {"expected_row_count": 3},
                "actual": 4,
                "row_count": 4,
                "null_count": 0,
                "duplicate_keys": [{"key": {"order_id": "ORD-1"}, "count": 2}],
            },
            fingerprint="eval002fp1234567",
        ),
        Finding(
            rule_id="EVAL-003",
            rule_name="Golden Rowset Snapshot Divergence",
            pillar=Pillar.EVAL,
            severity=Severity.ERROR,
            message="golden_ledger_rows: rowset mismatch",
            remediation="Inspect the missing and extra rows.",
            model_id="model.fintech.fct_ledger",
            model_name="fct_ledger",
            location=Location(file_path="models/marts/fct_ledger.sql", start_line=1),
            metadata={
                "assertion_id": "golden_ledger_rows",
                "expected": 2,
                "actual": 2,
                "missing_count": 1,
                "extra_count": 1,
                "missing_rows": [{"account_id": "A1", "net_eur": 100.0}],
                "extra_rows": [{"account_id": "A1", "net_eur": 150.0}],
            },
            fingerprint="eval003fp1234567",
        ),
        Finding(
            rule_id="EVAL-005",
            rule_name="Baseline vs Candidate Manifest Drift",
            pillar=Pillar.EVAL,
            severity=Severity.ERROR,
            message="baseline_revenue_diff: SUM(net_eur) 1000 -> 1250",
            remediation="Review candidate joins against the baseline manifest.",
            model_id="model.fintech.fct_daily_net_revenue",
            model_name="fct_daily_net_revenue",
            location=None,
            metadata={
                "assertion_id": "baseline_revenue_diff",
                "added_columns": ["debug_col"],
                "removed_columns": [],
                "metric_deltas": {
                    "net_eur": {
                        "baseline": 1000.0,
                        "candidate": 1250.0,
                        "abs_delta": 250.0,
                        "rel_delta_pct": 25.0,
                        "passed": False,
                    }
                },
                "missing_count": 0,
                "extra_count": 0,
                "missing_rows": [],
                "extra_rows": [],
            },
            fingerprint="",
        ),
    )

    suppressed = (
        Finding(
            rule_id="FINOPS-004",
            rule_name="CROSS JOIN Detected",
            pillar=Pillar.FINOPS,
            severity=Severity.WARNING,
            message="CROSS JOIN with calendar spine.",
            remediation="Use an explicit join key.",
            model_id="model.fintech.int_calendar",
            model_name="int_calendar",
            location=Location(file_path="models/intermediate/int_calendar.sql", start_line=9),
            suppressed=True,
            suppression_reason="Small 365-row date spine",
            fingerprint="sup001fp12345678",
        ),
    )

    by_pillar = _empty_by_pillar()
    for finding in findings:
        by_pillar[finding.pillar][finding.severity.value] += 1

    summary = GateSummary(
        passed=False,
        fail_on=Severity.ERROR,
        models_scanned=14,
        sources_scanned=4,
        evals_executed=4,
        error_count=sum(1 for f in findings if f.severity == Severity.ERROR),
        warning_count=sum(1 for f in findings if f.severity == Severity.WARNING),
        info_count=sum(1 for f in findings if f.severity == Severity.INFO),
        suppressed_count=len(suppressed),
        by_pillar=by_pillar,
        duration_ms=84.2,
    )

    return GateReport(
        tool_version="0.1.0",
        project_name="eu_fintech_ledger",
        summary=summary,
        findings=findings,
        suppressed_findings=suppressed,
        parse_warnings=("Manifest schema v13 detected; continuing defensively.",),
    )


def _make_eval_result() -> EvalRunResult:
    return EvalRunResult(
        suite_name="fintech_golden_suite",
        evals_executed=2,
        evals_passed=1,
        evals_failed=1,
        results=(
            EvalCaseResult(
                assertion_id="net_revenue_total",
                assertion_type="metric_tolerance",
                rule_id="EVAL-001",
                passed=False,
                model_id="model.fintech.fct_daily_net_revenue",
                expected=1000.0,
                actual=1250.0,
                delta={"abs_delta": 250.0, "rel_delta_pct": 25.0},
            ),
            EvalCaseResult(
                assertion_id="fx_conservation",
                assertion_type="conservation",
                rule_id="EVAL-004",
                passed=True,
                model_id="model.fintech.fct_daily_net_revenue",
                expected=500.0,
                actual=500.0,
                delta={"abs_delta": 0.0, "rel_delta_pct": 0.0},
            ),
        ),
        findings=(),
        duration_ms=27.5,
    )


def _make_model_lineage() -> ModelLineage:
    hop_src = LineageHop(
        node_id="source.fintech.raw_kyc.customers",
        relation="RAW_DB.RAW_KYC.CUSTOMERS",
        column="EMAIL",
        classification="source_pii",
    )
    hop_stg = LineageHop(
        node_id="model.fintech.stg_customers",
        relation="ANALYTICS_DB.STG.STG_CUSTOMERS",
        column="EMAIL",
        classification="passthrough",
        expression="EMAIL",
    )
    hop_mart = LineageHop(
        node_id="model.fintech.dim_customers",
        relation="ANALYTICS_DB.MARTS.DIM_CUSTOMERS",
        column="EMAIL",
        classification="transformed_pii",
        expression="LOWER(EMAIL)",
    )
    hop_masked = LineageHop(
        node_id="model.fintech.dim_customers",
        relation="ANALYTICS_DB.MARTS.DIM_CUSTOMERS",
        column="SSN_MASKED",
        classification="masked",
        expression="SSN",
    )
    hop_hash = LineageHop(
        node_id="model.fintech.dim_customers",
        relation="ANALYTICS_DB.MARTS.DIM_CUSTOMERS",
        column="EMAIL_HASH",
        classification="anonymized",
        expression="SHA2(EMAIL, 256)",
    )
    hop_agg = LineageHop(
        node_id="model.fintech.dim_customers",
        relation="ANALYTICS_DB.MARTS.DIM_CUSTOMERS",
        column="CUSTOMER_COUNT",
        classification="aggregated",
        expression="COUNT(EMAIL)",
    )

    columns = {
        "EMAIL": ColumnPiiStatus(
            node_id="model.fintech.dim_customers",
            relation="ANALYTICS_DB.MARTS.DIM_CUSTOMERS",
            column="EMAIL",
            is_pii=True,
            is_masked=False,
            has_pii_metadata=False,
            classification="transformed_pii",
            upstream_was_masked=True,
            wildcard_unverified=False,
            lineage_trace=(hop_src, hop_stg, hop_mart),
            expression="LOWER(EMAIL)",
        ),
        "SSN_MASKED": ColumnPiiStatus(
            node_id="model.fintech.dim_customers",
            relation="ANALYTICS_DB.MARTS.DIM_CUSTOMERS",
            column="SSN_MASKED",
            is_pii=True,
            is_masked=True,
            has_pii_metadata=True,
            classification="masked",
            upstream_was_masked=False,
            lineage_trace=(hop_masked,),
            expression="SSN",
        ),
        "EMAIL_HASH": ColumnPiiStatus(
            node_id="model.fintech.dim_customers",
            relation="ANALYTICS_DB.MARTS.DIM_CUSTOMERS",
            column="EMAIL_HASH",
            is_pii=False,
            is_masked=False,
            has_pii_metadata=False,
            classification="anonymized",
            upstream_was_masked=False,
            lineage_trace=(hop_src, hop_hash),
            expression="SHA2(EMAIL, 256)",
        ),
        "CUSTOMER_COUNT": ColumnPiiStatus(
            node_id="model.fintech.dim_customers",
            relation="ANALYTICS_DB.MARTS.DIM_CUSTOMERS",
            column="CUSTOMER_COUNT",
            is_pii=False,
            is_masked=False,
            has_pii_metadata=False,
            classification="aggregated",
            upstream_was_masked=False,
            lineage_trace=(hop_src, hop_agg),
            expression="COUNT(EMAIL)",
        ),
        "CREATED_AT": ColumnPiiStatus(
            node_id="model.fintech.dim_customers",
            relation="ANALYTICS_DB.MARTS.DIM_CUSTOMERS",
            column="CREATED_AT",
            is_pii=False,
            is_masked=False,
            has_pii_metadata=False,
            classification=None,
            upstream_was_masked=False,
            expression="CREATED_AT",
        ),
        "RAW_BLOB": ColumnPiiStatus(
            node_id="model.fintech.dim_customers",
            relation="ANALYTICS_DB.MARTS.DIM_CUSTOMERS",
            column="RAW_BLOB",
            is_pii=True,
            is_masked=False,
            has_pii_metadata=False,
            classification="passthrough",
            upstream_was_masked=False,
            wildcard_unverified=True,
            lineage_trace=(hop_src,),
            expression="*",
        ),
        "lower_col": ColumnPiiStatus(
            node_id="model.fintech.dim_customers",
            relation="ANALYTICS_DB.MARTS.DIM_CUSTOMERS",
            column="lower_col",
            is_pii=False,
            is_masked=False,
            has_pii_metadata=False,
            classification=None,
            upstream_was_masked=False,
        ),
    }

    return ModelLineage(
        model_id="model.fintech.dim_customers",
        relation="ANALYTICS_DB.MARTS.DIM_CUSTOMERS",
        columns=columns,
        wildcard_pii_columns={"RAW_BLOB": columns["RAW_BLOB"]},
        warnings=("Qualification fallback for RAW_BLOB",),
    )


class TestJsonReporter:
    def test_render_json_deterministic_and_sorted(self) -> None:
        report = _make_failing_report()
        first = render_json(report)
        second = render_json(report)

        assert first == second
        assert first.endswith("\n")
        parsed = json.loads(first)
        assert parsed["project_name"] == "eu_fintech_ledger"
        assert parsed["summary"]["passed"] is False
        assert len(parsed["findings"]) == len(report.findings)
        assert len(parsed["suppressed_findings"]) == 1
        assert list(parsed.keys()) == sorted(parsed.keys())

    def test_render_lineage_json_and_filtering(self) -> None:
        lineage = _make_model_lineage()
        full_output = render_lineage_json(lineage)
        assert full_output.endswith("\n")
        data = json.loads(full_output)

        assert set(data.keys()) == {"model_id", "relation", "columns"}
        assert data["model_id"] == "model.fintech.dim_customers"
        assert data["relation"] == "ANALYTICS_DB.MARTS.DIM_CUSTOMERS"
        assert len(data["columns"]) == 7

        email_entry = next(col for col in data["columns"] if col["column"] == "EMAIL")
        assert set(email_entry.keys()) == {
            "column",
            "is_pii",
            "is_masked",
            "has_pii_metadata",
            "classification",
            "upstream_was_masked",
            "wildcard_unverified",
            "expression",
            "hops",
        }
        assert email_entry["is_pii"] is True
        assert email_entry["upstream_was_masked"] is True
        assert len(email_entry["hops"]) == 3

        # Case-insensitive / Snowflake-normalized filter
        filtered = json.loads(render_lineage_json(lineage, column_filter="email"))
        assert [c["column"] for c in filtered["columns"]] == ["EMAIL"]

        quoted_filtered = json.loads(render_lineage_json(lineage, column_filter='"lower_col"'))
        assert [c["column"] for c in quoted_filtered["columns"]] == ["lower_col"]

        missing = json.loads(render_lineage_json(lineage, column_filter="does_not_exist"))
        assert missing["columns"] == []

    def test_render_rules_json_all_default_rules(self) -> None:
        registry = build_default_registry()
        raw = render_rules_json(registry.list_metadata())
        assert raw.endswith("\n")
        data = json.loads(raw)

        rules = data["rules"]
        assert len(rules) == 24
        ids = [rule["id"] for rule in rules]
        assert ids == sorted(ids)
        assert set(rules[0].keys()) == {
            "id",
            "name",
            "pillar",
            "default_severity",
            "supports_check_sql",
            "supports_check_sql_with_manifest",
            "is_static",
            "description",
            "remediation",
        }
        by_id = {rule["id"]: rule for rule in rules}
        assert by_id["MED-001"]["supports_check_sql"] is False
        assert by_id["MED-001"]["supports_check_sql_with_manifest"] is True
        assert by_id["FINOPS-003"]["supports_check_sql"] is True
        assert by_id["FINOPS-003"]["supports_check_sql_with_manifest"] is False


class TestGitHubAnnotationsReporter:
    def test_empty_report_returns_empty_string(self) -> None:
        assert render_github_annotations(_make_passing_report()) == ""

    def test_severity_mapping_locations_and_escaping(self) -> None:
        finding_with_specials = Finding(
            rule_id="FINOPS-003",
            rule_name="Bad: Rule, 100%\nName",
            pillar=Pillar.FINOPS,
            severity=Severity.WARNING,
            message="Rate dropped 50%\r\ncheck: a, b",
            remediation="Fix 100%\nnow",
            model_id="model.p.m",
            model_name="m",
            location=Location(
                file_path="models/a,b:c%d.sql",
                start_line=10,
                start_column=4,
                end_line=12,
                end_column=20,
            ),
        )
        finding_no_loc = Finding(
            rule_id="EVAL-005",
            rule_name="Baseline Drift",
            pillar=Pillar.EVAL,
            severity=Severity.ERROR,
            message="Drift detected",
            remediation="Inspect diff",
            location=None,
        )
        finding_info = Finding(
            rule_id="FINOPS-006",
            rule_name="Cluster Info",
            pillar=Pillar.FINOPS,
            severity=Severity.INFO,
            message="Consider date key",
            remediation="Change cluster_by",
            location=Location(file_path="models/m.sql", start_line=1),
        )
        report = GateReport(
            tool_version="0.1.0",
            project_name="test",
            summary=_make_passing_report().summary,
            findings=(finding_with_specials, finding_no_loc, finding_info),
        )

        output = render_github_annotations(report)
        assert output.endswith("\n")
        lines = output.splitlines()
        assert len(lines) == 3

        assert lines[0].startswith("::warning ")
        assert "file=models/a%2Cb%3Ac%25d.sql,line=10,col=4,endLine=12,endColumn=20," in lines[0]
        assert "title=FINOPS-003 Bad%3A Rule%2C 100%25%0AName::" in lines[0]
        assert lines[0].endswith("::Rate dropped 50%25%0D%0Acheck: a, b | Fix: Fix 100%25%0Anow")

        assert (
            lines[1] == "::error title=EVAL-005 Baseline Drift::Drift detected | Fix: Inspect diff"
        )
        assert lines[2] == (
            "::notice file=models/m.sql,line=1,title=FINOPS-006 Cluster Info::"
            "Consider date key | Fix: Change cluster_by"
        )


class TestSarifReporter:
    def test_build_and_render_sarif_details(self) -> None:
        report = _make_failing_report()
        sarif_text = render_sarif(report)
        assert sarif_text.endswith("\n")
        log = json.loads(sarif_text)

        assert log["$schema"] == "https://json.schemastore.org/sarif-2.1.0.json"
        assert log["version"] == "2.1.0"
        run = log["runs"][0]
        driver = run["tool"]["driver"]
        assert driver["name"] == "dbt-agent-gate"
        assert driver["version"] == "0.1.0"
        assert driver["informationUri"] == "https://github.com/KirillBudou/dbt-agent-gate"

        rules = driver["rules"]
        rule_ids = [rule["id"] for rule in rules]
        assert rule_ids == sorted(rule_ids)
        rules_by_id = {rule["id"]: rule for rule in rules}

        assert rules_by_id["PII-001"]["properties"]["security-severity"] == "8.5"
        assert rules_by_id["MED-001"]["properties"]["security-severity"] == "8.5"
        assert rules_by_id["EVAL-001"]["properties"]["security-severity"] == "7.0"
        assert rules_by_id["FINOPS-003"]["properties"]["security-severity"] == "4.5"
        assert rules_by_id["FINOPS-004"]["properties"]["security-severity"] == "4.5"

        results = run["results"]
        assert len(results) == len(report.findings) - 1

        med_res = next(r for r in results if r["ruleId"] == "MED-001")
        assert rules[med_res["ruleIndex"]]["id"] == "MED-001"
        phys = med_res["locations"][0]["physicalLocation"]
        assert phys["artifactLocation"] == {
            "uri": "models/marts/fct_orders.sql",
            "uriBaseId": "%SRCROOT%",
        }
        assert phys["region"]["startLine"] == 12
        assert phys["region"]["startColumn"] == 5
        assert phys["region"]["endLine"] == 14
        assert phys["region"]["endColumn"] == 40
        assert "raw_kyc" in phys["region"]["snippet"]["text"]

        pii_res = next(r for r in results if r["ruleId"] == "PII-001")
        assert len(pii_res["properties"]["lineage_trace"]) == 3

        assert all(result["ruleId"] != "EVAL-005" for result in results)
        notifications = run["invocations"][0]["toolExecutionNotifications"]
        drift = next(n for n in notifications if n.get("descriptor") == {"id": "EVAL-005"})
        assert drift["level"] == "error"
        assert "model.fintech.fct_daily_net_revenue" in drift["message"]["text"]
        assert "Review candidate joins" in drift["message"]["text"]
        assert any(n["level"] == "note" and "v13" in n["message"]["text"] for n in notifications)

    def test_custom_rule_and_truncation(self) -> None:
        custom_findings = tuple(
            Finding(
                rule_id=f"CUSTOM-{i:03}",
                rule_name="Custom Info Rule",
                pillar=Pillar.FINOPS,
                severity=Severity.INFO,
                message=f"Custom message {i}",
                remediation="Apply custom fix.",
                location=Location(file_path="models/custom.sql", start_line=i + 1),
            )
            for i in range(6)
        )
        report = GateReport(
            tool_version="0.1.0",
            project_name="custom_proj",
            summary=_make_passing_report().summary,
            findings=custom_findings,
        )

        log = build_sarif_log(report, max_results=3)
        run = log["runs"][0]
        assert len(run["results"]) == 3
        rules_by_id = {r["id"]: r for r in run["tool"]["driver"]["rules"]}
        assert rules_by_id["CUSTOM-000"]["properties"]["security-severity"] == "2.0"
        assert rules_by_id["CUSTOM-000"]["defaultConfiguration"]["level"] == "note"

        notifications = run["invocations"][0]["toolExecutionNotifications"]
        assert any(
            n["level"] == "warning" and "truncated from 6 to 3" in n["message"]["text"]
            for n in notifications
        )


class TestMarkdownReporter:
    def test_passing_report_markdown(self) -> None:
        md = render_markdown(_make_passing_report())
        assert md.startswith("<!-- dbt-agent-gate-comment -->\n")
        assert "## ✅ dbt-agent-gate: Gate Passed" in md
        assert "No active policy violations detected." in md
        assert "| Medallion | ✅ Pass |" in md
        assert "| Golden Evals | ✅ Pass |" in md

    def test_failing_report_markdown_details_and_escaping(self) -> None:
        report = _make_failing_report()
        eval_res = _make_eval_result()

        md_default = render_markdown(report, eval_result=eval_res, show_suppressed=False)
        assert md_default.startswith("<!-- dbt-agent-gate-comment -->\n")
        assert "## ❌ dbt-agent-gate: Gate Failed" in md_default
        assert "<details open>\n<summary><strong>Medallion</strong>" in md_default
        assert "<details open>\n<summary><strong>PII / GDPR</strong>" in md_default
        # FinOps only has warning + info -> collapsed <details> without open
        assert "<details>\n<summary><strong>FinOps</strong>" in md_default
        # Escaped pipe and newline inside table cell
        assert "\\| pipe<br>newline." in md_default
        # Lineage hop chain rendered cleanly
        assert (
            "`RAW_DB.RAW_KYC.CUSTOMERS.EMAIL` [source_pii] -> "
            "`ANALYTICS_DB.STG.STG_KYC_CUSTOMERS.EMAIL` [passthrough] -> "
            "`ANALYTICS_DB.MARTS.DIM_CUSTOMERS.CUSTOMER_EMAIL` [transformed_pii]"
        ) in md_default
        # Eval diff sections
        assert "**Metric Diff (`net_revenue_total`):**" in md_default
        assert "**Duplicate Grain Keys (`orders_grain`):**" in md_default
        assert "**Missing Rows (1) — `golden_ledger_rows`:**" in md_default
        assert "**Extra Rows (1) — `golden_ledger_rows`:**" in md_default
        assert "**Baseline Metric Diff (`baseline_revenue_diff`):**" in md_default
        assert "Eval Suite: fintech_golden_suite" in md_default
        # Suppressed hidden when show_suppressed=False
        assert "Suppressed Findings" not in md_default
        # Parse warning visible
        assert "Manifest schema v13 detected" in md_default

        md_suppressed = render_markdown(report, show_suppressed=True)
        assert "Suppressed Findings" in md_suppressed
        assert "Small 365-row date spine" in md_suppressed

    def test_render_rules_markdown(self) -> None:
        rules = [
            RuleMetadata(
                rule_id="Z-002",
                name="Rule | Two",
                pillar=Pillar.FINOPS,
                default_severity=Severity.WARNING,
                description="Line1\nLine2",
                remediation_template="Fix | it",
                supports_check_sql=True,
            ),
            RuleMetadata(
                rule_id="A-001",
                name="Rule One",
                pillar=Pillar.MEDALLION,
                default_severity=Severity.ERROR,
                description="Desc one",
                remediation_template="Fix one",
                supports_check_sql=False,
            ),
            RuleMetadata(
                rule_id="B-001",
                name="Rule Manifest",
                pillar=Pillar.PII,
                default_severity=Severity.ERROR,
                description="Desc manifest",
                remediation_template="Fix manifest",
                supports_check_sql=False,
                supports_check_sql_with_manifest=True,
            ),
        ]
        md = render_rules_markdown(rules)
        assert md.index("`A-001`") < md.index("`B-001`") < md.index("`Z-002`")
        assert "Rule \\| Two" in md
        assert "Line1<br>Line2" in md
        assert "Fix \\| it" in md
        assert "| Yes |" in md
        assert "| With `--manifest` |" in md
        assert "| No |" in md


class TestTerminalReporter:
    def test_render_terminal_passing_and_svg_export(self, tmp_path: Path) -> None:
        buf = io.StringIO()
        console = Console(file=buf, width=110, force_terminal=False, color_system=None)
        svg_path = tmp_path / "artifacts" / "passing.svg"

        render_terminal(
            _make_passing_report(),
            console=console,
            export_svg=svg_path,
            title="Passing Gate",
            dbt_version="1.9.1",
            has_catalog=True,
        )

        text = buf.getvalue()
        assert "eu_fintech_ledger" in text
        assert "PASS" in text
        assert "Medallion" in text
        assert "PII / GDPR" in text
        assert "FinOps" in text
        assert "Golden Evals" in text
        assert "dbt 1.9.1" in text
        assert "catalog: loaded" in text
        assert "No active policy violations detected." in text

        assert svg_path.exists()
        svg = svg_path.read_text(encoding="utf-8")
        assert "<svg" in svg
        assert "</svg>" in svg
        assert 'viewBox="0 0 1360 ' in svg
        assert "Passing Gate" in svg.replace("&#160;", " ")
        assert text.count("eu_fintech_ledger") == 1

    def test_render_terminal_failing_multi_pillar_and_svg(self, tmp_path: Path) -> None:
        buf = io.StringIO()
        console = Console(file=buf, width=110, force_terminal=False, color_system=None)
        svg_path = tmp_path / "failing.svg"

        render_terminal(
            _make_failing_report(),
            console=console,
            export_svg=svg_path,
            title="Failing Gate",
            show_suppressed=True,
            dbt_version="1.10.0",
            has_catalog=False,
            eval_result=_make_eval_result(),
        )

        text = buf.getvalue()
        assert "FAIL" in text
        assert "MED-001" in text
        assert "PII-001" in text
        assert "FINOPS-003" in text
        assert "EVAL-001" in text
        assert "EVAL-002" in text
        assert "EVAL-003" in text
        assert "EVAL-005" in text
        assert "payload[0]" in text
        assert "[source_pii]" in text
        assert "[passthrough]" in text
        assert "[transformed_pii]" in text
        assert "[UNMASKED]" in text
        assert "1000.00" in text
        assert "1250.00" in text
        assert "ORD-1" in text
        assert "Fix:" in text
        assert "Suppressed Findings" in text
        assert "Small 365-row date spine" in text
        assert "Manifest schema v13 detected" in text
        assert "fintech_golden_suite" in text

        svg = svg_path.read_text(encoding="utf-8")
        assert "<svg" in svg
        assert 'viewBox="0 0 1360 ' in svg
        assert "Failing Gate" in svg.replace("&#160;", " ")

    def test_render_lineage_tree_and_svg(self, tmp_path: Path) -> None:
        lineage = _make_model_lineage()
        buf = io.StringIO()
        console = Console(file=buf, width=110, force_terminal=False, color_system=None)
        svg_path = tmp_path / "lineage.svg"

        render_lineage_tree(
            lineage,
            console=console,
            export_svg=svg_path,
            title="Lineage Showcase",
        )

        text = buf.getvalue()
        assert "ANALYTICS_DB.MARTS.DIM_CUSTOMERS" in text
        assert "[UNMASKED]" in text
        assert "[MASKED]" in text
        assert "[ANONYMIZED]" in text
        assert "[AGGREGATED]" in text
        assert "[NON-PII]" in text
        assert "(wildcard unverified)" in text
        assert "(upstream masked)" in text
        assert "Lineage Warnings" in text

        svg = svg_path.read_text(encoding="utf-8")
        assert "<svg" in svg
        assert 'viewBox="0 0 1360 ' in svg
        assert "Lineage Showcase" in svg.replace("&#160;", " ")

        # Filtered to a single column
        filtered_buf = io.StringIO()
        render_lineage_tree(
            lineage,
            column_filter="email",
            console=Console(file=filtered_buf, width=110, force_terminal=False, color_system=None),
        )
        filtered_text = filtered_buf.getvalue()
        assert "EMAIL" in filtered_text
        assert "SSN_MASKED" not in filtered_text

        # Non-matching filter
        empty_buf = io.StringIO()
        render_lineage_tree(
            lineage,
            column_filter="nonexistent",
            console=Console(file=empty_buf, width=110, force_terminal=False, color_system=None),
        )
        assert "No columns found" in empty_buf.getvalue()

    def test_render_rules_table(self) -> None:
        registry = build_default_registry()
        buf = io.StringIO()
        console = Console(file=buf, width=120, force_terminal=False, color_system=None)

        render_rules_table(registry.list_metadata(), console=console)
        text = buf.getvalue()
        assert "dbt-agent-gate Rules" in text
        assert "MED-001" in text
        assert "with --manifest" in text
        assert "PII-001" in text
        assert "FINOPS-001" in text
        assert "EVAL-006" in text


def test_apply_fail_on_overrides_without_counting_suppressions() -> None:
    original = _make_failing_report()
    warning = original.findings[2]
    suppressed = original.findings[0].model_copy(update={"suppressed": True})
    report = original.model_copy(
        update={"findings": (warning,), "suppressed_findings": (suppressed,)}
    )
    passing = apply_fail_on(report, Severity.ERROR)
    assert passing.summary.passed
    assert apply_fail_on(passing, Severity.ERROR) is passing
    failing = apply_fail_on(passing, Severity.WARNING)
    assert not failing.summary.passed
    assert failing.summary.fail_on == Severity.WARNING
    assert passing.summary.fail_on == Severity.ERROR
    assert apply_fail_on(failing, Severity.ERROR) == passing


def test_merge_reports_recounts_and_sorts_both_finding_lists() -> None:
    report = _make_failing_report()
    med, pii, warning, info, metric, *_ = report.findings
    static = report.model_copy(update={"findings": (warning, med, info, pii)})
    suppressed = metric.model_copy(update={"suppressed": True})
    evaluation = _make_passing_report().model_copy(
        update={
            "findings": (metric,),
            "suppressed_findings": (suppressed,),
            "parse_warnings": (*static.parse_warnings, "Suite notice"),
        }
    )
    merged = merge_gate_reports(static, evaluation, fail_on=Severity.WARNING)
    assert merged.findings == (pii, metric, med, warning, info)
    assert merged.suppressed_findings == (suppressed, *static.suppressed_findings)
    assert merged.parse_warnings == (*static.parse_warnings, "Suite notice")
    summary = merged.summary
    assert not summary.passed and summary.fail_on == Severity.WARNING
    assert (summary.error_count, summary.warning_count, summary.info_count) == (3, 1, 1)
    assert summary.suppressed_count == 2
    assert summary.by_pillar[Pillar.FINOPS] == {"error": 0, "warning": 1, "info": 1}
    for pillar in (Pillar.MEDALLION, Pillar.PII, Pillar.EVAL):
        assert summary.by_pillar[pillar] == {"error": 1, "warning": 0, "info": 0}
    assert (summary.models_scanned, summary.sources_scanned, summary.evals_executed) == (14, 4, 8)
    assert summary.duration_ms == pytest.approx(102.6)
    warnings_only = static.model_copy(update={"findings": (warning,)})
    assert merge_gate_reports(warnings_only, _make_passing_report()).summary.passed
    assert not merge_gate_reports(
        warnings_only, _make_passing_report(), fail_on=Severity.WARNING
    ).summary.passed


@pytest.mark.parametrize("path", ["", ".", "..", "../foo.sql", r"models\..\..\outside.sql"])
def test_location_requires_a_project_relative_file(path: str) -> None:
    with pytest.raises(ValueError, match="relative"):
        Location(file_path=path)


def test_json_serializes_nested_duckdb_metadata_deterministically() -> None:
    report = _make_failing_report()
    metadata = {
        "values": [
            memoryview(b"\xff"),
            bytearray(b"\x01"),
            Decimal("9.001"),
            UUID(int=1),
            datetime(2026, 1, 1, 2),
            time(9, 30),
            {"b", "a"},
        ],
    }
    finding = report.findings[4].model_copy(update={"metadata": metadata})
    rendered = render_json(report.model_copy(update={"findings": (finding,)}))
    assert json.loads(rendered)["findings"][0]["metadata"]["values"] == [
        "0xff",
        "0x01",
        "9.001",
        "00000000-0000-0000-0000-000000000001",
        "2026-01-01T02:00:00",
        "09:30:00",
        ["a", "b"],
    ]


def test_json_serializes_nonfinite_eval_data_as_null() -> None:
    report = _make_failing_report()
    finding = report.findings[4].model_copy(update={"metadata": {"actual": float("inf")}})
    rendered = render_json(report.model_copy(update={"findings": (finding,)}))
    assert json.loads(rendered)["findings"][0]["metadata"] == {"actual": None}


def test_reporters_treat_untrusted_markup_and_sql_as_data() -> None:
    report = _make_failing_report()
    markup = "[bold]literal[/bold] [/red]"
    unsafe = "`</details>\n[click](https://example.invalid) | x"
    finding = report.findings[1]
    hop = finding.lineage_trace[0].model_copy(update={"relation": unsafe})
    finding = finding.model_copy(
        update={
            "message": markup,
            "remediation": unsafe,
            "sql_snippet": "select '[bold]sql[/bold]'",
            "lineage_trace": (hop,),
            "location": Location(file_path="models/a #1.sql", start_line=8),
        }
    )
    report = report.model_copy(update={"findings": (finding,), "parse_warnings": (unsafe,)})
    buf = io.StringIO()
    render_terminal(report, console=Console(file=buf, width=110))
    assert markup in buf.getvalue()
    assert "'[bold]sql[/bold]'" in buf.getvalue()
    md = render_markdown(report)
    assert md.count("</details>") == 2
    assert "[click](" not in md
    assert "&lt;/details&gt;<br>" in md
    assert "| `models/a #1.sql:8` |" in md
    assert "(models/" not in md
    linked = render_markdown(report, blob_base_url="https://example.org/blob/abc/")
    assert "[`models/a #1.sql:8`](https://example.org/blob/abc/models/a%20%231.sql#L8)" in linked
    assert "\\| x" in md


def test_human_reporters_handle_project_level_eval_errors() -> None:
    report = _make_failing_report()
    finding = Finding(
        rule_id="EVAL-006",
        rule_name="Execution failure",
        pillar=Pillar.EVAL,
        severity=Severity.ERROR,
        message="Fixture unavailable",
        remediation="Check fixture path.",
    )
    report = report.model_copy(
        update={
            "findings": (finding, finding.model_copy(update={"model_id": "model.shop.orders"})),
            "summary": report.summary.model_copy(update={"by_pillar": {}}),
        }
    )
    md = render_markdown(report)
    assert "| Golden Evals | ❌ Fail | 2 | 0 | 0 |" in md
    assert "| — | Fixture unavailable" in md
    assert "| `model.shop.orders` | Fixture unavailable" in md
    buf = io.StringIO()
    render_terminal(report, console=Console(file=buf, width=110))
    assert "2 err" in buf.getvalue()
    assert "(project)" in buf.getvalue()


def test_markdown_limits_row_diffs_and_opens_blocking_warnings() -> None:
    report = _make_failing_report()
    warning = report.findings[2]
    snapshot = report.findings[6].model_copy(
        update={"metadata": {"missing_rows": [{"id": i} for i in range(12)], "extra_rows": [{}]}}
    )
    report = report.model_copy(update={"findings": (warning, snapshot)})
    md = render_markdown(apply_fail_on(report, Severity.WARNING))
    assert "<details open>\n<summary><strong>FinOps</strong>" in md
    assert "| 9 |\n\n_…and 2 more rows_" in md
    assert "| 10 |" not in md
    assert "Extra Rows" not in md


@pytest.mark.parametrize("prefix", ["/abs", "C:/root", r"C:folder", r"\\host\dir", "a/../b"])
def test_path_prefix_rejects_non_project_paths(prefix: str) -> None:
    with pytest.raises(ValueError, match="relative"):
        normalize_path_prefix(prefix)


def test_path_prefix_can_repeat_a_project_directory() -> None:
    assert prefix_relative_path("models/marts/fct.sql", "models") == "models/models/marts/fct.sql"
    assert prefix_relative_path("models", "./models/") == "models/models"


@pytest.mark.parametrize("suffix", ["?plain=1", "#frag"])
def test_markdown_rejects_blob_query_and_fragment(suffix: str) -> None:
    with pytest.raises(ValueError, match="query or fragment"):
        render_markdown(
            _make_passing_report(), blob_base_url="https://github.com/org/repo/blob/main" + suffix
        )


def test_reporters_prefix_repository_paths_once() -> None:
    report = _make_failing_report()
    prefix = r".\dbt\ledger project/"
    path = "dbt/ledger project/models/marts/fct_orders.sql"
    assert normalize_path_prefix("./") == ""
    assert prefix_relative_path("models/marts/fct_orders.sql", prefix) == path
    assert prefix_relative_path("models2/file.sql", "models") == "models/models2/file.sql"
    assert f"file={path},line=12" in render_github_annotations(report, path_prefix=prefix)
    result = build_sarif_log(report, path_prefix=prefix)["runs"][0]["results"][0]
    uri = result["locations"][0]["physicalLocation"]["artifactLocation"]["uri"]
    assert uri == path.replace(" ", "%20")
    assert f"| `{path}:12` |" in render_markdown(report, path_prefix=prefix)
    base = "https://example.org/blob/abc"
    md = render_markdown(report, path_prefix=prefix, blob_base_url=base, show_suppressed=True)
    assert f"[`{path}:12`]({base}/{uri}#L12)" in md
    assert f"({base}/dbt/ledger%20project/models/intermediate/int_calendar.sql#L9)" in md


def test_locationless_notifications_do_not_consume_sarif_result_limit() -> None:
    report = _make_failing_report()
    missing = report.findings[-1].model_copy(update={"message": ""})
    mixed = report.model_copy(update={"findings": (missing, report.findings[0])})
    run = build_sarif_log(mixed, max_results=1)["runs"][0]
    assert [result["ruleId"] for result in run["results"]] == ["MED-001"]
    notifications = run["invocations"][0]["toolExecutionNotifications"]
    assert missing.rule_name in notifications[0]["message"]["text"]
    assert not any("truncated" in n["message"]["text"] for n in notifications)


def test_markdown_pr_limit_preserves_whole_lines_and_closes_details() -> None:
    report = _make_failing_report()
    report = report.model_copy(update={"findings": (report.findings[0],) * 800})
    full = render_markdown(report)
    assert len(full) > DEFAULT_MAX_PR_CHARS == 64_000
    limited = render_markdown(report, max_chars=DEFAULT_MAX_PR_CHARS)
    assert limited == truncate_markdown(full)
    assert len(limited) <= 64_000
    assert limited.startswith("<!-- dbt-agent-gate-comment -->")
    assert limited.count("<details") == limited.count("</details>") == 1
    assert " |\n</details>\n> ⚠️ Report truncated" in limited
    nested = "<details>\n<details open>\n" + "x" * 65_000
    assert truncate_markdown(nested).startswith("<details>\n<details open>\n</details>\n</details>")
    assert truncate_markdown(full, len(full.encode("utf-8"))) == full
    for limit in (0, 1, 5, 6, 120, 150, 200):
        assert len(truncate_markdown(nested, limit).encode("utf-8")) <= limit


def test_unicode_markdown_truncates_even_when_character_count_fits() -> None:
    body = "<details>\n<details open>\n" + "📌 café\n" * 60
    assert len(body) < 512 < len(body.encode("utf-8"))
    limited = truncate_markdown(body, 512)
    assert len(limited) <= len(limited.encode("utf-8")) <= 512
    assert "📌 café\n</details>\n</details>\n> ⚠️ Report truncated" in limited

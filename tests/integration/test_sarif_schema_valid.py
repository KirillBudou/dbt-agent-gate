"""Integration tests validating SARIF output against OASIS SARIF 2.1.0 & GitHub Code Scanning."""

from __future__ import annotations

import json
import re
from typing import Any

import jsonschema  # type: ignore[import-untyped]
import pytest

from dbt_agent_gate.models.diagnostics import (
    Finding,
    GateReport,
    GateSummary,
    LineageHop,
    Location,
    Pillar,
    Severity,
)
from dbt_agent_gate.reporters.sarif import SARIF_SCHEMA_URI, build_sarif_log, render_sarif

pytestmark = pytest.mark.integration

# Vendored OASIS SARIF 2.1.0 JSON Schema (Draft 7) covering all structures emitted by
# dbt-agent-gate, with strict additionalProperties enforcement and GitHub Code Scanning
# security-severity constraints.
SARIF_2_1_0_SCHEMA: dict[str, Any] = {
    "$schema": "http://json-schema.org/draft-07/schema#",
    "title": "Static Analysis Results Format (SARIF) Version 2.1.0 JSON Schema",
    "type": "object",
    "additionalProperties": False,
    "required": ["version", "runs"],
    "properties": {
        "$schema": {"type": "string", "format": "uri"},
        "version": {"type": "string", "enum": ["2.1.0"]},
        "runs": {
            "type": "array",
            "minItems": 1,
            "items": {"$ref": "#/definitions/run"},
        },
        "properties": {"$ref": "#/definitions/propertyBag"},
    },
    "definitions": {
        "propertyBag": {
            "type": "object",
            "additionalProperties": True,
        },
        "rulePropertyBag": {
            "type": "object",
            "additionalProperties": True,
            "properties": {
                "tags": {
                    "type": "array",
                    "items": {"type": "string", "minLength": 1},
                },
                "precision": {
                    "type": "string",
                    "enum": ["very-high", "high", "medium", "low"],
                },
                "security-severity": {
                    "type": "string",
                    "pattern": r"^(10(\.0)?|[0-9](\.[0-9])?)$",
                },
            },
        },
        "multiformatMessageString": {
            "type": "object",
            "additionalProperties": False,
            "required": ["text"],
            "properties": {
                "text": {"type": "string", "minLength": 1},
                "markdown": {"type": "string", "minLength": 1},
                "properties": {"$ref": "#/definitions/propertyBag"},
            },
        },
        "message": {
            "type": "object",
            "additionalProperties": False,
            "anyOf": [{"required": ["text"]}, {"required": ["id"]}],
            "properties": {
                "text": {"type": "string", "minLength": 1},
                "markdown": {"type": "string"},
                "id": {"type": "string"},
                "arguments": {"type": "array", "items": {"type": "string"}},
                "properties": {"$ref": "#/definitions/propertyBag"},
            },
        },
        "reportingConfiguration": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "enabled": {"type": "boolean"},
                "level": {"type": "string", "enum": ["none", "note", "warning", "error"]},
                "rank": {"type": "number", "minimum": -1.0, "maximum": 100.0},
                "parameters": {"$ref": "#/definitions/propertyBag"},
                "properties": {"$ref": "#/definitions/propertyBag"},
            },
        },
        "reportingDescriptor": {
            "type": "object",
            "additionalProperties": False,
            "required": ["id"],
            "properties": {
                "id": {"type": "string", "minLength": 1},
                "name": {"type": "string", "minLength": 1},
                "shortDescription": {"$ref": "#/definitions/multiformatMessageString"},
                "fullDescription": {"$ref": "#/definitions/multiformatMessageString"},
                "help": {"$ref": "#/definitions/multiformatMessageString"},
                "helpUri": {"type": "string", "format": "uri"},
                "defaultConfiguration": {"$ref": "#/definitions/reportingConfiguration"},
                "properties": {"$ref": "#/definitions/rulePropertyBag"},
            },
        },
        "toolComponent": {
            "type": "object",
            "additionalProperties": False,
            "required": ["name"],
            "properties": {
                "name": {"type": "string", "minLength": 1},
                "version": {"type": "string"},
                "semanticVersion": {"type": "string"},
                "informationUri": {"type": "string", "format": "uri"},
                "organization": {"type": "string"},
                "rules": {
                    "type": "array",
                    "items": {"$ref": "#/definitions/reportingDescriptor"},
                },
                "notifications": {
                    "type": "array",
                    "items": {"$ref": "#/definitions/reportingDescriptor"},
                },
                "properties": {"$ref": "#/definitions/propertyBag"},
            },
        },
        "tool": {
            "type": "object",
            "additionalProperties": False,
            "required": ["driver"],
            "properties": {
                "driver": {"$ref": "#/definitions/toolComponent"},
                "extensions": {
                    "type": "array",
                    "items": {"$ref": "#/definitions/toolComponent"},
                },
                "properties": {"$ref": "#/definitions/propertyBag"},
            },
        },
        "artifactLocation": {
            "type": "object",
            "required": ["uri", "uriBaseId"],
            "additionalProperties": False,
            "properties": {
                "uri": {"type": "string", "minLength": 1},
                "uriBaseId": {"type": "string", "minLength": 1},
                "index": {"type": "integer", "minimum": -1},
                "description": {"$ref": "#/definitions/message"},
                "properties": {"$ref": "#/definitions/propertyBag"},
            },
        },
        "artifactContent": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "text": {"type": "string"},
                "binary": {"type": "string"},
                "rendered": {"$ref": "#/definitions/multiformatMessageString"},
                "properties": {"$ref": "#/definitions/propertyBag"},
            },
        },
        "region": {
            "type": "object",
            "required": ["startLine"],
            "additionalProperties": False,
            "properties": {
                "startLine": {"type": "integer", "minimum": 1},
                "startColumn": {"type": "integer", "minimum": 1},
                "endLine": {"type": "integer", "minimum": 1},
                "endColumn": {"type": "integer", "minimum": 1},
                "charOffset": {"type": "integer", "minimum": -1},
                "charLength": {"type": "integer", "minimum": 0},
                "byteOffset": {"type": "integer", "minimum": -1},
                "byteLength": {"type": "integer", "minimum": 0},
                "snippet": {"$ref": "#/definitions/artifactContent"},
                "message": {"$ref": "#/definitions/message"},
                "sourceLanguage": {"type": "string"},
                "properties": {"$ref": "#/definitions/propertyBag"},
            },
        },
        "physicalLocation": {
            "type": "object",
            "required": ["artifactLocation", "region"],
            "additionalProperties": False,
            "properties": {
                "artifactLocation": {"$ref": "#/definitions/artifactLocation"},
                "region": {"$ref": "#/definitions/region"},
                "contextRegion": {"$ref": "#/definitions/region"},
                "properties": {"$ref": "#/definitions/propertyBag"},
            },
        },
        "logicalLocation": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "name": {"type": "string", "minLength": 1},
                "index": {"type": "integer", "minimum": -1},
                "fullyQualifiedName": {"type": "string", "minLength": 1},
                "decoratedName": {"type": "string"},
                "parentIndex": {"type": "integer", "minimum": -1},
                "kind": {"type": "string", "minLength": 1},
                "properties": {"$ref": "#/definitions/propertyBag"},
            },
        },
        "location": {
            "type": "object",
            "required": ["physicalLocation"],
            "additionalProperties": False,
            "properties": {
                "id": {"type": "integer", "minimum": -1},
                "physicalLocation": {"$ref": "#/definitions/physicalLocation"},
                "logicalLocations": {
                    "type": "array",
                    "items": {"$ref": "#/definitions/logicalLocation"},
                },
                "message": {"$ref": "#/definitions/message"},
                "annotations": {
                    "type": "array",
                    "items": {"$ref": "#/definitions/region"},
                },
                "properties": {"$ref": "#/definitions/propertyBag"},
            },
        },
        "result": {
            "type": "object",
            "additionalProperties": False,
            "required": ["message", "locations"],
            "properties": {
                "ruleId": {"type": "string", "minLength": 1},
                "ruleIndex": {"type": "integer", "minimum": -1},
                "kind": {
                    "type": "string",
                    "enum": [
                        "notApplicable",
                        "pass",
                        "fail",
                        "review",
                        "open",
                        "informational",
                    ],
                },
                "level": {"type": "string", "enum": ["none", "note", "warning", "error"]},
                "message": {"$ref": "#/definitions/message"},
                "locations": {
                    "type": "array",
                    "minItems": 1,
                    "items": {"$ref": "#/definitions/location"},
                },
                "partialFingerprints": {
                    "type": "object",
                    "additionalProperties": {"type": "string", "minLength": 1},
                },
                "fingerprints": {
                    "type": "object",
                    "additionalProperties": {"type": "string", "minLength": 1},
                },
                "rank": {"type": "number", "minimum": -1.0, "maximum": 100.0},
                "properties": {"$ref": "#/definitions/propertyBag"},
            },
        },
        "notification": {
            "type": "object",
            "additionalProperties": False,
            "required": ["message"],
            "properties": {
                "locations": {
                    "type": "array",
                    "items": {"$ref": "#/definitions/location"},
                },
                "message": {"$ref": "#/definitions/message"},
                "level": {"type": "string", "enum": ["none", "note", "warning", "error"]},
                "descriptor": {
                    "type": "object",
                    "required": ["id"],
                    "additionalProperties": False,
                    "properties": {"id": {"type": "string", "minLength": 1}},
                },
                "threadId": {"type": "integer"},
                "timeUtc": {"type": "string"},
                "properties": {"$ref": "#/definitions/propertyBag"},
            },
        },
        "invocation": {
            "type": "object",
            "additionalProperties": False,
            "required": ["executionSuccessful", "toolExecutionNotifications"],
            "properties": {
                "commandLine": {"type": "string"},
                "arguments": {"type": "array", "items": {"type": "string"}},
                "executionSuccessful": {"type": "boolean"},
                "toolExecutionNotifications": {
                    "type": "array",
                    "items": {"$ref": "#/definitions/notification"},
                },
                "toolConfigurationNotifications": {
                    "type": "array",
                    "items": {"$ref": "#/definitions/notification"},
                },
                "exitCode": {"type": "integer"},
                "properties": {"$ref": "#/definitions/propertyBag"},
            },
        },
        "run": {
            "type": "object",
            "additionalProperties": False,
            "required": ["tool", "results", "invocations"],
            "properties": {
                "tool": {"$ref": "#/definitions/tool"},
                "results": {
                    "type": "array",
                    "items": {"$ref": "#/definitions/result"},
                },
                "invocations": {
                    "type": "array",
                    "minItems": 1,
                    "items": {"$ref": "#/definitions/invocation"},
                },
                "properties": {"$ref": "#/definitions/propertyBag"},
            },
        },
    },
}

_SECURITY_SEVERITY_RE = re.compile(r"^(10(\.0)?|[0-9](\.[0-9])?)$")


def _assert_sarif_valid(log: dict[str, Any]) -> None:
    jsonschema.Draft7Validator.check_schema(SARIF_2_1_0_SCHEMA)
    jsonschema.validate(instance=log, schema=SARIF_2_1_0_SCHEMA)

    assert log["$schema"] == SARIF_SCHEMA_URI
    assert log["version"] == "2.1.0"
    assert len(log["runs"]) == 1

    run = log["runs"][0]
    rules = run["tool"]["driver"]["rules"]
    rules_by_id = {rule["id"]: rule for rule in rules}
    assert len(rules_by_id) == len(rules), "Duplicate rule IDs in tool.driver.rules"

    for rule in rules:
        sev = rule["properties"]["security-severity"]
        assert _SECURITY_SEVERITY_RE.match(sev), f"Invalid security-severity: {sev}"
        assert 0.0 <= float(sev) <= 10.0

    results = run["results"]
    assert len(results) <= 5000

    for res in results:
        rule_id = res["ruleId"]
        rule_index = res["ruleIndex"]
        assert rule_id in rules_by_id
        assert rules[rule_index]["id"] == rule_id

        fp = res["partialFingerprints"]["primaryLocationLineHash"]
        assert isinstance(fp, str) and len(fp) > 0

        phys = res["locations"][0]["physicalLocation"]
        uri = phys["artifactLocation"]["uri"]
        assert uri and not uri.startswith("/")
        assert "\\" not in uri
        assert ".." not in uri.split("/")
        assert phys["artifactLocation"]["uriBaseId"] == "%SRCROOT%"
        assert phys["region"]["startLine"] >= 1

    for notification in run["invocations"][0]["toolExecutionNotifications"]:
        assert notification["message"]["text"]
        assert notification["level"] in {"note", "warning", "error"}
        if "descriptor" in notification:
            assert notification["descriptor"]["id"] in rules_by_id


def _make_summary(findings: tuple[Finding, ...], *, passed: bool) -> GateSummary:
    by_pillar = {pillar: {sev.value: 0 for sev in Severity} for pillar in Pillar}
    for f in findings:
        by_pillar[f.pillar][f.severity.value] += 1
    return GateSummary(
        passed=passed,
        fail_on=Severity.ERROR,
        models_scanned=5,
        sources_scanned=2,
        evals_executed=2,
        error_count=sum(1 for f in findings if f.severity == Severity.ERROR),
        warning_count=sum(1 for f in findings if f.severity == Severity.WARNING),
        info_count=sum(1 for f in findings if f.severity == Severity.INFO),
        suppressed_count=0,
        by_pillar=by_pillar,
        duration_ms=12.5,
    )


def test_sarif_schema_valid_for_passing_report() -> None:
    report = GateReport(
        tool_version="0.1.0",
        project_name="clean_project",
        summary=_make_summary((), passed=True),
        findings=(),
    )
    rendered = render_sarif(report)
    parsed = json.loads(rendered)
    _assert_sarif_valid(parsed)
    assert parsed["runs"][0]["results"] == []


def test_sarif_schema_valid_for_multi_pillar_failing_report() -> None:
    findings = (
        Finding(
            rule_id="MED-001",
            rule_name="No Direct Source Reference Outside Staging",
            pillar=Pillar.MEDALLION,
            severity=Severity.ERROR,
            message="Direct raw source referenced in marts model.",
            remediation="Use a stg_* model instead.",
            model_id="model.fintech.fct_orders",
            model_name="fct_orders",
            location=Location(
                file_path="models/marts/fct_orders.sql",
                start_line=4,
                start_column=1,
                end_line=6,
                end_column=35,
            ),
            sql_snippet="SELECT * FROM {{ source('raw', 'orders') }}",
        ),
        Finding(
            rule_id="PII-001",
            rule_name="Unmasked PII Propagated Downstream",
            pillar=Pillar.PII,
            severity=Severity.ERROR,
            message="Unmasked PII email propagated to mart.",
            remediation="Attach a Snowflake masking policy.",
            model_id="model.fintech.dim_customers",
            model_name="dim_customers",
            location=Location(file_path="models/marts/dim_customers.sql", start_line=9),
            lineage_trace=(
                LineageHop(
                    node_id="source.fintech.raw.customers",
                    relation="RAW.KYC.CUSTOMERS",
                    column="EMAIL",
                    classification="source_pii",
                ),
                LineageHop(
                    node_id="model.fintech.dim_customers",
                    relation="ANALYTICS.MARTS.DIM_CUSTOMERS",
                    column="EMAIL",
                    classification="passthrough",
                ),
            ),
        ),
        Finding(
            rule_id="FINOPS-003",
            rule_name="SELECT * in Downstream Model",
            pillar=Pillar.FINOPS,
            severity=Severity.WARNING,
            message="Avoid SELECT * in mart models.",
            remediation="Project only required columns.",
            model_id="model.fintech.fct_orders",
            model_name="fct_orders",
            location=Location(file_path="models/marts/fct_orders.sql", start_line=2),
            sql_snippet="SELECT * FROM stg_orders",
        ),
        Finding(
            rule_id="CUSTOM-999",
            rule_name="Organization Policy Notice",
            pillar=Pillar.MEDALLION,
            severity=Severity.INFO,
            message="Optional organizational advisory.",
            remediation="Document owner in meta.",
            model_id="model.fintech.fct_orders",
            model_name="fct_orders",
            location=Location(file_path="models/marts/fct_orders.sql", start_line=1),
        ),
    )
    report = GateReport(
        tool_version="0.1.0",
        project_name="eu_fintech_ledger",
        summary=_make_summary(findings, passed=False),
        findings=findings,
        parse_warnings=("Non-fatal forward compatibility warning.",),
    )

    parsed = json.loads(render_sarif(report, path_prefix="./dbt project/"))
    _assert_sarif_valid(parsed)
    results = parsed["runs"][0]["results"]
    assert len(results) == 4
    for result in results:
        uri = result["locations"][0]["physicalLocation"]["artifactLocation"]["uri"]
        assert uri.startswith("dbt%20project/models/marts/")


def test_sarif_schema_valid_for_eval_error_without_file_path() -> None:
    findings = (
        Finding(
            rule_id="EVAL-005",
            rule_name="Baseline vs Candidate Manifest Drift",
            pillar=Pillar.EVAL,
            severity=Severity.ERROR,
            message="baseline_diff: SUM(net_eur) drifted by 25%.",
            remediation="Inspect candidate model SQL changes.",
            model_id="model.fintech.fct_daily_net_revenue",
            model_name="fct_daily_net_revenue",
            location=None,
        ),
        Finding(
            rule_id="EVAL-006",
            rule_name="Snowflake-to-DuckDB Transpilation or Execution Error",
            pillar=Pillar.EVAL,
            severity=Severity.ERROR,
            message="suite_setup: Failed to load missing fixture file.",
            remediation="Verify fixture paths in eval suite YAML.",
            model_id=None,
            model_name=None,
            location=None,
        ),
    )
    report = GateReport(
        tool_version="0.1.0",
        project_name="eval_project",
        summary=_make_summary(findings, passed=False),
        findings=findings,
    )

    parsed = json.loads(render_sarif(report))
    _assert_sarif_valid(parsed)
    run = parsed["runs"][0]
    assert run["results"] == []
    notifications = run["invocations"][0]["toolExecutionNotifications"]
    for notification, finding in zip(notifications, findings, strict=True):
        assert notification["descriptor"] == {"id": finding.rule_id}
        assert notification["level"] == "error"
        text = notification["message"]["text"]
        assert text.startswith(f"{finding.rule_id}: {finding.message}")
        assert finding.remediation in text
        if finding.model_id:
            assert finding.model_id in text


def test_sarif_schema_valid_when_truncated_at_github_limit() -> None:
    findings = tuple(
        Finding(
            rule_id="FINOPS-003",
            rule_name="SELECT * in Downstream Model",
            pillar=Pillar.FINOPS,
            severity=Severity.WARNING,
            message=f"SELECT * violation #{i}",
            remediation="List explicit columns.",
            model_id=f"model.proj.m_{i}",
            model_name=f"m_{i}",
            location=Location(file_path=f"models/marts/m_{i}.sql", start_line=1),
        )
        for i in range(5005)
    )
    report = GateReport(
        tool_version="0.1.0",
        project_name="large_project",
        summary=_make_summary(findings, passed=True),
        findings=findings,
    )

    log = build_sarif_log(report)
    _assert_sarif_valid(log)
    run = log["runs"][0]
    assert len(run["results"]) == 5000
    notifications = run["invocations"][0]["toolExecutionNotifications"]
    assert any(
        n["level"] == "warning"
        and "5005" in n["message"]["text"]
        and "5000" in n["message"]["text"]
        for n in notifications
    )

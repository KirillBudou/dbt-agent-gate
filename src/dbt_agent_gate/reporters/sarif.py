"""OASIS SARIF 2.1.0 reporter compatible with GitHub Code Scanning."""

from __future__ import annotations

import json
from typing import Any
from urllib.parse import quote

from dbt_agent_gate.models.diagnostics import (
    Finding,
    GateReport,
    Location,
    Pillar,
    Severity,
    compute_finding_fingerprint,
    prefix_relative_path,
)
from dbt_agent_gate.rules.base import RuleMetadata
from dbt_agent_gate.rules.registry import RuleRegistry, build_default_registry

SARIF_SCHEMA_URI = "https://json.schemastore.org/sarif-2.1.0.json"
SARIF_VERSION = "2.1.0"
TOOL_NAME = "dbt-agent-gate"
TOOL_INFORMATION_URI = "https://github.com/KirillBudou/dbt-agent-gate"

_SEVERITY_TO_SARIF_LEVEL: dict[Severity, str] = {
    Severity.ERROR: "error",
    Severity.WARNING: "warning",
    Severity.INFO: "note",
}


def _sarif_level(severity: Severity) -> str:
    return _SEVERITY_TO_SARIF_LEVEL[severity]


def _security_severity(severity: Severity, pillar: Pillar) -> str:
    if severity == Severity.ERROR:
        if pillar in (Pillar.PII, Pillar.MEDALLION):
            return "8.5"
        return "7.0"
    if severity == Severity.WARNING:
        return "4.5"
    return "2.0"


def _build_rule_descriptor(
    *,
    rule_id: str,
    name: str,
    pillar: Pillar,
    severity: Severity,
    description: str,
    remediation: str,
) -> dict[str, Any]:
    short_text = name or rule_id
    full_text = description or short_text
    help_text = f"{full_text} Remediation: {remediation}" if remediation else full_text
    help_md = f"**{rule_id} — {short_text}**\n\n{full_text}"
    if remediation:
        help_md += f"\n\n**Remediation:** {remediation}"

    return {
        "id": rule_id,
        "name": short_text,
        "shortDescription": {"text": short_text},
        "fullDescription": {"text": full_text},
        "help": {
            "text": help_text,
            "markdown": help_md,
        },
        "defaultConfiguration": {
            "level": _sarif_level(severity),
        },
        "properties": {
            "tags": [pillar.value, "dbt", "snowflake"],
            "precision": "very-high",
            "security-severity": _security_severity(severity, pillar),
        },
    }


def _collect_rules(report: GateReport, registry: RuleRegistry) -> list[dict[str, Any]]:
    by_id: dict[str, dict[str, Any]] = {}
    for meta in registry.list_metadata():
        by_id[meta.rule_id] = _rule_from_metadata(meta)

    # One descriptor per rule. Reflect the highest effective severity after overrides
    # and model-specific escalations (e.g. large incremental merges).
    effective: dict[str, Severity] = {}
    for finding in report.findings:
        previous = effective.get(finding.rule_id)
        if previous is not None and previous.rank <= finding.severity.rank:
            continue
        effective[finding.rule_id] = finding.severity
        if finding.rule_id in by_id:
            descriptor = by_id[finding.rule_id]
            descriptor["properties"]["security-severity"] = _security_severity(
                finding.severity, finding.pillar
            )
        else:
            by_id[finding.rule_id] = _build_rule_descriptor(
                rule_id=finding.rule_id,
                name=finding.rule_name,
                pillar=finding.pillar,
                severity=finding.severity,
                description=finding.rule_name,
                remediation=finding.remediation,
            )

    return [by_id[rule_id] for rule_id in sorted(by_id)]


def _rule_from_metadata(meta: RuleMetadata) -> dict[str, Any]:
    return _build_rule_descriptor(
        rule_id=meta.rule_id,
        name=meta.name,
        pillar=meta.pillar,
        severity=meta.default_severity,
        description=meta.description,
        remediation=meta.remediation_template,
    )


def _finding_fingerprint(finding: Finding) -> str:
    if finding.fingerprint:
        return finding.fingerprint
    location = finding.location
    return compute_finding_fingerprint(
        finding.rule_id,
        finding.model_id,
        location.file_path if location else None,
        location.start_line if location else None,
        finding.message,
    )


def _build_result(
    finding: Finding, location: Location, rule_index: int, path_prefix: str
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "ruleId": finding.rule_id,
        "ruleIndex": rule_index,
        "level": _sarif_level(finding.severity),
        "message": {"text": finding.message or finding.rule_name},
    }

    location_entry: dict[str, Any] = {}
    uri = quote(prefix_relative_path(location.file_path, path_prefix))
    region: dict[str, Any] = {"startLine": location.start_line}
    if location.start_column is not None:
        region["startColumn"] = location.start_column
    if location.end_line is not None:
        region["endLine"] = location.end_line
    if location.end_column is not None:
        region["endColumn"] = location.end_column
    if finding.sql_snippet:
        region["snippet"] = {"text": finding.sql_snippet}
    location_entry["physicalLocation"] = {
        "artifactLocation": {
            "uri": uri,
            "uriBaseId": "%SRCROOT%",
        },
        "region": region,
    }
    if finding.model_id:
        location_entry["logicalLocations"] = [
            {
                "name": finding.model_name or finding.model_id,
                "fullyQualifiedName": finding.model_id,
                "kind": "model",
            }
        ]

    result["locations"] = [location_entry]

    result["partialFingerprints"] = {
        "primaryLocationLineHash": _finding_fingerprint(finding),
    }

    props: dict[str, Any] = {
        "pillar": finding.pillar.value,
        "remediation": finding.remediation,
    }
    if finding.model_id is not None:
        props["model_id"] = finding.model_id
    if finding.lineage_trace:
        props["lineage_trace"] = [hop.model_dump(mode="json") for hop in finding.lineage_trace]
    result["properties"] = props

    return result


def build_sarif_log(
    report: GateReport,
    *,
    registry: RuleRegistry | None = None,
    max_results: int = 5000,
    path_prefix: str = "",
) -> dict[str, Any]:
    """Build an OASIS SARIF 2.1.0 log dictionary from a GateReport."""
    effective_registry = registry if registry is not None else build_default_registry()
    rules = _collect_rules(report, effective_registry)
    rule_index_map = {rule["id"]: idx for idx, rule in enumerate(rules)}

    limit = max(0, max_results)
    results: list[dict[str, Any]] = []
    notifications: list[dict[str, Any]] = []
    located = 0
    for finding in report.findings:
        location = finding.location
        if location is None or not location.file_path:
            text = f"{finding.rule_id}: {finding.message or finding.rule_name}"
            if finding.model_id:
                text += f" (model: {finding.model_id})"
            if finding.remediation:
                text += f" Remediation: {finding.remediation}"
            notifications.append(
                {
                    "descriptor": {"id": finding.rule_id},
                    "level": _sarif_level(finding.severity),
                    "message": {"text": text},
                }
            )
            continue

        located += 1
        if located <= limit:
            results.append(
                _build_result(finding, location, rule_index_map[finding.rule_id], path_prefix)
            )

    if located > limit:
        notifications.append(
            {
                "level": "warning",
                "message": {
                    "text": (
                        f"SARIF results truncated from {located} to {limit} "
                        "to comply with result limits."
                    )
                },
            }
        )

    for warning in report.parse_warnings:
        notifications.append(
            {
                "level": "note",
                "message": {"text": warning},
            }
        )

    return {
        "$schema": SARIF_SCHEMA_URI,
        "version": SARIF_VERSION,
        "runs": [
            {
                "tool": {
                    "driver": {
                        "name": TOOL_NAME,
                        "version": report.tool_version,
                        "informationUri": TOOL_INFORMATION_URI,
                        "rules": rules,
                    }
                },
                "results": results,
                "invocations": [
                    {
                        "executionSuccessful": True,
                        "toolExecutionNotifications": notifications,
                    }
                ],
            }
        ],
    }


def render_sarif(
    report: GateReport,
    *,
    registry: RuleRegistry | None = None,
    max_results: int = 5000,
    path_prefix: str = "",
    indent: int = 2,
) -> str:
    """Serialize a GateReport to a formatted OASIS SARIF 2.1.0 JSON string."""
    log = build_sarif_log(
        report, registry=registry, max_results=max_results, path_prefix=path_prefix
    )
    return json.dumps(log, indent=indent, default=str) + "\n"

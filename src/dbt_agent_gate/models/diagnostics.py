"""Deterministic diagnostics and gate reports."""

import hashlib
import json
import math
from collections import Counter
from collections.abc import Iterable
from datetime import date, time
from decimal import Decimal
from enum import StrEnum
from pathlib import PureWindowsPath
from typing import Any, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_serializer,
    field_validator,
    model_validator,
)

from .artifacts import normalize_posix_path


class Severity(StrEnum):
    ERROR = "error"
    WARNING = "warning"
    INFO = "info"

    @property
    def rank(self) -> int:
        return (Severity.ERROR, Severity.WARNING, Severity.INFO).index(self)

    def meets_threshold(self, fail_on: "Severity") -> bool:
        return self.rank <= fail_on.rank


class Pillar(StrEnum):
    MEDALLION = "medallion"
    PII = "pii"
    FINOPS = "finops"
    EVAL = "eval"


def relative_path(path: str) -> str:
    normalized = normalize_posix_path(path)
    windows = PureWindowsPath(normalized)
    if windows.anchor or ".." in windows.parts:
        return (
            windows.name
            if not PureWindowsPath(windows.name).anchor and windows.name != ".."
            else ""
        )
    return normalized


def normalize_path_prefix(prefix: str) -> str:
    """Validate the repository-relative project directory before collapsing segments."""
    normalized = normalize_posix_path(prefix)
    if PureWindowsPath(normalized).anchor or ".." in PureWindowsPath(prefix).parts:
        raise ValueError("Path prefix must be relative and cannot contain '..' segments.")
    return normalized


def prefix_relative_path(file_path: str, path_prefix: str = "") -> str:
    prefix = normalize_path_prefix(path_prefix)
    return f"{prefix}/{file_path}" if prefix else file_path


class Location(BaseModel):
    model_config = ConfigDict(frozen=True)

    file_path: str
    start_line: int = Field(default=1, ge=1)
    start_column: int | None = Field(default=None, ge=1)
    end_line: int | None = Field(default=None, ge=1)
    end_column: int | None = Field(default=None, ge=1)

    @field_validator("file_path")
    @classmethod
    def relative_path(cls, path: str) -> str:
        normalized = normalize_posix_path(path)
        if (
            not normalized
            or PureWindowsPath(path).anchor
            or PureWindowsPath(normalized).anchor
            or ".." in PureWindowsPath(normalized).parts
        ):
            raise ValueError("file_path must be relative to the project root")
        return normalized

    @model_validator(mode="after")
    def ordered_lines(self) -> Self:
        if self.end_line is not None and self.end_line < self.start_line:
            raise ValueError("end_line must be at least start_line")
        return self


class LineageHop(BaseModel):
    model_config = ConfigDict(frozen=True)

    node_id: str
    relation: str
    column: str
    classification: Literal[
        "source_pii", "passthrough", "transformed_pii", "anonymized", "aggregated", "masked"
    ]
    expression: str | None = None


def json_safe(value: Any) -> Any:
    """Encode nested DuckDB values only at the JSON boundary, preserving exact comparisons."""
    if isinstance(value, (bytes, bytearray, memoryview)):
        return "0x" + bytes(value).hex()
    if isinstance(value, (date, time)):
        return value.isoformat()
    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {str(json_safe(k)): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return sorted((json_safe(item) for item in value), key=repr)
    if value is None or isinstance(value, (str, int, float)):
        return value
    return str(value)


class Finding(BaseModel):
    model_config = ConfigDict(frozen=True)

    rule_id: str
    rule_name: str
    pillar: Pillar
    severity: Severity
    message: str
    remediation: str
    model_id: str | None = None
    model_name: str | None = None
    location: Location | None = None
    sql_snippet: str | None = None
    lineage_trace: tuple[LineageHop, ...] = ()
    metadata: dict[str, Any] = Field(default_factory=dict)
    fingerprint: str = ""
    suppressed: bool = False
    suppression_reason: str | None = None

    _serialize_metadata = field_serializer("metadata", when_used="json")(json_safe)


class GateSummary(BaseModel):
    model_config = ConfigDict(frozen=True)

    passed: bool
    fail_on: Severity
    models_scanned: int
    sources_scanned: int
    evals_executed: int
    parse_error_count: int = 0
    error_count: int
    warning_count: int
    info_count: int
    suppressed_count: int
    by_pillar: dict[Pillar, dict[str, int]]
    duration_ms: float


class GateReport(BaseModel):
    model_config = ConfigDict(frozen=True)

    tool_version: str
    project_name: str
    summary: GateSummary
    findings: tuple[Finding, ...]
    suppressed_findings: tuple[Finding, ...] = ()
    parse_warnings: tuple[str, ...] = ()


def compute_finding_fingerprint(
    rule_id: str,
    model_id: str | None,
    file_path: str | None,
    start_line: int | None,
    discriminator: str = "",
) -> str:
    path = normalize_posix_path(file_path) if file_path else None
    payload = json.dumps(
        (rule_id, model_id, path, start_line, discriminator), separators=(",", ":")
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def sort_findings(findings: Iterable[Finding]) -> tuple[Finding, ...]:
    def key(finding: Finding) -> tuple[int, str, int, str, str, str]:
        location = finding.location
        return (
            finding.severity.rank,
            location.file_path if location else "",
            location.start_line if location else 0,
            finding.rule_id,
            finding.model_id or "",
            finding.message,
        )

    return tuple(sorted(findings, key=key))


def gate_passed(findings: Iterable[Finding], fail_on: Severity, parse_error_count: int) -> bool:
    return parse_error_count == 0 and not any(f.severity.meets_threshold(fail_on) for f in findings)


def apply_fail_on(report: GateReport, fail_on: Severity) -> GateReport:
    """Return a GateReport with summary pass/fail recomputed for fail_on."""
    passed = gate_passed(report.findings, fail_on, report.summary.parse_error_count)
    if report.summary.fail_on == fail_on and report.summary.passed == passed:
        return report
    return report.model_copy(
        update={"summary": report.summary.model_copy(update={"fail_on": fail_on, "passed": passed})}
    )


def merge_gate_reports(
    static_report: GateReport,
    eval_report: GateReport,
    *,
    fail_on: Severity | None = None,
) -> GateReport:
    """Combine a static GateReport and an eval GateReport deterministically."""
    findings = sort_findings((*static_report.findings, *eval_report.findings))
    suppressed = sort_findings(
        (*static_report.suppressed_findings, *eval_report.suppressed_findings)
    )
    parse_warnings = tuple(
        dict.fromkeys((*static_report.parse_warnings, *eval_report.parse_warnings))
    )
    effective_fail_on = fail_on or static_report.summary.fail_on
    counts = Counter(f.severity for f in findings)
    by_pillar = {pillar: {sev.value: 0 for sev in Severity} for pillar in Pillar}
    for finding in findings:
        by_pillar[finding.pillar][finding.severity.value] += 1
    parse_errors = static_report.summary.parse_error_count + eval_report.summary.parse_error_count
    summary = GateSummary(
        passed=gate_passed(findings, effective_fail_on, parse_errors),
        parse_error_count=parse_errors,
        fail_on=effective_fail_on,
        models_scanned=max(
            static_report.summary.models_scanned, eval_report.summary.models_scanned
        ),
        sources_scanned=max(
            static_report.summary.sources_scanned, eval_report.summary.sources_scanned
        ),
        evals_executed=static_report.summary.evals_executed + eval_report.summary.evals_executed,
        error_count=counts[Severity.ERROR],
        warning_count=counts[Severity.WARNING],
        info_count=counts[Severity.INFO],
        suppressed_count=len(suppressed),
        by_pillar=by_pillar,
        duration_ms=static_report.summary.duration_ms + eval_report.summary.duration_ms,
    )
    return GateReport(
        tool_version=static_report.tool_version,
        project_name=static_report.project_name,
        summary=summary,
        findings=findings,
        suppressed_findings=suppressed,
        parse_warnings=parse_warnings,
    )

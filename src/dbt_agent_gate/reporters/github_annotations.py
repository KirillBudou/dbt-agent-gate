"""Native GitHub Actions workflow command annotations reporter."""

from __future__ import annotations

from dbt_agent_gate.models.diagnostics import GateReport, Severity, prefix_relative_path

_SEVERITY_TO_COMMAND: dict[Severity, str] = {
    Severity.ERROR: "error",
    Severity.WARNING: "warning",
    Severity.INFO: "notice",
}


def _escape_data(value: str) -> str:
    """Escape message data per GitHub Actions workflow command specification."""
    return value.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")


def _escape_property(value: str) -> str:
    """Escape parameter values per GitHub Actions workflow command specification."""
    return (
        value.replace("%", "%25")
        .replace("\r", "%0D")
        .replace("\n", "%0A")
        .replace(":", "%3A")
        .replace(",", "%2C")
    )


def render_github_annotations(report: GateReport, *, path_prefix: str = "") -> str:
    """Render active findings as GitHub Actions workflow annotations."""
    if not report.findings and not report.summary.parse_error_count:
        return ""

    lines: list[str] = []
    if report.summary.parse_error_count:
        details = _escape_data("\n".join(report.parse_warnings))
        lines.append(
            f"::error title=SQL/Jinja parse errors::{report.summary.parse_error_count} "
            f"model(s) failed to parse. {details}"
        )
    for finding in report.findings:
        command = _SEVERITY_TO_COMMAND[finding.severity]
        props: list[str] = []

        location = finding.location
        if location is not None and location.file_path:
            path = prefix_relative_path(location.file_path, path_prefix)
            props.append(f"file={_escape_property(path)}")
            props.append(f"line={location.start_line}")
            if location.start_column is not None:
                props.append(f"col={location.start_column}")
            if location.end_line is not None:
                props.append(f"endLine={location.end_line}")
            if location.end_column is not None and location.start_column is not None:
                props.append(f"endColumn={location.end_column}")

        title = _escape_property(f"{finding.rule_id} {finding.rule_name}")
        props.append(f"title={title}")

        body = _escape_data(f"{finding.message} | Fix: {finding.remediation}")
        lines.append(f"::{command} {','.join(props)}::{body}")

    return "\n".join(lines) + "\n"

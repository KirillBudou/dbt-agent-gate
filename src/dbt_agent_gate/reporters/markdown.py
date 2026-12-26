"""GitHub PR comment and Step Summary Markdown reporter."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from html import escape
from typing import Any
from urllib.parse import quote, urlsplit

from dbt_agent_gate.evals.assertions import EvalRunResult
from dbt_agent_gate.models.diagnostics import (
    Finding,
    GateReport,
    Pillar,
    Severity,
    prefix_relative_path,
)
from dbt_agent_gate.rules.base import RuleMetadata

COMMENT_MARKER = "<!-- dbt-agent-gate-comment -->"

DEFAULT_MAX_PR_CHARS = 64_000
_TRUNCATION_NOTICE = (
    "\n> ⚠️ Report truncated to stay within GitHub PR comment size limits. "
    "Download the full Markdown or JSON artifact for all findings.\n"
)


def truncate_markdown(body: str, max_chars: int = DEFAULT_MAX_PR_CHARS) -> str:
    """Keep complete lines and reserve space for closing every open detail section."""
    if max_chars < 0:
        raise ValueError("max_chars must be non-negative")
    if len(body) <= max_chars and len(body.encode("utf-8")) <= max_chars:
        return body
    close = "\n</details>"
    notice = _TRUNCATION_NOTICE.encode("utf-8")
    budget = max_chars - len(notice)
    if budget <= 0:
        return notice[:max_chars].decode("utf-8", errors="ignore")

    # A UTF-8 byte budget also bounds the character count. Closers are ASCII.
    end = depth = used_bytes = 0
    for line in body[: budget + 1].split("\n")[:-1]:
        next_bytes = used_bytes + len(line.encode("utf-8")) + 1
        next_depth = max(0, depth + line.count("<details") - line.count("</details>"))
        if next_bytes - 1 + next_depth * len(close) > budget:
            break
        end += len(line) + 1
        used_bytes, depth = next_bytes, next_depth
    return body[:end].removesuffix("\n") + close * depth + _TRUNCATION_NOTICE


def validate_blob_base_url(value: str | None) -> str | None:
    if value is not None:
        url = urlsplit(value)
        if url.scheme not in {"http", "https"} or not url.hostname or url.query or url.fragment:
            raise ValueError("Expected an HTTP(S) URL without a query or fragment.")
    return value


_PILLAR_ORDER: tuple[tuple[Pillar, str], ...] = (
    (Pillar.MEDALLION, "Medallion"),
    (Pillar.PII, "PII / GDPR"),
    (Pillar.FINOPS, "FinOps"),
    (Pillar.EVAL, "Golden Evals"),
)

_SEVERITY_BADGE: dict[Severity, str] = {
    Severity.ERROR: "❌ Error",
    Severity.WARNING: "⚠️ Warning",
    Severity.INFO: "\u2139\ufe0f Info",
}


def _escape_cell(value: Any) -> str:
    """Escape Markdown table cell delimiters and line breaks."""
    if value is None:
        return "—"
    text = escape(str(value), quote=False).translate(
        str.maketrans({"\\": "&#92;", "|": "\\|", "`": "&#96;", "[": "&#91;", "]": "&#93;"})
    )
    return text.replace("\r\n", "<br>").replace("\r", "<br>").replace("\n", "<br>")


def _format_location(
    finding: Finding, *, path_prefix: str = "", blob_base_url: str | None = None
) -> str:
    location = finding.location
    if location is not None and location.file_path:
        path = prefix_relative_path(location.file_path, path_prefix)
        label = f"`{_escape_cell(path)}:{location.start_line}`"
        if blob_base_url is None:
            return label
        return f"[{label}]({blob_base_url.rstrip('/')}/{quote(path)}#L{location.start_line})"
    if finding.model_name:
        return f"`{_escape_cell(finding.model_name)}`"
    if finding.model_id:
        return f"`{_escape_cell(finding.model_id)}`"
    return "—"


def _pillar_counts(report: GateReport, pillar: Pillar) -> tuple[int, int, int]:
    counts = report.summary.by_pillar.get(pillar)
    if counts is not None:
        return (
            counts.get(Severity.ERROR.value, 0),
            counts.get(Severity.WARNING.value, 0),
            counts.get(Severity.INFO.value, 0),
        )
    errors = sum(1 for f in report.findings if f.pillar == pillar and f.severity == Severity.ERROR)
    warnings = sum(
        1 for f in report.findings if f.pillar == pillar and f.severity == Severity.WARNING
    )
    infos = sum(1 for f in report.findings if f.pillar == pillar and f.severity == Severity.INFO)
    return errors, warnings, infos


def _pillar_status(errors: int, warnings: int, infos: int, fail_on: Severity) -> str:
    if (
        errors > 0
        or (warnings > 0 and Severity.WARNING.meets_threshold(fail_on))
        or (infos > 0 and fail_on == Severity.INFO)
    ):
        return "❌ Fail"
    if warnings > 0:
        return "⚠️ Warn"
    return "✅ Pass"


def _format_number(value: Any) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.4g}"
    return str(value)


def _format_compact_value(value: Any) -> str:
    if isinstance(value, (dict, list)):
        return json.dumps(value, sort_keys=True, default=str)
    return _format_number(value)


def _render_lineage_detail(finding: Finding) -> list[str]:
    hops = " -> ".join(
        f"`{_escape_cell(hop.relation)}.{_escape_cell(hop.column)}` [{hop.classification}]"
        for hop in finding.lineage_trace
    )
    label = finding.model_name or finding.model_id or finding.rule_id
    return [
        "",
        f"**Lineage Trace (`{_escape_cell(finding.rule_id)}` · `{_escape_cell(label)}`):**",
        f"{hops}",
    ]


def _render_rows_table(
    title: str, rows: Sequence[Mapping[str, Any]], *, max_rows: int = 10
) -> list[str]:
    if not rows:
        return []
    columns: list[str] = list(dict.fromkeys(key for row in rows[:max_rows] for key in row))
    if not columns:
        return []
    lines = [
        "",
        f"**{title}:**",
        "",
        "| " + " | ".join(_escape_cell(col) for col in columns) + " |",
        "| " + " | ".join(":---" for _ in columns) + " |",
    ]
    for row in rows[:max_rows]:
        cells = [_escape_cell(_format_compact_value(row.get(col))) for col in columns]
        lines.append("| " + " | ".join(cells) + " |")
    if len(rows) > max_rows:
        lines.extend(["", f"_…and {len(rows) - max_rows} more rows_"])
    return lines


def _render_eval_detail(finding: Finding) -> list[str]:
    meta = finding.metadata
    if not meta:
        return []

    lines: list[str] = []
    assertion_id = str(meta.get("assertion_id") or finding.model_name or finding.rule_id)

    metric_deltas = meta.get("metric_deltas")
    if isinstance(metric_deltas, Mapping) and metric_deltas:
        lines.extend(
            [
                "",
                f"**Baseline Metric Diff (`{_escape_cell(assertion_id)}`):**",
                "",
                "| Metric | Baseline | Candidate | Abs Delta | Rel Delta (%) | Status |",
                "| :--- | ---: | ---: | ---: | ---: | :---: |",
            ]
        )
        for metric_name, entry in sorted(metric_deltas.items()):
            if not isinstance(entry, Mapping):
                continue
            status = "✅ Pass" if entry.get("passed") else "❌ Drift"
            lines.append(
                "| "
                + " | ".join(
                    [
                        f"`{_escape_cell(metric_name)}`",
                        _escape_cell(_format_number(entry.get("baseline"))),
                        _escape_cell(_format_number(entry.get("candidate"))),
                        _escape_cell(_format_number(entry.get("abs_delta"))),
                        _escape_cell(_format_number(entry.get("rel_delta_pct"))),
                        status,
                    ]
                )
                + " |"
            )

    elif "abs_delta" in meta or (
        "expected" in meta
        and "actual" in meta
        and "duplicate_keys" not in meta
        and "missing_rows" not in meta
    ):
        lines.extend(
            [
                "",
                f"**Metric Diff (`{_escape_cell(assertion_id)}`):**",
                "",
                "| Assertion | Expected | Actual | Abs Delta | Rel Delta (%) |",
                "| :--- | ---: | ---: | ---: | ---: |",
                "| "
                + " | ".join(
                    [
                        f"`{_escape_cell(assertion_id)}`",
                        _escape_cell(_format_compact_value(meta.get("expected"))),
                        _escape_cell(_format_compact_value(meta.get("actual"))),
                        _escape_cell(_format_number(meta.get("abs_delta"))),
                        _escape_cell(_format_number(meta.get("rel_delta_pct"))),
                    ]
                )
                + " |",
            ]
        )

    duplicate_keys = meta.get("duplicate_keys")
    if (
        isinstance(duplicate_keys, Sequence)
        and not isinstance(duplicate_keys, (str, bytes))
        and duplicate_keys
    ):
        lines.extend(
            [
                "",
                f"**Duplicate Grain Keys (`{_escape_cell(assertion_id)}`):**",
                "",
                "| Grain Key | Count |",
                "| :--- | ---: |",
            ]
        )
        for item in duplicate_keys[:10]:
            if isinstance(item, Mapping):
                key_str = _format_compact_value(item.get("key"))
                count_str = _format_number(item.get("count"))
                lines.append(f"| `{_escape_cell(key_str)}` | {_escape_cell(count_str)} |")

    missing_cols = meta.get("missing_columns") or meta.get("removed_columns")
    extra_cols = meta.get("extra_columns") or meta.get("added_columns")
    if missing_cols or extra_cols:
        missing_str = _escape_cell(missing_cols or [])
        extra_str = _escape_cell(extra_cols or [])
        lines.extend(
            [
                "",
                f"**Schema Diff (`{_escape_cell(assertion_id)}`):** "
                f"missing=`{missing_str}`, extra=`{extra_str}`",
            ]
        )

    missing_rows = meta.get("missing_rows")
    if (
        isinstance(missing_rows, Sequence)
        and not isinstance(missing_rows, (str, bytes))
        and missing_rows
    ):
        count = meta.get("missing_count", len(missing_rows))
        lines.extend(
            _render_rows_table(
                f"Missing Rows ({_escape_cell(count)}) — `{_escape_cell(assertion_id)}`",
                missing_rows,
            )
        )

    extra_rows = meta.get("extra_rows")
    if isinstance(extra_rows, Sequence) and not isinstance(extra_rows, (str, bytes)) and extra_rows:
        count = meta.get("extra_count", len(extra_rows))
        lines.extend(
            _render_rows_table(
                f"Extra Rows ({_escape_cell(count)}) — `{_escape_cell(assertion_id)}`", extra_rows
            )
        )

    return lines


def _render_eval_suite_section(eval_result: EvalRunResult) -> list[str]:
    open_attr = " open" if eval_result.evals_failed > 0 else ""
    lines = [
        f"<details{open_attr}>",
        (
            f"<summary><strong>Eval Suite: {_escape_cell(eval_result.suite_name)}</strong> "
            f"({eval_result.evals_passed}/{eval_result.evals_executed} passed)</summary>"
        ),
        "",
        "| Assertion | Type | Rule | Status | Expected | Actual |",
        "| :--- | :--- | :--- | :---: | ---: | ---: |",
    ]
    for case in eval_result.results:
        status = "✅ Pass" if case.passed else "❌ Fail"
        lines.append(
            "| "
            + " | ".join(
                [
                    f"`{_escape_cell(case.assertion_id)}`",
                    f"`{_escape_cell(case.assertion_type)}`",
                    f"`{_escape_cell(case.rule_id)}`",
                    status,
                    _escape_cell(_format_compact_value(case.expected)),
                    _escape_cell(_format_compact_value(case.actual)),
                ]
            )
            + " |"
        )
    lines.extend(["", "</details>"])
    return lines


def render_markdown(
    report: GateReport,
    *,
    eval_result: EvalRunResult | None = None,
    show_suppressed: bool = False,
    path_prefix: str = "",
    blob_base_url: str | None = None,
    max_chars: int | None = None,
) -> str:
    """Render a GateReport as GitHub-Flavored Markdown for PR comments or Step Summaries."""
    validate_blob_base_url(blob_base_url)
    summary = report.summary
    verdict = (
        "## ✅ dbt-agent-gate: Gate Passed"
        if summary.passed
        else "## ❌ dbt-agent-gate: Gate Failed"
    )

    project_meta = (
        f"**Project:** `{_escape_cell(report.project_name)}` · "
        f"**Version:** `{_escape_cell(report.tool_version)}`"
    )
    summary_header = (
        "| Errors | Warnings | Info | Suppressed | Models Scanned | "
        "Evals Executed | Duration (ms) | Fail On |"
    )
    lines: list[str] = [
        COMMENT_MARKER,
        verdict,
        "",
        project_meta,
        "",
        summary_header,
        "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        (
            f"| {summary.error_count} | {summary.warning_count} | {summary.info_count} "
            f"| {summary.suppressed_count} | {summary.models_scanned} | {summary.evals_executed} "
            f"| {summary.duration_ms:.1f} | `{summary.fail_on.value}` |"
        ),
        "",
        "### Pillar Breakdown",
        "",
        "| Pillar | Status | Errors | Warnings | Info |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]

    for pillar, label in _PILLAR_ORDER:
        errors, warnings, infos = _pillar_counts(report, pillar)
        status = _pillar_status(errors, warnings, infos, summary.fail_on)
        lines.append(f"| {label} | {status} | {errors} | {warnings} | {infos} |")

    if summary.parse_error_count:
        lines.extend(
            [
                "",
                f"**SQL/Jinja parse errors: {summary.parse_error_count}.** "
                "Fix the syntax errors below and rerun the gate.",
            ]
        )
    elif not report.findings:
        lines.extend(["", "No active policy violations detected."])
    if report.findings:
        for pillar, label in _PILLAR_ORDER:
            pillar_findings = [f for f in report.findings if f.pillar == pillar]
            if not pillar_findings:
                continue
            failed = any(f.severity.meets_threshold(summary.fail_on) for f in pillar_findings)
            open_attr = " open" if failed else ""
            noun = "finding" if len(pillar_findings) == 1 else "findings"
            lines.extend(
                [
                    "",
                    f"<details{open_attr}>",
                    f"<summary><strong>{label}</strong> ({len(pillar_findings)} {noun})</summary>",
                    "",
                    "| Severity | Rule | Location | Message | Remediation |",
                    "| :--- | :--- | :--- | :--- | :--- |",
                ]
            )
            for finding in pillar_findings:
                lines.append(
                    "| "
                    + " | ".join(
                        [
                            _SEVERITY_BADGE[finding.severity],
                            f"`{_escape_cell(finding.rule_id)}`",
                            _format_location(
                                finding, path_prefix=path_prefix, blob_base_url=blob_base_url
                            ),
                            _escape_cell(finding.message),
                            _escape_cell(finding.remediation),
                        ]
                    )
                    + " |"
                )

            for finding in pillar_findings:
                if finding.lineage_trace:
                    lines.extend(_render_lineage_detail(finding))
                if finding.pillar == Pillar.EVAL:
                    lines.extend(_render_eval_detail(finding))

            lines.extend(["", "</details>"])

    if eval_result is not None and eval_result.results:
        lines.append("")
        lines.extend(_render_eval_suite_section(eval_result))

    if show_suppressed and report.suppressed_findings:
        lines.extend(
            [
                "",
                "<details>",
                (
                    f"<summary><strong>Suppressed Findings</strong> "
                    f"({len(report.suppressed_findings)})</summary>"
                ),
                "",
                "| Rule | Location | Message | Reason |",
                "| :--- | :--- | :--- | :--- |",
            ]
        )
        for finding in report.suppressed_findings:
            lines.append(
                "| "
                + " | ".join(
                    [
                        f"`{_escape_cell(finding.rule_id)}`",
                        _format_location(
                            finding, path_prefix=path_prefix, blob_base_url=blob_base_url
                        ),
                        _escape_cell(finding.message),
                        _escape_cell(finding.suppression_reason or "Inline suppression"),
                    ]
                )
                + " |"
            )
        lines.extend(["", "</details>"])

    if report.parse_warnings:
        warn_summary = (
            f"<summary><strong>Notices & Parse Warnings</strong> "
            f"({len(report.parse_warnings)})</summary>"
        )
        lines.extend(
            [
                "",
                "<details open>" if summary.parse_error_count else "<details>",
                warn_summary,
                "",
            ]
        )
        for warning in report.parse_warnings:
            lines.append(f"- {_escape_cell(warning)}")
        lines.extend(["", "</details>"])

    body = "\n".join(lines) + "\n"
    return body if max_chars is None else truncate_markdown(body, max_chars)


def render_rules_markdown(rules: Sequence[RuleMetadata]) -> str:
    """Render rule catalog metadata as a clean Markdown table."""
    ordered = sorted(rules, key=lambda rule: rule.rule_id)
    lines = [
        "# dbt-agent-gate Rules",
        "",
        "| Rule ID | Name | Pillar | Severity | `check-sql` | Description | Remediation |",
        "| :--- | :--- | :--- | :---: | :---: | :--- | :--- |",
    ]
    for rule in ordered:
        if rule.supports_check_sql:
            check_sql = "Yes"
        elif rule.supports_check_sql_with_manifest:
            check_sql = "With `--manifest`"
        else:
            check_sql = "No"
        lines.append(
            "| "
            + " | ".join(
                [
                    f"`{_escape_cell(rule.rule_id)}`",
                    _escape_cell(rule.name),
                    f"`{_escape_cell(rule.pillar.value)}`",
                    f"`{_escape_cell(rule.default_severity.value)}`",
                    check_sql,
                    _escape_cell(rule.description),
                    _escape_cell(rule.remediation_template),
                ]
            )
            + " |"
        )
    return "\n".join(lines) + "\n"

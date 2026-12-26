"""Rich terminal reporter with SVG export, lineage trees, and rules catalog table."""

from __future__ import annotations

import io
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from rich import box
from rich.console import Console, RenderableType
from rich.markup import escape
from rich.padding import Padding
from rich.panel import Panel
from rich.syntax import Syntax
from rich.table import Table
from rich.text import Text
from rich.tree import Tree

from dbt_agent_gate.evals.assertions import EvalRunResult
from dbt_agent_gate.models.diagnostics import Finding, GateReport, LineageHop, Pillar, Severity
from dbt_agent_gate.rules.base import RuleMetadata
from dbt_agent_gate.sql.lineage import ColumnPiiStatus, ModelLineage

from .json_reporter import filter_lineage_columns

_PILLAR_ORDER: tuple[tuple[Pillar, str], ...] = (
    (Pillar.MEDALLION, "Medallion"),
    (Pillar.PII, "PII / GDPR"),
    (Pillar.FINOPS, "FinOps"),
    (Pillar.EVAL, "Golden Evals"),
)

_SEVERITY_TAG: dict[Severity, str] = {
    Severity.ERROR: "[bold white on red] ERROR [/bold white on red]",
    Severity.WARNING: "[bold black on yellow] WARN  [/bold black on yellow]",
    Severity.INFO: "[bold white on blue] INFO  [/bold white on blue]",
}

_SEVERITY_STYLE: dict[Severity, str] = {
    Severity.ERROR: "bold red",
    Severity.WARNING: "bold yellow",
    Severity.INFO: "bold blue",
}

_CLASSIFICATION_STYLE: dict[str, str] = {
    "source_pii": "bold magenta",
    "passthrough": "yellow",
    "transformed_pii": "bold red",
    "masked": "bold green",
    "anonymized": "bold cyan",
    "aggregated": "cyan",
}


_OFFLINE_SVG_FORMAT = """\
<svg class="rich-terminal" viewBox="0 0 {width} {height}" xmlns="http://www.w3.org/2000/svg">
    <!-- Generated with Rich -->
    <style>

    @font-face {{
        font-family: "Fira Code";
        src: local("FiraCode-Regular");
        font-style: normal;
        font-weight: 400;
    }}
    @font-face {{
        font-family: "Fira Code";
        src: local("FiraCode-Bold");
        font-style: bold;
        font-weight: 700;
    }}

    .{unique_id}-matrix {{
        font-family: "Fira Code", ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
        font-size: {char_height}px;
        line-height: {line_height}px;
        font-variant-east-asian: full-width;
    }}

    .{unique_id}-title {{
        font-size: 18px;
        font-weight: bold;
        font-family: arial, sans-serif;
    }}

    {styles}
    </style>

    <defs>
    <clipPath id="{unique_id}-clip-terminal">
      <rect x="0" y="0" width="{terminal_width}" height="{terminal_height}" />
    </clipPath>
    {lines}
    </defs>

    {chrome}
    <g
        transform="translate({terminal_x}, {terminal_y})"
        clip-path="url(#{unique_id}-clip-terminal)"
    >
    {backgrounds}
    <g class="{unique_id}-matrix">
    {matrix}
    </g>
    </g>
</svg>
"""


def _render_renderables_svg(
    renderables: Sequence[RenderableType],
    *,
    title: str,
) -> str:
    recording = Console(
        record=True,
        width=110,
        height=40,
        force_terminal=True,
        color_system="truecolor",
        file=io.StringIO(),
    )
    for item in renderables:
        recording.print(item)
    return recording.export_svg(title=title, code_format=_OFFLINE_SVG_FORMAT)


def _export_renderables_svg(
    renderables: Sequence[RenderableType],
    export_svg: Path,
    *,
    title: str,
) -> None:
    svg = _render_renderables_svg(renderables, title=title)
    export_svg.parent.mkdir(parents=True, exist_ok=True)
    export_svg.write_text(svg, encoding="utf-8")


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


def _format_num(value: Any) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.4g}"
    if isinstance(value, (dict, list)):
        return json.dumps(value, sort_keys=True, default=str)
    return str(value)


def _build_summary_panel(
    report: GateReport,
    *,
    dbt_version: str | None,
    has_catalog: bool | None,
) -> Panel:
    summary = report.summary
    verdict_badge = (
        "[bold white on green] PASS [/bold white on green]"
        if summary.passed
        else "[bold white on red] FAIL [/bold white on red]"
    )
    grid = Table.grid(padding=(0, 2))
    grid.add_column(style="bold dim", no_wrap=True)
    grid.add_column()
    grid.add_column(style="bold dim", no_wrap=True)
    grid.add_column()

    grid.add_row(
        "Project:",
        escape(report.project_name),
        "Verdict:",
        f"{verdict_badge}  [dim](fail-on: {escape(summary.fail_on.value)})[/dim]",
    )
    grid.add_row(
        "Scanned:",
        f"{summary.models_scanned} models · {summary.sources_scanned} sources · "
        f"{summary.evals_executed} evals",
        "Duration:",
        f"{summary.duration_ms:.1f} ms",
    )

    counts_parts = [
        f"[bold red]{summary.error_count} errors[/bold red]"
        if summary.error_count
        else "[dim]0 errors[/dim]",
        f"[bold yellow]{summary.warning_count} warnings[/bold yellow]"
        if summary.warning_count
        else "[dim]0 warnings[/dim]",
        f"[bold blue]{summary.info_count} info[/bold blue]"
        if summary.info_count
        else "[dim]0 info[/dim]",
    ]
    if summary.suppressed_count:
        counts_parts.append(f"[dim]{summary.suppressed_count} suppressed[/dim]")

    extra_label = ""
    extra_value = ""
    if dbt_version is not None or has_catalog is not None:
        extra_parts: list[str] = []
        if dbt_version is not None:
            extra_parts.append(f"dbt {escape(dbt_version)}")
        if has_catalog is not None:
            cat_badge = (
                "[green]catalog: loaded[/green]"
                if has_catalog
                else "[yellow]catalog: none[/yellow]"
            )
            extra_parts.append(cat_badge)
        extra_label = "Context:"
        extra_value = " · ".join(extra_parts)

    grid.add_row("Findings:", " · ".join(counts_parts), extra_label, extra_value)

    border = "green" if summary.passed else "red"
    return Panel(
        grid,
        title=f"[bold]dbt-agent-gate[/bold] [dim]v{escape(report.tool_version)}[/dim]",
        border_style=border,
        box=box.ROUNDED,
    )


def _build_pillar_scorecard(report: GateReport) -> Table:
    table = Table(
        title="Pillar Scorecard",
        box=box.ROUNDED,
        expand=True,
        show_header=True,
        header_style="bold",
    )
    for _, label in _PILLAR_ORDER:
        table.add_column(label, justify="center", ratio=1)

    status_row: list[str] = []
    counts_row: list[str] = []
    for pillar, _ in _PILLAR_ORDER:
        errors, warnings, infos = _pillar_counts(report, pillar)
        failed = (
            errors > 0
            or (warnings > 0 and Severity.WARNING.meets_threshold(report.summary.fail_on))
            or (infos > 0 and report.summary.fail_on == Severity.INFO)
        )
        if failed:
            status_row.append("[bold red]✗ FAIL[/bold red]")
        elif warnings > 0:
            status_row.append("[bold yellow]▲ WARN[/bold yellow]")
        else:
            status_row.append("[bold green]✓ PASS[/bold green]")

        count_str = f"{errors} err · {warnings} warn"
        if infos:
            count_str += f" · {infos} info"
        counts_row.append(f"[dim]{count_str}[/dim]")

    table.add_row(*status_row)
    table.add_row(*counts_row)
    return table


def _format_hop_label(hop: LineageHop, *, mark_unmasked: bool = False) -> str:
    style = _CLASSIFICATION_STYLE.get(hop.classification, "white")
    tag = escape(f"[{hop.classification}]")
    label = f"[bold]{escape(hop.relation)}.{escape(hop.column)}[/bold] [{style}]{tag}[/{style}]"
    if mark_unmasked and hop.classification in ("source_pii", "passthrough", "transformed_pii"):
        label += f" [bold red]{escape('[UNMASKED]')}[/bold red]"
    if hop.expression:
        label += f" [dim]({escape(hop.expression)})[/dim]"
    return label


def _build_lineage_hop_tree(trace: Sequence[LineageHop]) -> Padding:
    tree = Tree("[dim]PII Lineage Trace[/dim]")
    branch = tree
    last_idx = len(trace) - 1
    for idx, hop in enumerate(trace):
        branch = branch.add(_format_hop_label(hop, mark_unmasked=idx == last_idx))
    return Padding(tree, (0, 0, 0, 4))


def _build_eval_metadata_renderables(finding: Finding) -> list[RenderableType]:
    meta = finding.metadata
    if not meta:
        return []

    items: list[RenderableType] = []

    metric_deltas = meta.get("metric_deltas")
    if isinstance(metric_deltas, Mapping) and metric_deltas:
        table = Table(box=box.SIMPLE_HEAVY, show_header=True, header_style="bold dim")
        table.add_column("Metric")
        table.add_column("Baseline", justify="right")
        table.add_column("Candidate", justify="right")
        table.add_column("Delta", justify="right")
        table.add_column("Delta %", justify="right")
        table.add_column("Status", justify="center")
        for metric_name, entry in sorted(metric_deltas.items()):
            if not isinstance(entry, Mapping):
                continue
            pct = (
                f"{entry['rel_delta_pct']:.2f}%"
                if isinstance(entry.get("rel_delta_pct"), (int, float))
                else "—"
            )
            status = "[green]PASS[/green]" if entry.get("passed") else "[red]DRIFT[/red]"
            table.add_row(
                escape(str(metric_name)),
                escape(_format_num(entry.get("baseline"))),
                escape(_format_num(entry.get("candidate"))),
                escape(_format_num(entry.get("abs_delta"))),
                escape(pct),
                status,
            )
        items.append(Padding(table, (0, 0, 0, 4)))

    elif "abs_delta" in meta or (
        "expected" in meta
        and "actual" in meta
        and "duplicate_keys" not in meta
        and "missing_rows" not in meta
    ):
        table = Table(box=box.SIMPLE_HEAVY, show_header=True, header_style="bold dim")
        table.add_column("Expected", justify="right")
        table.add_column("Actual", justify="right")
        table.add_column("Delta", justify="right")
        table.add_column("Delta %", justify="right")
        pct = (
            f"{meta['rel_delta_pct']:.2f}%"
            if isinstance(meta.get("rel_delta_pct"), (int, float))
            else "—"
        )
        table.add_row(
            escape(_format_num(meta.get("expected"))),
            escape(_format_num(meta.get("actual"))),
            escape(_format_num(meta.get("abs_delta"))),
            escape(pct),
        )
        items.append(Padding(table, (0, 0, 0, 4)))

    duplicate_keys = meta.get("duplicate_keys")
    if (
        isinstance(duplicate_keys, Sequence)
        and not isinstance(duplicate_keys, (str, bytes))
        and duplicate_keys
    ):
        table = Table(box=box.SIMPLE_HEAVY, show_header=True, header_style="bold dim")
        table.add_column("Duplicate Grain Key")
        table.add_column("Count", justify="right")
        for dup in duplicate_keys[:5]:
            if isinstance(dup, Mapping):
                table.add_row(
                    escape(_format_num(dup.get("key"))),
                    escape(_format_num(dup.get("count"))),
                )
        items.append(Padding(table, (0, 0, 0, 4)))

    missing_rows = meta.get("missing_rows")
    extra_rows = meta.get("extra_rows")
    missing_list: Sequence[Any] = (
        missing_rows
        if isinstance(missing_rows, Sequence) and not isinstance(missing_rows, (str, bytes))
        else ()
    )
    extra_list: Sequence[Any] = (
        extra_rows
        if isinstance(extra_rows, Sequence) and not isinstance(extra_rows, (str, bytes))
        else ()
    )
    if missing_list or extra_list:
        diff_table = Table(box=box.SIMPLE_HEAVY, show_header=True, header_style="bold dim")
        diff_table.add_column("Diff", style="bold")
        diff_table.add_column("Sample Row")
        for row in missing_list[:3]:
            diff_table.add_row("[red]- missing[/red]", escape(_format_num(row)))
        for row in extra_list[:3]:
            diff_table.add_row("[yellow]+ extra[/yellow]", escape(_format_num(row)))
        items.append(Padding(diff_table, (0, 0, 0, 4)))

    return items


def _finding_group_key(finding: Finding) -> str:
    if finding.location is not None and finding.location.file_path:
        return finding.location.file_path
    return finding.model_name or finding.model_id or "(project)"


def _finding_location_str(finding: Finding) -> str:
    if finding.location is not None and finding.location.file_path:
        loc = f"{finding.location.file_path}:{finding.location.start_line}"
        if finding.location.start_column is not None:
            loc += f":{finding.location.start_column}"
        return loc
    return finding.model_name or finding.model_id or ""


def _build_report_renderables(
    report: GateReport,
    *,
    show_suppressed: bool,
    dbt_version: str | None,
    has_catalog: bool | None,
    eval_result: EvalRunResult | None,
) -> list[RenderableType]:
    renderables: list[RenderableType] = [
        _build_summary_panel(report, dbt_version=dbt_version, has_catalog=has_catalog),
        _build_pillar_scorecard(report),
    ]

    if report.summary.parse_error_count:
        renderables.append(
            Text(
                f"SQL/Jinja parse errors: {report.summary.parse_error_count}. "
                "Fix the syntax errors below and rerun the gate.",
                style="bold red",
            )
        )
    elif not report.findings:
        renderables.append(
            Padding(
                Text("No active policy violations detected.", style="bold green"),
                (1, 0, 0, 1),
            )
        )
    if report.findings:
        grouped: dict[str, list[Finding]] = {}
        for finding in report.findings:
            grouped.setdefault(_finding_group_key(finding), []).append(finding)

        for group_key, findings in grouped.items():
            renderables.append(Padding(f"[bold cyan]{escape(group_key)}[/bold cyan]", (1, 0, 0, 0)))
            for finding in findings:
                sev_tag = _SEVERITY_TAG[finding.severity]
                loc_str = _finding_location_str(finding)
                loc_suffix = f" [dim]{escape(loc_str)}[/dim]" if loc_str else ""
                header = (
                    f"{sev_tag} [bold]{escape(finding.rule_id)}[/bold] "
                    f"{escape(finding.rule_name)}{loc_suffix}"
                )
                renderables.append(Padding(header, (1, 0, 0, 1)))
                renderables.append(Padding(Text(finding.message), (0, 0, 0, 4)))

                if finding.sql_snippet:
                    syntax = Syntax(
                        finding.sql_snippet,
                        "sql",
                        theme="ansi_dark",
                        background_color="default",
                        word_wrap=True,
                    )
                    renderables.append(Padding(syntax, (0, 0, 0, 4)))

                if finding.lineage_trace:
                    renderables.append(_build_lineage_hop_tree(finding.lineage_trace))

                if finding.pillar == Pillar.EVAL:
                    renderables.extend(_build_eval_metadata_renderables(finding))

                renderables.append(
                    Padding(
                        Panel(
                            Text.assemble(("Fix: ", "bold green"), finding.remediation),
                            border_style="green",
                            box=box.ROUNDED,
                        ),
                        (0, 0, 0, 4),
                    )
                )

    if eval_result is not None:
        suite_style = "green" if eval_result.evals_failed == 0 else "red"
        renderables.append(
            Padding(
                f"[{suite_style}]Eval Suite '{escape(eval_result.suite_name)}': "
                f"{eval_result.evals_passed}/{eval_result.evals_executed} passed "
                f"({eval_result.duration_ms:.1f} ms)[/{suite_style}]",
                (1, 0, 0, 0),
            )
        )

    if show_suppressed and report.suppressed_findings:
        sup_table = Table(
            title=f"Suppressed Findings ({len(report.suppressed_findings)})",
            box=box.SIMPLE,
            show_header=True,
            header_style="dim bold",
        )
        sup_table.add_column("Rule", style="dim")
        sup_table.add_column("Location", style="dim")
        sup_table.add_column("Reason", style="dim")
        for finding in report.suppressed_findings:
            sup_table.add_row(
                escape(finding.rule_id),
                escape(_finding_location_str(finding) or "—"),
                escape(finding.suppression_reason or "Inline suppression"),
            )
        renderables.append(Padding(sup_table, (1, 0, 0, 0)))

    if report.parse_warnings:
        warn_lines = "\n".join(f"• {escape(w)}" for w in report.parse_warnings)
        warn_title = f"[yellow]Notices & Parse Warnings ({len(report.parse_warnings)})[/yellow]"
        renderables.append(
            Padding(
                Panel(
                    warn_lines,
                    title=warn_title,
                    border_style="yellow",
                    box=box.ROUNDED,
                ),
                (1, 0, 0, 0),
            )
        )

    return renderables


def render_terminal_svg(
    report: GateReport,
    *,
    title: str = "dbt-agent-gate",
    show_suppressed: bool = False,
    dbt_version: str | None = None,
    has_catalog: bool | None = None,
    eval_result: EvalRunResult | None = None,
) -> str:
    """Render a GateReport directly to an offline Rich SVG document."""
    renderables = _build_report_renderables(
        report,
        show_suppressed=show_suppressed,
        dbt_version=dbt_version,
        has_catalog=has_catalog,
        eval_result=eval_result,
    )
    return _render_renderables_svg(renderables, title=title)


def render_terminal(
    report: GateReport,
    *,
    console: Console | None = None,
    export_svg: Path | None = None,
    title: str = "dbt-agent-gate",
    show_suppressed: bool = False,
    dbt_version: str | None = None,
    has_catalog: bool | None = None,
    eval_result: EvalRunResult | None = None,
) -> None:
    """Render a GateReport to a Rich terminal console and optionally export an SVG."""
    renderables = _build_report_renderables(
        report,
        show_suppressed=show_suppressed,
        dbt_version=dbt_version,
        has_catalog=has_catalog,
        eval_result=eval_result,
    )
    target_console = console if console is not None else Console()
    for item in renderables:
        target_console.print(item)

    if export_svg is not None:
        _export_renderables_svg(renderables, export_svg, title=title)


def _column_status_badge(col: ColumnPiiStatus) -> str:
    if col.classification == "masked" or (col.is_pii and col.is_masked):
        return f"[bold green]{escape('[MASKED]')}[/bold green]"
    if col.is_pii:
        return f"[bold red]{escape('[UNMASKED]')}[/bold red]"
    if col.classification == "anonymized":
        return f"[bold cyan]{escape('[ANONYMIZED]')}[/bold cyan]"
    if col.classification == "aggregated":
        return f"[cyan]{escape('[AGGREGATED]')}[/cyan]"
    return f"[dim]{escape('[NON-PII]')}[/dim]"


def _build_lineage_renderables(
    model_lineage: ModelLineage,
    *,
    column_filter: str | None,
) -> list[RenderableType]:
    filtered = filter_lineage_columns(model_lineage, column_filter)
    tree = Tree(
        f"[bold cyan]{escape(model_lineage.relation)}[/bold cyan] "
        f"[dim]({escape(model_lineage.model_id)})[/dim]"
    )

    if not filtered:
        suffix = f" matching '{escape(column_filter)}'" if column_filter else ""
        tree.add(f"[dim]No columns found{suffix}.[/dim]")
    else:
        for col in filtered:
            label = f"[bold]{escape(col.column)}[/bold] {_column_status_badge(col)}"
            if col.wildcard_unverified:
                label += " [bold yellow](wildcard unverified)[/bold yellow]"
            if col.upstream_was_masked and not col.is_masked:
                label += " [yellow](upstream masked)[/yellow]"
            if col.expression:
                label += f" [dim]= {escape(col.expression)}[/dim]"

            col_branch = tree.add(label)
            hop_parent = col_branch
            last_idx = len(col.lineage_trace) - 1
            for idx, hop in enumerate(col.lineage_trace):
                is_unmasked_end = idx == last_idx and col.is_pii and not col.is_masked
                hop_parent = hop_parent.add(_format_hop_label(hop, mark_unmasked=is_unmasked_end))

    renderables: list[RenderableType] = [tree]
    if model_lineage.warnings:
        warn_text = "\n".join(f"• {escape(w)}" for w in model_lineage.warnings)
        renderables.append(
            Padding(
                Panel(warn_text, title="[yellow]Lineage Warnings[/yellow]", border_style="yellow"),
                (1, 0, 0, 0),
            )
        )
    return renderables


def render_lineage_tree_svg(
    model_lineage: ModelLineage,
    *,
    column_filter: str | None = None,
    title: str = "dbt-agent-gate lineage",
) -> str:
    """Render column-level PII and masking lineage directly to an offline Rich SVG document."""
    renderables = _build_lineage_renderables(model_lineage, column_filter=column_filter)
    return _render_renderables_svg(renderables, title=title)


def render_lineage_tree(
    model_lineage: ModelLineage,
    *,
    column_filter: str | None = None,
    console: Console | None = None,
    export_svg: Path | None = None,
    title: str = "dbt-agent-gate lineage",
) -> None:
    """Render column-level PII and masking lineage as a Rich Tree."""
    renderables = _build_lineage_renderables(model_lineage, column_filter=column_filter)
    target_console = console if console is not None else Console()
    for item in renderables:
        target_console.print(item)

    if export_svg is not None:
        _export_renderables_svg(renderables, export_svg, title=title)


def render_rules_table(
    rules: Sequence[RuleMetadata],
    *,
    console: Console | None = None,
) -> None:
    """Render the rule catalog as a Rich Table."""
    ordered = sorted(rules, key=lambda rule: rule.rule_id)
    table = Table(
        title="dbt-agent-gate Rules",
        box=box.ROUNDED,
        show_header=True,
        header_style="bold",
    )
    table.add_column("Rule ID", style="bold cyan", no_wrap=True)
    table.add_column("Pillar", no_wrap=True)
    table.add_column("Severity", no_wrap=True)
    table.add_column("check-sql", justify="center", no_wrap=True)
    table.add_column("Name / Description")

    for rule in ordered:
        sev_style = _SEVERITY_STYLE[rule.default_severity]
        if rule.supports_check_sql:
            check_sql = "[green]yes[/green]"
        elif rule.supports_check_sql_with_manifest:
            check_sql = "[yellow]with --manifest[/yellow]"
        else:
            check_sql = "[dim]no[/dim]"
        name_desc = f"[bold]{escape(rule.name)}[/bold]\n[dim]{escape(rule.description)}[/dim]"
        table.add_row(
            escape(rule.rule_id),
            escape(rule.pillar.value),
            f"[{sev_style}]{escape(rule.default_severity.value)}[/{sev_style}]",
            check_sql,
            name_desc,
        )

    target_console = console if console is not None else Console()
    target_console.print(table)

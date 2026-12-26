"""Command-line interface for dbt-agent-gate."""

from __future__ import annotations

import importlib.util
import io
import json
import os
import sys
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from enum import StrEnum
from pathlib import Path
from typing import Annotated, NoReturn

import typer
from rich.console import Console

from dbt_agent_gate import __version__
from dbt_agent_gate.artifacts.catalog import merge_catalog, parse_catalog
from dbt_agent_gate.artifacts.loader import ProjectLoader
from dbt_agent_gate.artifacts.manifest import ArtifactParseError, parse_manifest
from dbt_agent_gate.demo.runner import DemoScenario, run_demo
from dbt_agent_gate.evals.assertions import EvalRunResult
from dbt_agent_gate.evals.runner import DuckDBEvalRunner, eval_result_to_gate_report
from dbt_agent_gate.models.artifacts import normalize_snowflake_identifier
from dbt_agent_gate.models.config import (
    BUILTIN_PRESETS,
    ConfigError,
    GateConfig,
    default_config_root,
    load_config,
)
from dbt_agent_gate.models.diagnostics import (
    GateReport,
    Pillar,
    Severity,
    apply_fail_on,
    merge_gate_reports,
    normalize_path_prefix,
)
from dbt_agent_gate.models.eval_spec import EvalConfigError, EvalSuite, load_eval_suite
from dbt_agent_gate.reporters import (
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
from dbt_agent_gate.reporters.markdown import validate_blob_base_url
from dbt_agent_gate.rules.engine import MATERIALIZATIONS, RuleEngine
from dbt_agent_gate.rules.registry import build_default_registry
from dbt_agent_gate.sql.lineage import ModelLineage, ProjectLineage, trace_project_lineage

app = typer.Typer(
    name="dbt-agent-gate",
    no_args_is_help=True,
    help="Check dbt projects against offline governance, Snowflake FinOps, and AI-SQL policies.",
)


class OutputFormat(StrEnum):
    RICH = "rich"
    JSON = "json"
    MARKDOWN = "markdown"
    SARIF = "sarif"


class FailOnOption(StrEnum):
    ERROR = "error"
    WARNING = "warning"


class LineageFormat(StrEnum):
    RICH = "rich"
    JSON = "json"


class RulesFormat(StrEnum):
    TABLE = "table"
    MARKDOWN = "markdown"
    JSON = "json"


class SchemaTarget(StrEnum):
    CONFIG = "config"
    EVAL = "eval"


def _fail(message: str, code: int = 2) -> NoReturn:
    typer.echo(f"Error: {message}", err=True)
    raise typer.Exit(code=code)


def _path_prefix(value: str) -> str:
    try:
        return normalize_path_prefix(value)
    except ValueError as exc:
        _fail(f"--path-prefix: {exc}")


def _blob_base_url(value: str | None) -> str | None:
    try:
        return validate_blob_base_url(value)
    except ValueError as exc:
        _fail(f"--blob-base-url: {exc}")


PathPrefix = Annotated[
    str,
    typer.Option(
        "--path-prefix", callback=_path_prefix, help="Project path relative to the repository root."
    ),
]
BlobBaseURL = Annotated[
    str | None,
    typer.Option(
        "--blob-base-url", callback=_blob_base_url, help="Base URL for Markdown file links."
    ),
]


def _split_csv(values: Sequence[str] | None, *, keep_empty: bool = False) -> tuple[str, ...] | None:
    if not values:
        return None
    tokens = tuple(
        part.strip() for raw in values for part in raw.split(",") if keep_empty or part.strip()
    )
    return tokens or None


def _write_text(path: Path, text: str) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    except OSError as exc:
        _fail(f"Cannot write output file {path}: {exc}")


def _write_result(output: Path | None, rendered: str) -> None:
    if output is None:
        sys.stdout.write(rendered)
    else:
        _write_text(output, rendered)


def _path_identity(path: Path) -> Path | tuple[int, int]:
    """Resolve aliases for new paths and recognize existing hard links."""
    try:
        resolved = path.resolve()
        if not resolved.exists():
            return resolved
        stat = resolved.stat()
        return stat.st_dev, stat.st_ino
    except (OSError, RuntimeError) as exc:
        _fail(f"Cannot resolve file path {path}: {exc}")


def _validate_output_paths(
    *, inputs: dict[str, Path | None] | None = None, **outputs: Path | None
) -> None:
    if not any(outputs.values()):
        return
    # Multiple input roles may share a file, e.g. a candidate and its baseline.
    seen = {_path_identity(path): label for label, path in (inputs or {}).items() if path}
    for name, path in outputs.items():
        if path is None:
            continue
        flag = "--" + name.replace("_", "-")
        key = _path_identity(path)
        if key in seen:
            _fail(f"{seen[key]} and {flag} require different file paths.")
        seen[key] = flag


@contextmanager
def _rich_console(
    output: Path | None, export_svg: Path | None = None, *, svg_only: bool = False
) -> Iterator[Console]:
    """Keep auxiliary SVG rendering off stdout and handle export errors like file errors."""
    buf = io.StringIO()
    try:
        _validate_output_paths(output=output, export_svg=export_svg)
        if output is None and not svg_only:
            yield Console()
        else:
            yield Console(file=buf, force_terminal=False, no_color=True, width=110)
    except OSError as exc:
        _fail(f"Cannot write report: {exc}")
    if output is not None and not svg_only:
        _write_text(output, buf.getvalue())


def _should_emit_annotations(
    explicit: bool | None, fmt: OutputFormat, *, output: Path | None = None
) -> bool:
    if explicit is not None:
        return explicit
    return os.environ.get("GITHUB_ACTIONS", "").lower() == "true" and (
        output is not None or fmt == OutputFormat.RICH
    )


def _emit_report(
    report: GateReport,
    *,
    fmt: OutputFormat,
    output: Path | None,
    export_svg: Path | None,
    github_annotations: bool | None,
    path_prefix: str = "",
    blob_base_url: str | None = None,
    json_out: Path | None = None,
    markdown_out: Path | None = None,
    sarif_out: Path | None = None,
    show_suppressed: bool = False,
    dbt_version: str | None = None,
    has_catalog: bool | None = None,
    eval_result: EvalRunResult | None = None,
    title: str = "dbt-agent-gate",
) -> None:
    if fmt == OutputFormat.RICH or export_svg is not None:
        with _rich_console(output, export_svg, svg_only=fmt != OutputFormat.RICH) as console:
            render_terminal(
                report,
                console=console,
                export_svg=export_svg,
                title=title,
                show_suppressed=show_suppressed,
                dbt_version=dbt_version,
                has_catalog=has_catalog,
                eval_result=eval_result,
            )
    for kind, extra_path in (
        (OutputFormat.JSON, json_out),
        (OutputFormat.MARKDOWN, markdown_out),
        (OutputFormat.SARIF, sarif_out),
    ):
        if fmt != kind and extra_path is None:
            continue
        if kind == OutputFormat.JSON:
            rendered = render_json(report)
        elif kind == OutputFormat.MARKDOWN:
            rendered = render_markdown(
                report,
                eval_result=eval_result,
                show_suppressed=show_suppressed,
                path_prefix=path_prefix,
                blob_base_url=blob_base_url,
            )
        else:
            rendered = render_sarif(report, path_prefix=path_prefix)
        if fmt == kind:
            _write_result(output, rendered)
        if extra_path is not None:
            _write_text(extra_path, rendered)

    if _should_emit_annotations(github_annotations, fmt, output=output):
        annotations = render_github_annotations(report, path_prefix=path_prefix)
        if annotations:
            primary_on_stdout = output is None and fmt in (
                OutputFormat.JSON,
                OutputFormat.SARIF,
                OutputFormat.MARKDOWN,
            )
            stream = sys.stderr if primary_on_stdout else sys.stdout
            stream.write(annotations)


def _exit_for_report(report: GateReport) -> None:
    if not report.summary.passed:
        raise typer.Exit(code=1)


def _resolve_lineage_target(
    lineage: ProjectLineage, target: str
) -> tuple[ModelLineage, str | None]:
    if target in lineage.models:
        return lineage.models[target], None

    model_key, separator, column_raw = target.rpartition(".")
    if model_key not in lineage.models:
        model_key, separator, column_raw = target.partition(".")
    matches = [
        model
        for uid, model in lineage.models.items()
        if uid == model_key or uid.split(".")[2:3] == [model_key]
    ]
    if len(matches) > 1:
        choices = ", ".join(sorted(model.model_id for model in matches))
        _fail(f"Ambiguous model {model_key!r}. Use a unique ID: {choices}")
    if matches:
        model = matches[0]
        if not separator:
            return model, None
        if normalize_snowflake_identifier(column_raw) in model.columns:
            return model, column_raw
        available = ", ".join(sorted(model.columns)) or "(none)"
        _fail(
            f"Column {column_raw!r} not found in model {model.model_id!r}. "
            f"Available columns: {available}"
        )
    available_models = ", ".join(sorted(lineage.models)) or "(none)"
    _fail(f"Model {target!r} not found in manifest. Available models: {available_models}")


def _starter_config_yaml(preset: str) -> str:
    return (
        "# dbt-agent-gate configuration\n"
        "# Docs: https://github.com/KirillBudou/dbt-agent-gate\n"
        "version: 1\n"
        f'extends: ["builtin:{preset}"]\n'
        "\n"
        "# Uncomment to override the selected preset:\n"
        "# fail_on: warning\n"
        "# rules:\n"
        "#   MED-004: {severity: error}\n"
    )


def _starter_eval_yaml() -> str:
    return (
        "# Offline DuckDB golden-query evaluation suite\n"
        "version: 1\n"
        'name: "Golden Query Evals"\n'
        'fixtures_dir: "."\n'
        "\n"
        "# Map source.* or model.* unique IDs to local synthetic fixtures:\n"
        "fixtures: {}\n"
        "\n"
        "# Add metric_tolerance, grain_invariant, rowset_snapshot, conservation,\n"
        "# or baseline_diff assertions below:\n"
        "assertions: []\n"
    )


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"dbt-agent-gate {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    version: Annotated[
        bool,
        typer.Option(
            "--version",
            callback=_version_callback,
            is_eager=True,
            help="Show the installed version and exit.",
        ),
    ] = False,
) -> None:
    """Handle global CLI options."""


@app.command()
def check(
    manifest: Annotated[
        Path,
        typer.Option("--manifest", help="Path to dbt manifest.json."),
    ] = Path("target/manifest.json"),
    catalog: Annotated[
        Path | None,
        typer.Option("--catalog", help="Optional path to dbt catalog.json."),
    ] = None,
    config: Annotated[
        Path | None,
        typer.Option("--config", help="Optional path to dbt-agent-gate.yml."),
    ] = None,
    preset: Annotated[
        str | None,
        typer.Option("--preset", help="Built-in preset (standard, strict, finops, gdpr)."),
    ] = None,
    packs: Annotated[
        list[str] | None,
        typer.Option("--packs", help="Static packs to run (medallion, pii, finops)."),
    ] = None,
    select: Annotated[
        list[str] | None,
        typer.Option("--select", help="Model names, globs, or unique_ids to include."),
    ] = None,
    changed_only: Annotated[
        bool,
        typer.Option("--changed-only", help="Check only models modified relative to --base-ref."),
    ] = False,
    base_ref: Annotated[
        str,
        typer.Option("--base-ref", help="Git ref used with --changed-only."),
    ] = "origin/main",
    include_downstream: Annotated[
        bool,
        typer.Option(
            "--include-downstream",
            help="Include downstream dependents for --select or --changed-only.",
        ),
    ] = False,
    run_eval: Annotated[
        bool,
        typer.Option("--eval", help="Also execute offline DuckDB golden-query evals."),
    ] = False,
    eval_suite: Annotated[
        Path | None,
        typer.Option("--eval-suite", help="Path to golden-query eval YAML suite."),
    ] = None,
    baseline_manifest: Annotated[
        Path | None,
        typer.Option(
            "--baseline-manifest", help="Optional baseline manifest.json for EVAL-005 drift checks."
        ),
    ] = None,
    output_format: Annotated[
        OutputFormat,
        typer.Option("--format", help="Output format: rich, json, markdown, or sarif."),
    ] = OutputFormat.RICH,
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Write formatted report to a file."),
    ] = None,
    json_out: Annotated[
        Path | None, typer.Option("--json-out", help="Also write a JSON report.")
    ] = None,
    markdown_out: Annotated[
        Path | None, typer.Option("--markdown-out", help="Also write a Markdown PR summary.")
    ] = None,
    sarif_out: Annotated[
        Path | None, typer.Option("--sarif-out", help="Also write a SARIF 2.1.0 report.")
    ] = None,
    fail_on: Annotated[
        FailOnOption | None,
        typer.Option("--fail-on", help="Minimum severity to fail the gate (error or warning)."),
    ] = None,
    path_prefix: PathPrefix = "",
    blob_base_url: BlobBaseURL = None,
    github_annotations: Annotated[
        bool | None,
        typer.Option(
            "--github-annotations/--no-github-annotations",
            help="Emit GitHub Actions workflow annotations.",
        ),
    ] = None,
    export_svg: Annotated[
        Path | None,
        typer.Option("--export-svg", help="Export Rich terminal report as an SVG file."),
    ] = None,
    show_suppressed: Annotated[
        bool,
        typer.Option("--show-suppressed", help="Include suppressed findings in human reports."),
    ] = False,
) -> None:
    """Run static policy checks (and optional DuckDB golden-query evals) on a dbt project."""
    _validate_output_paths(
        inputs={
            "--manifest": manifest,
            "--catalog": catalog,
            "--config": config,
            "--eval-suite": eval_suite,
            "--baseline-manifest": baseline_manifest,
        },
        output=output,
        export_svg=export_svg,
        json_out=json_out,
        markdown_out=markdown_out,
        sarif_out=sarif_out,
    )
    selected_packs = _split_csv(packs)
    selected_models = _split_csv(select, keep_empty=True)

    if run_eval and eval_suite is None:
        _fail("--eval requires --eval-suite <path>.")
    if baseline_manifest is not None and eval_suite is None:
        _fail("--baseline-manifest requires --eval-suite <path>.")

    try:
        loaded = ProjectLoader.load(
            manifest,
            catalog_path=catalog,
            config_path=config,
            preset=preset,
            select=selected_models,
            changed_only=changed_only,
            base_ref=base_ref,
            include_downstream=include_downstream,
        )
        effective_fail_on = (
            Severity(fail_on.value) if fail_on is not None else loaded.config.fail_on
        )
        static_report = RuleEngine().evaluate_project(loaded, packs=selected_packs)
        report = apply_fail_on(static_report, effective_fail_on)

        eval_result: EvalRunResult | None = None
        if eval_suite is not None:
            suite = load_eval_suite(eval_suite)
            baseline_graph = (
                parse_manifest(baseline_manifest, layer_config=loaded.config.layers)
                if baseline_manifest is not None
                else None
            )
            # The eval runner understands IDs, not globs, git diffs or downstream selectors.
            eval_select = loaded.selected_model_ids if selected_models or changed_only else None
            eval_result = DuckDBEvalRunner().run(
                loaded.graph,
                suite,
                suite_dir=eval_suite.parent,
                baseline_graph=baseline_graph,
                select=eval_select,
            )
            eval_report = eval_result_to_gate_report(
                eval_result,
                project_name=loaded.graph.project_name,
                fail_on=effective_fail_on,
            )
            report = merge_gate_reports(report, eval_report, fail_on=effective_fail_on)
    except (ConfigError, ArtifactParseError, EvalConfigError, OSError, ValueError) as exc:
        _fail(str(exc))

    _emit_report(
        report,
        fmt=output_format,
        output=output,
        export_svg=export_svg,
        github_annotations=github_annotations,
        path_prefix=path_prefix,
        blob_base_url=blob_base_url,
        show_suppressed=show_suppressed,
        dbt_version=loaded.graph.dbt_version or None,
        has_catalog=loaded.graph.has_catalog,
        eval_result=eval_result,
        json_out=json_out,
        markdown_out=markdown_out,
        sarif_out=sarif_out,
        title=f"dbt-agent-gate check ({loaded.graph.project_name})",
    )
    _exit_for_report(report)


@app.command(name="eval")
def eval_cmd(
    suite: Annotated[
        Path,
        typer.Option("--suite", help="Path to golden-query eval YAML suite."),
    ],
    manifest: Annotated[
        Path,
        typer.Option("--manifest", help="Path to dbt manifest.json."),
    ] = Path("target/manifest.json"),
    baseline_manifest: Annotated[
        Path | None,
        typer.Option(
            "--baseline-manifest", help="Optional baseline manifest.json for EVAL-005 drift checks."
        ),
    ] = None,
    select: Annotated[
        list[str] | None,
        typer.Option("--select", help="Assertion IDs or model names/unique_ids to run."),
    ] = None,
    output_format: Annotated[
        OutputFormat,
        typer.Option("--format", help="Output format: rich, json, markdown, or sarif."),
    ] = OutputFormat.RICH,
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Write formatted report to a file."),
    ] = None,
    fail_on: Annotated[
        FailOnOption,
        typer.Option("--fail-on", help="Minimum severity to fail the gate (error or warning)."),
    ] = FailOnOption.ERROR,
    path_prefix: PathPrefix = "",
    blob_base_url: BlobBaseURL = None,
    github_annotations: Annotated[
        bool | None,
        typer.Option(
            "--github-annotations/--no-github-annotations",
            help="Emit GitHub Actions workflow annotations.",
        ),
    ] = None,
    export_svg: Annotated[
        Path | None,
        typer.Option("--export-svg", help="Export Rich terminal report as an SVG file."),
    ] = None,
) -> None:
    """Run offline DuckDB golden-query evaluations against local synthetic fixtures."""
    _validate_output_paths(
        inputs={"--manifest": manifest, "--suite": suite, "--baseline-manifest": baseline_manifest},
        output=output,
        export_svg=export_svg,
    )
    selected = _split_csv(select, keep_empty=True)
    effective_fail_on = Severity(fail_on.value)
    try:
        graph = parse_manifest(manifest)
        loaded_suite = load_eval_suite(suite)
        baseline_graph = (
            parse_manifest(baseline_manifest) if baseline_manifest is not None else None
        )
        eval_result = DuckDBEvalRunner().run(
            graph,
            loaded_suite,
            suite_dir=suite.parent,
            baseline_graph=baseline_graph,
            select=selected,
            strict_select=True,
        )
        report = eval_result_to_gate_report(
            eval_result,
            project_name=graph.project_name,
            fail_on=effective_fail_on,
        )
    except (ConfigError, ArtifactParseError, EvalConfigError, OSError, ValueError) as exc:
        _fail(str(exc))

    _emit_report(
        report,
        fmt=output_format,
        output=output,
        export_svg=export_svg,
        github_annotations=github_annotations,
        path_prefix=path_prefix,
        blob_base_url=blob_base_url,
        dbt_version=graph.dbt_version or None,
        has_catalog=graph.has_catalog,
        eval_result=eval_result,
        title=f"dbt-agent-gate eval ({graph.project_name})",
    )
    _exit_for_report(report)


@app.command(name="check-sql")
def check_sql(
    path: Annotated[
        str,
        typer.Argument(help="Path to a Snowflake SQL file, or '-' to read from stdin."),
    ],
    layer: Annotated[
        str,
        typer.Option("--layer", help="Medallion layer for the SQL file (e.g. staging, marts)."),
    ] = "marts",
    materialized: Annotated[
        str,
        typer.Option(
            "--materialized", help=f"dbt materialization ({', '.join(MATERIALIZATIONS)})."
        ),
    ] = "table",
    model_name: Annotated[
        str | None,
        typer.Option("--model-name", help="Override inferred model name."),
    ] = None,
    manifest: Annotated[
        Path | None,
        typer.Option(
            "--manifest",
            help="Optional path to dbt manifest.json for upstream layer and PII checks.",
        ),
    ] = None,
    catalog: Annotated[
        Path | None,
        typer.Option(
            "--catalog",
            help="Optional path to dbt catalog.json (requires --manifest).",
        ),
    ] = None,
    config: Annotated[
        Path | None,
        typer.Option("--config", help="Optional path to dbt-agent-gate.yml."),
    ] = None,
    preset: Annotated[
        str | None,
        typer.Option("--preset", help="Built-in preset (standard, strict, finops, gdpr)."),
    ] = None,
    packs: Annotated[
        list[str] | None,
        typer.Option("--packs", help="Static packs to run (medallion, pii, finops)."),
    ] = None,
    output_format: Annotated[
        OutputFormat,
        typer.Option("--format", help="Output format: rich, json, markdown, or sarif."),
    ] = OutputFormat.RICH,
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Write formatted report to a file."),
    ] = None,
    fail_on: Annotated[
        FailOnOption | None,
        typer.Option("--fail-on", help="Minimum severity to fail the gate (error or warning)."),
    ] = None,
    path_prefix: PathPrefix = "",
    blob_base_url: BlobBaseURL = None,
    github_annotations: Annotated[
        bool | None,
        typer.Option(
            "--github-annotations/--no-github-annotations",
            help="Emit GitHub Actions workflow annotations.",
        ),
    ] = None,
    export_svg: Annotated[
        Path | None,
        typer.Option("--export-svg", help="Export Rich terminal report as an SVG file."),
    ] = None,
    show_suppressed: Annotated[
        bool,
        typer.Option("--show-suppressed", help="Include suppressed findings in human reports."),
    ] = False,
) -> None:
    """Run Snowflake SQL AST checks on a file or stdin, with optional manifest context."""
    _validate_output_paths(
        inputs={
            "SQL file": Path(path) if path != "-" else None,
            "--manifest": manifest,
            "--catalog": catalog,
            "--config": config,
        },
        output=output,
        export_svg=export_svg,
    )
    if catalog is not None and manifest is None:
        _fail("--catalog requires --manifest <path>.")
    selected_packs = _split_csv(packs)
    try:
        loaded_config = load_config(config, preset=preset, root_dir=default_config_root(config))
        if path == "-":
            sql_text = sys.stdin.read()
            resolved_name = model_name or "stdin_model"
            rel_file = f"{resolved_name}.sql"
        else:
            sql_path = Path(path)
            if not sql_path.is_file():
                _fail(f"SQL file not found: {sql_path}")
            sql_text = sql_path.read_text(encoding="utf-8")
            resolved_name = model_name or sql_path.stem
            try:
                rel_file = sql_path.resolve().relative_to(Path.cwd().resolve()).as_posix()
            except ValueError:
                rel_file = sql_path.name

        effective_fail_on = (
            Severity(fail_on.value) if fail_on is not None else loaded_config.fail_on
        )
        if not sql_text.strip():
            _fail("Expected SQL in the input file or stdin.")
        graph = None
        if manifest is not None:
            graph = parse_manifest(manifest, layer_config=loaded_config.layers)
            if catalog is not None:
                graph = merge_catalog(graph, parse_catalog(catalog))
        report = RuleEngine().evaluate_sql(
            sql_text,
            config=loaded_config,
            graph=graph,
            model_name=resolved_name,
            file_path=rel_file,
            layer=layer,
            materialized=materialized,
            packs=selected_packs,
        )
        report = apply_fail_on(report, effective_fail_on)
    except (ConfigError, ArtifactParseError, OSError, ValueError) as exc:
        _fail(str(exc))

    _emit_report(
        report,
        fmt=output_format,
        output=output,
        export_svg=export_svg,
        github_annotations=github_annotations,
        path_prefix=path_prefix,
        blob_base_url=blob_base_url,
        show_suppressed=show_suppressed,
        dbt_version=(graph.dbt_version or None) if graph is not None else None,
        has_catalog=graph.has_catalog if graph is not None else None,
        title=f"dbt-agent-gate check-sql ({resolved_name})",
    )
    _exit_for_report(report)


@app.command()
def lineage(
    target: Annotated[
        str,
        typer.Argument(
            help="Target model or model.column (e.g. dim_customers or dim_customers.iban)."
        ),
    ],
    manifest: Annotated[
        Path,
        typer.Option("--manifest", help="Path to dbt manifest.json."),
    ] = Path("target/manifest.json"),
    catalog: Annotated[
        Path | None,
        typer.Option("--catalog", help="Optional path to dbt catalog.json."),
    ] = None,
    config: Annotated[
        Path | None,
        typer.Option("--config", help="Optional path to dbt-agent-gate.yml."),
    ] = None,
    preset: Annotated[
        str | None,
        typer.Option("--preset", help="Built-in preset (standard, strict, finops, gdpr)."),
    ] = None,
    output_format: Annotated[
        LineageFormat,
        typer.Option("--format", help="Output format: rich or json."),
    ] = LineageFormat.RICH,
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Write formatted lineage output to a file."),
    ] = None,
    export_svg: Annotated[
        Path | None,
        typer.Option("--export-svg", help="Export Rich lineage tree as an SVG file."),
    ] = None,
) -> None:
    """Trace multi-hop column-level PII provenance and Snowflake masking status."""
    _validate_output_paths(
        inputs={"--manifest": manifest, "--catalog": catalog, "--config": config},
        output=output,
        export_svg=export_svg,
    )
    try:
        loaded = ProjectLoader.load(
            manifest,
            catalog_path=catalog,
            config_path=config,
            preset=preset,
        )
        project_lineage = trace_project_lineage(
            loaded.graph, loaded.mapping_schema, loaded.config.pii
        )
    except (ConfigError, ArtifactParseError, OSError) as exc:
        _fail(str(exc))

    model_lineage, column_filter = _resolve_lineage_target(project_lineage, target)
    svg_title = (
        f"dbt-agent-gate lineage ({model_lineage.model_id}.{column_filter})"
        if column_filter
        else f"dbt-agent-gate lineage ({model_lineage.model_id})"
    )

    if output_format == LineageFormat.RICH or export_svg is not None:
        with _rich_console(
            output, export_svg, svg_only=output_format == LineageFormat.JSON
        ) as console:
            render_lineage_tree(
                model_lineage,
                column_filter=column_filter,
                console=console,
                export_svg=export_svg,
                title=svg_title,
            )
    if output_format == LineageFormat.JSON:
        _write_result(output, render_lineage_json(model_lineage, column_filter=column_filter))


@app.command()
def rules(
    pack: Annotated[
        str | None,
        typer.Option("--pack", help="Filter by pillar (medallion, pii, finops, eval)."),
    ] = None,
    output_format: Annotated[
        RulesFormat,
        typer.Option("--format", help="Output format: table, markdown, or json."),
    ] = RulesFormat.TABLE,
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Write rule catalog to a file."),
    ] = None,
) -> None:
    """List built-in policy rules, pillars, default severities, and remediation hints."""
    pillar: Pillar | None = None
    if pack is not None:
        try:
            pillar = Pillar(pack.casefold())
        except ValueError:
            valid = ", ".join(p.value for p in Pillar)
            _fail(f"Unknown pack {pack!r}. Choose from: {valid}")

    registry = build_default_registry()
    entries = registry.list_metadata(pillar=pillar)

    if output_format == RulesFormat.JSON:
        _write_result(output, render_rules_json(entries))
    elif output_format == RulesFormat.MARKDOWN:
        _write_result(output, render_rules_markdown(entries))
    else:
        with _rich_console(output) as console:
            render_rules_table(entries, console=console)


@app.command()
def init(
    preset: Annotated[
        str,
        typer.Option("--preset", help="Preset to extend (standard, strict, finops, gdpr)."),
    ] = "standard",
    directory: Annotated[
        Path,
        typer.Option("--dir", help="Target directory for scaffolded files."),
    ] = Path("."),
    force: Annotated[
        bool,
        typer.Option("--force", help="Overwrite existing starter files."),
    ] = False,
) -> None:
    """Scaffold starter dbt-agent-gate.yml and evals/golden.yml files."""
    normalized_preset = preset.removeprefix("builtin:")
    if normalized_preset not in BUILTIN_PRESETS:
        _fail(f"Unknown preset {preset!r}. Choose from: {', '.join(BUILTIN_PRESETS)}")

    config_target = directory / "dbt-agent-gate.yml"
    eval_target = directory / "evals" / "golden.yml"
    existing = [p for p in (config_target, eval_target) if p.exists() or p.is_symlink()]
    if existing and not force:
        joined = ", ".join(str(p) for p in existing)
        _fail(f"Refusing to overwrite existing file(s): {joined}. Pass --force to overwrite.")

    _write_text(config_target, _starter_config_yaml(normalized_preset))
    _write_text(eval_target, _starter_eval_yaml())
    typer.echo(f"Created {config_target}")
    typer.echo(f"Created {eval_target}")


@app.command()
def demo(
    scenario: Annotated[
        DemoScenario,
        typer.Option("--scenario", help="Demo scenario: bad-agent-pr, clean, or compare."),
    ] = DemoScenario.BAD_AGENT_PR,
    output_format: Annotated[
        OutputFormat,
        typer.Option("--format", help="Output format: rich, json, markdown, or sarif."),
    ] = OutputFormat.RICH,
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Write formatted report to a file."),
    ] = None,
    export_svg: Annotated[
        Path | None,
        typer.Option("--export-svg", help="Export Rich terminal report as an SVG file."),
    ] = None,
    github_annotations: Annotated[
        bool | None,
        typer.Option(
            "--github-annotations/--no-github-annotations",
            help="Emit GitHub Actions workflow annotations.",
        ),
    ] = None,
    show_suppressed: Annotated[
        bool,
        typer.Option("--show-suppressed", help="Include suppressed findings in human reports."),
    ] = False,
) -> None:
    """Run the bundled offline EU FinTech Ledger showcase (zero Snowflake credentials)."""
    try:
        result = run_demo(scenario)
    except (ConfigError, ArtifactParseError, EvalConfigError, OSError, ValueError) as exc:
        _fail(str(exc))

    _emit_report(
        result.report,
        fmt=output_format,
        output=output,
        export_svg=export_svg,
        github_annotations=github_annotations,
        show_suppressed=show_suppressed,
        dbt_version=result.dbt_version or None,
        has_catalog=result.has_catalog,
        eval_result=result.eval_result,
        title=f"dbt-agent-gate demo ({result.scenario.value})",
    )
    _exit_for_report(result.report)


@app.command()
def mcp(
    workspace_root: Annotated[
        Path | None,
        typer.Option("--workspace-root", help="Optional root directory boundary for file access."),
    ] = None,
    config: Annotated[
        Path | None,
        typer.Option("--config", help="Optional default path to dbt-agent-gate.yml."),
    ] = None,
) -> None:
    """Start the optional MCP v2 stdio server for AI coding agent self-checks."""
    # Strict stdout hygiene: all diagnostics in MCP mode MUST go to stderr.
    sdk = importlib.util.find_spec("mcp")
    if sdk is None:
        _fail(
            "MCP server requires the optional 'mcp' extra. "
            "Install it with: pip install 'dbt-agent-gate[mcp]'"
        )
    if sdk.submodule_search_locations is None:
        _fail("Expected the MCP SDK package. Upgrade with pip install 'dbt-agent-gate[mcp]'.")
    try:
        from dbt_agent_gate.mcp.server import run_mcp_server

        run_mcp_server(workspace_root=workspace_root, config_path=config)
    except (ImportError, ConfigError, OSError, RuntimeError, ValueError) as exc:
        _fail(str(exc))


@app.command()
def schema(
    target: Annotated[
        SchemaTarget,
        typer.Option("--target", help="Schema target: config or eval."),
    ] = SchemaTarget.CONFIG,
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Write JSON Schema to a file."),
    ] = None,
) -> None:
    """Emit JSON Schema for dbt-agent-gate.yml or golden-query eval suites."""
    schema_dict = (
        GateConfig.model_json_schema()
        if target == SchemaTarget.CONFIG
        else EvalSuite.model_json_schema()
    )
    rendered = json.dumps(schema_dict, indent=2, sort_keys=True) + "\n"
    _write_result(output, rendered)

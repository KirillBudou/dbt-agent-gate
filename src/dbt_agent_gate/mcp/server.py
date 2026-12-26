"""Offline dbt policy checks and golden evals over MCP v2 stdio."""

import json
import logging
import sys
from collections.abc import Callable
from functools import wraps
from importlib.resources import files
from pathlib import Path
from typing import Any, ParamSpec

import yaml

from dbt_agent_gate import __version__
from dbt_agent_gate.artifacts.loader import LoadedProject, ProjectLoader
from dbt_agent_gate.artifacts.manifest import ArtifactParseError, parse_manifest
from dbt_agent_gate.evals.runner import DuckDBEvalRunner, eval_result_to_gate_report
from dbt_agent_gate.models.config import (
    BUILTIN_PRESETS,
    ConfigError,
    GateConfig,
    default_config_root,
    load_config,
)
from dbt_agent_gate.models.diagnostics import Pillar, apply_fail_on
from dbt_agent_gate.models.eval_spec import (
    EvalConfigError,
    EvalSuite,
    InlineFixtureSpec,
    RowsetSnapshotAssertion,
    load_eval_suite,
)
from dbt_agent_gate.reporters import render_json, render_lineage_json, render_rules_json
from dbt_agent_gate.rules.engine import RuleEngine
from dbt_agent_gate.rules.registry import build_default_registry
from dbt_agent_gate.sql.lineage import trace_project_lineage

try:
    from mcp.server.mcpserver import MCPServer
    from mcp.server.mcpserver.exceptions import ToolError
except ImportError as exc:
    raise ImportError("MCP SDK v2 is required. Run pip install 'dbt-agent-gate[mcp]'") from exc


_P = ParamSpec("_P")


def _tool_errors(fn: Callable[_P, dict[str, Any]]) -> Callable[_P, dict[str, Any]]:
    """Expose actionable input errors through the SDK without logging a traceback."""

    @wraps(fn)
    def checked(*args: _P.args, **kwargs: _P.kwargs) -> dict[str, Any]:
        try:
            return fn(*args, **kwargs)
        except (ArtifactParseError, ConfigError, EvalConfigError, OSError, ValueError) as exc:
            raise ToolError(str(exc)) from exc

    return checked


def _resolve_path(raw_path: str | Path, *, workspace_root: Path | None, label: str) -> Path:
    if "\x00" in str(raw_path):
        raise ValueError(f"{label} contains a null byte")
    path = Path(raw_path)
    if workspace_root is not None and not path.is_absolute():
        path = workspace_root / path
    resolved = path.resolve()
    if workspace_root is not None and not resolved.is_relative_to(workspace_root):
        raise ValueError(f"{label} is outside the workspace root: {raw_path}")
    return resolved


def _check_fixture_paths(suite: EvalSuite, suite_dir: Path, root: Path) -> None:
    base = _resolve_path(suite_dir / suite.fixtures_dir, workspace_root=root, label="fixtures_dir")
    for fixture in suite.fixtures.values():
        if not isinstance(fixture, InlineFixtureSpec):
            _resolve_path(base / fixture.path, workspace_root=root, label="fixture path")
    for case in suite.assertions:
        if isinstance(case, RowsetSnapshotAssertion) and case.expected_file is not None:
            _resolve_path(base / case.expected_file, workspace_root=root, label="expected_file")


def create_mcp_server(
    workspace_root: Path | None = None, config_path: Path | None = None
) -> MCPServer:
    """Build a server with independent workspace and configuration defaults."""
    root = workspace_root.resolve() if workspace_root is not None else None
    if root is not None and not root.is_dir():
        raise ValueError(f"--workspace-root must be an existing directory: {workspace_root}")

    def resolve(raw: str | Path, label: str) -> Path:
        return _resolve_path(raw, workspace_root=root, label=label)

    def configuration(override: str | None) -> GateConfig:
        raw = config_path if override is None else override
        path = resolve(raw, "config_path") if raw is not None else None
        return load_config(path, root_dir=root or default_config_root(path))

    if config_path is not None:
        configuration(None)  # Fail before starting stdio, then revalidate on each request.

    def project(
        manifest: str, catalog: str | None, config: str | None, models: list[str] | None = None
    ) -> LoadedProject:
        return ProjectLoader.load(
            resolve(manifest, "manifest_path"),
            catalog_path=resolve(catalog, "catalog_path") if catalog is not None else None,
            config=configuration(config),
            select=models,
        )

    server = MCPServer(
        name="dbt-agent-gate",
        version=__version__,
        instructions=(
            "Check dbt artifacts or draft Snowflake SQL, trace PII, and run offline DuckDB "
            "evals. Relative paths use the configured workspace root or the working directory."
        ),
        log_level="WARNING",
    )

    @server.tool()
    @_tool_errors
    def gate_check_project(
        manifest_path: str,
        catalog_path: str | None = None,
        config_path: str | None = None,
        models: list[str] | None = None,
        packs: list[str] | None = None,
    ) -> dict[str, Any]:
        """Check selected dbt models against static policy packs and return the full gate report."""
        loaded = project(manifest_path, catalog_path, config_path, models)
        report = RuleEngine().evaluate_project(loaded, packs=packs)
        payload: dict[str, Any] = json.loads(
            render_json(apply_fail_on(report, loaded.config.fail_on))
        )
        return payload

    @server.tool()
    @_tool_errors
    def gate_check_sql(
        sql: str,
        model_name: str = "draft_model",
        layer: str = "marts",
        materialized: str = "table",
        manifest_path: str | None = None,
        config_path: str | None = None,
    ) -> dict[str, Any]:
        """Check draft Snowflake SQL, using an optional dbt manifest for dependencies and PII."""
        if not sql.strip():
            raise ValueError("sql must not be empty")
        cfg = configuration(config_path)
        graph = None
        if manifest_path is not None:
            manifest = resolve(manifest_path, "manifest_path")
            graph = parse_manifest(manifest, layer_config=cfg.layers)
        report = RuleEngine().evaluate_sql(
            sql,
            config=cfg,
            graph=graph,
            model_name=model_name,
            file_path=f"{model_name}.sql",
            layer=layer,
            materialized=materialized,
        )
        report = apply_fail_on(report, cfg.fail_on)
        payload: dict[str, Any] = json.loads(
            report.model_dump_json(include={"findings", "summary", "parse_warnings"})
        )
        payload["passed"] = report.summary.passed
        return payload

    @server.tool()
    @_tool_errors
    def gate_trace_pii_lineage(
        manifest_path: str,
        model_name: str,
        column_name: str | None = None,
        catalog_path: str | None = None,
        config_path: str | None = None,
    ) -> dict[str, Any]:
        """Trace PII and masking by unique model ID or unambiguous short name."""
        loaded = project(manifest_path, catalog_path, config_path)
        lineage = trace_project_lineage(loaded.graph, loaded.mapping_schema, loaded.config.pii)
        model = lineage.models.get(model_name)
        if model is None:
            matches = [uid for uid, node in loaded.graph.models.items() if node.name == model_name]
            if not matches:
                raise ValueError(f"Model {model_name!r} not found")
            if len(matches) > 1:
                raise ValueError(f"Ambiguous model {model_name!r}. Use one of {sorted(matches)}")
            model = lineage.models[matches[0]]

        # The lineage reporter applies filter_lineage_columns and serializes the hops.
        payload: dict[str, Any] = json.loads(render_lineage_json(model, column_filter=column_name))
        if column_name is not None and (not column_name.strip() or not payload["columns"]):
            raise ValueError(f"Column {column_name!r} not found in {model.model_id}")
        payload["model"] = payload.pop("model_id")
        payload["warnings"] = list(model.warnings)
        return payload

    @server.tool()
    @_tool_errors
    def gate_run_evals(
        manifest_path: str,
        suite_path: str,
        baseline_manifest_path: str | None = None,
        select: list[str] | None = None,
    ) -> dict[str, Any]:
        """Run local DuckDB assertions, optionally comparing with a baseline manifest."""
        manifest = resolve(manifest_path, "manifest_path")
        suite_file = resolve(suite_path, "suite_path")
        baseline = (
            resolve(baseline_manifest_path, "baseline_manifest_path")
            if baseline_manifest_path is not None
            else None
        )
        graph = parse_manifest(manifest)
        suite = load_eval_suite(suite_file)
        if root is not None:
            _check_fixture_paths(suite, suite_file.parent, root)
        result = DuckDBEvalRunner().run(
            graph,
            suite,
            suite_dir=suite_file.parent,
            baseline_graph=parse_manifest(baseline) if baseline is not None else None,
            select=select,
            strict_select=True,
        )
        report = eval_result_to_gate_report(result, project_name=graph.project_name)
        payload: dict[str, Any] = json.loads(result.model_dump_json(exclude={"results"}))
        payload["passed"] = report.summary.passed
        return payload

    @server.tool()
    @_tool_errors
    def gate_list_rules(pack: str | None = None) -> dict[str, Any]:
        """List rules, optionally filtered by medallion, pii, finops, or eval."""
        pillar = Pillar(pack.casefold()) if pack is not None else None
        rules = build_default_registry().list_metadata(pillar=pillar)
        payload: dict[str, Any] = json.loads(render_rules_json(rules))
        return payload

    @server.resource("dbt-agent-gate://rules/catalog", mime_type="application/json")
    def rules_catalog() -> str:
        """All built-in rules with descriptions and remediation guidance."""
        return render_rules_json(build_default_registry().list_metadata())

    @server.resource("dbt-agent-gate://presets", mime_type="application/json")
    def presets() -> str:
        """Built-in policy presets as parsed mappings and original YAML."""
        directory = files("dbt_agent_gate.rules.presets")
        result = {}
        for name in BUILTIN_PRESETS:
            raw = directory.joinpath(f"{name}.yml").read_text(encoding="utf-8")
            result[name] = {"parsed": yaml.safe_load(raw), "yaml": raw}
        return json.dumps(result, allow_nan=False)

    return server


def run_mcp_server(workspace_root: Path | None = None, config_path: Path | None = None) -> None:
    """Serve JSON-RPC on stdio with diagnostics confined to stderr."""
    logging.basicConfig(stream=sys.stderr, level=logging.WARNING, force=True)
    server = create_mcp_server(workspace_root=workspace_root, config_path=config_path)
    server.run(transport="stdio")

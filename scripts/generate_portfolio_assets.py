"""Generate the offline portfolio assets and check them for drift."""

import argparse
import math
import re
import sys
from importlib.resources import as_file, files
from pathlib import Path
from xml.etree import ElementTree

from dbt_agent_gate.artifacts.loader import ProjectLoader
from dbt_agent_gate.demo import DemoScenario, run_demo
from dbt_agent_gate.reporters.terminal import render_lineage_tree_svg, render_terminal_svg
from dbt_agent_gate.sql.lineage import trace_project_lineage

DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parents[1] / "docs" / "assets"
DEMO_BUDGET_MS = 2000.0
DEMOS = {
    "demo-failure.svg": DemoScenario.BAD_AGENT_PR,
    "demo-clean.svg": DemoScenario.CLEAN,
}
LINEAGE_MODEL = "model.fintech_ledger.dim_customers"
ARCHITECTURE = """\
flowchart LR
    subgraph inputs["Inputs"]
        artifacts["dbt manifest.json + optional catalog.json"]
        draft["Draft SQL"]
        policy["YAML Policy & Presets"]
        fixtures["Synthetic Fixtures + optional Baseline"]
    end

    subgraph offline["dbt-agent-gate (100% offline)"]
        builder["Artifact Graph & Schema Builder"]
        ast["Sandboxed Jinja + SQLGlot Snowflake AST"]
        lineage["Multi-Hop PII Lineage"]
        runner["Snowflake -> DuckDB Transpiler & Eval Runner"]
        subgraph static["Static Rule Engine"]
            medallion["Medallion"]
            pii["PII / GDPR"]
            finops["Snowflake FinOps"]
        end
        evals["Golden Evals"]
        report["GateReport"]
    end

    subgraph outputs["Outputs & Interfaces"]
        cli["Rich CLI & SVG"]
        json["JSON"]
        pr["PR Markdown & Annotations"]
        sarif["SARIF 2.1.0"]
        action["Composite GitHub Action"]
        mcp["MCP v2 stdio Server"]
    end

    artifacts --> builder
    builder --> ast
    draft --> ast
    builder --> lineage
    ast --> lineage
    policy --> static
    policy --> runner
    ast --> medallion & finops
    lineage --> pii
    builder --> runner
    ast --> runner
    fixtures --> runner
    runner --> evals
    medallion & pii & finops & evals --> report
    report --> cli & json & pr & sarif & mcp
    json & pr & sarif --> action
"""


def _recorded_durations(svg: bytes) -> tuple[float, float] | None:
    """Read the two displayed times across Rich text nodes and non-breaking spaces."""
    if b"<!DOCTYPE" in svg:
        return None
    try:
        root = ElementTree.fromstring(svg.decode("utf-8"))  # noqa: S314 - no DTDs allowed
    except (ElementTree.ParseError, UnicodeDecodeError):
        return None
    text = "".join(root.itertext())
    summary = re.search(r"Duration:\s*([0-9]+\.[0-9])\s+ms\b", text)
    suite = re.search(r"passed\s+\(([0-9]+\.[0-9])\s+ms\)", text)
    if not summary or not suite:
        return None
    summary_ms, eval_ms = float(summary[1]), float(suite[1])
    if not (math.isfinite(summary_ms) and math.isfinite(eval_ms)):
        return None
    if not (0.0 < eval_ms <= summary_ms < DEMO_BUDGET_MS):
        return None
    return summary_ms, eval_ms


def _render_demo(scenario: DemoScenario, durations: tuple[float, float] | None) -> bytes:
    output = run_demo(scenario)
    report = output.report
    eval_result = output.eval_result
    expected_pass = scenario is DemoScenario.CLEAN
    if report.summary.passed is not expected_pass:
        raise AssertionError(f"Unexpected verdict for {scenario}: passed={report.summary.passed}")

    # Rich derives SVG IDs from the full recording, including both timings.
    if durations is not None:
        summary = report.summary.model_copy(update={"duration_ms": durations[0]})
        report = report.model_copy(update={"summary": summary})
        eval_result = eval_result.model_copy(update={"duration_ms": durations[1]})

    return render_terminal_svg(
        report,
        title=f"dbt-agent-gate demo ({scenario})",
        dbt_version=output.dbt_version,
        has_catalog=output.has_catalog,
        eval_result=eval_result,
    ).encode("utf-8")


def _render_lineage() -> bytes:
    with as_file(files("dbt_agent_gate.demo").joinpath("data")) as data:
        scenario = data / "bad_agent_pr"
        loaded = ProjectLoader.load(
            scenario / "manifest.json",
            catalog_path=scenario / "catalog.json",
            config_path=data / "dbt-agent-gate.yml",
        )
    lineage = trace_project_lineage(loaded.graph, loaded.mapping_schema, loaded.config.pii)
    return render_lineage_tree_svg(
        lineage.models[LINEAGE_MODEL],
        title=f"dbt-agent-gate lineage ({LINEAGE_MODEL})",
    ).encode("utf-8")


def _render_asset(name: str, durations: tuple[float, float] | None = None) -> bytes:
    if name in DEMOS:
        return _render_demo(DEMOS[name], durations)
    if name == "lineage-tree.svg":
        return _render_lineage()
    return ARCHITECTURE.encode("utf-8")


def _check_asset(target: Path) -> str | None:
    if not target.is_file():
        return "is missing"
    recorded = target.read_bytes()
    durations = None
    if target.name in DEMOS:
        durations = _recorded_durations(recorded)
        if durations is None:
            return "has missing or invalid timings"

    generated = _render_asset(target.name, durations)
    return None if generated == recorded else "is stale"


def generate(output_dir: Path, *, check: bool) -> int:
    names = (*DEMOS, "lineage-tree.svg", "architecture.mmd")
    if not check:
        output_dir.mkdir(parents=True, exist_ok=True)
        for name in names:
            (output_dir / name).write_bytes(_render_asset(name))
        return 0

    failed = False
    for name in names:
        target = output_dir / name
        if problem := _check_asset(target):
            print(f"{target} {problem}.", file=sys.stderr)
            failed = True
    if failed:
        print("Run scripts/generate_portfolio_assets.py to regenerate.", file=sys.stderr)
        return 1
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--check", action="store_true", help="Fail on missing or stale assets.")
    args = parser.parse_args()
    return generate(args.output_dir, check=args.check)


if __name__ == "__main__":
    raise SystemExit(main())

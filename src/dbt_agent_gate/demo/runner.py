"""Execute bundled offline EU FinTech Ledger demo scenarios."""

from dataclasses import dataclass
from enum import StrEnum
from importlib.resources import as_file, files

from dbt_agent_gate.artifacts.loader import ProjectLoader
from dbt_agent_gate.evals.assertions import EvalRunResult
from dbt_agent_gate.evals.runner import DuckDBEvalRunner, eval_result_to_gate_report
from dbt_agent_gate.models.artifacts import DbtProjectGraph
from dbt_agent_gate.models.config import ConfigError
from dbt_agent_gate.models.diagnostics import GateReport, merge_gate_reports
from dbt_agent_gate.models.eval_spec import load_eval_suite
from dbt_agent_gate.rules.engine import RuleEngine


class DemoScenario(StrEnum):
    BAD_AGENT_PR = "bad-agent-pr"
    CLEAN = "clean"
    COMPARE = "compare"


@dataclass(frozen=True)
class DemoRunOutput:
    scenario: DemoScenario
    report: GateReport
    eval_result: EvalRunResult
    dbt_version: str
    has_catalog: bool


def _resolve_scenario(scenario: DemoScenario | str) -> DemoScenario:
    if isinstance(scenario, DemoScenario):
        return scenario
    try:
        return DemoScenario(scenario)
    except ValueError as exc:
        valid = ", ".join(item.value for item in DemoScenario)
        raise ConfigError(f"Unknown demo scenario {scenario!r}. Choose from: {valid}") from exc


def run_demo(scenario: DemoScenario | str = DemoScenario.BAD_AGENT_PR) -> DemoRunOutput:
    """Run one of the bundled offline EU FinTech Ledger demo scenarios."""
    resolved = _resolve_scenario(scenario)
    data_resource = files("dbt_agent_gate.demo").joinpath("data")
    with as_file(data_resource) as data_dir:
        config_path = data_dir / "dbt-agent-gate.yml"
        eval_suite_path = data_dir / "evals" / "finance_golden.yml"
        scenario_dir = data_dir / ("clean" if resolved is DemoScenario.CLEAN else "bad_agent_pr")

        loaded = ProjectLoader.load(
            scenario_dir / "manifest.json",
            catalog_path=scenario_dir / "catalog.json",
            config_path=config_path,
        )
        static_report = RuleEngine().evaluate_project(loaded)

        suite = load_eval_suite(eval_suite_path)
        baseline_graph: DbtProjectGraph | None = None
        if resolved is DemoScenario.COMPARE:
            baseline_dir = data_dir / "clean"
            baseline_loaded = ProjectLoader.load(
                baseline_dir / "manifest.json",
                catalog_path=baseline_dir / "catalog.json",
                config=loaded.config,
            )
            baseline_graph = baseline_loaded.graph

        eval_result = DuckDBEvalRunner().run(
            loaded.graph,
            suite,
            suite_dir=eval_suite_path.parent,
            baseline_graph=baseline_graph,
        )
        eval_report = eval_result_to_gate_report(
            eval_result,
            project_name=loaded.graph.project_name,
            fail_on=loaded.config.fail_on,
        )
        merged_report = merge_gate_reports(
            static_report,
            eval_report,
            fail_on=loaded.config.fail_on,
        )
        return DemoRunOutput(
            scenario=resolved,
            report=merged_report,
            eval_result=eval_result,
            dbt_version=loaded.graph.dbt_version,
            has_catalog=loaded.graph.has_catalog,
        )

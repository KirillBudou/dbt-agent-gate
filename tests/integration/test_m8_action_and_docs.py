"""M8 contracts for reporting, the composite action, workflows and documentation."""

import itertools
import json
import os
import re
import runpy
import shutil
import subprocess
import sys
import tomllib
from fnmatch import fnmatchcase
from pathlib import Path
from typing import Any
from unittest.mock import patch
from urllib.parse import unquote, urlsplit
from zipfile import ZipFile

import pytest
import yaml
from typer.testing import CliRunner

from dbt_agent_gate.cli import app
from dbt_agent_gate.evals.runner import DuckDBEvalRunner
from dbt_agent_gate.rules.engine import RuleEngine
from dbt_agent_gate.rules.registry import build_default_registry

from .test_sarif_schema_valid import _assert_sarif_valid

pytestmark = pytest.mark.integration
ROOT = Path(__file__).resolve().parents[2]
LEDGER = ROOT / "examples/fintech_ledger"
OUTPUTS = ("--output", "--export-svg", "--json-out", "--markdown-out", "--sarif-out")


@pytest.mark.parametrize("scenario,exit_code", [("clean", 0), ("bad_agent_pr", 1)])
def test_single_pass_reports(
    cli_runner: CliRunner, tmp_path: Path, scenario: str, exit_code: int
) -> None:
    fixture = LEDGER / "fixtures" / scenario
    primary = tmp_path / "primary.json"
    report = tmp_path / "extra/gate.json"
    markdown = tmp_path / "gate.md"
    sarif = tmp_path / "gate.sarif"
    args = [
        "check",
        "--manifest",
        str(fixture / "manifest.json"),
        "--catalog",
        str(fixture / "catalog.json"),
        "--config",
        str(LEDGER / "dbt-agent-gate.yml"),
        "--eval-suite",
        str(LEDGER / "evals/finance_golden.yml"),
        "--baseline-manifest",
        str(LEDGER / "fixtures/clean/manifest.json"),
        "--format",
        "json",
        "--output",
        str(primary),
        "--json-out",
        str(report),
        "--markdown-out",
        str(markdown),
        "--sarif-out",
        str(sarif),
    ]
    with (
        patch.object(
            RuleEngine, "evaluate_project", autospec=True, side_effect=RuleEngine.evaluate_project
        ) as static,
        patch.object(
            DuckDBEvalRunner, "run", autospec=True, side_effect=DuckDBEvalRunner.run
        ) as evals,
    ):
        result = cli_runner.invoke(app, args, catch_exceptions=False)
    assert result.exit_code == exit_code, result.output
    static.assert_called_once()
    evals.assert_called_once()
    assert primary.read_bytes() == report.read_bytes()
    payload = json.loads(report.read_bytes())
    assert payload["summary"]["passed"] is (exit_code == 0)
    assert payload["summary"]["evals_executed"] == 5
    summary = markdown.read_text(encoding="utf-8")
    assert summary.startswith("<!-- dbt-agent-gate-comment -->")
    assert "Eval Suite: EU FinTech Ledger Golden Evals" in summary
    log = json.loads(sarif.read_bytes())
    _assert_sarif_valid(log)
    assert len(log["runs"][0]["results"]) == len(payload["findings"])


@pytest.mark.parametrize("first,second", list(itertools.combinations(OUTPUTS, 2)))
def test_output_collisions(cli_runner: CliRunner, tmp_path: Path, first: str, second: str) -> None:
    file = tmp_path / "report"
    file.write_text("original", encoding="utf-8")
    alias = tmp_path / "nested" / ".." / "report"
    result = cli_runner.invoke(app, ["check", first, str(file), second, str(alias)])
    assert result.exit_code == 2
    assert f"{first} and {second} require different file paths" in result.stderr
    assert file.read_text(encoding="utf-8") == "original"


@pytest.mark.parametrize("output", OUTPUTS)
@pytest.mark.parametrize(
    "source", ["--manifest", "--catalog", "--config", "--eval-suite", "--baseline-manifest"]
)
def test_check_protects_input_files(
    cli_runner: CliRunner, tmp_path: Path, source: str, output: str
) -> None:
    artifact = tmp_path / "artifact"
    artifact.write_bytes((LEDGER / "fixtures/clean/manifest.json").read_bytes())
    original = artifact.read_bytes()
    result = cli_runner.invoke(app, ["check", source, str(artifact), output, str(artifact)])
    assert result.exit_code == 2
    assert f"{source} and {output} require different file paths" in result.stderr
    assert artifact.read_bytes() == original


@pytest.mark.parametrize(
    "args",
    [
        ["eval", "--suite"],
        ["lineage", "dim_customers", "--manifest"],
        ["check-sql"],
        ["check-sql", "-", "--config"],
        ["check-sql", "-", "--manifest"],
        ["check-sql", "-", "--manifest", str(LEDGER / "fixtures/clean/manifest.json"), "--catalog"],
    ],
)
@pytest.mark.parametrize("link", ["symlink", "hardlink"])
def test_report_commands_reject_input_aliases(
    cli_runner: CliRunner, tmp_path: Path, args: list[str], link: str
) -> None:
    artifact = tmp_path / "input"
    artifact.write_text("select 1", encoding="utf-8")
    alias = tmp_path / "report"
    if link == "hardlink":
        alias.hardlink_to(artifact)
    else:
        alias.symlink_to(artifact)
    result = cli_runner.invoke(app, [*args, str(artifact), "--export-svg", str(alias)])
    assert result.exit_code == 2
    assert "and --export-svg require different file paths" in result.stderr
    assert artifact.read_bytes() == b"select 1"


def test_rules_reference(tmp_path: Path) -> None:
    def generate(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(  # noqa: S603
            [sys.executable, str(ROOT / "scripts/generate_rules_docs.py"), *args],
            capture_output=True,
            text=True,
            cwd=tmp_path,
            check=False,
        )

    result = generate("--check")
    assert result.returncode == 0, result.stderr
    reference = (ROOT / "docs/RULES_REFERENCE.md").read_bytes()
    entries = build_default_registry().list_metadata()
    assert len(entries) == 24
    for entry in entries:
        assert f"### {entry.rule_id}\n".encode() in reference
        if entry.supports_check_sql_with_manifest:
            row = reference.split(f"| [`{entry.rule_id}`]".encode(), 1)[1].splitlines()[0]
            assert b"| with `--manifest` |" in row
            details = reference.split(f"### {entry.rule_id}\n".encode(), 1)[1].split(b"\n##", 1)[0]
            assert b"- `supports_check_sql_with_manifest` `true`" in details

    path = tmp_path / "new/rules.md"
    args = ("--output", str(path))
    assert generate(*args, "--check").returncode == 1
    assert generate(*args).returncode == 0
    assert path.read_bytes() == reference
    path.write_bytes(reference.replace(b"\n", b"\r\n"))
    stale = generate(*args, "--check")
    assert stale.returncode == 1
    assert "stale" in stale.stderr and str(path) in stale.stderr


def _yaml(name: str) -> dict[str, Any]:
    data = yaml.safe_load((ROOT / name).read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    return data


def test_action_contract() -> None:
    action = _yaml("action.yml")
    assert action["name"] == "dbt Agent Gate"
    assert action["author"] == "KirillBudou"
    assert action["description"] == (
        "Offline Policy-as-Code linter, Snowflake FinOps static analyzer, "
        "PII masking lineage auditor, and DuckDB AI-SQL eval harness for dbt."
    )
    assert action["branding"] == {"icon": "shield", "color": "blue"}
    defaults = {
        "manifest": "target/manifest.json",
        "catalog": "",
        "config": "dbt-agent-gate.yml",
        "eval-suite": "",
        "baseline-manifest": "",
        "packs": "",
        "changed-only": "false",
        "base-ref": "origin/main",
        "fail-on": "",
        "include-downstream": "false",
        "comment-pr": "true",
        "sarif-file": "dbt-agent-gate.sarif",
        "working-directory": ".",
        "version": "action",
        "github-token": "${{ github.token }}",
    }
    assert {k: v["default"] for k, v in action["inputs"].items()} == defaults
    assert set(action["outputs"]) == {
        "passed",
        "error-count",
        "warning-count",
        "sarif-file",
        "json-file",
        "markdown-file",
    }
    for name, output in action["outputs"].items():
        assert output["value"] == "${{ steps.run-gate.outputs." + name + " }}"
    assert action["runs"]["using"] == "composite"
    setup, gate, comment, enforce = action["runs"]["steps"]
    assert setup["uses"].startswith("astral-sh/setup-uv@")
    assert setup["with"]["enable-cache"] == "auto"
    assert setup["with"]["working-directory"] == "${{ github.action_path }}"
    assert setup["with"]["cache-dependency-glob"] == "uv.lock"
    assert gate["id"] == "run-gate" and gate["shell"] == "bash"
    assert "INPUT_GITHUB_TOKEN" not in gate["env"]
    assert "${{ inputs.github-token }}" not in gate["env"].values()
    assert comment["with"]["github-token"] == "${{ inputs.github-token }}"
    for name in defaults.keys() - {"github-token"}:
        key = "INPUT_" + name.upper().replace("-", "_")
        assert gate["env"][key] == "${{ inputs." + name + " }}"
    assert gate["env"]["ACTION_PATH"] == "${{ github.action_path }}"
    assert gate["env"]["GITHUB_SERVER_URL"] == "${{ github.server_url }}"
    assert gate["env"]["GITHUB_REPOSITORY"] == "${{ github.repository }}"
    assert gate["env"]["PR_HEAD_SHA"] == "${{ github.event.pull_request.head.sha || github.sha }}"
    assert comment["if"] == (
        "inputs.comment-pr == 'true' && (github.event_name == 'pull_request' || "
        "github.event_name == 'pull_request_target') && steps.run-gate.outputs.markdown-file != ''"
    )
    assert (
        gate["run"].count(
            'uv run --project "$ACTION_PATH" --locked --no-dev dbt-agent-gate "${args[@]}"'
        )
        == 1
    )
    assert gate["run"].count('uvx --from "dbt-agent-gate==${INPUT_VERSION}"') == 1
    assert comment["uses"].startswith("actions/github-script@")
    assert comment["env"]["MARKDOWN_FILE"] == "${{ steps.run-gate.outputs.markdown-file }}"
    assert "process.env.MARKDOWN_FILE" in comment["with"]["script"]
    assert "<!-- dbt-agent-gate-comment -->" in comment["with"]["script"]
    assert enforce["id"] == "enforce-gate"
    assert enforce["if"] == "always() && steps.run-gate.outputs.exit-code != ''"
    assert enforce["env"]["GATE_EXIT_CODE"] == "${{ steps.run-gate.outputs.exit-code }}"


def _run_bash(script: str, cwd: Path, **env: str) -> subprocess.CompletedProcess[str]:
    bash = shutil.which("bash")
    assert bash is not None
    return subprocess.run(  # noqa: S603
        [bash, "-eo", "pipefail", "-c", script],
        cwd=cwd,
        env={"PATH": os.environ["PATH"], **env},
        text=True,
        capture_output=True,
        check=False,
    )


def _input_defaults(action: dict[str, Any]) -> dict[str, str]:
    return {
        "INPUT_" + name.upper().replace("-", "_"): spec["default"]
        for name, spec in action["inputs"].items()
        if name != "github-token"
    }


@pytest.mark.parametrize("project", [".", "nested/dbt project", "../outside"])
def test_action_repository_options(tmp_path: Path, project: str) -> None:
    action = _yaml("action.yml")
    gate = action["runs"]["steps"][1]
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / project).mkdir(parents=True, exist_ok=True)
    env = _input_defaults(action)
    env["INPUT_WORKING_DIRECTORY"] = project
    if project != ".":
        env.update(
            INPUT_CHANGED_ONLY="true", INPUT_INCLUDE_DOWNSTREAM="true", INPUT_FAIL_ON="warning"
        )
        env["PR_HEAD_SHA"] = "abc123"
    stub = r"""
    uv() {
        [[ -z "${VIRTUAL_ENV:-}" ]] || return 88
        [[ "$UV_PROJECT_ENVIRONMENT" == "$REPORT_DIR/.venv" ]] || return 89
        printf '%s\n' "$@"
        printf '%s' '{"summary":{"passed":true,"error_count":0,"warning_count":0}}' > "$JSON_OUT"
    }
    """
    result = _run_bash(
        stub + gate["run"],
        workspace,
        ACTION_PATH=str(ROOT),
        RUNNER_TEMP=str(tmp_path),
        GITHUB_OUTPUT=str(tmp_path / "outputs"),
        GITHUB_WORKSPACE=str(workspace),
        GITHUB_SERVER_URL="https://example.org",
        GITHUB_REPOSITORY="org/repo",
        VIRTUAL_ENV=str(tmp_path / "caller-venv"),
        **env,
    )
    assert result.returncode == 0, result.stderr
    args = result.stdout.splitlines()
    if project == "nested/dbt project":
        assert args[args.index("--path-prefix") + 1] == project
    else:
        assert "--path-prefix" not in args
    if project == ".":
        assert {"--fail-on", "--include-downstream", "--blob-base-url"}.isdisjoint(args)
    else:
        assert args[args.index("--fail-on") + 1] == "warning"
        assert "--changed-only" in args and "--include-downstream" in args
        assert args[args.index("--blob-base-url") + 1] == "https://example.org/org/repo/blob/abc123"


@pytest.mark.parametrize(
    "code,report,expected",
    [
        (2, "", 2),
        (0, "", 2),
        (0, "{", 2),
        (0, "{}", 2),
        (0, '{"summary": {"passed": true, "error_count": 1e999, "warning_count": 0}}', 2),
        (1, "", 1),
        (0, '{"summary": {"passed": true, "error_count": 0, "warning_count": 1}}', 0),
    ],
)
def test_action_report_fallback(tmp_path: Path, code: int, report: str, expected: int) -> None:
    action = _yaml("action.yml")
    _, gate, _, enforce = action["runs"]["steps"]
    env = _input_defaults(action)
    output = tmp_path / "outputs"
    # Run the actual step with a local CLI stand-in. No packages or network required.
    stub = """
    uv() {
        [[ "$1" == run && "$2" == --project && "$3" == "$ACTION_PATH" ]] || return 90
        [[ "$4" == --locked && "$5" == --no-dev ]] || return 91
        [[ "$6" == dbt-agent-gate && "$7" == check ]] || return 92
        [[ "$UV_PROJECT_ENVIRONMENT" == "$REPORT_DIR/.venv" ]] || return 93
        if [[ -n "$REPORT" ]]; then printf '%s' "$REPORT" > "$JSON_OUT"; fi
        return "$CODE"
    }
    """
    if code == 2:
        # A rejected destination can already exist, for example an input artifact.
        (tmp_path / env["INPUT_SARIF_FILE"]).write_bytes(b"existing input")
    result = _run_bash(
        stub + gate["run"],
        tmp_path,
        ACTION_PATH=str(ROOT),
        RUNNER_TEMP=str(tmp_path),
        GITHUB_OUTPUT=str(output),
        CODE=str(code),
        REPORT=report,
        **env,
    )
    assert result.returncode == 0, result.stderr
    values = dict(line.split("=", 1) for line in output.read_text(encoding="utf-8").splitlines())
    assert values["sarif-file"] == values["markdown-file"] == ""
    if report:
        assert Path(values["json-file"]).read_text(encoding="utf-8") == report
    else:
        assert values["json-file"] == ""
    assert values["passed"] == ("true" if expected == 0 else "false")
    assert values["error-count"] == "0"
    assert values["warning-count"] == ("1" if expected == 0 else "0")
    assert values["exit-code"] == str(expected)
    enforced = _run_bash(enforce["run"], tmp_path, GATE_EXIT_CODE=values["exit-code"])
    assert enforced.returncode == expected


def test_action_pypi_version_invalid_version_and_python_fallback(tmp_path: Path) -> None:
    action = _yaml("action.yml")
    gate = action["runs"]["steps"][1]
    env = _input_defaults(action)
    env["INPUT_VERSION"] = "0.1.0"
    output = tmp_path / "outputs"
    # Simulate a runner where python3 is a broken alias and only python (or uv python) works.
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    broken_py3 = fake_bin / "python3"
    broken_py3.write_text("#!/bin/sh\nexit 127\n", encoding="utf-8")
    broken_py3.chmod(0o755)
    working_py = fake_bin / "python"
    working_py.write_text(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n', encoding="utf-8")
    working_py.chmod(0o755)
    stub = """
    uvx() {
        [[ "$1" == --from && "$2" == "dbt-agent-gate==0.1.0" ]] || return 90
        [[ "$3" == dbt-agent-gate && "$4" == check ]] || return 91
        printf '%s' '{"summary":{"passed":true,"error_count":0,"warning_count":0}}' > "$JSON_OUT"
    }
    """
    result = _run_bash(
        stub + gate["run"],
        tmp_path,
        PATH=f"{fake_bin}:{os.environ['PATH']}",
        ACTION_PATH=str(ROOT),
        RUNNER_TEMP=str(tmp_path),
        GITHUB_OUTPUT=str(output),
        **env,
    )
    assert result.returncode == 0, result.stderr
    values = dict(line.split("=", 1) for line in output.read_text(encoding="utf-8").splitlines())
    assert values["passed"] == "true" and values["exit-code"] == "0"

    # Also verify fallback to `uv run --no-project python -I` when neither python3 nor python works.
    broken_py = fake_bin / "python"
    broken_py.write_text("#!/bin/sh\nexit 127\n", encoding="utf-8")
    uv_fallback_stub = f"""
    uv() {{
        if [[ "$1" == run && "$2" == --no-project && "$3" == python ]]; then
            shift 3
            "{sys.executable}" "$@"
            return $?
        fi
        return 95
    }}
    """
    output2 = tmp_path / "outputs2"
    fallback = _run_bash(
        uv_fallback_stub + stub + gate["run"],
        tmp_path,
        PATH=f"{fake_bin}:{os.environ['PATH']}",
        ACTION_PATH=str(ROOT),
        RUNNER_TEMP=str(tmp_path),
        GITHUB_OUTPUT=str(output2),
        **env,
    )
    assert fallback.returncode == 0, fallback.stderr
    values2 = dict(line.split("=", 1) for line in output2.read_text(encoding="utf-8").splitlines())
    assert values2["passed"] == "true" and values2["exit-code"] == "0"

    # Invalid package version fails before execution with exit 2.
    invalid_env = {**env, "INPUT_VERSION": "0.1.0; echo pwn"}
    invalid = _run_bash(
        gate["run"],
        tmp_path,
        ACTION_PATH=str(ROOT),
        RUNNER_TEMP=str(tmp_path),
        GITHUB_OUTPUT=str(tmp_path / "outputs3"),
        **invalid_env,
    )
    assert invalid.returncode == 2
    assert "Invalid package version." in invalid.stderr


@pytest.mark.parametrize("rows", [8_000, 12_000])
def test_sticky_comment_ownership_and_update_errors(tmp_path: Path, rows: int) -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is needed to exercise actions/github-script")
    comment = _yaml("action.yml")["runs"]["steps"][2]
    assert comment["env"]["ALLOW_CUSTOM_BOT"] == "${{ inputs.github-token != github.token }}"
    markdown = tmp_path / "report.md"
    markdown.write_text(
        "<!-- dbt-agent-gate-comment -->\n<details open>\n<details>\n" + "📌 row\n" * rows,
        encoding="utf-8",
    )
    harness = r"""
    const assert = require('node:assert/strict')
    const context = {repo: {owner: 'org', repo: 'repo'}, issue: {number: 1}}
    const body = '<!-- dbt-agent-gate-comment -->'
    const user = {id: 1, user: {type: 'User', login: 'reader'}, body}
    const bot = {id: 2, user: {type: 'Bot', login: 'github-actions[bot]'}, body}
    const app = {id: 3, user: {type: 'Bot', login: 'custom[bot]'}, body}
    const service = {id: 4, user: {type: 'User', login: 'service'}, body}
    function verifyBody(text) {
      assert.ok(text.startsWith(body))
      assert.ok(text.length <= 64000)
      assert.ok(Buffer.byteLength(text, 'utf8') <= 64000)
      assert.ok(text.includes('📌 row\n</details>\n</details>\n> ⚠️ Report truncated'))
      assert.ok(text.includes('markdown-file') && text.includes('json-file'))
      assert.ok(!text.includes('artifact'))
    }
    async function run(comments, status, custom = false, login = null, denied = false) {
      process.env.ALLOW_CUSTOM_BOT = String(custom)
      const calls = []
      const core = {notice: () => calls.push('notice')}
      const github = {
        paginate: async () => comments,
        rest: {users: {
          getAuthenticated: async () => {
            calls.push('viewer')
            if (!login) throw {status: 403}
            return {data: {login}}
          }
        }, issues: {
          createComment: async ({body}) => {
            verifyBody(body)
            calls.push('create')
            if (denied) throw {status: 403}
          },
          updateComment: async ({comment_id, body}) => {
            verifyBody(body)
            calls.push(comment_id)
            if (status) throw {status}
          }
        }}
      }
      await (async () => {SCRIPT})()
      return calls
    }
    async function check() {
      assert.deepEqual(await run([user]), ['create'])
      assert.deepEqual(await run([user, app, bot]), [2])
      assert.deepEqual(await run([user, app], 0, true), ['viewer', 3])
      assert.deepEqual(await run([user, app, service], 0, true, 'service'), ['viewer', 4])
      assert.deepEqual(await run([user, bot], 0, true, 'service'), ['viewer', 'create'])
      assert.deepEqual(await run([app], 403, true), ['viewer', 3, 'create'])
      assert.deepEqual(await run([bot], 403), [2, 'create'])
      assert.deepEqual(await run([bot], 403, false, null, true), [2, 'create', 'notice'])
      assert.deepEqual(await run([bot], 404), [2, 'create'])
      await assert.rejects(run([bot], 500), {status: 500})
    }
    check().catch(error => { console.error(error); process.exitCode = 1 })
    """
    subprocess.run(  # noqa: S603
        [node, "-e", harness.replace("SCRIPT", comment["with"]["script"])],
        cwd=tmp_path,
        env={"MARKDOWN_FILE": str(markdown)},
        check=True,
    )


@pytest.mark.parametrize(
    "filename", ["action.yml", ".github/workflows/ci.yml", ".github/workflows/release.yml"]
)
def test_action_pins_and_no_expression_interpolation(filename: str) -> None:
    def audit(node: object) -> None:
        if isinstance(node, dict):
            for key, value in node.items():
                if key in ("run", "script"):
                    assert isinstance(value, str)
                    assert "${{" not in value, value
                if key == "uses" and not value.startswith("./"):
                    assert re.fullmatch(r"[^@\s]+@[0-9a-f]{40}", value), value
                audit(value)
        elif isinstance(node, list):
            for item in node:
                audit(item)

    audit(_yaml(filename))


@pytest.mark.parametrize("name,lint", [("ci", "lint-and-typecheck"), ("release", "verify")])
def test_workflow_checks(name: str, lint: str) -> None:
    workflow = _yaml(f".github/workflows/{name}.yml")
    assert workflow["permissions"] == {"contents": "read"}
    jobs = workflow["jobs"]
    publish = {job for job, spec in jobs.items() if "id-token" in spec.get("permissions", {})}
    assert publish == ({"testpypi-publish", "pypi-publish"} if name == "release" else set())
    checks = {step.get("run") for step in jobs[lint]["steps"]}
    assert {
        "uv sync --locked --all-extras --dev",
        "uv run ruff check .",
        "uv run ruff format --check .",
        "uv run mypy src tests scripts",
        "uv run python scripts/generate_rules_docs.py --check",
    } <= checks
    test = jobs["test"]
    assert "uv sync --locked --all-extras --dev" in {step.get("run") for step in test["steps"]}
    assert test["strategy"]["matrix"]["python-version"] == ["3.11", "3.12", "3.13"]
    assert [step["run"] for step in test["steps"][-2:]] == [
        'uv run pytest -m "not benchmark" --cov=dbt_agent_gate --cov-report=term-missing',
        "uv run pytest -m benchmark --no-cov",
    ]
    commands = [step.get("run", "") for step in jobs["build"]["steps"]]
    assert commands[commands.index("uv build") + 1] == (
        'uvx --from "twine>=7" twine check --strict dist/*'
    )
    build = "\n".join(commands)
    for required in (
        "uv build",
        "py.typed",
        "mcp/server.py",
        "demo/data",
        "standard.yml",
        "strict.yml",
        "finops.yml",
        "gdpr.yml",
        "cd /tmp",
        'uvx --from "$WHEEL" dbt-agent-gate demo --scenario clean',
    ):
        assert required in build


@pytest.mark.parametrize("name", ["ci", "release"])
def test_workflow_runs_both_fixtures(name: str) -> None:
    job = _yaml(f".github/workflows/{name}.yml")["jobs"]["action-self-test"]
    assert job["runs-on"] == "ubuntu-latest"
    clean, bad = [step for step in job["steps"] if step.get("uses") == "./"]
    for step, fixture in [(clean, "clean"), (bad, "bad_agent_pr")]:
        inputs = step["with"]
        assert inputs["working-directory"] == "examples/fintech_ledger"
        assert inputs["manifest"] == f"fixtures/{fixture}/manifest.json"
        assert inputs["catalog"] == f"fixtures/{fixture}/catalog.json"
        assert inputs["eval-suite"] == "evals/finance_golden.yml"
        assert inputs["comment-pr"] == "false"
    assert bad["continue-on-error"] is True
    assert bad["with"]["baseline-manifest"] == clean["with"]["manifest"]
    verification = job["steps"][-1]["run"]
    assert "uv run --locked --dev python" in verification
    assert "_assert_sarif_valid" in verification
    assert 'result["locations"][0]["physicalLocation"]["artifactLocation"]["uri"]' in verification
    assert '(Path(os.environ["GITHUB_WORKSPACE"]) / unquote(uri)).is_file()' in verification


def test_release_permissions_and_routing() -> None:
    workflow = _yaml(".github/workflows/release.yml")
    triggers = workflow["on"]
    assert triggers == {"push": {"tags": ["v*.*.*"]}, "workflow_dispatch": None}
    pattern = triggers["push"]["tags"][0]
    assert not fnmatchcase("v1", pattern)
    assert fnmatchcase("v1.2.3", pattern)
    jobs = workflow["jobs"]
    assert jobs["build"]["needs"] == ["verify", "test", "action-self-test"]
    assert jobs["build"]["outputs"]["is-prerelease"] == (
        "${{ steps.version-check.outputs.is-prerelease }}"
    )
    assert jobs["build"]["steps"][-1]["uses"].startswith("actions/upload-artifact@")
    for env, value in [("testpypi", "true"), ("pypi", "false")]:
        condition = f"needs.build.outputs.is-prerelease == '{value}'"
        job = jobs[f"{env}-publish"]
        assert job["needs"] == "build"
        assert job["permissions"] == {"id-token": "write"}
        assert job["environment"]["name"] == env
        assert job["if"] == (
            f"startsWith(github.ref, 'refs/tags/v') && {condition} && github.event_name == 'push'"
        )
        download, publish = job["steps"]
        assert download["uses"].startswith("actions/download-artifact@")
        assert publish["uses"].startswith("pypa/gh-action-pypi-publish@")
        url = publish.get("with", {}).get("repository-url")
        assert url == ("https://test.pypi.org/legacy/" if env == "testpypi" else None)
    release = jobs["github-release"]
    assert release["needs"] == ["build", "pypi-publish"]
    assert release["permissions"] == {"contents": "write"}
    assert release["if"] == jobs["pypi-publish"]["if"]
    assert release["steps"][-1]["uses"].startswith("softprops/action-gh-release@")
    assert release["steps"][-1]["with"] == {"generate_release_notes": True, "files": "dist/*"}


@pytest.mark.parametrize(
    "version,expected",
    [
        ("1.0.0", "false"),
        ("1.0.0.post1", "false"),
        ("1.0.0a1", "true"),
        ("1.0.0b2", "true"),
        ("1.0.0rc1", "true"),
        ("1.0.0.dev0", "true"),
        ("1.0.0a1.dev0", "true"),
        ("1.0.0.post1.dev0", "true"),
        ("1.0.0.dev", None),
        ("1.0.0bogus", None),
        ("0.1.0+local", None),
        ("1.0.0+g1234", None),
    ],
)
def test_release_compares_tag_to_wheel_metadata(
    tmp_path: Path, version: str, expected: str | None
) -> None:
    steps = _yaml(".github/workflows/release.yml")["jobs"]["build"]["steps"]
    guard = next(step for step in steps if step.get("id") == "version-check")
    assert guard["env"]["GITHUB_REF_NAME"] == "${{ github.ref_name }}"
    assert guard["env"]["GITHUB_REF_TYPE"] == "${{ github.ref_type }}"
    assert "if" not in guard
    assert steps.index({"run": "uv build"}) < steps.index(guard) < len(steps) - 1
    dist = tmp_path / "dist"
    dist.mkdir()
    with ZipFile(dist / "example.whl", "w") as archive:
        archive.writestr("example.dist-info/METADATA", f"Name: example\nVersion: {version}\n")
    output = tmp_path / "output"
    env = {"GITHUB_OUTPUT": str(output), "GITHUB_REF_TYPE": "tag"}
    valid = _run_bash(guard["run"], tmp_path, GITHUB_REF_NAME=f"v{version}", **env)
    if expected is None:
        assert valid.returncode != 0 and "Invalid PEP 440" in valid.stderr
        assert not output.exists()
        return
    assert valid.returncode == 0, valid.stderr
    assert output.read_text(encoding="utf-8") == f"is-prerelease={expected}\n"
    mismatch = _run_bash(guard["run"], tmp_path, GITHUB_REF_NAME="v1.2.4", **env)
    assert mismatch.returncode != 0
    assert "v1.2.4" in mismatch.stderr and version in mismatch.stderr
    env["GITHUB_REF_TYPE"] = "branch"
    manual = _run_bash(guard["run"], tmp_path, GITHUB_REF_NAME="main", **env)
    assert manual.returncode == 0, manual.stderr


@pytest.mark.parametrize(
    "filename",
    [
        "README.md",
        "AGENTS.md",
        "CONTRIBUTING.md",
        "SECURITY.md",
        "CODE_OF_CONDUCT.md",
        "CHANGELOG.md",
        "docs/CONFIGURATION.md",
        "docs/RULES_REFERENCE.md",
        "docs/MCP_SETUP.md",
        "docs/PORTFOLIO_CASE_STUDY.md",
        "examples/fintech_ledger/README.md",
    ],
)
def test_relative_links(filename: str) -> None:
    document = ROOT / filename
    content = document.read_text(encoding="utf-8")
    for target in re.findall(r"\]\(([^)]+)\)", content):
        url = urlsplit(target)
        if not url.scheme and not url.netloc and url.path:
            assert (document.parent / unquote(url.path)).is_file(), f"{filename} -> {target}"


def test_package_license_and_self_contained_sdist() -> None:
    config = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert config["build-system"]["requires"] == ["hatchling>=1.27"]
    project = config["project"]
    assert {"sqlglot>=30.0", "jinja2>=3.1.6"} <= set(project["dependencies"])
    assert project["license"] == "MIT" and project["license-files"] == ["LICENSE"]
    assert not any(c.startswith("License ::") for c in project["classifiers"])
    assert "readme" in project["dynamic"] and "readme" not in project
    hatch = config["tool"]["hatch"]
    assert "custom" in hatch["metadata"]["hooks"]
    includes = hatch["build"]["targets"]["sdist"]["include"]
    assert all(entry.startswith("/") for entry in includes)
    assert {
        "/src",
        "/tests",
        "/docs",
        "/examples",
        "/scripts",
        "/.github",
        "/action.yml",
        "/hatch_build.py",
        "/README.md",
        "/LICENSE",
        "/CHANGELOG.md",
        "/pyproject.toml",
        "/uv.lock",
    } <= set(includes)


@pytest.mark.parametrize(
    "version,ref", [("0.1.0", "v0.1.0"), ("1.0.0rc1", "v1.0.0rc1"), ("1.0.0", "v1.0.0")]
)
def test_pypi_readme(version: str, ref: str) -> None:
    transform = runpy.run_path(str(ROOT / "hatch_build.py"))["transform_readme_for_pypi"]
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    content = transform(readme, version=version)
    blob = f"https://github.com/KirillBudou/dbt-agent-gate/blob/{ref}"
    raw = f"https://raw.githubusercontent.com/KirillBudou/dbt-agent-gate/{ref}"
    assert "```mermaid" not in content
    assert f"[architecture diagram]({blob}/docs/assets/architecture.mmd)" in content
    assert f"]({blob}/docs/RULES_REFERENCE.md#medallion)" in content
    assert f")]({blob}/LICENSE)" in content
    for image in ("demo-clean", "demo-failure", "lineage-tree"):
        assert f"]({raw}/docs/assets/{image}.svg)" in content
    for target in re.findall(r"\]\(([^)]+)\)", content):
        assert target.startswith(("http://", "https://", "mailto:", "#")), target
    unchanged = "[web](http://example.org) [email](mailto:dev@example.org) [here](#intro)"
    assert transform(unchanged, version=version) == unchanged

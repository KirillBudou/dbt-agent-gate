"""Exercise the public command surface, streams, files and packaged offline demo."""

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import sysconfig
import xml.etree.ElementTree as ET
from collections.abc import Callable
from pathlib import Path
from zipfile import ZipFile

import jsonschema  # type: ignore[import-untyped]
import pytest
from typer.testing import CliRunner, Result

from dbt_agent_gate.cli import app
from dbt_agent_gate.models.config import BUILTIN_PRESETS, load_config
from dbt_agent_gate.models.eval_spec import load_eval_suite
from dbt_agent_gate.rules.registry import build_default_registry

from .test_sarif_schema_valid import _assert_sarif_valid

pytestmark = pytest.mark.integration

ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = ROOT / "examples" / "fintech_ledger"
CLEAN = EXAMPLE / "fixtures" / "clean" / "manifest.json"
BAD = EXAMPLE / "fixtures" / "bad_agent_pr" / "manifest.json"
CONFIG = EXAMPLE / "dbt-agent-gate.yml"
SUITE = EXAMPLE / "evals" / "finance_golden.yml"
FORMATS = ("rich", "json", "markdown", "sarif")
STAR = "SELECT * FROM {{ ref('stg_payments') }}"
COLUMNS = "SELECT payment_id FROM {{ ref('stg_payments') }}"


def _run(
    runner: CliRunner, expected: int, *args: str | Path, stdin: str = "", actions: bool = False
) -> Result:
    result = runner.invoke(
        app,
        [str(arg) for arg in args],
        input=stdin,
        env={"GITHUB_ACTIONS": "true" if actions else "false", "COLUMNS": "110"},
        catch_exceptions=False,
    )
    assert result.exit_code == expected, result.output
    if expected == 2:
        assert result.stdout_bytes == b""
        assert result.stderr.strip()
    return result


def _assert_report(text: str, fmt: str, passed: bool, rule: str) -> None:
    if fmt == "json":
        report = json.loads(text)
        assert report["summary"]["passed"] is passed
        ids = {f["rule_id"] for f in report["findings"]}
        assert (not ids) if passed else (rule in ids)
    elif fmt == "sarif":
        log = json.loads(text)
        _assert_sarif_valid(log)
        ids = {f["ruleId"] for f in log["runs"][0]["results"]}
        assert (not ids) if passed else (rule in ids)
    elif fmt == "markdown":
        assert text.startswith("<!-- dbt-agent-gate-comment -->")
        assert ("Gate Passed" if passed else "Gate Failed") in text
        if passed:
            assert "No active policy violations" in text
        else:
            assert rule in text
    else:
        assert "Pillar Scorecard" in text
        assert ("No active policy violations" if passed else "FAIL") in text
        assert (rule not in text) if passed else (rule in text)


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("manifest,code", [(CLEAN, 0), (BAD, 1)])
def test_check(cli_runner: CliRunner, fmt: str, manifest: Path, code: int) -> None:
    result = _run(
        cli_runner,
        code,
        "check",
        "--manifest",
        manifest,
        "--catalog",
        manifest.with_name("catalog.json"),
        "--config",
        CONFIG,
        "--format",
        fmt,
    )
    assert not result.stderr
    _assert_report(result.stdout, fmt, code == 0, "MED-001")
    if fmt == "json":
        report = json.loads(result.stdout)
        assert report["summary"]["models_scanned"] == 7
        assert report["summary"]["evals_executed"] == 0
    if fmt == "rich":
        assert "catalog: loaded" in result.stdout


def test_check_infers_missing_project(cli_runner: CliRunner, tmp_path: Path) -> None:
    path = tmp_path / "manifest.json"
    model = {"package_name": "shop", "raw_code": "SELECT * FROM raw.users"}
    path.write_text(json.dumps({"nodes": {"model.shop.users": model}}))
    result = _run(cli_runner, 1, "check", "--manifest", path, "--format", "json")
    report = json.loads(result.stdout)
    assert report["project_name"] == "shop"
    assert report["summary"]["models_scanned"] == 1
    assert any("inferred root package 'shop'" in warning for warning in report["parse_warnings"])
    assert "FINOPS-003" in {finding["rule_id"] for finding in report["findings"]}


def test_check_rejects_ambiguous_project(cli_runner: CliRunner, tmp_path: Path) -> None:
    path = tmp_path / "manifest.json"
    nodes = {f"model.{name}.users": {"package_name": name} for name in ("vendor", "shop")}
    path.write_text(json.dumps({"nodes": nodes}))
    result = _run(cli_runner, 2, "check", "--manifest", path)
    assert "metadata.project_name" in result.stderr and "shop, vendor" in result.stderr


@pytest.mark.parametrize("sql", ["select (", "select {{ broken("])
def test_parse_failures_exit_one(cli_runner: CliRunner, tmp_path: Path, sql: str) -> None:
    path = tmp_path / "manifest.json"
    path.write_text(
        json.dumps(
            {
                "metadata": {"project_name": "shop", "dbt_schema_version": "v12"},
                "nodes": {"model.shop.broken": {"raw_code": sql}},
            }
        )
    )
    for args in (("check-sql", "-"), ("check", "--manifest", str(path))):
        result = _run(cli_runner, 1, *args, "--format", "json", stdin=sql)
        report = json.loads(result.stdout)
        assert report["summary"]["passed"] is False
        assert report["summary"]["parse_error_count"] == 1
        assert report["parse_warnings"]


def test_benign_parse_warnings_pass(cli_runner: CliRunner, manifest_dir: Path) -> None:
    for args in (
        ("check-sql", "-"),
        (
            "check",
            "--manifest",
            str(manifest_dir / "manifest_v13_future.json"),
            "--packs",
            "finops",
            "--select",
            "stg_orders",
        ),
    ):
        result = _run(cli_runner, 0, *args, "--format", "json", stdin="select {{ mystery() }}")
        report = json.loads(result.stdout)
        assert report["parse_warnings"]
        assert report["summary"]["passed"] and report["summary"]["parse_error_count"] == 0


@pytest.mark.parametrize("override", ["FINOP-003: {}", "MED-003: {params: {allow_tables: null}}"])
def test_invalid_rule_overrides_exit_two(
    cli_runner: CliRunner, tmp_path: Path, override: str
) -> None:
    path = tmp_path / "config.yml"
    path.write_text(f"rules:\n  {override}\n")
    result = _run(cli_runner, 2, "check-sql", "-", "--config", path, stdin="select 1")
    assert override.split(":")[0] in result.stderr


def test_check_select_pack_preset_and_threshold(cli_runner: CliRunner) -> None:
    args = (
        "check",
        "--manifest",
        BAD,
        "--select",
        "fct_daily_net_revenue",
        "--packs",
        "finops",
        "--format",
        "json",
    )
    report = json.loads(_run(cli_runner, 0, *args).stdout)
    assert report["summary"]["models_scanned"] == 1
    assert [f["rule_id"] for f in report["findings"]] == ["FINOPS-004"]
    failed = json.loads(_run(cli_runner, 1, *args, "--fail-on", "warning").stdout)
    assert failed["summary"]["fail_on"] == "warning"
    assert not failed["summary"]["passed"]
    strict = json.loads(_run(cli_runner, 1, *args, "--preset", "strict").stdout)
    assert strict["findings"][0]["severity"] == "error"


def test_check_changed_only(
    cli_runner: CliRunner, git_repo: Callable[[str], Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(git_repo("models/staging/stg_stripe_payments.sql"))
    args = (
        "check",
        "--manifest",
        BAD,
        "--changed-only",
        "--base-ref",
        "HEAD~1",
        "--eval-suite",
        SUITE,
        "--format",
        "json",
    )
    direct = json.loads(_run(cli_runner, 0, *args).stdout)
    assert direct["summary"]["models_scanned"] == 1
    assert direct["summary"]["evals_executed"] == 0
    downstream = json.loads(_run(cli_runner, 1, *args, "--include-downstream").stdout)
    assert downstream["summary"]["models_scanned"] == 4
    assert downstream["summary"]["evals_executed"] == 4
    assert {f["model_name"] for f in downstream["findings"]} == {
        "fct_ledger_entries",
        "fct_daily_net_revenue",
    }
    empty = json.loads(_run(cli_runner, 0, *args, "--select", "dim_customers").stdout)
    assert empty["summary"]["models_scanned"] == empty["summary"]["evals_executed"] == 0
    assert empty["summary"]["sources_scanned"] == 0


def test_check_changed_only_no_matching_files(
    cli_runner: CliRunner, git_repo: Callable[[str], Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(git_repo("docs/notes.yml"))
    result = _run(
        cli_runner,
        0,
        "check",
        "--manifest",
        BAD,
        "--changed-only",
        "--base-ref",
        "HEAD~1",
        "--format",
        "json",
    )
    assert json.loads(result.stdout)["summary"]["models_scanned"] == 0


def test_check_glob_and_eval_suite(cli_runner: CliRunner) -> None:
    result = _run(
        cli_runner,
        1,
        "check",
        "--manifest",
        BAD,
        "--format",
        "json",
        "--eval",
        "--eval-suite",
        SUITE,
        "--select",
        "fct_daily_*",
        "--packs",
        "medallion,finops",
    )
    report = json.loads(result.stdout)
    assert report["summary"]["evals_executed"] == 4
    assert {f["pillar"] for f in report["findings"]} == {"eval", "finops", "medallion"}


@pytest.mark.parametrize("fmt", ["rich", "markdown"])
def test_check_show_suppressed(cli_runner: CliRunner, tmp_path: Path, fmt: str) -> None:
    manifest = json.loads(BAD.read_text(encoding="utf-8"))
    model = manifest["nodes"]["model.fintech_ledger.dim_customers"]
    directive = '-- dbt-agent-gate: ignore-file[FINOPS-003] reason="approved fixture"\n'
    model["raw_code"] = directive + model["raw_code"]
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    args = (
        "check",
        "--manifest",
        path,
        "--select",
        "dim_customers",
        "--packs",
        "finops",
        "--format",
        fmt,
    )
    assert "Suppressed Findings" not in _run(cli_runner, 0, *args).stdout
    shown = _run(cli_runner, 0, *args, "--show-suppressed").stdout
    assert "Suppressed Findings" in shown and "approved fixture" in shown


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("manifest,code", [(CLEAN, 0), (BAD, 1)])
def test_eval(cli_runner: CliRunner, fmt: str, manifest: Path, code: int) -> None:
    result = _run(
        cli_runner,
        code,
        "eval",
        "--manifest",
        manifest,
        "--suite",
        SUITE,
        "--format",
        fmt,
        "--fail-on",
        "warning",
    )
    _assert_report(result.stdout, fmt, code == 0, "EVAL-001")
    if fmt == "json":
        report = json.loads(result.stdout)
        assert report["summary"]["evals_executed"] == 4
        assert all(f["pillar"] == "eval" for f in report["findings"])


def test_eval_select_assertion_ids(cli_runner: CliRunner) -> None:
    result = _run(
        cli_runner,
        1,
        "eval",
        "--manifest",
        BAD,
        "--suite",
        SUITE,
        "--select",
        "net_revenue_total,daily_revenue_grain",
        "--format",
        "json",
    )
    report = json.loads(result.stdout)
    assert report["summary"]["evals_executed"] == 2
    assert [f["rule_id"] for f in report["findings"]] == ["EVAL-001", "EVAL-002"]


@pytest.mark.parametrize("command,option", [("check", "--eval-suite"), ("eval", "--suite")])
def test_baseline(cli_runner: CliRunner, command: str, option: str) -> None:
    result = _run(
        cli_runner,
        1,
        command,
        "--manifest",
        BAD,
        option,
        SUITE,
        "--baseline-manifest",
        CLEAN,
        "--format",
        "json",
    )
    report = json.loads(result.stdout)
    assert report["summary"]["evals_executed"] == 5
    drift = next(f for f in report["findings"] if f["rule_id"] == "EVAL-005")
    assert drift["metadata"]["row_counts"] == [3, 4]
    assert any(f["pillar"] != "eval" for f in report["findings"]) == (command == "check")


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("use_file", [True, False])
@pytest.mark.parametrize("sql,code", [(COLUMNS, 0), (STAR, 1)])
def test_check_sql(
    cli_runner: CliRunner, tmp_path: Path, fmt: str, use_file: bool, sql: str, code: int
) -> None:
    path = tmp_path / "draft #1.sql"
    if use_file:
        path.write_text(sql, encoding="utf-8")
    result = _run(
        cli_runner,
        code,
        "check-sql",
        path if use_file else "-",
        "--config",
        CONFIG,
        "--layer",
        "marts",
        "--model-name",
        "draft",
        "--format",
        fmt,
        stdin="" if use_file else sql,
    )
    _assert_report(result.stdout, fmt, code == 0, "FINOPS-003")
    if code and fmt == "json":
        finding = json.loads(result.stdout)["findings"][0]
        assert finding["model_name"] == "draft"
        assert finding["location"]["file_path"] == (path.name if use_file else "draft.sql")
    if code and fmt == "sarif":
        result_data = json.loads(result.stdout)["runs"][0]["results"][0]
        physical = result_data["locations"][0]["physicalLocation"]
        assert physical["artifactLocation"]["uri"] == (
            "draft%20%231.sql" if use_file else "draft.sql"
        )


def test_sql_relative_path_layer_and_materialization(
    cli_runner: CliRunner, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    sql = Path("models/marts/ledger.sql")
    sql.parent.mkdir(parents=True)
    sql.write_text(STAR, encoding="utf-8")
    args = ("check-sql", sql, "--packs", "finops", "--format", "json")
    _run(cli_runner, 0, *args, "--layer", "staging")
    _run(cli_runner, 2, *args, "--materialized", "incrementall")
    result = _run(cli_runner, 1, *args, "--layer", "marts", "--materialized", " INCREMENTAL ")
    findings = json.loads(result.stdout)["findings"]
    assert {f["rule_id"] for f in findings} == {"FINOPS-001", "FINOPS-003"}
    assert {f["location"]["file_path"] for f in findings} == {sql.as_posix()}


def test_check_sql_with_manifest_and_catalog(cli_runner: CliRunner) -> None:
    clean_catalog = EXAMPLE / "fixtures" / "clean" / "catalog.json"
    raw_pii_sql = "SELECT email FROM {{ source('raw_kyc', 'customers') }}"
    result = _run(
        cli_runner,
        1,
        "check-sql",
        "-",
        "--manifest",
        CLEAN,
        "--config",
        CONFIG,
        "--layer",
        "marts",
        "--format",
        "json",
        stdin=raw_pii_sql,
    )
    report = json.loads(result.stdout)
    assert {f["rule_id"] for f in report["findings"]} == {
        "MED-001",
        "MED-002",
        "PII-001",
        "PII-002",
    }

    star_pii_sql = "SELECT * FROM {{ ref('stg_kyc_customers') }}"
    with_catalog = _run(
        cli_runner,
        1,
        "check-sql",
        "-",
        "--manifest",
        CLEAN,
        "--catalog",
        clean_catalog,
        "--config",
        CONFIG,
        "--layer",
        "marts",
        "--format",
        "json",
        stdin=star_pii_sql,
    )
    catalog_report = json.loads(with_catalog.stdout)
    pii_columns = {
        f["metadata"]["column"] for f in catalog_report["findings"] if f["rule_id"] == "PII-002"
    }
    assert pii_columns == {"EMAIL", "IBAN"}

    rich_out = _run(
        cli_runner,
        1,
        "check-sql",
        "-",
        "--manifest",
        CLEAN,
        "--catalog",
        clean_catalog,
        "--format",
        "rich",
        stdin=raw_pii_sql,
    ).stdout
    assert "catalog: loaded" in rich_out

    missing_manifest = _run(
        cli_runner, 2, "check-sql", "-", "--catalog", clean_catalog, stdin=COLUMNS
    )
    assert "--catalog requires --manifest" in missing_manifest.stderr

    bad_manifest = _run(
        cli_runner, 2, "check-sql", "-", "--manifest", "missing.json", stdin=COLUMNS
    )
    assert "missing.json" in bad_manifest.stderr


@pytest.mark.parametrize(
    "actions,flags,emit",
    [
        (False, (), False),
        (False, ("--github-annotations",), True),
        (True, (), True),
        (True, ("--no-github-annotations",), False),
    ],
)
def test_annotations(
    cli_runner: CliRunner, actions: bool, flags: tuple[str, ...], emit: bool
) -> None:
    result = _run(
        cli_runner, 1, "check", "--manifest", BAD, "--format", "rich", *flags, actions=actions
    )
    assert ("::error file=" in result.stdout) == emit
    assert ("::warning file=" in result.stdout) == emit
    assert not result.stderr


@pytest.mark.parametrize("fmt", ["json", "sarif", "markdown"])
@pytest.mark.parametrize("explicit", [True, False, None])
def test_machine_streams(
    cli_runner: CliRunner, fmt: str, explicit: bool | None, tmp_path: Path
) -> None:
    flags = {True: ("--github-annotations",), False: ("--no-github-annotations",), None: ()}
    args = ("check-sql", "-", "--format", fmt, *flags[explicit])
    result = _run(cli_runner, 1, *args, actions=True, stdin=STAR)
    _assert_report(result.stdout, fmt, False, "FINOPS-003")
    assert "::error" not in result.stdout
    assert result.stderr.startswith("::error file=stdin_model.sql,") == (explicit is True)
    out = tmp_path / f"report.{fmt}"
    saved = _run(cli_runner, 1, *args, "--output", out, actions=True, stdin=STAR)
    assert saved.stdout.startswith("::error file=stdin_model.sql,") == (explicit is not False)
    assert not saved.stderr
    _assert_report(out.read_text(encoding="utf-8"), fmt, False, "FINOPS-003")


def test_check_markdown_redirect_and_json_file(cli_runner: CliRunner, tmp_path: Path) -> None:
    args = ("check", "--manifest", BAD)
    md = _run(cli_runner, 1, *args, "--format", "markdown", actions=True)
    _assert_report(md.stdout, "markdown", False, "MED-001")
    assert "::error" not in md.stdout and "::warning" not in md.stdout
    assert not md.stderr

    out = tmp_path / "file.json"
    saved = _run(cli_runner, 1, *args, "--format", "json", "--output", out, "--github-annotations")
    assert "::error file=" in saved.stdout and "::warning file=" in saved.stdout
    assert not saved.stderr
    _assert_report(out.read_text(encoding="utf-8"), "json", False, "MED-001")


REPORT_COMMANDS = [
    ("check", "--manifest", BAD),
    ("eval", "--manifest", BAD, "--suite", SUITE),
    ("check-sql", "-"),
]


@pytest.mark.parametrize("args", REPORT_COMMANDS)
def test_repository_report_options(cli_runner: CliRunner, args: tuple[str | Path, ...]) -> None:
    base = "https://example.org/owner/repo/blob/abc"
    options = ("--path-prefix", r".\dbt\my project/", "--blob-base-url", base)
    md = _run(
        cli_runner, 1, *args, *options, "--format", "markdown", "--github-annotations", stdin=STAR
    )
    assert "[`dbt/my project/" in md.stdout
    assert f"]({base}/dbt/my%20project/" in md.stdout
    assert "file=dbt/my project/" in md.stderr
    sarif = _run(cli_runner, 1, *args, *options, "--format", "sarif", stdin=STAR)
    results = json.loads(sarif.stdout)["runs"][0]["results"]
    assert results
    for result in results:
        uri = result["locations"][0]["physicalLocation"]["artifactLocation"]["uri"]
        assert uri.startswith("dbt/my%20project/")


@pytest.mark.parametrize("args", REPORT_COMMANDS)
@pytest.mark.parametrize(
    "option,value",
    [
        ("--path-prefix", "/root"),
        ("--path-prefix", r"C:\project"),
        ("--path-prefix", "dbt/../project"),
        ("--blob-base-url", "file:///repo"),
        ("--blob-base-url", "https://"),
        ("--blob-base-url", "https://github.com/org/repo/blob/main?plain=1"),
        ("--blob-base-url", "https://github.com/org/repo/blob/main#frag"),
    ],
)
def test_invalid_repository_report_options(
    cli_runner: CliRunner, args: tuple[str | Path, ...], option: str, value: str
) -> None:
    result = _run(cli_runner, 2, *args, option, value, stdin=STAR)
    assert option in result.stderr


@pytest.mark.parametrize(
    "target,column",
    [
        ("dim_customers", None),
        ("dim_customers.customer_email", "CUSTOMER_EMAIL"),
        ("model.fintech_ledger.dim_customers", None),
        ("model.fintech_ledger.dim_customers.iban", "IBAN"),
    ],
)
@pytest.mark.parametrize("fmt", ["rich", "json"])
def test_lineage(cli_runner: CliRunner, target: str, column: str | None, fmt: str) -> None:
    result = _run(
        cli_runner,
        0,
        "lineage",
        target,
        "--manifest",
        BAD,
        "--catalog",
        BAD.with_name("catalog.json"),
        "--config",
        CONFIG,
        "--format",
        fmt,
    )
    if fmt == "json":
        data = json.loads(result.stdout)
        assert data["model_id"] == "model.fintech_ledger.dim_customers"
        columns = {c["column"]: c for c in data["columns"]}
        if column:
            assert set(columns) == {column}
        else:
            assert {"IBAN", "CUSTOMER_EMAIL"} <= columns.keys()
        if "CUSTOMER_EMAIL" in columns:
            email = columns["CUSTOMER_EMAIL"]
            assert email["is_pii"] and not email["is_masked"]
            assert len(email["hops"]) == 3
    else:
        assert "DIM_CUSTOMERS" in result.stdout
        assert ("CUSTOMER_EMAIL" in result.stdout) == (column != "IBAN")
        assert ("IBAN" in result.stdout) == (column != "CUSTOMER_EMAIL")


@pytest.mark.parametrize("fmt", ["json", "markdown", "table"])
def test_rules(cli_runner: CliRunner, tmp_path: Path, fmt: str) -> None:
    args = ("rules", "--format", fmt)
    text = _run(cli_runner, 0, *args).stdout
    ids = {r.rule_id for r in build_default_registry().list_metadata()}
    assert len(ids) == 24
    assert all(rule_id in text for rule_id in ids)
    if fmt == "json":
        assert [r["id"] for r in json.loads(text)["rules"]] == sorted(ids)
    if fmt == "markdown":
        assert text.startswith("# dbt-agent-gate Rules")
    path = tmp_path / fmt
    assert _run(cli_runner, 0, *args, "--output", path).stdout_bytes == b""
    assert path.read_text(encoding="utf-8") == text


@pytest.mark.parametrize("pack,count", [("medallion", 5), ("pii", 5), ("finops", 8), ("eval", 6)])
def test_rules_by_pack(cli_runner: CliRunner, pack: str, count: int) -> None:
    result = _run(cli_runner, 0, "rules", "--pack", pack, "--format", "json")
    rules = json.loads(result.stdout)["rules"]
    assert len(rules) == count
    assert {r["pillar"] for r in rules} == {pack}


@pytest.mark.parametrize("preset", BUILTIN_PRESETS)
def test_init(cli_runner: CliRunner, tmp_path: Path, preset: str) -> None:
    directory = tmp_path / "project"
    args = ("init", "--dir", directory, "--preset", preset)
    config = directory / "dbt-agent-gate.yml"
    suite = directory / "evals" / "golden.yml"
    _run(cli_runner, 0, *args)
    assert load_config(config) == load_config(preset=preset)
    assert load_eval_suite(suite).assertions == ()
    assert "--force" in _run(cli_runner, 2, *args).stderr
    suite.write_text("keep this", encoding="utf-8")
    config.unlink()
    assert "--force" in _run(cli_runner, 2, *args).stderr
    assert suite.read_text(encoding="utf-8") == "keep this"
    assert not config.exists()
    _run(cli_runner, 0, *args, "--force")
    assert load_config(config) == load_config(preset=preset)
    assert load_eval_suite(suite).name


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("scenario,code", [("clean", 0), ("bad-agent-pr", 1), ("compare", 1)])
def test_demo(cli_runner: CliRunner, fmt: str, scenario: str, code: int) -> None:
    result = _run(cli_runner, code, "demo", "--scenario", scenario, "--format", fmt)
    assert result.stderr_bytes == b""
    _assert_report(result.stdout, fmt, code == 0, "EVAL-001")
    if fmt == "sarif":
        log = json.loads(result.stdout)
        assert log["version"] == "2.1.0"
        run = log["runs"][0]
        results = run["results"]
        if scenario == "clean":
            assert results == []
        else:
            assert {r["properties"]["pillar"] for r in results} == {
                "medallion",
                "pii",
                "finops",
                "eval",
            }
            assert all(r["locations"][0]["physicalLocation"] for r in results)
            rules = {rule["id"]: rule for rule in run["tool"]["driver"]["rules"]}
            assert rules["FINOPS-002"]["properties"]["security-severity"] == "7.0"
        assert any(r["ruleId"] == "EVAL-005" for r in results) == (scenario == "compare")
    elif fmt == "json":
        report = json.loads(result.stdout)
        assert report["summary"]["evals_executed"] == (5 if scenario == "compare" else 4)
    elif scenario == "compare":
        assert "EVAL-005" in result.stdout and "41.88" in result.stdout
    elif scenario == "clean":
        assert "4/4 passed" in result.stdout


@pytest.mark.parametrize(
    "args,fmt,code,marker",
    [
        (("check", "--manifest", BAD), "rich", 1, "MED-001"),
        (("eval", "--manifest", BAD, "--suite", SUITE), "markdown", 1, "EVAL-001"),
        (("demo",), "sarif", 1, "PII-001"),
        (("check-sql", "-"), "json", 1, "FINOPS-003"),
        (("lineage", "dim_customers", "--manifest", BAD), "rich", 0, "CUSTOMER_EMAIL"),
        (("lineage", "dim_customers", "--manifest", BAD), "json", 0, "CUSTOMER_EMAIL"),
    ],
)
def test_output_and_svg(
    cli_runner: CliRunner,
    tmp_path: Path,
    args: tuple[str | Path, ...],
    fmt: str,
    code: int,
    marker: str,
) -> None:
    path = tmp_path / "out" / fmt
    svg = tmp_path / "graphics" / "report.svg"
    result = _run(
        cli_runner, code, *args, "--output", path, "--format", fmt, "--export-svg", svg, stdin=STAR
    )
    assert result.stdout_bytes == result.stderr_bytes == b""
    text = path.read_text(encoding="utf-8")
    assert marker in text
    if fmt in ("json", "sarif"):
        assert json.loads(text)
    image = ET.parse(svg).getroot()  # noqa: S314 - generated locally by Rich
    assert image.tag == "{http://www.w3.org/2000/svg}svg"
    assert marker in "".join(image.itertext())


@pytest.mark.parametrize("target", ["eval", "config"])
def test_schema(cli_runner: CliRunner, tmp_path: Path, target: str) -> None:
    args = ("schema", "--target", target)
    result = _run(cli_runner, 0, *args, actions=True)
    schema = json.loads(result.stdout)
    assert schema["$defs"] and schema["properties"]
    assert ("assertions" if target == "eval" else "rules") in schema["properties"]
    jsonschema.Draft202012Validator.check_schema(schema)
    path = tmp_path / f"{target}.json"
    assert _run(cli_runner, 0, *args, "--output", path).stdout_bytes == b""
    assert path.read_text(encoding="utf-8") == result.stdout


@pytest.mark.parametrize("extra_present", [True, False])
def test_mcp_unavailable(
    cli_runner: CliRunner, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, extra_present: bool
) -> None:
    original = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name: (
            (original("sys") if extra_present else None) if name == "mcp" else original(name)
        ),
    )
    result = _run(cli_runner, 2, "mcp", "--workspace-root", tmp_path, "--config", CONFIG)
    assert result.stdout_bytes == b""
    assert "MCP" in result.stderr
    assert ("Upgrade" if extra_present else "pip install") in result.stderr


@pytest.mark.parametrize(
    "args,message",
    [
        (("check", "--manifest", "missing.json"), "missing.json"),
        (("check", "--manifest", BAD.with_name("catalog.json")), "--catalog"),
        (("check", "--manifest", CLEAN, "--catalog", "missing.json"), "missing.json"),
        (("check", "--manifest", CLEAN, "--config", "missing.yml"), "missing.yml"),
        (("check", "--manifest", CLEAN, "--eval"), "--eval-suite"),
        (("check", "--manifest", BAD, "--baseline-manifest", CLEAN), "--eval-suite"),
        (("check", "--manifest", CLEAN, "--packs", "unknown"), "unknown"),
        (("check", "--manifest", CLEAN, "--select", "dim_customers,typo"), "matched no models"),
        (("check", "--manifest", CLEAN, "--select", " "), "selector"),
        (("eval", "--manifest", CLEAN, "--suite", SUITE, "--select", ""), "selector"),
        (
            ("eval", "--manifest", CLEAN, "--suite", SUITE, "--select", "net_revenue_total,typo"),
            "matched no assertions",
        ),
        (("eval", "--manifest", BAD), "suite"),
        (("eval", "--manifest", BAD, "--suite", "missing.yml"), "missing.yml"),
        (("check-sql", "missing.sql"), "missing.sql"),
        (("check-sql", "-", "--config", "missing.yml"), "missing.yml"),
        (("check-sql", "-"), "Expected SQL"),
        (("lineage", "unknown", "--manifest", CLEAN), "Available models"),
        (("lineage", "dim_customers.unknown", "--manifest", CLEAN), "Available columns"),
        (("lineage", "dim_customers", "--manifest", "missing.json"), "missing.json"),
        (("rules", "--pack", "unknown"), "Unknown pack"),
        (("init", "--preset", "unknown"), "Unknown preset"),
        (("demo", "--scenario", "unknown"), "unknown"),
        (("schema", "--target", "unknown"), "unknown"),
    ],
)
def test_usage_errors(
    cli_runner: CliRunner,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    args: tuple[str | Path, ...],
    message: str,
) -> None:
    monkeypatch.chdir(tmp_path)
    result = _run(cli_runner, 2, *args)
    assert message in result.stderr


@pytest.mark.parametrize("fmt", FORMATS)
def test_invalid_eval_paths(cli_runner: CliRunner, tmp_path: Path, fmt: str) -> None:
    suite = tmp_path / "invalid.yml"
    suite.write_text("name: invalid\nfixtures_dir: ../outside\n", encoding="utf-8")
    result = _run(cli_runner, 2, "eval", "--manifest", CLEAN, "--suite", suite, "--format", fmt)
    assert "fixtures_dir" in result.stderr


@pytest.mark.parametrize("flag", ["--output", "--export-svg"])
def test_output_errors(cli_runner: CliRunner, tmp_path: Path, flag: str) -> None:
    result = _run(cli_runner, 2, "check-sql", "-", "--format", "json", flag, tmp_path, stdin=STAR)
    assert "Cannot write" in result.stderr


def test_reject_colliding_output_paths(cli_runner: CliRunner, tmp_path: Path) -> None:
    path = tmp_path / "report"
    result = _run(
        cli_runner, 2, "check-sql", "-", "--output", path, "--export-svg", path, stdin=COLUMNS
    )
    assert "different file paths" in result.stderr
    assert not path.exists()


def test_lineage_rejects_ambiguous_short_names(cli_runner: CliRunner, tmp_path: Path) -> None:
    manifest = json.loads(BAD.read_text(encoding="utf-8"))
    uid = "model.extra.dim_customers"
    manifest["nodes"][uid] = {
        **manifest["nodes"]["model.fintech_ledger.dim_customers"],
        "unique_id": uid,
        "package_name": "extra",
        "schema": "EXTRA",
        "alias": "dim_other",
    }
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    error = _run(cli_runner, 2, "lineage", "dim_customers.iban", "--manifest", path)
    assert "Ambiguous" in error.stderr and uid in error.stderr
    result = _run(cli_runner, 0, "lineage", f"{uid}.iban", "--manifest", path, "--format", "json")
    assert json.loads(result.stdout)["model_id"] == uid


def test_demo_from_offline_wheel(tmp_path: Path) -> None:
    uv = shutil.which("uv")
    assert uv is not None, "Offline wheel verification requires uv"
    subprocess.run(  # noqa: S603
        [uv, "build", "--offline", "--wheel", "--out-dir", str(tmp_path)],
        cwd=ROOT,
        check=True,
    )
    (wheel,) = tmp_path.glob("*.whl")
    unpacked = tmp_path / "wheel"
    with ZipFile(wheel) as archive:
        archive.extractall(unpacked)
    # -S skips editable-install .pth files. Include only the wheel and dependency
    # directories, never the inherited PYTHONPATH or the repository's src tree.
    paths = [str(unpacked), sysconfig.get_path("purelib"), sysconfig.get_path("platlib")]
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(dict.fromkeys(paths)),
        "GITHUB_ACTIONS": "false",
        "UV_OFFLINE": "1",
    }
    python = [sys.executable, "-S"]
    probe = subprocess.run(  # noqa: S603
        [
            *python,
            "-c",
            "import dbt_agent_gate, sys; "
            "from dbt_agent_gate.models.config import BUILTIN_PRESETS, load_config; "
            "print(dbt_agent_gate.__file__); print(sys.path); "
            "print([load_config(preset=p).extends for p in BUILTIN_PRESETS])",
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        check=True,
        text=True,
    )
    assert Path(probe.stdout.splitlines()[0]).resolve().is_relative_to(unpacked.resolve())
    assert str(ROOT / "src") not in probe.stdout
    for preset in BUILTIN_PRESETS:
        assert f"builtin:{preset}" in probe.stdout
    for scenario, code in (("clean", 0), ("bad-agent-pr", 1)):
        result = subprocess.run(  # noqa: S603
            [*python, "-m", "dbt_agent_gate", "demo", "--scenario", scenario, "--format", "json"],
            cwd=tmp_path,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == code, result.stderr
        assert not result.stderr
        _assert_report(result.stdout, "json", code == 0, "EVAL-001")
        assert json.loads(result.stdout)["summary"]["evals_executed"] == 4


@pytest.mark.parametrize("command", [("check", "--manifest", CLEAN), ("check-sql", "-")])
@pytest.mark.parametrize("absolute", [True, False])
def test_config_extends_boundary(
    cli_runner: CliRunner, tmp_path: Path, command: tuple[str | Path, ...], absolute: bool
) -> None:
    folder = tmp_path / "project"
    folder.mkdir()
    parent = tmp_path / "outside.yml"
    parent.write_text("fail_on: warning")
    config = folder / "gate.yml"
    ref = str(parent) if absolute else "../outside.yml"
    config.write_text(f"extends: ['{ref}']")
    result = _run(cli_runner, 2, *command, "--config", config, stdin=COLUMNS)
    assert "escapes allowed root" in result.stderr

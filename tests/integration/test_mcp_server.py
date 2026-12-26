"""Exercise the optional MCP interface through real stdio pipes and the server factory."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import shutil
import subprocess
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest
import yaml
from typer.testing import CliRunner

from dbt_agent_gate import __version__
from dbt_agent_gate.cli import app

if TYPE_CHECKING:
    from mcp.client.session import ClientSession

pytestmark = pytest.mark.integration

EXAMPLE = Path(__file__).resolve().parents[2] / "examples" / "fintech_ledger"
BAD = "fixtures/bad_agent_pr/manifest.json"
CLEAN = "fixtures/clean/manifest.json"
SUITE = "evals/finance_golden.yml"
CONFIG = "dbt-agent-gate.yml"
CATALOG_URI = "dbt-agent-gate://rules/catalog"
PRESETS_URI = "dbt-agent-gate://presets"


@pytest.mark.parametrize("ref", ["/etc/passwd", "../../../../secret"])
def test_default_mcp_root_blocks_extends_before_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ref: str
) -> None:
    pytest.importorskip("mcp")
    from dbt_agent_gate.mcp.server import create_mcp_server
    from dbt_agent_gate.models.config import ConfigError

    config = tmp_path / "gate.yml"
    config.write_text(f'extends: ["{ref}"]')
    read_text = Path.read_text

    def guarded_read(path: Path, *args: Any, **kwargs: Any) -> str:
        assert path != (config.parent / ref).resolve()
        return read_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", guarded_read)
    with pytest.raises(ConfigError, match="escapes allowed root"):
        create_mcp_server(config_path=config)


@asynccontextmanager
async def _session(
    transport: str, root: Path, config: Path | None = None
) -> AsyncIterator[ClientSession]:
    pytest.importorskip("mcp")
    from mcp.client.session import ClientSession
    from mcp.client.stdio import StdioServerParameters, stdio_client

    if transport == "memory":
        from mcp.client import Client

        from dbt_agent_gate.mcp.server import create_mcp_server

        async with Client(create_mcp_server(root, config)) as connection:
            yield connection.session
        return

    options = ["--config", str(config)] if config is not None else []
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "dbt_agent_gate", "mcp", "--workspace-root", str(root), *options],
    )
    errors: list[Exception] = []

    async def capture_errors(message: object) -> None:
        # The SDK can deliver a malformed stdout line separately from a successful response.
        if isinstance(message, Exception):
            errors.append(message)

    async with (
        stdio_client(params) as streams,
        ClientSession(*streams, message_handler=capture_errors, read_timeout_seconds=20) as client,
    ):
        info = (await client.initialize()).server_info
        assert (info.name, info.version) == ("dbt-agent-gate", __version__)
        assert not errors
        yield client
    assert not errors


async def _call(client: ClientSession, name: str, **args: Any) -> dict[str, Any]:
    result = await client.call_tool(name, args)
    assert not result.is_error, result.content
    assert isinstance(result.structured_content, dict)
    json.dumps(result.structured_content, allow_nan=False)
    return result.structured_content


async def _error(client: ClientSession, name: str, expected: str, **args: Any) -> None:
    from mcp.types import TextContent

    result = await client.call_tool(name, args)
    assert result.is_error
    assert isinstance(result.content[0], TextContent)
    assert expected in result.content[0].text


async def _discovery(client: ClientSession) -> None:
    from mcp.types import TextResourceContents

    assert {tool.name for tool in (await client.list_tools()).tools} == {
        "gate_check_project",
        "gate_check_sql",
        "gate_trace_pii_lineage",
        "gate_run_evals",
        "gate_list_rules",
    }
    resources = (await client.list_resources()).resources
    assert {item.uri for item in resources} == {CATALOG_URI, PRESETS_URI}
    data = {}
    for item in resources:
        (content,) = (await client.read_resource(item.uri)).contents
        assert isinstance(content, TextResourceContents)
        assert content.mime_type == item.mime_type == "application/json"
        data[item.uri] = json.loads(content.text)
    assert len(data[CATALOG_URI]["rules"]) == 24
    assert await _call(client, "gate_list_rules") == data[CATALOG_URI]
    presets = data[PRESETS_URI]
    assert set(presets) == {"standard", "strict", "finops", "gdpr"}
    for preset in presets.values():
        assert yaml.safe_load(preset["yaml"]) == preset["parsed"]
        assert preset["parsed"]["version"] == 1
    rules = (await _call(client, "gate_list_rules", pack="finops"))["rules"]
    assert len(rules) == 8
    assert all(rule["pillar"] == "finops" for rule in rules)


async def _static_checks(client: ClientSession) -> None:
    clean = await _call(
        client,
        "gate_check_project",
        manifest_path=str(EXAMPLE / CLEAN),
        catalog_path="fixtures/clean/catalog.json",
        config_path=CONFIG,
    )
    assert clean["summary"]["passed"] and clean["findings"] == []
    bad = await _call(
        client,
        "gate_check_project",
        manifest_path=BAD,
        catalog_path="fixtures/bad_agent_pr/catalog.json",
    )
    assert not bad["summary"]["passed"]
    assert {"PII-001", "MED-001", "FINOPS-002"} <= {f["rule_id"] for f in bad["findings"]}
    selected = await _call(
        client,
        "gate_check_project",
        manifest_path=BAD,
        models=["dim_customers"],
        packs=["pii"],
    )
    assert selected["summary"]["models_scanned"] == 1
    assert {f["pillar"] for f in selected["findings"]} == {"pii"}

    sql = await _call(client, "gate_check_sql", sql="select * from raw.users", manifest_path=CLEAN)
    assert sql["passed"] is sql["summary"]["passed"] is False
    assert "FINOPS-003" in {f["rule_id"] for f in sql["findings"]}
    assert sql["parse_warnings"] == []
    assert (await _call(client, "gate_check_sql", sql="select 1 as id"))["passed"]
    malformed = await _call(client, "gate_check_sql", sql="select (")
    assert not malformed["passed"] and malformed["summary"]["parse_error_count"] == 1
    incremental = await _call(
        client, "gate_check_sql", sql="select 1", materialized=" INCREMENTAL "
    )
    assert [f["rule_id"] for f in incremental["findings"]] == ["FINOPS-001"]

    for query, layer, expected in (
        (
            "select email from {{ source('raw_kyc','customers') }}",
            "marts",
            {"MED-001", "MED-002", "PII-001", "PII-002"},
        ),
        ("select email from {{ ref('stg_kyc_customers') }}", "staging", {"MED-002", "PII-001"}),
        ("select email from {{ ref('stg_kyc_customers') }}", "marts", {"PII-001", "PII-002"}),
    ):
        draft = await _call(client, "gate_check_sql", sql=query, layer=layer, manifest_path=CLEAN)
        assert {f["rule_id"] for f in draft["findings"]} == expected
        assert not draft["passed"] and draft["summary"]["models_scanned"] == 1

    lineage = await _call(
        client,
        "gate_trace_pii_lineage",
        manifest_path=BAD,
        model_name="dim_customers",
        column_name="customer_email",
        catalog_path="fixtures/bad_agent_pr/catalog.json",
    )
    assert lineage["model"] == "model.fintech_ledger.dim_customers"
    assert lineage["relation"].endswith(".DIM_CUSTOMERS") and lineage["warnings"] == []
    (email,) = lineage["columns"]
    assert email["column"] == "CUSTOMER_EMAIL" and email["classification"] == "transformed_pii"
    assert email["is_pii"] and email["upstream_was_masked"]
    assert not email["is_masked"] and not email["has_pii_metadata"]
    assert [hop["column"] for hop in email["hops"]] == ["EMAIL", "EMAIL", "CUSTOMER_EMAIL"]
    clean_lineage = await _call(
        client,
        "gate_trace_pii_lineage",
        manifest_path=CLEAN,
        model_name=lineage["model"],
    )
    assert any(col["column"] == "IBAN" and col["is_masked"] for col in clean_lineage["columns"])


async def _evals(client: ClientSession) -> None:
    clean = await _call(client, "gate_run_evals", manifest_path=CLEAN, suite_path=SUITE)
    assert clean["passed"] and clean["evals_executed"] == clean["evals_passed"] == 4
    drift = await _call(
        client,
        "gate_run_evals",
        manifest_path=BAD,
        suite_path=SUITE,
        baseline_manifest_path=CLEAN,
    )
    assert drift["suite_name"] == "EU FinTech Ledger Golden Evals"
    assert not drift["passed"] and drift["evals_executed"] == drift["evals_failed"] == 5
    assert {f["rule_id"] for f in drift["findings"]} == {f"EVAL-00{i}" for i in range(1, 6)}
    revenue = drift["metric_deltas"]["pr_drift_guard"]["net_revenue_eur"]
    assert (revenue["baseline"], revenue["candidate"]) == (2746, 3896)
    selected = await _call(
        client,
        "gate_run_evals",
        manifest_path=BAD,
        suite_path=SUITE,
        select=["daily_revenue_grain"],
    )
    assert selected["evals_executed"] == 1
    duplicate = selected["findings"][0]["metadata"]["duplicate_keys"][0]
    assert duplicate["key"]["revenue_date"] == "2026-01-15"


@pytest.mark.parametrize("transport", ["stdio", "memory"])
def test_fintech_ledger(transport: str) -> None:
    async def exercise() -> None:
        async with _session(transport, EXAMPLE) as client:
            await _discovery(client)
            await _static_checks(client)
            await _evals(client)

    asyncio.run(exercise())


@pytest.mark.parametrize("transport", ["stdio", "memory"])
def test_workspace_boundary_and_tool_errors(tmp_path: Path, transport: str) -> None:
    root = shutil.copytree(EXAMPLE, tmp_path / "workspace")
    external = tmp_path / "external.json"
    shutil.copyfile(EXAMPLE / CLEAN, external)
    (root / "link.json").symlink_to(external)
    (root / "parent.yml").write_text("extends: [../external.yml]\n")
    (root / "default.yml").write_text("extends: [builtin:standard]\nfail_on: warning\n")
    (root / "nested.yml").write_text("extends: [parent.yml]\n")
    (root / "invalid.yml").write_text("rules: {FINOP-003: {enabled: true}}")
    (tmp_path / "external.yml").write_text("version: 1\n")
    manifest = json.loads(external.read_text(encoding="utf-8"))
    uid = "model.other.dim_customers"
    manifest["nodes"][uid] = {
        **manifest["nodes"]["model.fintech_ledger.dim_customers"],
        "unique_id": uid,
        "package_name": "other",
        "schema": "OTHER",
        "alias": "dim_other",
    }
    manifest["metadata"]["dbt_schema_version"] = "v13"
    (root / "ambiguous.json").write_text(json.dumps(manifest))
    suite = (root / SUITE).read_text(encoding="utf-8")
    for name, original, replacement in [
        ("fixtures_dir", "./fixtures", "../.."),
        ("fixture", "raw_stripe_payments.csv", "../../../outside.csv"),
        ("expected_file", "golden_daily_net_revenue.csv", "../../../outside.csv"),
    ]:
        (root / "evals" / f"{name}.yml").write_text(suite.replace(original, replacement))

    async def exercise() -> None:
        async with _session(transport, root, Path("default.yml")) as client:
            draft = await _call(
                client, "gate_check_sql", sql="select 1", manifest_path="ambiguous.json"
            )
            assert sum("v13" in warning for warning in draft["parse_warnings"]) == 1
            for path in ("../external.json", str(external), "link.json"):
                await _error(client, "gate_check_project", "outside", manifest_path=path)
            await _error(client, "gate_check_project", "null byte", manifest_path="a\x00b")
            await _error(
                client,
                "gate_check_project",
                "--catalog",
                manifest_path="fixtures/bad_agent_pr/catalog.json",
            )
            await _error(
                client, "gate_check_project", "outside", manifest_path=CLEAN, catalog_path="../x"
            )
            await _error(
                client,
                "gate_check_sql",
                "escapes allowed root",
                sql="select 1",
                config_path="nested.yml",
            )
            await _error(
                client, "gate_check_sql", "outside", sql="select 1", manifest_path="link.json"
            )
            await _error(
                client,
                "gate_check_sql",
                "missing.json",
                sql="select 1",
                manifest_path="missing.json",
            )
            await _error(client, "gate_check_sql", "empty", sql="  ")
            await _error(
                client,
                "gate_check_sql",
                "materialized",
                sql="select 1",
                materialized="incrementall",
            )
            await _error(
                client, "gate_check_sql", "FINOP-003", sql="select 1", config_path="invalid.yml"
            )
            await _error(
                client,
                "gate_check_project",
                "matched no models",
                manifest_path=CLEAN,
                models=["dim_customers", "typo"],
            )
            for selectors in ([], ["daily_revenue_grain", "typo"]):
                await _error(
                    client,
                    "gate_run_evals",
                    "selector",
                    manifest_path=CLEAN,
                    suite_path=SUITE,
                    select=selectors,
                )
            await _error(client, "gate_list_rules", "Pillar", pack="unknown")
            await _error(
                client,
                "gate_trace_pii_lineage",
                "Ambiguous",
                manifest_path="ambiguous.json",
                model_name="dim_customers",
            )
            exact = await _call(
                client, "gate_trace_pii_lineage", manifest_path="ambiguous.json", model_name=uid
            )
            assert exact["model"] == uid
            await _error(
                client,
                "gate_trace_pii_lineage",
                "not found",
                manifest_path=CLEAN,
                model_name="unknown",
            )
            await _error(
                client,
                "gate_trace_pii_lineage",
                "not found",
                manifest_path=CLEAN,
                model_name="dim_customers",
                column_name="missing",
            )
            await _error(
                client,
                "gate_run_evals",
                "outside",
                manifest_path=CLEAN,
                suite_path=SUITE,
                baseline_manifest_path="link.json",
            )
            for name in ("fixtures_dir", "fixture", "expected_file"):
                await _error(
                    client,
                    "gate_run_evals",
                    "outside",
                    manifest_path=CLEAN,
                    suite_path=f"evals/{name}.yml",
                )
            default = await _call(client, "gate_check_sql", sql="select 1")
            override = await _call(client, "gate_check_sql", sql="select 1", config_path=CONFIG)
            assert default["summary"]["fail_on"] == "warning"
            assert override["summary"]["fail_on"] == "error"
            # A workspace edit can change the default's parents after initialization.
            (root / "default.yml").write_text("extends: [nested.yml]\n")
            await _error(client, "gate_check_sql", "escapes allowed root", sql="select 1")

    asyncio.run(exercise())


def test_missing_extra(cli_runner: CliRunner, monkeypatch: pytest.MonkeyPatch) -> None:
    original = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util, "find_spec", lambda name: None if name == "mcp" else original(name)
    )
    result = cli_runner.invoke(app, ["mcp"])
    assert result.exit_code == 2
    assert result.stdout_bytes == b""
    assert "pip install 'dbt-agent-gate[mcp]'" in result.stderr


@pytest.mark.parametrize(
    "case, message",
    [
        ("missing", b"--workspace-root"),
        ("file", b"--workspace-root"),
        ("config", b"Invalid configuration"),
        ("outside", b"outside"),
        ("eof", b""),
    ],
)
def test_cli_setup_and_eof(tmp_path: Path, case: str, message: bytes) -> None:
    pytest.importorskip("mcp")
    config = tmp_path / "invalid.yml"
    config.write_text("fail_on: invalid\n")
    root = {"missing": tmp_path / "missing", "file": config}.get(case, tmp_path)
    args = [] if case == "eof" else ["--workspace-root", str(root)]
    if case in {"config", "outside"}:
        args.extend(["--config", config.name if case == "config" else str(EXAMPLE / CONFIG)])
    result = subprocess.run(  # noqa: S603
        [sys.executable, "-m", "dbt_agent_gate", "mcp", *args],
        input=b"",
        capture_output=True,
        timeout=20,
        check=False,
    )
    assert result.stdout == b""
    if case == "eof":
        assert result.returncode == 0
        return
    assert result.returncode == 2
    assert result.stderr.startswith(b"Error:") and message in result.stderr
    assert b"Traceback" not in result.stderr

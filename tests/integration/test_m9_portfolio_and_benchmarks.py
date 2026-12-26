"""Offline portfolio regeneration and end-to-end performance budgets."""

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from time import perf_counter
from urllib.parse import unquote, urlsplit
from xml.etree import ElementTree

import pytest
import yaml

from dbt_agent_gate.artifacts.loader import ProjectLoader
from dbt_agent_gate.demo import DemoScenario, run_demo
from dbt_agent_gate.rules.engine import RuleEngine

pytestmark = pytest.mark.integration

ROOT = Path(__file__).resolve().parents[2]
GENERATOR = ROOT / "scripts/generate_portfolio_assets.py"
CASE_STUDY = "docs/PORTFOLIO_CASE_STUDY.md"
SVG_TEXT = {
    "demo-failure.svg": (
        "FAIL",
        "MED-001",
        "PII-001",
        "FINOPS-002",
        "EVAL-001",
        "13 errors",
        "2 warnings",
    ),
    "demo-clean.svg": ("PASS", "0 errors", "4/4 passed"),
    "lineage-tree.svg": ("DIM_CUSTOMERS", "CUSTOMER_EMAIL", "[UNMASKED]", "IBAN", "[MASKED]"),
}


@pytest.mark.parametrize("filename", ["README.md", CASE_STUDY])
def test_relative_links(filename: str) -> None:
    document = ROOT / filename
    content = document.read_text(encoding="utf-8")
    for target in re.findall(r"\]\(([^)]+)\)", content):
        url = urlsplit(target)
        if not url.scheme and not url.netloc and url.path:
            assert (document.parent / unquote(url.path)).is_file(), f"{filename} -> {target}"


@pytest.mark.parametrize("filename,assets", [("README.md", "docs/assets"), (CASE_STUDY, "assets")])
def test_portfolio_embeds(filename: str, assets: str) -> None:
    content = (ROOT / filename).read_text(encoding="utf-8")
    images = re.findall(r"!\[[^\]]*\]\(([^)]+)\)", content)
    for name in SVG_TEXT:
        assert f"{assets}/{name}" in images
    links = re.findall(r"(?<!!)\[[^\]]+\]\(([^)]+)\)", content)
    assert f"{assets}/architecture.mmd" in links
    if filename == "README.md":
        assert CASE_STUDY in links

    diagram = (ROOT / "docs/assets/architecture.mmd").read_text(encoding="utf-8").strip()
    assert f"```mermaid\n{diagram}\n```" in content


@pytest.mark.parametrize("workflow,job", [("ci", "lint-and-typecheck"), ("release", "verify")])
def test_workflow_checks_portfolio_assets(workflow: str, job: str) -> None:
    path = ROOT / f".github/workflows/{workflow}.yml"
    jobs = yaml.safe_load(path.read_text(encoding="utf-8"))["jobs"]
    commands = [step.get("run") for step in jobs[job]["steps"]]
    rules = commands.index("uv run python scripts/generate_rules_docs.py --check")
    assert commands[rules + 1] == "uv run python scripts/generate_portfolio_assets.py --check"


def _run_generator(cwd: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(  # noqa: S603
        [sys.executable, str(GENERATOR), *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=False,
    )


def test_repository_assets_match_from_other_directory(tmp_path: Path) -> None:
    result = _run_generator(tmp_path, "--check")
    assert result.returncode == 0, result.stderr


def test_generate_and_check_portfolio_assets(tmp_path: Path) -> None:
    assets = tmp_path / "assets"
    args = ("--output-dir", str(assets))
    generated = _run_generator(tmp_path, *args)
    assert generated.returncode == 0, generated.stderr
    assert {path.name for path in assets.iterdir()} == {*SVG_TEXT, "architecture.mmd"}

    for name, expected in SVG_TEXT.items():
        raw_svg = (assets / name).read_text(encoding="utf-8")
        assert "cdnjs.cloudflare.com" not in raw_svg
        assert 'url("http' not in raw_svg
        svg = ElementTree.fromstring(raw_svg)  # noqa: S314 - local Rich output
        assert svg.tag == "{http://www.w3.org/2000/svg}svg"
        text = "".join(svg.itertext()).replace("\xa0", " ")
        for token in expected:
            assert token in text, (name, token)

    diagram = (assets / "architecture.mmd").read_text(encoding="utf-8")
    assert diagram.startswith("flowchart LR")
    for component in ("SQLGlot", "DuckDB", "SARIF", "MCP", "GitHub Action"):
        assert component in diagram
    for tag in ("<br", "<div", "<span"):
        assert tag not in diagram.lower()

    checked = _run_generator(tmp_path, *args, "--check")
    assert checked.returncode == 0, checked.stderr


@pytest.mark.parametrize(
    "name,pattern,replacement",
    [
        ("demo-failure.svg", b"Untagged", b"Unclassified"),
        ("demo-clean.svg", rb">[0-9]+\.[0-9]&#160;ms", b">-1.0&#160;ms"),
        ("demo-clean.svg", rb">[0-9]+\.[0-9]</text>", b">NaN</text>"),
        # A valid time edited in isolation no longer matches the Rich recording's IDs.
        ("demo-clean.svg", rb">([0-9]+\.[0-9])</text>", rb">1\g<1></text>"),
        ("lineage-tree.svg", rb"\[MASKED\]", b"[UNKNOWN]"),
        ("architecture.mmd", b"SQLGlot", b"SQL"),
    ],
    ids=["finding", "negative-summary", "nonfinite-eval", "edited-eval", "lineage", "diagram"],
)
def test_check_rejects_drift(tmp_path: Path, name: str, pattern: bytes, replacement: bytes) -> None:
    assets = shutil.copytree(ROOT / "docs/assets", tmp_path / "assets")
    target = assets / name
    content = target.read_bytes()
    changed, count = re.subn(pattern, replacement, content, count=1)
    assert count == 1
    target.write_bytes(changed)
    result = _run_generator(tmp_path, "--output-dir", str(assets), "--check")
    assert result.returncode == 1
    assert name in result.stderr
    assert target.read_bytes() == changed


def test_check_rejects_consistent_out_of_budget_or_inverted_timings(tmp_path: Path) -> None:
    from dbt_agent_gate.reporters.terminal import render_terminal_svg

    assets = shutil.copytree(ROOT / "docs/assets", tmp_path / "assets")
    output = run_demo(DemoScenario.CLEAN)
    for summary_ms, eval_ms in ((9999.9, 8888.8), (50.0, 75.0)):
        forged_summary = output.report.summary.model_copy(update={"duration_ms": summary_ms})
        forged_report = output.report.model_copy(update={"summary": forged_summary})
        forged_eval = output.eval_result.model_copy(update={"duration_ms": eval_ms})
        forged_svg = render_terminal_svg(
            forged_report,
            title="dbt-agent-gate demo (clean)",
            dbt_version=output.dbt_version,
            has_catalog=output.has_catalog,
            eval_result=forged_eval,
        )
        (assets / "demo-clean.svg").write_text(forged_svg, encoding="utf-8")
        result = _run_generator(tmp_path, "--output-dir", str(assets), "--check")
        assert result.returncode == 1
        assert "demo-clean.svg" in result.stderr


def test_check_lists_missing_assets_without_creating_directory(tmp_path: Path) -> None:
    assets = tmp_path / "missing"
    result = _run_generator(tmp_path, "--output-dir", str(assets), "--check")
    assert result.returncode == 1
    for name in (*SVG_TEXT, "architecture.mmd"):
        assert name in result.stderr
    assert not assets.exists()


def _columns(types: dict[str, str]) -> dict[str, dict[str, object]]:
    columns: dict[str, dict[str, object]] = {}
    for name, data_type in types.items():
        columns[name] = {"name": name, "data_type": data_type}
        if name in {"email", "iban"}:
            columns[name].update(tags=["pii"], meta={"pii": True, "masking_policy": f"mask_{name}"})
    return columns


def _catalog_entry(uid: str, types: dict[str, str], rows: int) -> dict[str, object]:
    return {
        "unique_id": uid,
        "columns": {
            name.upper(): {"name": name.upper(), "type": data_type, "index": index}
            for index, (name, data_type) in enumerate(types.items(), 1)
        },
        "stats": {
            "row_count": {"value": rows, "include": True},
            "bytes": {"value": rows * 128, "include": True},
        },
    }


def build_synthetic_medallion_project(tmp_path: Path, model_count: int) -> tuple[Path, Path]:
    """Build five models per region, with two staging views feeding a join and two marts."""
    sources: dict[str, object] = {}
    nodes: dict[str, object] = {}
    catalog_sources: dict[str, object] = {}
    catalog_nodes: dict[str, object] = {}
    customers = {
        "customer_id": "VARCHAR",
        "email": "VARCHAR",
        "iban": "VARCHAR",
        "updated_at": "TIMESTAMP_NTZ",
    }
    payments = {
        "payment_id": "VARCHAR",
        "customer_id": "VARCHAR",
        "amount": "NUMBER(18,2)",
        "updated_at": "TIMESTAMP_NTZ",
    }

    def add_model(
        name: str,
        layer: str,
        parents: list[str],
        sql: str,
        types: dict[str, str],
        *,
        key: str | None = None,
        incremental: bool = False,
    ) -> str:
        uid = f"model.synthetic.{name}"
        config: dict[str, object] = {"materialized": "view", "copy_grants": True}
        if key:
            config.update(materialized="table", contract={"enforced": True})
            for test in ("unique", "not_null"):
                test_name = f"{test}_{name}_{key}"
                test_id = f"test.synthetic.{test_name}"
                nodes[test_id] = {
                    "unique_id": test_id,
                    "name": test_name,
                    "resource_type": "test",
                    "attached_node": uid,
                    "depends_on": {"nodes": [uid]},
                    "test_metadata": {"name": test, "kwargs": {"column_name": key}},
                }
        if incremental:
            config.update(
                materialized="incremental",
                incremental_strategy="merge",
                unique_key=key,
                cluster_by=["updated_at"],
                incremental_predicates=[
                    "DBT_INTERNAL_DEST.updated_at >= DATEADD(day, -7, CURRENT_DATE())"
                ],
            )
            sql += (
                "\n{% if is_incremental() %}\n"
                "WHERE updated_at >= (SELECT MAX(updated_at) FROM {{ this }})\n"
                "{% endif %}"
            )
        nodes[uid] = {
            "unique_id": uid,
            "resource_type": "model",
            "package_name": "synthetic",
            "name": name,
            "alias": name,
            "database": "ANALYTICS",
            "schema": layer.upper(),
            "original_file_path": f"models/{layer}/{name}.sql",
            "depends_on": {"nodes": parents},
            "config": config,
            "raw_code": sql,
            "columns": _columns(types),
        }
        rows = 25_000_000 if "payment_id" in types else 500_000
        catalog_nodes[uid] = _catalog_entry(uid, types, rows)
        return uid

    for region in range((model_count + 4) // 5):
        remaining = model_count - 5 * region
        staging: list[str] = []
        for entity, types, key in (
            ("customers", customers, "customer_id"),
            ("payments", payments, "payment_id"),
        ):
            if len(staging) == remaining:
                break
            name = f"{entity}_{region}"
            uid = f"source.synthetic.raw.{name}"
            sources[uid] = {
                "unique_id": uid,
                "resource_type": "source",
                "package_name": "synthetic",
                "source_name": "raw",
                "name": name,
                "identifier": name.upper(),
                "database": "LANDING",
                "schema": "RAW",
                "original_file_path": "models/staging/_sources.yml",
                "columns": _columns(types),
            }
            catalog_sources[uid] = _catalog_entry(
                uid, types, 30_000_000 if entity == "payments" else 600_000
            )
            # Only the synthetic column and relation names defined above enter this SQL.
            staging.append(
                add_model(
                    f"stg_{name}",
                    "staging",
                    [uid],
                    f"SELECT {', '.join(types)} FROM {{{{ source('raw', '{name}') }}}}\n"  # noqa: S608
                    f"QUALIFY ROW_NUMBER() OVER (PARTITION BY {key} ORDER BY updated_at DESC) = 1",
                    types,
                )
            )
        if remaining < 3:
            break
        enriched = add_model(
            f"int_payments_{region}",
            "intermediate",
            staging,
            "SELECT p.payment_id, p.customer_id, p.amount, p.updated_at, c.email, c.iban\n"
            f"FROM {{{{ ref('stg_payments_{region}') }}}} AS p\n"
            f"JOIN {{{{ ref('stg_customers_{region}') }}}} AS c ON p.customer_id = c.customer_id",
            {**payments, "email": "VARCHAR", "iban": "VARCHAR"},
        )
        if remaining >= 4:
            add_model(
                f"dim_customers_{region}",
                "marts",
                [staging[0]],
                "SELECT customer_id, SHA2(email, 256) AS email_hash, iban, updated_at\n"
                f"FROM {{{{ ref('stg_customers_{region}') }}}}",
                {
                    "customer_id": "VARCHAR",
                    "email_hash": "VARCHAR",
                    "iban": "VARCHAR",
                    "updated_at": "TIMESTAMP_NTZ",
                },
                key="customer_id",
            )
        if remaining >= 5:
            add_model(
                f"fct_payments_{region}",
                "marts",
                [enriched],
                "SELECT payment_id, customer_id, amount, updated_at,\n"
                "       SHA2(email, 256) AS email_hash\n"
                f"FROM {{{{ ref('int_payments_{region}') }}}}",
                {**payments, "email_hash": "VARCHAR"},
                key="payment_id",
                incremental=True,
            )

    manifest = {
        "metadata": {
            "dbt_schema_version": "https://schemas.getdbt.com/dbt/manifest/v12.json",
            "dbt_version": "1.10.4",
            "project_name": "synthetic",
            "adapter_type": "snowflake",
        },
        "nodes": nodes,
        "sources": sources,
    }
    catalog = {
        "metadata": {
            "dbt_schema_version": "https://schemas.getdbt.com/dbt/catalog/v1.json",
            "dbt_version": "1.10.4",
        },
        "nodes": catalog_nodes,
        "sources": catalog_sources,
    }
    manifest_path = tmp_path / "manifest.json"
    catalog_path = tmp_path / "catalog.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    catalog_path.write_text(json.dumps(catalog), encoding="utf-8")
    return manifest_path, catalog_path


@pytest.mark.benchmark
@pytest.mark.parametrize("model_count", [50, 100])
def test_static_medallion_budget(tmp_path: Path, model_count: int) -> None:
    manifest, catalog = build_synthetic_medallion_project(tmp_path, model_count)
    start = perf_counter()
    loaded = ProjectLoader.load(manifest, catalog_path=catalog)
    report = RuleEngine().evaluate_project(loaded)
    elapsed = perf_counter() - start

    assert loaded.graph.has_catalog
    assert report.summary.models_scanned == model_count
    assert report.summary.sources_scanned == 2 * model_count // 5
    assert report.parse_warnings == ()
    assert report.summary.passed
    assert report.findings == ()
    if sys.gettrace() is None:
        assert elapsed < 1.5


@pytest.mark.benchmark
def test_compare_demo_budget() -> None:
    start = perf_counter()
    output = run_demo(DemoScenario.COMPARE)
    elapsed = perf_counter() - start

    assert output.report.summary.evals_executed == 5
    assert "EVAL-005" in {finding.rule_id for finding in output.report.findings}
    if sys.gettrace() is None:
        assert elapsed < 2.0

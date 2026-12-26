"""Shared pytest fixtures for offline dbt projects."""

import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from dbt_agent_gate.artifacts.manifest import parse_manifest, parse_manifest_data
from dbt_agent_gate.models.artifacts import DbtProjectGraph

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def cli_runner() -> CliRunner:
    return CliRunner()


@pytest.fixture(scope="session")
def manifest_dir() -> Path:
    return FIXTURES / "manifests"


@pytest.fixture(scope="session")
def catalog_dir() -> Path:
    return FIXTURES / "catalogs"


@pytest.fixture
def v11_graph(manifest_dir: Path) -> DbtProjectGraph:
    return parse_manifest(manifest_dir / "manifest_v11.json")


@pytest.fixture
def v12_graph(manifest_dir: Path) -> DbtProjectGraph:
    return parse_manifest(manifest_dir / "manifest_v12_dbt110_meta.json")


@pytest.fixture
def build_project() -> Callable[[dict[str, dict[str, Any]]], DbtProjectGraph]:
    """Build a parse-only project from model names and manifest field overrides."""

    def build(models: dict[str, dict[str, Any]]) -> DbtProjectGraph:
        nodes = {
            f"model.shop.{name}": {
                "name": name,
                "resource_type": "model",
                "package_name": "shop",
                "database": "warehouse",
                "schema": "stage",
                "original_file_path": f"models/staging/{name}.sql",
                **fields,
            }
            for name, fields in models.items()
        }
        return parse_manifest_data(
            {
                "metadata": {"project_name": "shop", "dbt_schema_version": "v12"},
                "nodes": nodes,
            }
        )

    return build


@pytest.fixture
def git_repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Callable[[str], Path]:
    """Commit a single changed project file in an isolated repository without remotes."""
    for key in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(tmp_path / "empty.gitconfig"))
    root = tmp_path / "shop"
    root.mkdir()

    executable = shutil.which("git")
    assert executable is not None, "The offline changed-only tests require Git"

    def git(*args: str) -> None:
        subprocess.run(  # noqa: S603
            [executable, *args],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
        )

    git("init")
    git("config", "user.name", "Synthetic Test")
    git("config", "user.email", "test@example.invalid")

    def change(relative_path: str) -> Path:
        path = root / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        before, after = (
            ("select 1", "select 2")
            if path.suffix == ".sql"
            else ("version: 2", "version: 2\nmodels: []")
        )
        for content in (before, after):
            path.write_text(content + "\n", encoding="utf-8")
            git("add", "--", relative_path)
            git("commit", "-m", "Update synthetic project")
        return root

    return change

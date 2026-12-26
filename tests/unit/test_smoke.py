from importlib.resources import files

import pytest
import yaml
from typer.testing import CliRunner

from dbt_agent_gate import __version__
from dbt_agent_gate.cli import app
from dbt_agent_gate.rules import presets

pytestmark = pytest.mark.unit


def test_package_version() -> None:
    assert __version__.strip()


def test_cli_version(cli_runner: CliRunner) -> None:
    result = cli_runner.invoke(app, ["--version"])
    assert result.exit_code == 0, result.output
    assert result.output == f"dbt-agent-gate {__version__}\n"


@pytest.mark.parametrize("name", ["standard", "strict", "finops", "gdpr"])
def test_builtin_preset(name: str) -> None:
    resource = files(presets).joinpath(f"{name}.yml")
    preset = yaml.safe_load(resource.read_text(encoding="utf-8"))
    assert isinstance(preset, dict)
    assert preset["version"] == 1
    assert isinstance(preset["rules"], dict)
    if name == "standard":
        assert len(preset["rules"]) == 18
        assert all(rule["enabled"] is True for rule in preset["rules"].values())
    else:
        assert preset["extends"] == ["builtin:standard"]

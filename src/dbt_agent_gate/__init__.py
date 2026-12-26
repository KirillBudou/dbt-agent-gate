"""Offline policy checks for dbt projects."""

from importlib.metadata import PackageNotFoundError, version

__all__ = ["__version__"]

try:
    __version__ = version("dbt-agent-gate")
except PackageNotFoundError:
    __version__ = "1.0.0"

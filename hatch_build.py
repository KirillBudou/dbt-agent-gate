"""Prepare the package description without changing the GitHub README."""

import re
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

_REPO = "KirillBudou/dbt-agent-gate"


def transform_readme_for_pypi(content: str, *, version: str) -> str:
    ref = f"v{version}"
    blob = f"https://github.com/{_REPO}/blob/{ref}"
    raw = f"https://raw.githubusercontent.com/{_REPO}/{ref}"

    def rewrite(match: re.Match[str]) -> str:
        label, target = match.groups()
        url = urlsplit(target)
        if url.scheme or url.netloc or not url.path:
            return match.group()
        base = raw if label.startswith("!") else blob
        return f"{label}({base}/{target.removeprefix('./')})"

    # Match the closing bracket alone for links so linked image badges work too.
    content = re.sub(r"(!\[[^\]\n]*\]|\])\(([^)\n]+)\)", rewrite, content)
    return re.sub(
        r"^```mermaid[ \t]*\r?\n.*?^```[ \t]*$",
        "dbt artifacts and SQL feed SQLGlot policy checks and DuckDB evaluations. "
        "The CLI and GitHub Action report findings in terminal, JSON, Markdown and SARIF. "
        f"See the [architecture diagram]({blob}/docs/assets/architecture.mmd).",
        content,
        flags=re.MULTILINE | re.DOTALL,
    )


try:
    from hatchling.metadata.plugin.interface import MetadataHookInterface
except ModuleNotFoundError:
    # The transformation can also be tested outside Hatchling's build environment.
    pass
else:

    class CustomMetadataHook(MetadataHookInterface):
        def update(self, metadata: dict[str, Any]) -> None:
            content = (Path(self.root) / "README.md").read_text(encoding="utf-8")
            metadata["readme"] = {
                "content-type": "text/markdown",
                "text": transform_readme_for_pypi(content, version=metadata["version"]),
            }

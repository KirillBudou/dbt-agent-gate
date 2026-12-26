# Contributing to dbt-agent-gate

Use Python 3.11+ and uv. From the repository root, install the locked
dependencies, including MCP and development tools.

```sh
uv sync --locked --all-extras --dev
uv run pre-commit install
```

The Git hooks are optional. With dependencies cached, set `UV_OFFLINE=1`
to keep uv offline as well.

## Development guidelines

- Keep analysis and tests deterministic and offline with zero Snowflake credentials.
  Use SQLGlot's Snowflake dialect, dbt artifact graphs and local DuckDB evals.
- Configure rule behavior in YAML. Give each diagnostic a clear fix.
- Use only synthetic fixtures. Remove secrets, personal data and private SQL
  from examples, reports and issue descriptions.
- Keep the diff focused. Add a regression test for a fix and cover both
  passing and failing cases for a new rule.

## Verification

```sh
uv run ruff check .
uv run ruff format --check .
uv run mypy src tests scripts
uv run python scripts/generate_rules_docs.py --check
uv run python scripts/generate_portfolio_assets.py --check
uv run pytest
uv run pytest -m benchmark -q
```

When rules or demo output change, regenerate the affected files and review
the diff. Keep the Mermaid blocks in the README and case study in sync with
[the diagram source](docs/assets/architecture.mmd).

```sh
uv run python scripts/generate_rules_docs.py
uv run python scripts/generate_portfolio_assets.py
```

## Pull requests

Describe the problem, link any related issue, and include the verification
results. Update user-facing docs and the [changelog](CHANGELOG.md) for
behavior changes. Follow the [code of conduct](CODE_OF_CONDUCT.md) and
use [private reporting](SECURITY.md) for vulnerabilities.

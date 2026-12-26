# Working on dbt-agent-gate

`dbt-agent-gate` checks dbt projects for policy violations, Snowflake cost
risks and changes to SQL results. The CLI, GitHub Action and optional MCP
server share the same offline checks.

## Core invariants

- Keep parsing, analysis, evals and tests offline. Never require Snowflake credentials.
- Use deterministic SQLGlot Snowflake syntax trees, dbt manifest and catalog
  graphs, and local DuckDB assertions. Make each finding traceable to its inputs.
- Configure rule packs in YAML and give users actionable diagnostics.
- Use synthetic fixtures only. Keep secrets, `.env` files and real PII out of the repository.
- Limit changes to the task and cover changed behavior with focused tests.

## Repository layout

| Path | Contents |
| --- | --- |
| `src/` | Python package, built-in rule packs and bundled demo |
| `tests/` | Unit tests, integration tests, fixtures and benchmarks |
| `docs/` | Configuration, MCP setup, generated rule reference and case study |
| `examples/` | Synthetic FinTech ledger project |
| `scripts/` | Rule reference and portfolio asset generators |
| [action.yml](action.yml) | Composite GitHub Action |

## Local verification

Use Python 3.11+ and uv from the repository root.

```sh
uv sync --locked --all-extras --dev
uv run ruff check .
uv run ruff format --check .
uv run mypy src tests scripts
uv run pytest
```

See [Contributing](CONTRIBUTING.md) for generated files and pull request checks.

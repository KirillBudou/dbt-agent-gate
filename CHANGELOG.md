# Changelog

This project follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/)
and [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0] - 2026-12-26

### Added

- Reproducible Rich SVG captures, a canonical Mermaid architecture diagram, a [portfolio case study](docs/PORTFOLIO_CASE_STUDY.md) with an MCP self-check walkthrough, and offline benchmarks for synthetic 50- and 100-model projects.
- Offline dbt artifact and Snowflake SQL analysis with 18 static rules for layer contracts, PII lineage and FinOps, four YAML presets and inline suppressions.
- DuckDB golden-query suites with five assertion types, baseline comparison and a bundled synthetic ledger demo.
- Python 3.11+ CLI with draft SQL checks, lineage tracing, JSON Schema, terminal and SVG reports, plus single-pass JSON, Markdown and SARIF output.
- Optional MCP stdio server with five tools and two resources.
- Composite GitHub Action with annotations, job summaries and sticky PR comments.
- Generated rule reference, configuration and MCP guides, CI fixture and wheel checks, and tag-based Trusted Publishing and GitHub Release workflows.

### Changed

- Raised minimum dependency floors (`sqlglot>=30.0`, `duckdb>=2.0`, `pydantic>=2.10,<3`, `typer>=0.26`, `rich>=14.0`) to verified Python 3.11–3.13 releases.
- PyPI descriptions link to the matching release tag. Source distributions include the lockfile.

### Fixed

- SQL and Jinja parse failures now fail the gate. Explicit selectors that match no models return a usage error.
- Policy loading rejects unknown rule IDs, unknown parameters and invalid parameter types. Draft SQL checks validate the requested materialization.
- DuckDB keeps case-sensitive Snowflake quoted relation names distinct. Snapshot diffs encode binary values as JSON-safe hexadecimal strings.

### Security

- DuckDB applies a separate timeout to each query, with a default of 30 seconds.
- All external actions in the composite Action, CI and release workflows are pinned to Node 24-era commit SHAs. The composite Action, CI and release jobs enforce the lockfile during dependency sync.
- Raised the Jinja2 minimum to 3.1.6 and rejected local version identifiers during release validation.

[Unreleased]: https://github.com/KirillBudou/dbt-agent-gate/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/KirillBudou/dbt-agent-gate/releases/tag/v0.1.0

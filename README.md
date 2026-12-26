# dbt-agent-gate

[![CI](https://github.com/KirillBudou/dbt-agent-gate/actions/workflows/ci.yml/badge.svg)](https://github.com/KirillBudou/dbt-agent-gate/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
[![MIT License](https://img.shields.io/badge/license-MIT-green)](LICENSE)
![Offline / Zero Snowflake Credentials](https://img.shields.io/badge/offline-zero%20Snowflake%20credentials-13795b)

Catch dbt changes that expose sensitive columns, widen Snowflake scans, or
silently change financial totals. Run the same checks from a terminal, a pull
request or an AI coding agent. Analysis runs locally with **zero Snowflake
credentials** and no runtime dependency on dbt-core or dbt-snowflake.

In the bundled ledger example, a join bypasses the staging model that
deduplicates customers. One payment is counted twice. The SQL runs, but net
revenue jumps from **€2,746 to €3,896**. The gate traces the raw dependency
and shows the extra row and metric drift together.

## 10-second offline quickstart

The synthetic [EU FinTech Ledger](examples/fintech_ledger/README.md) ships
with the package. Run it from any directory with uvx.

```sh
uvx dbt-agent-gate demo                     # simulated bad PR, exit 1
uvx dbt-agent-gate demo --scenario clean    # 4/4 assertions pass, exit 0
uvx dbt-agent-gate demo --scenario compare  # add baseline drift, exit 1
```

First installation requires package access or cached dependencies. Once
installed, `dbt-agent-gate demo` runs offline without a dbt project.
In a local source checkout, use `uv run dbt-agent-gate demo`.

### Visual previews

The clean ledger passes all four assertions.

![Clean baseline demo output](docs/assets/demo-clean.svg)

In the simulated PR, the customer mart loses the email masking policy while
the IBAN stays masked.

![PII lineage tree](docs/assets/lineage-tree.svg)

<details>
<summary>See all 15 findings from the simulated PR</summary>

![Failing bad-agent-pr demo output](docs/assets/demo-failure.svg)

</details>

## Where it fits

| Tool | Use it to | Inputs and execution |
| --- | --- | --- |
| [sqlfluff](https://github.com/sqlfluff/sqlfluff) | Lint SQL and apply formatting fixes | SQL files and a chosen templater |
| [dbt-project-evaluator](https://dbt-labs.github.io/dbt-project-evaluator/latest/) | Test dbt modeling, documentation, governance and project conventions | A dbt package builds and tests models on your adapter |
| dbt-agent-gate | Enforce layer boundaries, follow PII, flag Snowflake cost risks and compare query results | Local artifacts, SQL and synthetic DuckDB fixtures |

## How it works

```mermaid
flowchart LR
    subgraph inputs["Inputs"]
        artifacts["dbt manifest.json + optional catalog.json"]
        draft["Draft SQL"]
        policy["YAML Policy & Presets"]
        fixtures["Synthetic Fixtures + optional Baseline"]
    end

    subgraph offline["dbt-agent-gate (100% offline)"]
        builder["Artifact Graph & Schema Builder"]
        ast["Sandboxed Jinja + SQLGlot Snowflake AST"]
        lineage["Multi-Hop PII Lineage"]
        runner["Snowflake -> DuckDB Transpiler & Eval Runner"]
        subgraph static["Static Rule Engine"]
            medallion["Medallion"]
            pii["PII / GDPR"]
            finops["Snowflake FinOps"]
        end
        evals["Golden Evals"]
        report["GateReport"]
    end

    subgraph outputs["Outputs & Interfaces"]
        cli["Rich CLI & SVG"]
        json["JSON"]
        pr["PR Markdown & Annotations"]
        sarif["SARIF 2.1.0"]
        action["Composite GitHub Action"]
        mcp["MCP v2 stdio Server"]
    end

    artifacts --> builder
    builder --> ast
    draft --> ast
    builder --> lineage
    ast --> lineage
    policy --> static
    policy --> runner
    ast --> medallion & finops
    lineage --> pii
    builder --> runner
    ast --> runner
    fixtures --> runner
    runner --> evals
    medallion & pii & finops & evals --> report
    report --> cli & json & pr & sarif & mcp
    json & pr & sarif --> action
```

See the [architecture diagram source](docs/assets/architecture.mmd) and the
[Portfolio case study](docs/PORTFOLIO_CASE_STUDY.md) for the MCP walkthrough
and offline benchmarks.

The [24-rule reference](docs/RULES_REFERENCE.md) covers four pillars.

| Pillar | What a finding tells you |
| --- | --- |
| [Medallion](docs/RULES_REFERENCE.md#medallion) | A mart reads raw data directly, a hardcoded relation bypasses dbt, or a contract is missing. |
| [PII / GDPR](docs/RULES_REFERENCE.md#pii--gdpr) | A downstream column loses masking metadata or a refresh puts policy retention at risk. |
| [Snowflake FinOps](docs/RULES_REFERENCE.md#snowflake-finops) | An incremental merge scans an unbounded target or a predicate may prevent pruning. |
| [DuckDB golden evals](docs/RULES_REFERENCE.md#duckdb-golden-evals) | A metric, grain, rowset, reconciliation or baseline comparison changed, or local SQL execution failed. |

Static checks infer risk from artifacts. They cannot measure billed credits
or verify live masking. DuckDB runs transpiled SQL on the rows you supply.
Review parse warnings and execution errors when using Snowflake-specific features.

## CLI

Supply a current `manifest.json` for project checks. The catalog adds column
and size information. In a local checkout, replace `uvx` with `uv run`.

```sh
uvx dbt-agent-gate check --manifest target/manifest.json --catalog target/catalog.json \
  --config dbt-agent-gate.yml --eval-suite evals/golden.yml \
  --json-out reports/gate.json --markdown-out reports/summary.md --sarif-out reports/gate.sarif
```

This keeps the terminal report and writes three files from one run.
`--format rich|json|markdown|sarif` and `--output` control the primary report.
A passing gate exits `0`. SQL or Jinja parse errors, blocking findings and
failed evals cause the gate to exit `1`. Invalid selectors, configuration
or usage exit `2`.

| Command | Purpose |
| --- | --- |
| `init --preset strict` | Create starter policy and eval files. |
| `check --changed-only --base-ref origin/main` | Limit project analysis to changes relative to a Git ref. |
| `check-sql - --layer marts` | Read draft SQL from stdin and run supported rules, optionally with `--manifest`. |
| `lineage dim_customers.iban` | Follow column provenance and masking evidence. |
| `eval --suite evals/golden.yml --baseline-manifest baseline/manifest.json` | Run assertions and compare candidate and baseline graphs. |
| `rules --pack finops` | List diagnostics and fixes. |
| `schema --target config` | Generate JSON Schema for a policy file. Use `--target eval` for a suite. |
| `demo --scenario clean` | Try the bundled passing project. |
| `mcp --workspace-root .` | Start the optional stdio server. |

See [configuration and eval examples](docs/CONFIGURATION.md) for presets,
selectors, inline suppressions and fixture formats.

## GitHub Action

Run the [composite Action](action.yml) after making the candidate manifest
available. The example assumes `target/manifest.json` already exists after
checkout or an artifact download. Inside this repository, use `uses: ./`
to run the checked-out Action.

```yaml
name: dbt policies
on: pull_request
permissions:
  contents: read
  pull-requests: write
  security-events: write
jobs:
  gate:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v7
        with:
          fetch-depth: 0
      # Restore or generate target/manifest.json here.
      - id: gate
        uses: KirillBudou/dbt-agent-gate@v0.1.0
        with:
          manifest: target/manifest.json
          fail-on: error
          sarif-file: dbt-agent-gate.sarif
      - name: Upload findings to Code Scanning
        if: always() && steps.gate.outputs.sarif-file != ''
        uses: github/codeql-action/upload-sarif@v4
        with:
          sarif_file: ${{ steps.gate.outputs.sarif-file }}
```

The Action uses `bash` (tested on `ubuntu-latest`, with Python fallback for
Linux, macOS and Windows Git Bash runners) and pins dependencies to `uv.lock`
under the default `version: action` mode. It posts annotations, appends a job
summary and updates a single PR comment before enforcing the gate. Set
`comment-pr: 'false'` to skip comments or `sarif-file: ''` to disable SARIF.
Fork permissions may prevent comments. The outputs are `passed`, `error-count`,
`warning-count`, `json-file`, `markdown-file` and `sarif-file`. See GitHub's
[SARIF upload requirements](https://docs.github.com/en/code-security/how-tos/find-and-fix-code-vulnerabilities/integrate-with-existing-tools/upload-sarif-file).

## MCP for coding agents

Launch the optional stdio server with your dbt project as its workspace.

```sh
uvx --from 'dbt-agent-gate[mcp]' dbt-agent-gate mcp \
  --workspace-root /absolute/path/to/project --config dbt-agent-gate.yml
```

For the bundled example in a local checkout, run
`uv run --extra mcp dbt-agent-gate mcp --workspace-root examples/fintech_ledger --config dbt-agent-gate.yml`.

Use `gate_check_sql` while drafting a model, then check the refreshed manifest
and run evals before opening the PR. [MCP setup](docs/MCP_SETUP.md) includes
Claude Code, Codex CLI, Cursor and Antigravity configurations.

[Portfolio case study](docs/PORTFOLIO_CASE_STUDY.md) · [Changelog](CHANGELOG.md) · [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md) · [MIT License](LICENSE)

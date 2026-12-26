# Catching a €1,150 revenue overstatement before a dbt pull request

## Executive summary

In a simulated agent pull request, a change to a customer join inflated net
revenue by **41.88%**. The SQL ran, the output columns stayed the same, and
the number of distinct day-country keys stayed at three. A fourth output row
counted one payment twice.

For teams using coding agents on Snowflake, this is a gap in pre-PR review.
`sqlfluff` checks SQL structure and style. `dbt-project-evaluator` tests
project conventions and governance through dbt on an adapter. A reviewer still
needs to connect a changed dependency to its effect on a specific payment,
a masking policy or a merge scan before granting warehouse access.

`dbt-agent-gate` combines YAML policy checks on local artifacts with executable
assertions on synthetic rows. The static report points to the join on line 8.
The DuckDB comparison accounts for the entire €1,150 difference in one row.
An agent can inspect both results offline and repeat the checks after editing.

## System architecture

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

The [architecture.mmd](assets/architecture.mmd) source maps five subsystems
from input to review.

1. **Artifact graph.** A tolerant parser reads dbt manifest v10–v12, warns
   and parses defensively on newer versions, and enriches nodes with optional
   catalog v1 column types, row counts and byte sizes. Dependency edges let the
   engine check layer boundaries even without a warehouse.
2. **SQL analysis.** Sandboxed Jinja renders full-refresh and incremental
   branches. `sqlglot` parses Snowflake abstract syntax trees (ASTs) so rules
   can compare predicates and distinguish dbt references from physical tables.
3. **Column lineage.** The engine follows projections and aliases across
   models. An anonymization classifier distinguishes recognized hashes from
   transformations that retain PII. Each hop records the evidence for the
   downstream classification.
4. **Golden evals.** A Snowflake-to-DuckDB transpiler runs the required part
   of the graph against local fixtures. Separate in-memory catalogs preserve
   three-part names. Baseline and candidate run in isolated sessions with
   identical input rows.
5. **Delivery.** The CLI, [composite GitHub Action](../action.yml) and
   optional MCP v2 stdio server (`MCPServer`, `mcp>=2.0`) expose the same
   checks. A reviewer can follow a rule ID from an agent response to the
   corresponding PR annotation.

## Visual demo · Synthetic EU FinTech Ledger

The [ledger project](../examples/fintech_ledger/README.md) has seven models
and three sources. The clean baseline passes the metric, grain, snapshot and
conservation assertions in the [finance suite](../examples/fintech_ledger/evals/finance_golden.yml).

![Clean baseline demo output](assets/demo-clean.svg)

Three mart edits in the [candidate manifest](../examples/fintech_ledger/fixtures/bad_agent_pr/manifest.json)
exercise different failure modes.

- **`fct_daily_net_revenue`** joins raw KYC history instead of the staging
  model that keeps the latest customer revision. `C-102` has two tiers, so
  `PAY-002` joins twice. Grouping by `kyc_tier` puts each copy in a separate
  group. Even `COUNT(DISTINCT payment_id)` counts it once per group. Net
  revenue jumps from **€2,746 to €3,896 (+41.88%)**.
- **`dim_customers`** replaces `SHA2(email, 256)` with `LOWER(email)`,
  drops masking metadata and exposes the new alias through `SELECT *`.
  The address remains identifiable. The lineage tree shows where the email
  loses masking while the IBAN retains it.
- **`fct_ledger_entries`** hardcodes `FINTECH_RAW.RAW_FX.DAILY_RATES` and
  removes the incremental source filter, destination `incremental_predicates`
  and `cluster_by`. Catalog metadata describes a 45M-row merge. The check
  flags scan risk without executing that merge or estimating billed credits.

![PII lineage tree](assets/lineage-tree.svg)

The default `bad-agent-pr` demo combines 11 static findings with four failed
assertions. That gives **13 errors and 2 warnings** across all four pillars.

<details>
<summary>Inspect the 15 findings and their suggested fixes</summary>

![Failing bad-agent-pr demo output](assets/demo-failure.svg)

</details>

## Before and after · An agent self-check over MCP v2

Start the [MCP server](MCP_SETUP.md) with `examples/fintech_ledger` as the
workspace root and `dbt-agent-gate.yml` as its policy. The calls below use
client shorthand and selected fields from the captured tool responses.
Paths are relative to that root.

### 1. Check the draft before generating artifacts

Pass the editor buffer as `draft_sql`. To replay the example, use the
`raw_code` of `model.fintech_ledger.fct_ledger_entries` in the candidate
manifest. The tool itself receives no manifest.

```python
gate_check_sql(sql=draft_sql, model_name="fct_ledger_entries",
               layer="marts", materialized="incremental")
```

The draft failed in **7.83 ms**. `FINOPS-001` reported a missing
`is_incremental()` call at line 1. `MED-003` located the hardcoded FX join
at line 22. Both errors can be fixed from the SQL alone.

### 2. Check the candidate graph

```python
candidate = "fixtures/bad_agent_pr/manifest.json"
catalog = "fixtures/bad_agent_pr/catalog.json"
gate_check_project(manifest_path=candidate, catalog_path=catalog)
```

The response had `summary.passed = false`, **9 errors and 2 warnings** across
seven models and three sources. Medallion contributed three errors, PII two
errors and one warning, and FinOps four errors and one warning. With the
project context, `FINOPS-002` reported two distinct omissions on the large
merge, one for clustering and one for the destination predicate.

### 3. Trace the exposed address

```python
gate_trace_pii_lineage(manifest_path=candidate, catalog_path=catalog,
                       model_name="dim_customers", column_name="customer_email")
```

The three hops in `columns[0].hops` locate the loss at the mart.

```text
FINTECH_RAW.RAW_KYC.CUSTOMERS.EMAIL [masked]
  -> FINTECH_ANALYTICS.STAGING.STG_KYC_CUSTOMERS.EMAIL [masked]
  -> FINTECH_ANALYTICS.MARTS.DIM_CUSTOMERS.CUSTOMER_EMAIL [transformed_pii]
```

```json
{
  "is_pii": true,
  "is_masked": false,
  "upstream_was_masked": true,
  "has_pii_metadata": false,
  "wildcard_unverified": false
}
```

The catalog resolves the wildcard here. The agent can identify the specific
column to remove, hash or protect with a declared masking policy.

### 4. Compare the candidate to the clean baseline

```python
baseline = "fixtures/clean/manifest.json"
suite = "evals/finance_golden.yml"
gate_run_evals(manifest_path=candidate, suite_path=suite,
               baseline_manifest_path=baseline)
```

Supplying `baseline_manifest_path` activates the fifth assertion. **All five
failed** on `fct_daily_net_revenue`.

| Assertion | Evidence |
| --- | --- |
| `EVAL-001` · metric | The net total exceeds the expected value by €1,150. |
| `EVAL-002` · grain | Four rows for three keys. `(2026-01-15, FR)` occurs twice. |
| `EVAL-003` · snapshot | One extra French row contains €1,196 gross, €1,150 net and one payment. No rows are missing. |
| `EVAL-004` · conservation | Gross revenue in the mart is €4,024. Settled payments in `int_payments_eur` total €2,828. |
| `EVAL-005` · baseline | Row count rises from 3 to 4 with no change in distinct keys or column names. |

The `metric_deltas.pr_drift_guard` values tie the aggregate drift to the
extra row. Percentages are rounded to two decimal places.

| Metric | Baseline → candidate | Change |
| --- | ---: | ---: |
| `net_revenue_eur` | 2746.0 → 3896.0 | +41.88% |
| `gross_revenue_eur` | 2828.0 → 4024.0 | +42.29% |
| `payment_count` | 4 → 5 | +25.00% |

### 5. Repair the models and repeat both checks

Restore the [staged customer join and day-country grain](../examples/fintech_ledger/models/marts/fct_daily_net_revenue.sql),
the [explicit projection and email hash](../examples/fintech_ledger/models/marts/dim_customers.sql),
and the [staged FX reference, filters and clustering](../examples/fintech_ledger/models/marts/fct_ledger_entries.sql).
Refresh the candidate artifacts after edits. The replay uses the clean
fixture as the repaired candidate and keeps the original baseline fixed.

```python
repaired = "fixtures/clean/manifest.json"
gate_check_project(manifest_path=repaired, catalog_path="fixtures/clean/catalog.json")
gate_run_evals(manifest_path=repaired, suite_path=suite,
               baseline_manifest_path=baseline)
```

| Tool | Captured result excerpt |
| --- | --- |
| `gate_check_project` | `{"summary": {"passed": true, "error_count": 0, "warning_count": 0}}` |
| `gate_run_evals` | `{"passed": true, "evals_executed": 5, "evals_passed": 5, "evals_failed": 0}` |

All three metric deltas return to zero. Checking both responses matters
because a passing revenue suite alone says nothing about email masking.

## Engineering and performance measurements

| Measure | v1.0.0 result |
| --- | --- |
| [Built-in rules](RULES_REFERENCE.md) | 24 across 4 pillars. 5 Medallion (`MED-001`–`MED-005`), 5 PII/GDPR (`PII-001`–`PII-005`), 8 Snowflake FinOps (`FINOPS-001`–`FINOPS-008`), 6 DuckDB golden eval rules (`EVAL-001`–`EVAL-006`) |
| [YAML presets](CONFIGURATION.md) | 4 — `standard`, `strict`, `finops`, `gdpr` |
| CLI commands | 9 — `check`, `eval`, `check-sql`, `lineage`, `rules`, `init`, `demo`, `mcp`, `schema` |
| Report formats | 4 — `rich` with `--export-svg`, `json`, `markdown`, `sarif` 2.1.0, plus GitHub Actions annotations |
| MCP tools | 5 — `gate_check_project`, `gate_check_sql`, `gate_trace_pii_lineage`, `gate_run_evals`, `gate_list_rules` |
| MCP resources | 2 — `dbt-agent-gate://rules/catalog` and `dbt-agent-gate://presets` |
| pytest | 1182 passed on Python 3.13.5 |
| Combined line and branch coverage | 98% across 5586 statements and 2194 branches |
| Static checks | `mypy --strict` (configured in [pyproject.toml](../pyproject.toml)), `ruff check` and `ruff format --check` pass |
| Core runtime | 7 dependencies — `sqlglot`, `duckdb`, `pydantic`, `pyyaml`, `typer`, `rich`, `jinja2`. No `dbt-core` or `snowflake-connector-python`. 0 Snowflake credentials |

Each median covers five offline runs on Apple Silicon with Python 3.13.
The [demo tests](../tests/integration/test_demo_scenarios.py) and
[benchmark tests](../tests/integration/test_m9_portfolio_and_benchmarks.py)
enforce per-run budgets. The synthetic DAG timer starts after artifact
generation and includes loading, catalog enrichment, lineage and static rules.

| Workload | Scope | Median | Budget |
| --- | --- | ---: | ---: |
| `demo --scenario clean` | 7 models, 3 sources, 4 DuckDB evals | 79.3 ms | < 2.0 s |
| `demo --scenario bad-agent-pr` | 7 models, 3 sources, 4 DuckDB evals, 15 findings | 76.6 ms | < 2.0 s |
| `demo --scenario compare` | Baseline and candidate, 5 DuckDB evals | 105.6 ms | < 2.0 s |
| 50-model medallion DAG | Static checks, catalog and lineage | 198.9 ms | < 1.5 s |
| 100-model medallion DAG | Static checks, catalog and lineage | 376.8 ms | < 1.5 s |

## Engineering trade-offs

- **Preserving SQL evidence.** A full-refresh `compiled_code` can omit a
  valid incremental filter. The analyzer renders raw Jinja with
  `is_incremental()` both false and true, then checks whether the second AST
  adds a filter or limit. Preserving newlines in comments and multiline
  `config` calls keeps diagnostics aligned with the editor. SQL or Jinja
  parse failures block the gate, so an unsupported construct can require
  manual review even when no rule fires.
- **Incomplete schemas.** Without `catalog.json`, model metadata may be too
  sparse to expand `SELECT *`. The lineage engine carries known upstream PII
  forward with `wildcard_unverified`. Reviewers can resolve that uncertainty
  by supplying a catalog or naming the projected columns explicitly.
- **Warehouse fidelity.** DuckDB uses `ATTACH ':memory:'` catalogs to keep
  `database.schema.table` names distinct. Scalar compatibility macros cover
  `DIV0`, `ZEROIFNULL`, `NVL` and `EQUAL_NULL`. Mocking a boundary model
  with a fixture stops upstream traversal there. This isolates a join for
  testing but leaves the mocked model's own SQL outside the assertion.
- **Query limits.** Each DuckDB query gets 30 seconds by default. A timeout
  yields `EVAL-006`. Large fixtures may need a higher suite setting, and
  many queries can still take longer than one timeout in total.
- **MCP process boundaries.** Only JSON-RPC goes to stdout. Diagnostics go
  to stderr. With `--workspace-root` set, resolved paths must stay inside
  the workspace, including symlink targets, policy `extends` chains, fixtures
  and snapshots. The server reads the artifacts supplied by the client.
- **PR automation.** The composite Action binds inputs through `env:` and
  passes quoted arguments to the CLI to prevent script injection. One
  evaluation produces JSON, Markdown and SARIF. Sticky comment updates
  require a marker and a bot author, restricted to `github-actions[bot]`
  with the default token. The Action and workflows pin external actions to
  commit SHAs, so maintainers must review and update those pins for fixes.

## Try locally

From a checkout with dependencies installed or cached, run each scenario
independently. The simulated failures deliberately return exit code 1.

```sh
uv run dbt-agent-gate demo                     # bad-agent-pr, exit 1
uv run dbt-agent-gate demo --scenario clean    # 4/4 passed, exit 0
uv run dbt-agent-gate demo --scenario compare  # 5/5 failed, exit 1
```

To reproduce the v1.0.0 demo from [PyPI](https://pypi.org/project/dbt-agent-gate/1.0.0/),
run `uvx dbt-agent-gate@1.0.0 demo --scenario compare`. For pull requests,
use `KirillBudou/dbt-agent-gate@v1.0.0` in the
[GitHub Action workflow](../README.md#github-action).

# Configuring dbt-agent-gate

Use a policy file to decide which static findings block a change. Use an eval
suite to specify what the queries must return on synthetic data. Start with
`dbt-agent-gate init --preset standard` in a new project. It creates
`dbt-agent-gate.yml` and an empty `evals/golden.yml`. Existing files require
`--force` to overwrite.

```sh
dbt-agent-gate check --manifest target/manifest.json --config dbt-agent-gate.yml
dbt-agent-gate check --manifest target/manifest.json --config dbt-agent-gate.yml \
  --eval-suite evals/golden.yml --baseline-manifest baseline/manifest.json
```

The CLI needs an explicit `--config` to use a local policy file. The
[GitHub Action](../action.yml) also picks up `dbt-agent-gate.yml` if present
in its working directory. Pass `--catalog target/catalog.json` when available
to add column information and table statistics.

## Policy file

```yaml
version: 1
extends: ["builtin:standard"]
fail_on: error
require_suppression_reason: true
allow_wildcard_ignore: false
include_packages: [shared_finance]
exclude_paths: ["models/sandbox/**", "models/**/experimental/**"]
exclude_models: ["tmp_*"]
layers:
  definitions:
    marts:
      name_prefixes: [fct_, dim_, mart_, rpt_]
  allowed_upstreams:
    marts: [staging, intermediate, marts, seed]
pii:
  pii_meta_keys:
    sensitivity: [restricted, personal]
finops:
  large_table_row_threshold: 5000000
  max_cluster_keys: 3
rules:
  MED-004: {severity: error}
  FINOPS-003:
    enabled: true
    params:
      check_ctes: true
      layer_severities: {intermediate: error}
```

### Inheritance and presets

Use integer `version: 1`. Unknown settings are rejected. `extends` takes a
list of `builtin:NAME` entries and local YAML paths relative to the declaring
file. Parents load left to right, then the child applies its overrides.
Mappings merge recursively. Scalars and lists replace earlier values. Cycles
are errors. For example, `extends: ["builtin:strict", "./team.yml"]` uses
the team settings to override strict defaults.

When the top-level file omits `extends`, the CLI uses `--preset` or
`standard`. An explicit `extends: []` starts from the schema defaults,
including the registry's default static rules, with no preset exclusions.

| Preset | Policy |
| --- | --- |
| `standard` | Enables all 18 static rules. Excludes `models/sandbox/**` and `tmp_*` models. |
| `strict` | Requires suppression reasons, checks CTE wildcards, and promotes MED-004, PII-003/004 and FINOPS-004/006 to errors. |
| `finops` | Runs only the eight static Snowflake cost checks. |
| `gdpr` | Keeps MED-001 through MED-004 and all PII rules. Promotes PII-003/004 to errors. |

See the [preset matrix and rule parameters](RULES_REFERENCE.md#built-in-preset-matrix).
Regenerate the reference with `uv run python scripts/generate_rules_docs.py`.

### Selection and failure

- `include_packages` adds exact package names to the root project. It defaults
  to an empty list. `exclude_paths` matches project-relative paths, with `*`
  for one segment and `**` for zero or more segments. `exclude_models` accepts
  case-sensitive globs against short names or unique IDs.
- Narrow the selection with `--select 'fct_*'`, an exact model ID, or a path
  glob. Append `+` for descendants or use `--include-downstream`.
  `--changed-only --base-ref origin/main` requires the Git history for a
  three-dot diff against HEAD. File paths in the manifest must match Git paths.
- `--packs medallion,pii,finops` filters the enabled static rules. Under
  `rules`, key each override by its ID and set any of `enabled` (boolean),
  `severity` (`error`, `warning`, `info`), or `params` (rule-specific mapping).
  The built-in registry validates rule IDs and `params` keys and types.
  Unknown rule IDs, unknown parameter keys and invalid types exit `2`.
- `fail_on` defaults to `error`. Set `warning` to fail on warnings too.
  The CLI inherits the policy unless you supply `--fail-on`. The Action
  likewise inherits `fail_on` unless you explicitly set its `fail-on` input.
  Suppressed findings do not count toward failure.
- SQL or Jinja parse errors fail the gate even when there are no blocking
  rule findings. Check `summary.parse_error_count` in the JSON report.

| Exit code | Meaning |
| --- | --- |
| `0` | Gate passed, including a `--changed-only` run with zero changed models. |
| `1` | Blocking finding, failed eval or SQL/Jinja parse failure. |
| `2` | Invalid usage, configuration or artifact, including an explicit `--select` selector that matches no models. |

### Inline suppressions

Put a directive on the SQL line that triggers a static finding or immediately
above it. Standalone directives target the next SQL line, skipping blank lines
and comments. Use `ignore-file` for an exception throughout a model.

```sql
-- dbt-agent-gate: ignore-file[MED-004] reason="Temporary migration model"
-- dbt-agent-gate: ignore[FINOPS-003] reason="Mirror the upstream export schema"
select * from {{ ref('stg_export') }}
```

Separate IDs with commas inside the brackets. Both `require_suppression_reason`
and `allow_wildcard_ignore` default to `false` in standard. When a reason is
required, a missing or blank quoted reason leaves the finding active.
Wildcards `[*]` and `[ALL]` require explicit opt-in. Inspect `parse_warnings`
for rejected directives and use `--show-suppressed` for human reports.
JSON includes `suppressed_findings`.

### Layers

`layers.order` defaults to `[source, staging, intermediate, marts]`.
`definitions` maps each layer to `tags`, `path_globs` and `name_prefixes`.
Tags take priority, then seed/snapshot resource types, paths, and finally
prefixes. Order breaks ties within a matching method. Tags and prefixes ignore
case. Unmatched models resolve to `unknown`.

| Layer | Default path and prefixes | `allowed_upstreams` |
| --- | --- | --- |
| staging | `models/staging/**`, `stg_` | source, seed |
| intermediate | `models/intermediate/**`, `int_` | staging, intermediate, seed |
| marts | `models/marts/**`, `fct_`, `dim_`, `mart_` | staging, intermediate, marts, seed |

Each layer also recognizes its own name as a tag. MED-002 checks direct parents.
MED-001 separately limits direct source access via `allowed_source_layers`.

### PII and masking

The `pii` mapping controls evidence the analyzer can see in artifacts and SQL.
Review the [standard preset](../src/dbt_agent_gate/rules/presets/standard.yml)
before replacing lists.

| Fields | Meaning |
| --- | --- |
| `pii_tags`, `pii_meta_keys` | Sensitive column tags and accepted values per metadata key. An empty list matches a truthy value, as for `gdpr_category`. |
| `masking_meta_keys`, `masking_tags` | Policy or tag declarations such as `masking_policy` and `masked`. Only tags matching `masking_tags` count as masking evidence in `ALTER TABLE ... MODIFY COLUMN ... SET TAG` post-hooks for PII-001/PII-002 (PII-003 also accepts `pii_tags`). Direct `SET MASKING POLICY` hooks always count. |
| `masking_hook_macros` | Recognized masking hooks, including `apply_masking_policy`. |
| `anonymization_functions` | Recognized SQL transforms such as `SHA2`. Review this list against your policy. |
| `heuristic_column_patterns` | Regular expressions for potentially sensitive names such as email and IBAN. Invalid patterns fail configuration loading. |
| `heuristic_ignore_prefixes`, `heuristic_ignore_suffixes` | Skip name heuristics for `has_`, `is_` and endings `_hash`, `_count`, `_flag`, `_is_valid` by default. |

These checks cannot confirm which policies are active in a live warehouse.

### Snowflake FinOps

A model is large if **any** signal matches under `finops`.

- Catalog rows meet `large_table_row_threshold` (10,000,000) or bytes meet
  `large_table_bytes_threshold` (1,073,741,824).
- A model tag matches `large_table_tags` (`large_table`, `ledger`, `high_volume`,
  `fact_large`).
- `large_table_meta_key` (default `table_size_tier`) has one of
  `large_table_meta_values` (`large` or `xlarge`).

FINOPS-002 expects large merges to have between one and `max_cluster_keys`
(default four) clustering keys. `sargable_sensitive_functions` lists functions
such as `DATE_TRUNC` and `CAST` that can interfere with pruning when applied
to filtered columns.

## Golden-query eval suites

Run a suite independently with `dbt-agent-gate eval --suite evals/golden.yml`
or add `--eval-suite` to `check`. Eval IDs describe outcomes. The suite selects
assertions independently of static rule overrides and inline suppressions.
Use `eval --select` with assertion IDs or model names/IDs to narrow a run.

Set `query_timeout_seconds` at the suite root to a finite number greater
than zero (default `30.0`). Each DuckDB fixture, model and assertion query
gets its own deadline. A timeout produces `EVAL-006`.

The transpiler preserves Snowflake case distinctions for quoted relation
identifiers in DuckDB. For example, `"Orders"` and `"orders"` remain distinct,
while `"ORDERS"` and unquoted `orders` refer to the same relation.

The following suite exercises all five assertion types with a synthetic
model fixture. Run it with the [ledger manifests](../examples/fintech_ledger/README.md).
A model fixture replaces its SQL and upstream dependencies. To exercise actual
model logic, use source fixtures as in the
[complete finance suite](../examples/fintech_ledger/evals/finance_golden.yml).

```yaml
version: 1
name: Synthetic ledger totals
query_timeout_seconds: 30.0
fixtures_dir: "."
fixtures:
  model.fintech_ledger.fct_daily_net_revenue:
    format: inline
    types: {country_code: VARCHAR, net_revenue_eur: INTEGER}
    rows:
      - {country_code: FR, net_revenue_eur: 30}
      - {country_code: MT, net_revenue_eur: 20}
  model.fintech_ledger.int_payments_eur:
    format: inline
    rows: [{amount: 25}, {amount: 25}]
assertions:
  - id: total
    type: metric_tolerance
    model: fct_daily_net_revenue
    query: "SELECT SUM(net_revenue_eur) FROM {{ target }}"
    expected: 50
    abs_tol: 0.01
  - id: one_per_country
    type: grain_invariant
    model: fct_daily_net_revenue
    grain_columns: [country_code]
    expected_row_count: 2
  - id: by_country
    type: rowset_snapshot
    model: fct_daily_net_revenue
    expected_rows:
      - {country_code: MT, net_revenue_eur: 20}
      - {country_code: FR, net_revenue_eur: 30}
  - id: reconciled
    type: conservation
    left_model: fct_daily_net_revenue
    left_query: "SELECT SUM(net_revenue_eur) FROM {{ left }}"
    right_model: int_payments_eur
    right_query: "SELECT SUM(amount) FROM {{ right }}"
  - id: drift
    type: baseline_diff
    model: fct_daily_net_revenue
    grain_columns: [country_code]
    metric_columns: [net_revenue_eur]
    rel_tol: 0.001
```

### Fixtures

Use integer `version: 1` and a required suite `name`. `fixtures` defaults to
an empty mapping and `assertions` to an empty list. Key fixtures by source
unique ID, model unique ID or unambiguous model name. File `path` and
`expected_file` are relative to `fixtures_dir` (default `.` under the suite
file's directory). Paths must be relative and resolve inside the suite directory.

| `format` | Fields |
| --- | --- |
| `csv` | Required `path`, optional `delimiter` (comma) and `header` (`true`). |
| `parquet` | Required `path` to a local Parquet file. |
| `json` or `jsonl` | Required `path` to JSON or newline-delimited JSON. |
| `inline` | `rows` is a list of mappings. Supply `types` for an empty relation. |

All formats accept a `types` mapping of column names to SQL type strings.
Use `VARCHAR` for identifiers with leading zeros. Quote types containing
commas in flow mappings, for example `{amount: "DECIMAL(18,2)"}`.

### Assertion options

Each assertion requires a unique string `id` and a `type`. Add an optional
`description` for readers. Use a model ID or unambiguous name for each target.

| Type | Required input and behavior | Optional fields |
| --- | --- | --- |
| `metric_tolerance` | `model`, scalar `query` using `{{ target }}`, numeric `expected` | `abs_tol`, `rel_tol` |
| `grain_invariant` | `model` and nonempty `grain_columns` must identify unique rows | `allow_null_grain: false`, `expected_row_count`, `min_rows`, `max_rows` |
| `rowset_snapshot` | `model` and exactly one of `expected_file` (CSV, Parquet, JSON or JSONL) or `expected_rows` | `order_sensitive: false`, `float_decimals: 2`, `ignore_columns: []`, `max_diff_rows: 20` |
| `conservation` | `left_model`, `right_model`, scalar `left_query` and `right_query` using `{{ left }}` and `{{ right }}` | `abs_tol`, `rel_tol` |
| `baseline_diff` | `model` and a baseline manifest for comparison of schemas and counts | `grain_columns: []`, `metric_columns: []`, `ignore_columns: []`, `compare_rowset: true`, `float_decimals: 4`, `max_diff_rows: 20`, `abs_tol`, `rel_tol` |

Tolerances default to zero. The allowed difference is the larger of `abs_tol`
and `rel_tol` times the absolute expected or baseline value. Conservation uses
the larger absolute value of the two totals. `rel_tol: 0.01` means 1%.
Counts and tolerances must be nonnegative. Set `float_decimals: null` to skip
rounding. `max_diff_rows` bounds the reported examples. Snapshot diffs encode
binary (`BLOB`) values as JSON-safe hexadecimal strings such as `"0x00ff"`.

Without `--baseline-manifest` the runner skips `baseline_diff`. With a baseline
it compares both graphs on the same fixtures, including distinct grain counts
and sums of configured metrics. Rowset comparison is independent of metric
tolerance. Disable it to allow row changes that preserve the other invariants.
Fixture loading, transpilation or execution failures can surface as EVAL-006.

## JSON Schema

Generate editor schemas from the installed version. Run the gate as well to
check file references, inheritance and cross-field constraints.

```sh
dbt-agent-gate schema --target config --output gate.schema.json
dbt-agent-gate schema --target eval --output eval.schema.json
```

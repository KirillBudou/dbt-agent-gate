# EU FinTech Ledger — `dbt-agent-gate` Example Project

This standalone example project mirrors the synthetic **EU FinTech Ledger** bundled inside `dbt-agent-gate demo`. It uses **100% synthetic data** (`@example.invalid` emails and fake IBANs such as `DE00000000000000000001`) and runs **100% offline** with zero Snowflake credentials.

## Project Topology

```text
FINTECH_RAW (Sources)
├── raw_stripe.payments         (Stripe payment events in cents, multi-currency)
├── raw_kyc.customers           (KYC revision history with email & IBAN PII; C-102 has 2 rows)
└── raw_fx.daily_rates          (Daily EUR FX fixing rates)

FINTECH_ANALYTICS.STAGING (Views, 1:1 with sources)
├── stg_stripe_payments         (Snowflake NVL / IFF / DATE_TRUNC normalization)
├── stg_kyc_customers           (Deduplicates KYC via QUALIFY ROW_NUMBER(); preserves PII masking)
└── stg_fx_daily_rates          (Typed FX rates)

FINTECH_ANALYTICS.INTERMEDIATE (Views)
└── int_payments_eur            (Joins payments + FX rates; computes EUR amounts)

FINTECH_ANALYTICS.MARTS (Contract-enforced tables & incremental ledger)
├── fct_daily_net_revenue       (Daily EUR gross/net revenue per country)
├── fct_ledger_entries          (45M-row incremental merge ledger with predicates + cluster_by)
└── dim_customers               (SHA2-hashed email + masked IBAN with copy_grants + post_hook)

EXPOSURES
└── finance_executive_dashboard (Depends on fct_daily_net_revenue, dim_customers)
```

## Running `dbt-agent-gate` Against This Example

From `examples/fintech_ledger/`:

### 1. Clean Baseline (Expected: Pass — 0 errors, 0 warnings, 4/4 golden evals)

```bash
dbt-agent-gate check \
  --manifest fixtures/clean/manifest.json \
  --catalog fixtures/clean/catalog.json \
  --config dbt-agent-gate.yml \
  --eval-suite evals/finance_golden.yml
```

### 2. Simulated Bad Agent PR (Expected: Fail across all 4 pillars)

```bash
dbt-agent-gate check \
  --manifest fixtures/bad_agent_pr/manifest.json \
  --catalog fixtures/bad_agent_pr/catalog.json \
  --config dbt-agent-gate.yml \
  --eval-suite evals/finance_golden.yml
```

What `fixtures/bad_agent_pr/` simulates when an AI coding agent edits finance marts without guardrails:

| Model | Regressions Introduced | Rules Triggered |
| :--- | :--- | :--- |
| `fct_daily_net_revenue` | Joins raw `source('raw_kyc', 'customers')` directly (skipping `stg_kyc_customers` deduplication), groups by `c.kyc_tier` (fanning out `C-102` in `FR` from 3 to 4 rows and inflating net EUR revenue from `2746.00` to `3896.00`, `+41.88%`), and adds non-sargable `DATE_TRUNC('day', p.created_at) >= '2026-01-01'`. | `MED-001`, `MED-002`, `FINOPS-004`, `EVAL-001`, `EVAL-002`, `EVAL-003`, `EVAL-004` |
| `dim_customers` | Replaces `SHA2(email, 256)` with `LOWER(email) AS customer_email`, drops PII/masking metadata, and projects `SELECT * FROM customers_enriched`. | `PII-001`, `PII-002`, `PII-004`, `FINOPS-003` |
| `fct_ledger_entries` | Hardcodes `FINTECH_RAW.RAW_FX.DAILY_RATES`, removes `{% if is_incremental() %}` predicate, and drops `incremental_predicates` and `cluster_by` on a 45M-row / 6 GiB `ledger`-tagged merge model. | `MED-003`, `FINOPS-001`, `FINOPS-002` (escalated to `error`) |

### 3. PR vs Main Baseline Drift Comparison (`EVAL-005`)

```bash
dbt-agent-gate check \
  --manifest fixtures/bad_agent_pr/manifest.json \
  --catalog fixtures/bad_agent_pr/catalog.json \
  --baseline-manifest fixtures/clean/manifest.json \
  --config dbt-agent-gate.yml \
  --eval-suite evals/finance_golden.yml
```

### 4. One-Command Bundled Demo

You can also run the identical bundled scenarios from any working directory without cloning the repository:

```bash
dbt-agent-gate demo --scenario clean
dbt-agent-gate demo --scenario bad-agent-pr
dbt-agent-gate demo --scenario compare
```

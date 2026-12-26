# Run dbt-agent-gate over MCP

The optional MCP v2 server speaks JSON-RPC over stdio. A client can check
draft Snowflake SQL, inspect dbt artifacts and run synthetic DuckDB evals
before opening a pull request. It needs no warehouse credentials.

## Install and launch

Use Python 3.11+ and uv. The server waits for a client on stdin.

### Published package

Use uvx to install the MCP extra and start the server in one command.

```sh
uvx --from 'dbt-agent-gate[mcp]' dbt-agent-gate mcp \
  --workspace-root /absolute/path/to/project --config dbt-agent-gate.yml
```

### Local checkout / offline

From the repository root, sync the MCP extra and launch the example.
For a fully offline setup, cache the dependencies first and set `UV_OFFLINE=1`.

```sh
uv sync --locked --extra mcp
uv run --extra mcp dbt-agent-gate mcp \
  --workspace-root examples/fintech_ledger --config dbt-agent-gate.yml
```

## Configure a client

Replace `/absolute/path/to/project` with the dbt project directory. For the
walkthrough below, point it at the checkout's `examples/fintech_ledger`.
Omit `--config` and its value if you want the standard preset without a local
file. Merge the entry with any servers you already use.

These examples use the published package. To use a local checkout offline,
set `command` to the absolute path of the synced checkout's
`.venv/bin/dbt-agent-gate` and remove the first three arguments
(`--from`, `dbt-agent-gate[mcp]` and `dbt-agent-gate`). The first argument
will then be `mcp`.

### Claude Code

Use [project configuration](https://code.claude.com/docs/en/mcp) in `.mcp.json`
at the project root. Review and approve the project server in Claude Code.

```json
{
  "mcpServers": {
    "dbt-agent-gate": {
      "type": "stdio",
      "command": "uvx",
      "args": ["--from", "dbt-agent-gate[mcp]", "dbt-agent-gate", "mcp",
               "--workspace-root", "/absolute/path/to/project", "--config", "dbt-agent-gate.yml"]
    }
  }
}
```

### Codex CLI

Add the server to [Codex MCP settings](https://developers.openai.com/codex/mcp/)
in `~/.codex/config.toml`.

```toml
[mcp_servers.dbt-agent-gate]
command = "uvx"
args = [
  "--from", "dbt-agent-gate[mcp]", "dbt-agent-gate", "mcp",
  "--workspace-root", "/absolute/path/to/project", "--config", "dbt-agent-gate.yml"
]
```

### Cursor

Add this entry to `.cursor/mcp.json` in the project root. See the
[MCP guide to local servers](https://modelcontextprotocol.io/docs/develop/connect-local-servers)
for connection and troubleshooting steps.

```json
{
  "mcpServers": {
    "dbt-agent-gate": {
      "command": "uvx",
      "args": ["--from", "dbt-agent-gate[mcp]", "dbt-agent-gate", "mcp",
               "--workspace-root", "/absolute/path/to/project", "--config", "dbt-agent-gate.yml"]
    }
  }
}
```

### Antigravity

Open [Manage MCP Servers → View raw config](https://antigravity.google/docs/mcp/)
in the IDE and add this entry to `mcp_config.json`.

```json
{
  "mcpServers": {
    "dbt-agent-gate": {
      "command": "uvx",
      "args": ["--from", "dbt-agent-gate[mcp]", "dbt-agent-gate", "mcp",
               "--workspace-root", "/absolute/path/to/project", "--config", "dbt-agent-gate.yml"]
    }
  }
}
```

## Tool reference

Arguments are strings except `models`, `packs` and `select`, which take lists
of strings. Optional arguments default to `null` unless shown. Where accepted,
`config_path` overrides the server's default for that request.

| Tool | Required arguments | Optional arguments | Result |
| --- | --- | --- | --- |
| `gate_check_project` | `manifest_path` | `catalog_path`, `config_path`, `models`, `packs` | Full static gate report, including `summary.passed`, `findings`, `suppressed_findings` and `parse_warnings`. |
| `gate_check_sql` | `sql` | `model_name="draft_model"`, `layer="marts"`, `materialized="table"`, `manifest_path`, `config_path` | `passed`, `summary`, `findings` and `parse_warnings` for a nonempty draft. |
| `gate_trace_pii_lineage` | `manifest_path`, `model_name` | `column_name`, `catalog_path`, `config_path` | `model`, `relation`, `columns` with classifications, masking evidence and lineage `hops`, and `warnings`. Use a unique ID if the short name is ambiguous. |
| `gate_run_evals` | `manifest_path`, `suite_path` | `baseline_manifest_path`, `select` | `passed`, `suite_name`, `evals_executed`, `evals_passed`, `evals_failed`, `findings`, `metric_deltas` and `duration_ms`. Select assertion IDs or model names/IDs. |
| `gate_list_rules` | None | `pack` | A `rules` array with IDs, names, descriptions, default severities, pillar, static and SQL support flags and remediation. |

For `gate_check_sql`, pass `manifest_path` to resolve the draft model's
`ref` and `source` dependencies and trace upstream PII lineage. This enables
the manifest-backed rules `MED-001`, `MED-002`, `PII-001` and `PII-002`
for the draft. Valid `materialized` values are `table`, `view`, `incremental`,
`ephemeral`, `materialized_view` and `dynamic_table`.

Project `models` accepts CLI model selectors. `packs` restricts static checks
to `medallion`, `pii` or `finops`. The catalog filter `pack` also accepts
`eval`. A failed gate is a normal tool result. Invalid paths, ambiguous names
and invalid inputs can return tool errors.

## JSON resources

- `dbt-agent-gate://rules/catalog` serves the complete [rule catalog](RULES_REFERENCE.md)
  in the same JSON format as `gate_list_rules`.
- `dbt-agent-gate://presets` maps `standard`, `strict`, `finops` and `gdpr`
  to `yaml` (original text) and `parsed` (the mapping before inheritance).

## Pre-PR self-check

With the [ledger example](../examples/fintech_ledger/README.md) as workspace root,
ask your agent to follow these steps.

1. Run `gate_check_sql` on the draft with its actual layer and materialization.
   Use `gate_list_rules` to interpret any IDs.
2. Run `gate_check_project` with `manifest_path="fixtures/bad_agent_pr/manifest.json"`
   and `catalog_path="fixtures/bad_agent_pr/catalog.json"`. Check
   `summary.passed` and review parse warnings.
3. Use `gate_trace_pii_lineage` on that manifest with `model_name="dim_customers"`
   and `column_name="customer_email"`. Inspect the upstream PII and masking flags.
4. Call `gate_run_evals` with the following arguments. Compare metric deltas
   with the grain violation before changing a threshold.

```json
{
  "manifest_path": "fixtures/bad_agent_pr/manifest.json",
  "suite_path": "evals/finance_golden.yml",
  "baseline_manifest_path": "fixtures/clean/manifest.json"
}
```

5. Repeat with the clean candidate to confirm recovery. In a real project,
   refresh candidate artifacts after editing SQL and rerun both checks before
   opening the PR. The server reads the supplied artifacts as-is.

## Process and file boundaries

- Reserve stdout for JSON-RPC. Keep wrapper logging on stderr. If startup
  fails, check the executable path, MCP v2 installation, root and policy file.
- `--workspace-root` must exist. Relative paths resolve from it and resolved
  paths must stay inside it, including symlinks, inherited configs, fixtures
  and snapshots. Omitting it uses the process working directory for relative
  paths and removes the server's workspace boundary.
- Use trusted projects and synthetic fixtures. Limit the server process's
  filesystem access. Findings can include SQL snippets, names and example
  values that your MCP client may share with its model. Keep secrets and
  real customer data out of inputs. See [configuration](CONFIGURATION.md)
  for fixture path limits and suppression controls.

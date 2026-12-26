# Security policy

The supported release series is **0.1.x**. Use the latest patch in this series.

## Report a vulnerability

[Open a private GitHub Security Advisory](https://github.com/KirillBudou/dbt-agent-gate/security/advisories/new).
Include the affected version, impact and minimal reproduction steps with
synthetic inputs. Keep exploit details out of public issues and pull requests.
Remove credentials, private SQL and real customer data from all attachments.

## Security boundaries

- The gate analyzes local artifacts with zero live Snowflake credentials.
  Reports may contain SQL, relation names and example rows. Review them before
  sharing a PR comment, workflow summary or MCP response.
- Templates render in a Jinja sandbox with dbt helpers. Run untrusted projects
  in a restricted process with limited memory, CPU and filesystem access.
- DuckDB runs candidate and baseline queries in separate in-memory sessions.
  The runner loads local fixtures before disabling external access for model
  and assertion SQL. Each query has a configurable timeout of 30 seconds by
  default. The timeout does not cap memory or total suite duration.
- Set MCP `--workspace-root` to the smallest project directory needed. It
  constrains resolved paths, including symlinks and inherited policies.
  Omitting it removes the server's workspace restriction.

See [eval configuration](docs/CONFIGURATION.md) and [MCP setup](docs/MCP_SETUP.md)
for details.

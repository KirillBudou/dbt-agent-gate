"""Privacy checks over source, model, catalog and stateless projection evidence."""

import json
from pathlib import Path
from typing import Any

import pytest
from sqlglot.schema import MappingSchema

from dbt_agent_gate.artifacts.catalog import merge_catalog, parse_catalog_data
from dbt_agent_gate.artifacts.loader import LoadedProject, ProjectLoader
from dbt_agent_gate.artifacts.manifest import parse_manifest_data
from dbt_agent_gate.artifacts.schema_builder import build_mapping_schema
from dbt_agent_gate.models.config import GateConfig, PiiConfig, RuleOverride
from dbt_agent_gate.models.diagnostics import Finding
from dbt_agent_gate.rules import RuleEngine

pytestmark = pytest.mark.unit
SOURCE = "source.shop.raw.users"
STAGE = "model.shop.stg_users"
MODEL = "model.shop.output"
TAGGED = {"meta": {"pii": True}}
MASKED = {"meta": {"pii": True, "masking_policy": "mask_email"}}


def check(
    rule: str,
    *,
    projection: str = "email",
    layer: str = "marts",
    exposed: bool = False,
    empty_schema: bool = False,
    params: dict[str, Any] | None = None,
    catalog: dict[str, Any] | None = None,
    columns: dict[str, Any] | None = None,
    pii: PiiConfig | None = None,
    **config: Any,
) -> list[Finding]:
    graph = parse_manifest_data(
        {
            "metadata": {"dbt_schema_version": "v12", "project_name": "shop"},
            "sources": {
                SOURCE: {
                    "source_name": "raw",
                    "schema": "raw",
                    "columns": {"email": TAGGED, "id": {}},
                }
            },
            "nodes": {
                STAGE: {
                    "raw_code": "select id, email from {{ source('raw', 'users') }}",
                    "depends_on": {"nodes": [SOURCE]},
                    "columns": {"email": MASKED},
                },
                MODEL: {
                    "raw_code": " ".join(("select", projection, "from {{ ref('stg_users') }}")),
                    "original_file_path": f"models/{layer}/output.sql",
                    "schema": "reports",
                    "depends_on": {"nodes": [STAGE]},
                    "config": config,
                    "columns": columns or {},
                },
            },
            "exposures": {"exposure.shop.bi": {"depends_on": {"nodes": [MODEL]}}}
            if exposed
            else {},
        }
    )
    if catalog:
        graph = merge_catalog(graph, parse_catalog_data(catalog))
    schema = MappingSchema(dialect="snowflake") if empty_schema else build_mapping_schema(graph)
    settings = GateConfig(pii=pii or PiiConfig(), rules={rule: RuleOverride(params=params or {})})
    loaded = LoadedProject(graph, settings, (MODEL,), schema)
    report = RuleEngine().evaluate_project(loaded, packs=["pii"])
    assert not report.parse_warnings
    return [f for f in report.findings if f.rule_id == rule]


def test_three_hop_transformed_pii() -> None:
    (finding,) = check("PII-001", projection="lower(trim(email)) as contact")
    assert [hop.node_id for hop in finding.lineage_trace] == [SOURCE, STAGE, MODEL]
    assert finding.lineage_trace[-1].classification == "transformed_pii"
    assert "RAW.USERS.EMAIL -> STG_USERS.EMAIL -> REPORTS.OUTPUT.CONTACT" in finding.remediation
    assert "metadata" in finding.message and "masking" in finding.message


def test_retained_protection_and_opt_out() -> None:
    assert not check("PII-001", columns={"email": MASKED})
    assert not check(
        "PII-001",
        columns={"email": {"policy_tags": ["private"]}},
        params={"require_tag_propagation": False},
    )


@pytest.mark.parametrize("expr", ["sha2(email,256)", "count(distinct email)"])
def test_safe_transformations(expr: str) -> None:
    assert not check("PII-001", projection=f"{expr} as email")
    assert not check("PII-002", projection=f"{expr} as email")


def test_mask_drop_even_outside_required_layers() -> None:
    (finding,) = check("PII-001", layer="staging", columns={"email": TAGGED})
    assert "masking" in finding.message and "metadata" not in finding.message


@pytest.mark.parametrize("rule", ["PII-001", "PII-002"])
def test_wildcard_fallback_is_reported_once(rule: str) -> None:
    (finding,) = check(rule, projection="*", empty_schema=True)
    assert finding.lineage_trace[-1].column == "EMAIL"


@pytest.mark.parametrize("rule", ["PII-001", "PII-002"])
@pytest.mark.parametrize(
    ("incremental", "full", "branch"),
    [("email", "sha2(email)", "incremental"), ("sha2(email)", "email", "full_refresh")],
)
def test_branch_specific_exposure(rule: str, incremental: str, full: str, branch: str) -> None:
    projection = (
        "{% if is_incremental() %}" + incremental + "{% else %}" + full + "{% endif %} as contact"
    )
    (finding,) = check(rule, projection=projection)
    assert finding.message.endswith(f" (in {branch} branch).")
    assert finding.metadata["branch"] == branch
    assert finding.metadata["column"] == "CONTACT"


@pytest.mark.parametrize("rule", ["PII-001", "PII-002"])
def test_incremental_only_projection_line(rule: str) -> None:
    projection = "id\n{% if is_incremental() %}\n, email as contact\n{% endif %}"
    (finding,) = check(rule, projection=projection)
    assert finding.location and finding.location.start_line == 3
    assert finding.metadata["branch"] == "incremental"


@pytest.mark.parametrize("rule", ["PII-001", "PII-002"])
def test_safe_branch_suppression_cannot_hide_incremental_leak(rule: str) -> None:
    projection = (
        "\n{% if is_incremental() %}\nemail as contact\n{% else %}\n"
        f"sha2(email) as contact -- dbt-agent-gate: ignore[{rule}]\n"
        "{% endif %}"
    )
    (finding,) = check(rule, projection=projection)
    assert finding.location and finding.location.start_line == 3
    assert finding.metadata["branch"] == "incremental"


@pytest.mark.parametrize("rule", ["PII-001", "PII-002"])
def test_full_refresh_hook_leaves_incremental_projection_unmasked(rule: str) -> None:
    hook = (
        "{% if not is_incremental() %}alter table {{ this }} modify column email "
        "set masking policy m{% endif %}"
    )
    (finding,) = check(
        rule,
        projection="email {% if is_incremental() %}, id{% endif %}",
        post_hook=hook,
        columns={"email": TAGGED},
    )
    assert finding.metadata["branch"] == "incremental"


@pytest.mark.parametrize("rule", ["PII-001", "PII-002"])
def test_shared_branch_outcomes(rule: str) -> None:
    extra = " as contact {% if is_incremental() %}, id{% endif %}"
    (finding,) = check(rule, projection="email" + extra)
    assert "branch" not in finding.metadata and "branch" not in finding.message
    assert not check(rule, projection="sha2(email)" + extra)


@pytest.mark.parametrize("rule", ["PII-001", "PII-002"])
@pytest.mark.parametrize(
    "expr",
    [
        "object_construct(*)",
        "object_construct(stg_users.*)",
        "object_construct_keep_null(*)",
        "array_construct(*)",
        "object_construct('k', id, 'rest', object_construct(*))",
    ],
)
def test_nested_wildcard_exposure(rule: str, expr: str) -> None:
    (finding,) = check(rule, projection=f"{expr} as payload")
    assert finding.metadata["column"] == "PAYLOAD"
    assert finding.lineage_trace[-1].classification == "transformed_pii"
    assert finding.lineage_trace[0].column == "EMAIL"


@pytest.mark.parametrize(
    "expr",
    [
        "object_construct(* exclude (email))",
        "object_construct(stg_users.* exclude (email))",
        "count(*)",
        "hash(*)",
    ],
)
def test_nested_wildcard_protection(expr: str) -> None:
    assert not check("PII-002", projection=f"{expr} as payload")


def test_unmasked_mart_and_exposed_staging() -> None:
    for layer, exposed in (("marts", False), ("staging", True)):
        (finding,) = check("PII-002", layer=layer, exposed=exposed)
        assert len(finding.lineage_trace) == 3
        assert finding.model_id == MODEL


def test_masked_output_and_unexposed_intermediate() -> None:
    assert not check("PII-002", columns={"email": MASKED})
    assert not check("PII-002", layer="intermediate")
    assert not check(
        "PII-002", post_hook="alter table output modify column email set masking policy m"
    )


@pytest.mark.parametrize("rule", ["PII-001", "PII-002"])
@pytest.mark.parametrize(
    ("action", "masked"),
    [
        ("tag finance.cost_center = 'sales'", False),
        ("tag masked = 'true'", True),
        ("tag governance.MASKED = 'true'", True),
        ("masking policy governance.mask_email", True),
    ],
)
def test_hook_masking_evidence(rule: str, action: str, masked: bool) -> None:
    hook = "alter table {{ this }} modify column email set " + action
    findings = check(rule, columns={"email": TAGGED}, post_hook=hook)
    assert len(findings) == (0 if masked else 1)


@pytest.mark.parametrize(
    ("tag", "masked"),
    [
        ("governance.pii_mask", True),
        ("gov_db.GOVERNANCE.PII_MASK", True),
        ("finance.pii_mask", False),
        ("pii_mask", False),
        ('"governance.pii_mask"', False),
        ('"Gov.Sec"."Mask"', True),
        ('"Gov.Sec"."MASK"', False),
    ],
)
def test_qualified_masking_hook_tags(tag: str, masked: bool) -> None:
    pii = PiiConfig(masking_tags=("governance.pii_mask", '"Gov.Sec"."Mask"'))
    hook = "alter table {{ this }} modify column email set tag " + tag + " = 'true'"
    for rule in ("PII-001", "PII-002"):
        findings = check(rule, columns={"email": TAGGED}, post_hook=hook, pii=pii)
        assert len(findings) == (0 if masked else 1)


def test_restricted_schema_and_macro_alone() -> None:
    assert not check("PII-002", exposed=True, params={"exclude_schemas": ["RePoRtS"]})
    assert check("PII-002", post_hook="{{ apply_masking_policy() }}")


@pytest.mark.parametrize("tag", ['"WHERE"', 'gov."SELECT"'])
def test_keyword_masking_tag(tag: str) -> None:
    hook = f"alter table output modify column email set tag {tag} = 'true'"
    assert not check("PII-002", post_hook=hook, pii=PiiConfig(masking_tags=(tag,)))


def test_multiple_tag_assignments_and_removals() -> None:
    prefix = "alter table output modify column email "
    set_tags = prefix + "set tag governance.other = '1', governance.masked = 'true'"
    unset_tags = prefix + "unset tag (governance.other, governance.masked)"
    assert not check("PII-002", post_hook=set_tags)
    assert check("PII-002", post_hook=[set_tags, unset_tags])


def test_full_refresh_of_governed_table() -> None:
    assert check("PII-003", materialized="table")
    assert check(
        "PII-003", projection="id", materialized="incremental", grants={"select": ["role"]}
    )
    assert check(
        "PII-003", projection="id", materialized="table", columns={"id": {"tags": ["masked"]}}
    )
    assert not check("PII-003", projection="id", materialized="table", columns={"id": {}})


@pytest.mark.parametrize(
    "settings",
    [
        {"copy_grants": True},
        {"post_hook": "{{ apply_snowflake_tags() }}"},
        {"post_hook": "{{ pkg.apply_snowflake_tags() }}"},
        {"post_hook": "call apply_snowflake_tags()"},
        {"post_hook": "alter table output modify column email set masking policy mask_email"},
    ],
)
def test_refresh_protection(settings: dict[str, Any]) -> None:
    assert not check("PII-003", materialized="table", **settings)


@pytest.mark.parametrize(
    "hook",
    [
        "{% if false %}{{ apply_snowflake_tags() }}{% endif %}",
        "{% if is_incremental() %}{{ pkg.apply_snowflake_tags() }}{% endif %}",
        "{% if false %}call apply_snowflake_tags(){% endif %}",
        "{{ apply_snowflake_tags() }}{{ 1 / 0 }}",
    ],
)
def test_dead_or_broken_masking_hook_does_not_protect(hook: str) -> None:
    assert check("PII-003", materialized="table", post_hook=hook)


def test_unset_policy_does_not_protect() -> None:
    assert check(
        "PII-003",
        materialized="table",
        post_hook="alter table output modify column email unset masking policy",
    )


def test_ephemeral_and_view_policy() -> None:
    hook = "{{ apply_meta_as_tags() }}"
    assert not check("PII-003", materialized="ephemeral")
    assert check("PII-003", materialized="view")
    assert not check("PII-003", materialized="view", params={"check_views": False})
    assert check("PII-003", materialized="view", post_hook=hook)
    assert not check("PII-003", materialized="view", secure=True, post_hook=hook)


@pytest.mark.parametrize("materialized", ["table", "incremental", "view"])
def test_refresh_protection_requires_all_columns_and_preserves_grants(materialized: str) -> None:
    settings: dict[str, Any] = {
        "materialized": materialized,
        "secure": materialized == "view",
        "projection": "email, iban",
        "columns": {"iban": MASKED},
    }
    email = "alter table {{ this }} modify column email set masking policy mask_email"
    iban = "alter table {{ this }} modify column iban set tag gov.pii = 'yes'"
    assert check("PII-003", post_hook=email, **settings)
    assert not check("PII-003", post_hook=[email, iban], **settings)
    assert not check("PII-003", post_hook="{{ apply_meta_as_tags() }}", **settings)
    settings["grants"] = {"select": ["reader"]}
    assert check("PII-003", post_hook=[email, iban], **settings)
    assert check("PII-003", post_hook="{{ apply_meta_as_tags() }}", **settings)
    assert not check("PII-003", copy_grants=True, **settings)


def test_catalog_only_names_and_model_selection() -> None:
    catalog: dict[str, Any] = {
        "nodes": {MODEL: {"columns": {"USER_EMAIL": {}}}, STAGE: {"columns": {"SSN": {}}}},
        "sources": {SOURCE: {"columns": {"IBAN": {}}}},
    }
    matches = check("PII-004", catalog=catalog)
    assert {(f.model_id, f.metadata["column"]) for f in matches} == {
        (SOURCE, "IBAN"),
        (MODEL, "USER_EMAIL"),
    }


def test_explicit_classification_and_heuristic_exemptions() -> None:
    assert not check(
        "PII-004",
        columns={
            "email": TAGGED,
            "phone": {"meta": {"pii": False}},
            "HAS_SSN": {},
            "IBAN_HASH": {},
        },
    )


def test_classified_aggregate_and_hash() -> None:
    for projection in ("count(email) as email", "sha2(email,256) as email"):
        assert not check("PII-004", projection=projection, columns={"email": {}})


@pytest.mark.parametrize(
    "projection",
    [
        "sha2(email,256) as email",
        "count(distinct email) as email",
        "count(*) as email",
        "hash(ssn) as ssn",
        "has_iban, email_count, phone_hash",
        "email as customer_key",
    ],
)
def test_draft_safe_outputs(projection: str) -> None:
    sql = " ".join(("select", projection, "from t"))
    assert not RuleEngine().evaluate_sql(sql, packs=["pii"]).findings


def test_draft_incremental_suspected_pii_and_deduplication() -> None:
    sql = "select {% if is_incremental() %}EMAIL, ssn{% else %}email{% endif %} from t"
    findings = RuleEngine().evaluate_sql(sql, packs=["pii"]).findings
    assert sorted(f.metadata["column"] for f in findings) == ["email", "ssn"]


@pytest.mark.parametrize("hashed", ["hash(id)", "hash(email)"])
def test_suspected_pii_requires_protection_in_every_variant(hashed: str) -> None:
    projection = "{% if is_incremental() %}id{% else %}" + hashed + "{% endif %} as customer_ssn"
    (finding,) = check("PII-004", projection=projection)
    assert finding.metadata["column"] == "CUSTOMER_SSN"
    assert not check("PII-004", projection=projection.replace("%}id", "%}sha2(id)"))


@pytest.mark.parametrize("expr", ["max(email)", "iff(ok, sha2(email,256), email)", "lower(email)"])
def test_draft_leaking_expression(expr: str) -> None:
    sql = "\n".join(("select id,", expr, "as user_email from t"))
    (finding,) = RuleEngine().evaluate_sql(sql, packs=["pii"]).findings
    assert finding.rule_id == "PII-004"
    assert finding.location and finding.location.start_line == 2


@pytest.mark.parametrize("documented", [False, True])
@pytest.mark.parametrize("leak_line", [3, 5])
def test_suspected_pii_line_tracks_unprotected_branch(documented: bool, leak_line: int) -> None:
    safe = "hash(id) as customer_ssn -- dbt-agent-gate: ignore[PII-004]"
    raw = "id as customer_ssn"
    inc, full = (raw, safe) if leak_line == 3 else (safe, raw)
    projection = "\n{% if is_incremental() %}\n" + inc + "\n{% else %}\n" + full + "\n{% endif %}"
    columns: dict[str, Any] = {"customer_ssn": {}} if documented else {}
    (finding,) = check("PII-004", projection=projection, columns=columns)
    assert finding.location and finding.location.start_line == leak_line


def test_suspected_pii_distinguishes_omitted_from_unknown_outputs() -> None:
    projection = "{% if is_incremental() %}id{% else %}hash(id) as customer_ssn{% endif %}"
    assert not check("PII-004", projection=projection)
    assert check("PII-004", projection=projection.replace("%}id", "%}*"))


@pytest.mark.parametrize(
    "expr",
    ["object_construct('k', hash(id), 'v', object_construct(*))", "array_construct(hash(id), *)"],
)
def test_suspected_pii_unprotected_wildcard_sibling(expr: str) -> None:
    (finding,) = check(
        "PII-004", projection=f"{expr} as customer_ssn", columns={"customer_ssn": {}}
    )
    assert finding.metadata["column"] == "customer_ssn"


@pytest.mark.parametrize("source", ["a", "{{ ref('stg_users') }}"])
def test_suspected_pii_union_count_with_raw_arm(source: str) -> None:
    projection = "count(*) as ssn from SOURCE union all select ssn".replace("SOURCE", source)
    (finding,) = check("PII-004", projection=projection)
    assert finding.metadata["column"] == "SSN"


def test_pii_cluster_expression() -> None:
    (finding,) = check("PII-005", cluster_by=["substr(email,1,3)", "EMAIL"])
    assert finding.metadata["column"] == "EMAIL" and len(finding.lineage_trace) == 3


def test_surrogate_cluster_key() -> None:
    assert not check("PII-005", cluster_by=["id", "to_date(event_ts)"])


def test_cluster_anonymized_vs_locally_tagged() -> None:
    assert not check("PII-005", projection="sha2(email,256) as digest", cluster_by="digest")
    assert check("PII-005", projection="id", cluster_by="id", columns={"id": TAGGED})


@pytest.mark.parametrize(
    "sql",
    [
        "select count(*) over(partition by id) as email from t",
        "select iff(flag, sha2(email,256), hash(email)) as email from t",
        "select case when flag then hash(email) else md5(email) end as email from t",
        "select hash(email) as email from t union all select hash(email) from b",
    ],
)
def test_draft_only_protected_values(sql: str) -> None:
    assert not RuleEngine().evaluate_sql(sql, packs=["pii"]).findings


@pytest.mark.parametrize(
    "sql",
    [
        "select hash(email) as email from t union all select address from b",
        "select id from t union all by name select email from b",
    ],
)
def test_union_cannot_hide_raw_email(sql: str) -> None:
    (finding,) = RuleEngine().evaluate_sql(sql, packs=["pii"]).findings
    assert finding.metadata["column"] == "email"


@pytest.mark.parametrize("rule", ["PII-001", "PII-002", "PII-004"])
def test_project_line_suppression_targets_projection(rule: str) -> None:
    fields: dict[str, Any] = {"user_email": {}}
    sql = "id,\n lower(email) as user_email"
    (finding,) = check(rule, projection=sql, columns=fields)
    assert finding.location and finding.location.start_line == 2
    assert not check(rule, projection=sql + f" -- dbt-agent-gate: ignore[{rule}]\n", columns=fields)


@pytest.mark.parametrize("raw_code", ["", "select 1"])
def test_catalog_column_without_matching_sql_expression(raw_code: str) -> None:
    graph = parse_manifest_data(
        {
            "metadata": {"dbt_schema_version": "v12", "project_name": "shop"},
            "nodes": {MODEL: {"raw_code": raw_code, "original_file_path": "output.sql"}},
        }
    )
    graph = merge_catalog(
        graph,
        parse_catalog_data(
            {
                "nodes": {MODEL: {"columns": {"PHONE": {}}}},
            }
        ),
    )
    loaded = LoadedProject(graph, GateConfig(), (MODEL,), build_mapping_schema(graph))
    (finding,) = RuleEngine().evaluate_project(loaded, packs=["pii"]).findings
    assert finding.rule_id == "PII-004"
    assert finding.location and finding.location.start_line == 1


@pytest.mark.parametrize(
    "post_hook",
    [
        "alter table {{ this }} modify column email set masking policy mask_email",
        "alter table {{ ref('output') }} modify column email set masking policy mask_email",
        "{{ dbt_snow_mask.apply_masking_policy() }}",
        "{{ dbt_snow_mask.create_masking_policy() }}",
        [
            "alter table {{ this }} modify column email unset masking policy",
            "alter table {{ this }} modify column email set masking policy mask_email",
        ],
        [
            "alter table {{ this }} modify column email set masking policy mask_email",
            "alter table other_db.other_schema.other_t modify column email unset masking policy",
        ],
    ],
)
def test_refresh_protection_rendered_target_and_order(post_hook: str | list[str]) -> None:
    assert not check("PII-003", materialized="table", post_hook=post_hook)


@pytest.mark.parametrize(
    "post_hook",
    [
        "alter table other_db.other_schema.other_table modify column email set masking policy m",
        "alter table {{ ref('stg_users') }} modify column email set masking policy m",
        (
            "alter table {{ this }} modify column email set masking policy m; "
            "alter table {{ this }} modify column email unset masking policy"
        ),
        [
            "alter table {{ this }} modify column email set masking policy m",
            "alter table {{ this }} modify column email unset masking policy",
        ],
        [
            "alter table {{ this }} modify column email set tag privacy.pii = 'yes'",
            "alter table {{ this }} modify column email unset tag (privacy.pii)",
        ],
    ],
)
def test_refresh_protection_rejects_foreign_or_unset_hooks(post_hook: str | list[str]) -> None:
    assert check("PII-003", materialized="table", post_hook=post_hook)


def test_suspected_pii_respects_source_package_and_exclude_paths() -> None:
    graph = parse_manifest_data(
        {
            "metadata": {"dbt_schema_version": "v12", "project_name": "shop"},
            "sources": {
                "source.shop.raw.active": {
                    "source_name": "raw",
                    "original_file_path": "models/staging/sources.yml",
                    "columns": {"email": {}},
                },
                "source.shop.raw.sandbox": {
                    "source_name": "raw",
                    "original_file_path": "models/sandbox/sources.yml",
                    "columns": {"ssn": {}},
                },
                "source.vendor.ext.users": {
                    "package_name": "vendor",
                    "source_name": "ext",
                    "original_file_path": "models/ext/sources.yml",
                    "columns": {"phone": {}},
                },
            },
            "nodes": {MODEL: {"raw_code": "select 1 as id", "original_file_path": "marts/out.sql"}},
        }
    )
    schema = build_mapping_schema(graph)
    base_cfg = GateConfig(exclude_paths=("models/sandbox/**",))
    report = RuleEngine().evaluate_project(
        LoadedProject(graph, base_cfg, (MODEL,), schema), packs=["pii"]
    )
    assert [(f.model_id, f.metadata["column"]) for f in report.findings] == [
        ("source.shop.raw.active", "email")
    ]
    with_vendor = GateConfig(exclude_paths=("models/sandbox/**",), include_packages=("vendor",))
    report_vendor = RuleEngine().evaluate_project(
        LoadedProject(graph, with_vendor, (MODEL,), schema), packs=["pii"]
    )
    assert {(f.model_id, f.metadata["column"]) for f in report_vendor.findings} == {
        ("source.shop.raw.active", "email"),
        ("source.vendor.ext.users", "phone"),
    }


def test_draft_union_by_name_deduplicates_case_insensitively() -> None:
    sql = "select email from a union all by name select EMAIL from b"
    findings = RuleEngine().evaluate_sql(sql, packs=["pii"]).findings
    assert len(findings) == 1
    assert findings[0].rule_id == "PII-004"


@pytest.mark.parametrize(
    "sql",
    [
        "with c as (select sha2(email, 256) as email from t) select email from c",
        "with c as (select count(distinct email) as email from t) select src.email from c as src",
        (
            "with c1 as (select sha2(email, 256) as email from t), "
            "c2 as (select * from c1) select lower(email) as user_email from c2"
        ),
        (
            "with c as (select id, sha2(email, 256) as email from t) "
            "select c.email from c join raw_users u on c.id = u.id"
        ),
        (
            "with c as (select sha2(email, 256) as email from a "
            "union all select md5(email) as email from b) select email from c"
        ),
    ],
)
def test_draft_cte_anonymized_columns_are_protected(sql: str) -> None:
    assert not RuleEngine().evaluate_sql(sql, packs=["pii"]).findings


@pytest.mark.parametrize(
    "sql",
    [
        "with c as (select lower(email) as email from t) select email from c",
        (
            "with c as (select sha2(email, 256) as email from a "
            "union all select email from b) select email from c"
        ),
        (
            "with c as (select id, sha2(email, 256) as email from t) "
            "select u.email from c join raw_users u on c.id = u.id"
        ),
        (
            "with c as (select id, sha2(email, 256) as email from t) "
            "select email from c join raw_users u on c.id = u.id"
        ),
        (
            "with c1 as (select raw_table.email from raw_table), "
            "c2 as (select sha2(email, 256) as email from t2 union all select * from c1) "
            "select c2.email from c2"
        ),
        (
            "with c1 as (select raw_table.email from raw_table), "
            "c2 as (select * from c1 union all by name select sha2(email, 256) as email from t2) "
            "select c2.email from c2"
        ),
    ],
)
def test_draft_cte_unprotected_columns_still_flagged(sql: str) -> None:
    findings = RuleEngine().evaluate_sql(sql, packs=["pii"]).findings
    assert len(findings) == 1 and findings[0].rule_id == "PII-004"


def test_refresh_protection_rejects_ambiguous_unqualified_hook_target() -> None:
    graph = parse_manifest_data(
        {
            "metadata": {"dbt_schema_version": "v12", "project_name": "shop"},
            "nodes": {
                MODEL: {
                    "database": "db",
                    "schema": "reports",
                    "alias": "output",
                    "original_file_path": "models/marts/output.sql",
                    "columns": {"email": TAGGED},
                    "config": {
                        "materialized": "table",
                        "post_hook": "alter table output modify column email set masking policy m",
                    },
                },
                "model.shop.other_output": {
                    "database": "db",
                    "schema": "other",
                    "alias": "output",
                    "original_file_path": "models/marts/other_output.sql",
                },
            },
        }
    )
    loaded = LoadedProject(graph, GateConfig(), (MODEL,), build_mapping_schema(graph))
    findings = [
        f
        for f in RuleEngine().evaluate_project(loaded, packs=["pii"]).findings
        if f.rule_id == "PII-003"
    ]
    assert len(findings) == 1


def test_refresh_protection_tracks_multiple_tags_independently() -> None:
    graph = parse_manifest_data(
        {
            "metadata": {"dbt_schema_version": "v12", "project_name": "shop"},
            "nodes": {
                MODEL: {
                    "database": "db",
                    "schema": "reports",
                    "alias": "output",
                    "original_file_path": "models/marts/output.sql",
                    "columns": {"email": TAGGED},
                    "config": {
                        "materialized": "table",
                        "post_hook": [
                            "alter table {{ this }} modify column email set tag gov.pii = '1'",
                            "alter table {{ this }} modify column email set tag gov.masked = '2'",
                            "alter table {{ this }} modify column email unset tag (gov.pii)",
                        ],
                    },
                },
            },
        }
    )
    loaded = LoadedProject(graph, GateConfig(), (MODEL,), build_mapping_schema(graph))
    findings = [
        f
        for f in RuleEngine().evaluate_project(loaded, packs=["pii"]).findings
        if f.rule_id == "PII-003"
    ]
    assert findings == []


@pytest.mark.parametrize(
    ("post_hook", "protected"),
    [
        ("alter table {{ this }} modify column email set tag finance.cost_center = 'sales'", False),
        ("alter table {{ this }} modify column email set tag gov.pii = 'yes'", True),
        ("alter table {{ this }} modify column email set tag gov.masked = 'true'", True),
        (
            [
                "alter table {{ this }} modify column email set tag gov.masked = 'true'",
                "alter table {{ this }} modify column email set tag finance.cost_center = 'sales'",
                "alter table {{ this }} modify column email unset tag (gov.masked)",
            ],
            False,
        ),
    ],
)
def test_refresh_protection_ignores_unrelated_column_tags(
    post_hook: str | list[str], protected: bool
) -> None:
    findings = check(
        "PII-003", materialized="table", columns={"email": MASKED}, post_hook=post_hook
    )
    assert len(findings) == (0 if protected else 1)


def test_undocumented_projection_and_local_protection() -> None:
    (finding,) = check("PII-004", projection="id,\n customer_ssn")
    assert finding.metadata["column"] == "CUSTOMER_SSN"
    assert finding.location and finding.location.start_line == 2
    for expr in ("sha2(id, 256)", "count(id)", "count(*)"):
        assert not check("PII-004", projection=f"{expr} as customer_ssn")
    assert not check("PII-004", projection="email")
    assert not check(
        "PII-004",
        projection="ssn",
        post_hook="alter table output modify column ssn set masking policy m",
    )


def test_quoted_pii_names_and_exemptions() -> None:
    (finding,) = check(
        "PII-004", projection="id", columns={'"ssn"': {}, '"has_email"': {}, '"ssn_hash"': {}}
    )
    assert finding.metadata["column"] == '"ssn"'
    (projected,) = check("PII-004", projection='id as "ssn"')
    assert projected.metadata["column"] == "ssn"
    assert not check("PII-004", projection='sha2(id, 256) as "ssn"')


@pytest.mark.parametrize(
    ("select", "changes", "expected"),
    [
        (None, None, None),
        (["output"], set(), ()),
        (None, set(), ()),
        (["output"], None, (SOURCE,)),
        (None, {"models/output.sql"}, (SOURCE,)),
        (None, {"models/other.yml"}, ("source.shop.raw.other",)),
        (None, {"models/output.sql", "models/other.yml"}, ("source.shop.raw.other", SOURCE)),
    ],
)
def test_scoped_source_findings(
    tmp_path: Path,
    select: list[str] | None,
    changes: set[str] | None,
    expected: tuple[str, ...] | None,
) -> None:
    other = "source.shop.raw.other"
    path = tmp_path / "manifest.json"
    path.write_text(
        json.dumps(
            {
                "metadata": {"project_name": "shop", "dbt_schema_version": "v12"},
                "sources": {
                    SOURCE: {"original_file_path": "models/users.yml", "columns": {"ssn": {}}},
                    other: {"original_file_path": "models/other.yml", "columns": {"phone": {}}},
                },
                "nodes": {
                    STAGE: {"depends_on": {"nodes": [SOURCE]}},
                    MODEL: {
                        "depends_on": {"nodes": [STAGE]},
                        "original_file_path": "models/output.sql",
                    },
                },
            }
        )
    )
    loaded = ProjectLoader.load(
        path, select=select, changed_only=changes is not None, changed_files=changes
    )
    assert loaded.selected_source_ids == expected
    report = RuleEngine().evaluate_project(loaded, packs=["pii"])
    sources = set(expected) if expected is not None else {SOURCE, other}
    assert report.summary.sources_scanned == len(sources)
    assert {f.model_id for f in report.findings if f.rule_id == "PII-004"} == sources

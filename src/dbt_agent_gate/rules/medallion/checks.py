"""Layer boundaries, dbt references and model contracts."""

from collections import defaultdict
from collections.abc import Mapping
from typing import Any

from dbt_agent_gate.models.artifacts import ModelNode, TestNode, normalize_snowflake_identifier
from dbt_agent_gate.models.diagnostics import Finding, Pillar, Severity
from dbt_agent_gate.rules.base import Rule, RuleContext, RuleMetadata
from dbt_agent_gate.sql.ast import extract_table_references


def _parent_line(context: RuleContext, model: ModelNode, uid: str) -> int:
    rendered = context.sql[model.unique_id].rendered
    if uid.startswith("source."):
        source = context.graph.sources.get(uid)
        names = (source.source_name, source.name) if source else tuple(uid.split(".")[-2:])
        return next(
            (c.line for c in rendered.source_calls if (c.source_name, c.table_name) == names), 1
        )
    parent = context.graph.models[uid]
    return next(
        (
            c.line
            for c in rendered.ref_calls
            if c.model == parent.name and c.package in (None, parent.package_name)
        ),
        1,
    )


class DirectSource(Rule):
    metadata = RuleMetadata(
        "MED-001",
        "No Direct Source Reference Outside Staging",
        Pillar.MEDALLION,
        Severity.ERROR,
        "Raw sources may only feed approved layers.",
        "Route raw source '{source}' through a staging model (stg_*) before using it in '{model}'.",
        supports_check_sql_with_manifest=True,
        default_params={"allowed_source_layers": ["staging"]},
    )

    def evaluate(
        self, context: RuleContext, effective_severity: Severity, params: Mapping[str, Any]
    ) -> list[Finding]:
        findings = []
        for model in context.models:
            if model.resource_type != "model" or model.layer in params["allowed_source_layers"]:
                continue
            for uid in context.graph.parent_map.get(model.unique_id, ()):
                if uid.startswith("source."):
                    findings.append(
                        self.build_finding(
                            model,
                            effective_severity,
                            f"{model.layer} model directly references {uid}.",
                            line=_parent_line(context, model, uid),
                            source=uid,
                        )
                    )
        return findings


class UpstreamLayers(Rule):
    metadata = RuleMetadata(
        "MED-002",
        "Allowed Upstream Layer Matrix Violation",
        Pillar.MEDALLION,
        Severity.ERROR,
        "Each direct parent must belong to a permitted upstream layer.",
        "In '{model}', replace '{parent}' with a model from these layers: {allowed}.",
        supports_check_sql_with_manifest=True,
        default_params={"strict_unknown_layers": False},
    )

    def evaluate(
        self, context: RuleContext, effective_severity: Severity, params: Mapping[str, Any]
    ) -> list[Finding]:
        findings = []
        for model in context.models:
            allowed = context.config.layers.allowed_upstreams.get(model.layer)
            if allowed is None:
                continue
            for uid in context.graph.parent_map.get(model.unique_id, ()):
                if uid.startswith("source."):
                    layer = "source"
                elif uid in context.graph.models:
                    layer = context.graph.models[uid].layer
                else:
                    continue
                if layer in allowed or (layer == "unknown" and not params["strict_unknown_layers"]):
                    continue
                findings.append(
                    self.build_finding(
                        model,
                        effective_severity,
                        f"{model.layer} cannot depend on {uid} ({layer}).",
                        line=_parent_line(context, model, uid),
                        parent=uid,
                        allowed=", ".join(allowed),
                    )
                )
        return findings


class PhysicalTables(Rule):
    metadata = RuleMetadata(
        "MED-003",
        "Hardcoded Physical Table Reference in SQL",
        Pillar.MEDALLION,
        Severity.ERROR,
        "Hardcoded relations bypass dbt lineage, tests and policy tracking.",
        "Replace '{table}' with dbt '{{{{ ref(...) }}}}' or '{{{{ source(...) }}}}'.",
        supports_check_sql=True,
        default_params={"allow_tables": []},
    )

    def evaluate(
        self, context: RuleContext, effective_severity: Severity, params: Mapping[str, Any]
    ) -> list[Finding]:
        allowed = {name.casefold() for name in params["allow_tables"]}
        findings = []
        for model in context.models:
            seen: set[tuple[str, int]] = set()
            for query in context.sql[model.unique_id].sentinel_queries():
                for ref in extract_table_references(query, raw_sql=model.raw_code):
                    key = (ref.fqn, ref.line)
                    if (
                        ref.is_cte
                        or ref.is_sentinel
                        or ref.is_system
                        or ref.fqn.casefold() in allowed
                        or key in seen
                    ):
                        continue
                    seen.add(key)
                    findings.append(
                        self.build_finding(
                            model,
                            effective_severity,
                            f"Hardcoded table {ref.fqn}.",
                            line=ref.line,
                            table=ref.fqn,
                        )
                    )
        return findings


_BUILTIN_UNIQUE_TYPES = (
    "unique",
    "unique_combination_of_columns",
    "dbt_utils.unique_combination_of_columns",
    "dbt_expectations.expect_compound_columns_to_be_unique",
)


def _unique_key_columns(test: TestNode) -> tuple[str, ...]:
    quote_columns = test.kwargs.get("quote_columns") is True

    def key_column(col: str) -> str:
        quoted = len(col) >= 2 and col[0] == col[-1] == '"'
        return col if quote_columns and not quoted else normalize_snowflake_identifier(col)

    for name in ("combination_of_columns", "column_list", "columns"):
        columns = test.kwargs.get(name)
        if (
            isinstance(columns, (list, tuple))
            and columns
            and all(isinstance(col, str) and col.strip() for col in columns)
        ):
            return tuple(dict.fromkeys(key_column(col) for col in columns))
    if test.column_name and test.column_name.strip():
        return (normalize_snowflake_identifier(test.column_name),)
    return ()


def _missing_pk_tests(model_tests: list[TestNode], unique_types: set[str]) -> list[str]:
    unique_tests = [test for test in model_tests if test.test_type in unique_types]
    has_any_not_null = any(test.test_type == "not_null" for test in model_tests)
    if not unique_tests or not has_any_not_null:
        missing = []
        if not unique_tests:
            missing.append("a unique key test")
        if not has_any_not_null:
            missing.append("a not_null test")
        return missing

    not_null_cols = {
        normalize_snowflake_identifier(test.column_name)
        for test in model_tests
        if test.test_type == "not_null" and test.column_name
    }
    first_uncovered: list[str] = []
    for test in unique_tests:
        key_cols = _unique_key_columns(test)
        if not key_cols:
            # Custom model-level tests may describe their keys outside standard dbt kwargs.
            if test.test_type not in _BUILTIN_UNIQUE_TYPES:
                return []
            continue
        uncovered = [col for col in key_cols if col not in not_null_cols]
        if not uncovered:
            return []
        if not first_uncovered:
            first_uncovered = uncovered
    if first_uncovered:
        return [f"a not_null test on primary key column(s) {', '.join(first_uncovered)}"]
    return ["a not_null test matching the unique key"]


class MartContract(Rule):
    metadata = RuleMetadata(
        "MED-004",
        "Mart Model Contract & Primary Key Test Required",
        Pillar.MEDALLION,
        Severity.WARNING,
        "Marts and tagged models require enforced contracts and primary key tests.",
        "Update schema.yml for '{model}' to include {missing}.",
        default_params={
            "target_layers": ["marts"],
            "contract_tags": ["contract_required"],
            "require_contract": True,
            "require_pk_tests": True,
            "unique_test_types": list(_BUILTIN_UNIQUE_TYPES),
        },
    )

    def evaluate(
        self, context: RuleContext, effective_severity: Severity, params: Mapping[str, Any]
    ) -> list[Finding]:
        attached: dict[str, list[TestNode]] = defaultdict(list)
        for test in context.graph.tests.values():
            targets = (
                (test.attached_node,) if test.attached_node is not None else test.depends_on_nodes
            )
            for uid in targets:
                if uid:
                    attached[uid].append(test)
        findings = []
        for model in context.models:
            if model.config.materialized == "ephemeral" or (
                model.layer not in params["target_layers"]
                and model.tags.isdisjoint(params["contract_tags"])
            ):
                continue
            missing = []
            if params["require_contract"] and not model.config.contract_enforced:
                missing.append("contract: {enforced: true}")
            if params["require_pk_tests"]:
                unique_types = set(params["unique_test_types"])
                missing.extend(_missing_pk_tests(attached[model.unique_id], unique_types))
            if missing:
                details = ", ".join(missing)
                findings.append(
                    self.build_finding(
                        model, effective_severity, f"{model.name} lacks {details}.", missing=details
                    )
                )
        return findings


class StagingHygiene(Rule):
    metadata = RuleMetadata(
        "MED-005",
        "Staging Layer Hygiene",
        Pillar.MEDALLION,
        Severity.WARNING,
        "Keep staging models lightweight and aligned to one source.",
        "For '{model}', {fix}.",
        default_params={
            "allow_multi_source_models": [],
            "allowed_staging_materializations": ["view", "ephemeral"],
        },
    )

    def evaluate(
        self, context: RuleContext, effective_severity: Severity, params: Mapping[str, Any]
    ) -> list[Finding]:
        findings = []
        allowed = params["allowed_staging_materializations"]
        for model in context.models:
            if model.layer != "staging" or model.resource_type != "model":
                continue
            parents = context.graph.parent_map.get(model.unique_id, ())
            sources = {uid for uid in parents if uid.startswith("source.")}
            if len(sources) > 1 and {model.name, model.unique_id}.isdisjoint(
                params["allow_multi_source_models"]
            ):
                findings.append(
                    self.build_finding(
                        model,
                        effective_severity,
                        f"Staging model joins {len(sources)} direct sources.",
                        fix="move multi-source joins to intermediate models",
                    )
                )
            if model.config.materialized not in allowed:
                findings.append(
                    self.build_finding(
                        model,
                        effective_severity,
                        f"Disallowed staging materialization '{model.config.materialized}'.",
                        fix=f"set materialized to one of {', '.join(allowed)}",
                    )
                )
        return findings


MEDALLION_RULES = (
    DirectSource(),
    UpstreamLayers(),
    PhysicalTables(),
    MartContract(),
    StagingHygiene(),
)

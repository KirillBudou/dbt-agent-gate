"""Registry resolution, draft mode, suppression handling and report accounting."""

from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pytest

from dbt_agent_gate.artifacts.loader import LoadedProject, ProjectLoader
from dbt_agent_gate.artifacts.manifest import parse_manifest_data
from dbt_agent_gate.artifacts.schema_builder import build_mapping_schema
from dbt_agent_gate.models.config import ConfigError, GateConfig, RuleOverride, load_config
from dbt_agent_gate.models.diagnostics import Pillar, Severity, sort_findings
from dbt_agent_gate.rules import RuleEngine, build_default_registry
from dbt_agent_gate.rules.medallion.checks import DirectSource
from dbt_agent_gate.sql.ast import parse_snowflake_sql
from dbt_agent_gate.sql.lineage import trace_project_lineage

pytestmark = pytest.mark.unit

DRAFT_RULES = {
    "MED-003",
    "PII-004",
    "FINOPS-001",
    "FINOPS-003",
    "FINOPS-004",
    "FINOPS-005",
    "FINOPS-006",
    "FINOPS-007",
}


def test_registry_catalog() -> None:
    registry = build_default_registry()
    assert len(registry.list_metadata()) == 24
    assert len(registry.list_rules(static_only=True)) == 18
    assert len(registry.list_rules(Pillar.MEDALLION)) == 5
    assert registry.list_rules(Pillar.EVAL) == ()
    assert {m.rule_id for m in registry.list_metadata() if m.supports_check_sql} == DRAFT_RULES
    assert {m.rule_id for m in registry.list_metadata() if m.supports_check_sql_with_manifest} == {
        "MED-001",
        "MED-002",
        "PII-001",
        "PII-002",
    }
    evals = registry.list_metadata(Pillar.EVAL)
    assert [m.rule_id for m in evals] == [f"EVAL-{n:03}" for n in range(1, 7)]
    assert all(not m.is_static and m.default_severity == Severity.ERROR for m in evals)
    assert registry.get_metadata("EVAL-001").name == "Metric Tolerance Drift"
    for rule in registry.list_rules():
        meta = registry.get_metadata(rule.metadata.rule_id)
        assert (
            meta == rule.metadata
            and meta.is_static
            and meta.description
            and meta.remediation_template
        )
    with pytest.raises(ValueError, match="Duplicate"):
        registry.register(registry.get_rule("MED-001"))


def test_custom_registry_validates_yaml_overrides(tmp_path: Path) -> None:
    class CustomRule(DirectSource):
        metadata = replace(DirectSource.metadata, rule_id="TEAM-001")

    registry = build_default_registry()
    registry.register(CustomRule())
    path = tmp_path / "policy.yml"
    path.write_text(
        "rules:\n  TEAM-001:\n    severity: info\n    params: {allowed_source_layers: [raw]}\n"
    )
    config = load_config(path, registry=registry)
    resolved = registry.resolve_rule_config("TEAM-001", config)
    assert resolved.severity is Severity.INFO
    assert resolved.params == {"allowed_source_layers": ["raw"]}
    with pytest.raises(ConfigError, match="TEAM-001"):
        load_config(path)
    path.write_text("rules: {TEAM-001: {params: {allowed_source_layers: false}}}")
    with pytest.raises(ConfigError, match="allowed_source_layers"):
        load_config(path, registry=registry)


def test_yaml_override_and_default_isolation(tmp_path: Path) -> None:
    path = tmp_path / "policy.yml"
    path.write_text("""extends: [builtin:strict]
rules:
  FINOPS-003:
    severity: info
    params:
      layer_severities: {marts: warning}
  MED-003:
    enabled: false
""")
    config = load_config(path)
    registry = build_default_registry()
    resolved = registry.resolve_rule_config("FINOPS-003", config)
    assert resolved.enabled and resolved.severity == Severity.INFO
    assert resolved.params["layer_severities"] == {"intermediate": "warning", "marts": "warning"}
    resolved.params["allow_in_layers"].append("marts")
    assert registry.get_metadata("FINOPS-003").default_params["allow_in_layers"] == ["staging"]
    assert not registry.resolve_rule_config("MED-003", config).enabled
    assert registry.resolve_rule_config("EVAL-001", config).severity == Severity.ERROR
    report = RuleEngine(registry).evaluate_sql(
        "with t as (select * from raw) select id from t", config=config
    )
    assert report.summary.warning_count == 1 and report.summary.passed
    intermediate = RuleEngine(registry).evaluate_sql(
        "with t as (select * from raw) select id from t", layer="intermediate", config=config
    )
    assert intermediate.summary.info_count == 1 and intermediate.summary.passed


def test_draft_all_supported_rules_and_determinism() -> None:
    sql = """select a.*, a.email from raw.a a
    cross join raw.b b
    where year(a.ts) = 2025
    union select * from raw.c
    order by email"""
    engine = RuleEngine()
    first = engine.evaluate_sql(sql, materialized="incremental")
    second = engine.evaluate_sql(sql, materialized="incremental")
    assert not first.parse_warnings
    assert {f.rule_id for f in first.findings} == DRAFT_RULES
    assert first.findings == second.findings == sort_findings(reversed(first.findings))
    assert len({f.fingerprint for f in first.findings}) == len(first.findings)
    assert all(len(f.fingerprint) == 16 and f.sql_snippet for f in first.findings)
    summary = first.summary
    assert not summary.passed and summary.fail_on == Severity.ERROR
    assert summary.models_scanned == 1 and summary.sources_scanned == summary.evals_executed == 0
    assert summary.error_count == 7 and summary.warning_count == 4 and summary.info_count == 0
    assert summary.suppressed_count == 0 and summary.duration_ms >= 0
    assert set(summary.by_pillar) == set(Pillar)
    assert summary.by_pillar[Pillar.EVAL] == {"error": 0, "warning": 0, "info": 0}
    assert summary.by_pillar[Pillar.FINOPS] == {"error": 4, "warning": 3, "info": 0}


@pytest.mark.parametrize(
    ("preset", "expected"),
    [
        (
            "standard",
            {
                "FINOPS-003": "error",
                "MED-003": "error",
                "PII-004": "warning",
                "FINOPS-006": "warning",
            },
        ),
        (
            "strict",
            {"FINOPS-003": "error", "MED-003": "error", "PII-004": "error", "FINOPS-006": "error"},
        ),
        ("finops", {"FINOPS-003": "error", "FINOPS-006": "warning"}),
        ("gdpr", {"MED-003": "error", "PII-004": "error"}),
    ],
)
def test_preset_execution(preset: str, expected: dict[str, str]) -> None:
    report = RuleEngine().evaluate_sql(
        "select *, phone from t order by phone", config=load_config(preset=preset)
    )
    assert {f.rule_id: f.severity.value for f in report.findings} == expected


def test_pack_filters_and_unknown_pack() -> None:
    engine = RuleEngine()
    sql = "select *, email from t"
    assert {f.rule_id for f in engine.evaluate_sql(sql, packs=["PII", "Medallion"]).findings} == {
        "PII-004",
        "MED-003",
    }
    assert not engine.evaluate_sql(sql, packs=[]).findings
    for pack in ("typo", "eval"):
        with pytest.raises(ConfigError, match=pack):
            engine.evaluate_sql(sql, packs=[pack])


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("<stdin>", "<stdin>"),
        ("./models/a.sql", "models/a.sql"),
        (r"models\abc.sql", "models/abc.sql"),
        (r"C:\work\draft.sql", "draft.sql"),
        ("/workspace/file.sql", "file.sql"),
        ("../t.sql", "t.sql"),
        ("", "draft_model.sql"),
        ("/", "draft_model.sql"),
    ],
)
def test_safe_draft_location(path: str, expected: str) -> None:
    (finding,) = (
        RuleEngine()
        .evaluate_sql("select id from t", file_path=path, model_name="candidate")
        .findings
    )
    assert finding.location and finding.location.file_path == expected
    assert finding.model_name == "candidate"


def test_inline_suppressions_and_file_order() -> None:
    sql = """-- dbt-agent-gate: ignore-file[MED-003] reason="legacy"
-- dbt-agent-gate: ignore[FINOPS-003] reason="wide output"

select * from t
where year(ts) = 2025 -- dbt-agent-gate: ignore[FINOPS-004] reason="tiny"
order by ts"""
    report = RuleEngine().evaluate_sql(sql, config=load_config(preset="strict"))
    assert [f.rule_id for f in report.findings] == ["FINOPS-006"]
    assert report.summary.suppressed_count == 3 and report.summary.error_count == 1
    assert report.suppressed_findings == sort_findings(reversed(report.suppressed_findings))
    assert all(f.suppressed for f in report.suppressed_findings)
    assert [f.suppression_reason for f in report.suppressed_findings] == [
        "wide output",
        "legacy",
        "tiny",
    ]
    assert not report.parse_warnings


@pytest.mark.parametrize("reason", ["", ' reason=""', ' reason="  "'])
def test_strict_requires_real_reason(reason: str) -> None:
    sql = f"-- dbt-agent-gate: ignore[MED-003]{reason}\nselect id from t"
    standard = RuleEngine().evaluate_sql(sql)
    assert standard.summary.passed and standard.summary.suppressed_count == 1
    strict = RuleEngine().evaluate_sql(sql, config=load_config(preset="strict"))
    assert not strict.summary.passed and not strict.suppressed_findings
    assert not strict.findings[0].suppressed
    assert 'reason="..."' in strict.parse_warnings[0]


def test_wildcard_policy_and_parser_warnings() -> None:
    sql = "-- dbt-agent-gate: ignore-file[*]\nselect * from t"
    rejected = RuleEngine().evaluate_sql(sql)
    assert rejected.findings and "wildcard" in rejected.parse_warnings[0]
    allowed = RuleEngine().evaluate_sql(sql, config=GateConfig(allow_wildcard_ignore=True))
    assert allowed.summary.passed and allowed.summary.suppressed_count == 2
    broken = RuleEngine().evaluate_sql("select (")
    assert broken.parse_warnings and not broken.findings


@pytest.mark.parametrize(
    "sql",
    [
        "select (",
        "select {{ broken(",
        "select {{ (1).__class__ }}",
        "select 1 {% if is_incremental() %}where ({% endif %}",
    ],
)
def test_fatal_parse_errors_are_counted_once(sql: str) -> None:
    report = RuleEngine().evaluate_sql(sql)
    assert report.parse_warnings and not report.findings
    assert not report.summary.passed and report.summary.parse_error_count == 1


@pytest.mark.parametrize(
    ("compiled", "errors", "rules"),
    [
        ("select id from eph where id > 1", 0, []),
        ("select * from eph where id > 1", 0, ["FINOPS-003"]),
        ("select (", 1, []),
    ],
)
def test_ephemeral_invalid_operator_stub_uses_compiled_ast(
    compiled: str, errors: int, rules: list[str]
) -> None:
    uid = "model.shop.fct_orders"
    graph = parse_manifest_data(
        {
            "metadata": {"project_name": "shop", "dbt_schema_version": "v12"},
            "nodes": {
                "model.shop.eph": {
                    "config": {"materialized": "ephemeral"},
                    "raw_code": "select 2 as id",
                },
                uid: {
                    "depends_on": {"nodes": ["model.shop.eph"]},
                    "raw_code": "select id from {{ ref('eph') }} where id {{ compare() }} 1",
                    "compiled_code": compiled,
                },
            },
        }
    )
    loaded = LoadedProject(graph, GateConfig(), (uid,), build_mapping_schema(graph))
    report = RuleEngine().evaluate_project(loaded, packs=["finops"])
    assert any("compare" in warning for warning in report.parse_warnings)
    assert report.summary.parse_error_count == errors
    assert [f.rule_id for f in report.findings] == rules
    assert report.summary.passed == (not errors and not rules)


@pytest.mark.parametrize("language", ["python", "Python"])
def test_python_models_do_not_enter_sql_analysis(language: str) -> None:
    python = "def model(dbt, session):\n    return dbt.ref('orders')\n"
    graph = parse_manifest_data(
        {
            "metadata": {"project_name": "shop", "dbt_schema_version": "v12"},
            "nodes": {
                "model.shop.orders": {"raw_code": "select 1 as id"},
                "model.shop.predictions": {
                    "language": language,
                    "raw_code": python,
                    "compiled_code": python,
                    "depends_on": {"nodes": ["model.shop.orders"]},
                    "columns": {"id": {"data_type": "int"}},
                },
            },
        }
    )
    assert graph.models["model.shop.orders"].language == "sql"
    assert graph.models["model.shop.predictions"].language == language
    loaded = LoadedProject(graph, GateConfig(), tuple(graph.models), build_mapping_schema(graph))
    report = RuleEngine().evaluate_project(loaded)
    assert report.summary.models_scanned == 2
    assert report.summary.passed and report.summary.parse_error_count == 0
    assert not report.parse_warnings


def test_valid_compiled_fallback_and_unselected_errors() -> None:
    uid = "model.shop.output"
    graph = parse_manifest_data(
        {
            "metadata": {"project_name": "shop"},
            "nodes": {
                uid: {"raw_code": "select {{ broken(", "compiled_code": "select 1"},
                "model.shop.other": {"raw_code": "select ("},
            },
        }
    )
    loaded = LoadedProject(graph, GateConfig(), (uid,), build_mapping_schema(graph))
    report = RuleEngine().evaluate_project(loaded)
    assert report.parse_warnings and report.summary.passed
    assert report.summary.parse_error_count == 0


@pytest.mark.parametrize(
    "config",
    [
        GateConfig(rules={"FINOP-003": RuleOverride()}),
        GateConfig(rules={"PII-002": RuleOverride(params={"exclude_schemas": [None]})}),
    ],
)
def test_validate_all_overrides_before_rule_selection(config: GateConfig) -> None:
    registry = build_default_registry()
    with pytest.raises(ConfigError):
        registry.resolve_rule_config("FINOPS-001", config)
    with pytest.raises(ConfigError):
        RuleEngine(registry).evaluate_sql("select 1", config=config, packs=[])


def test_threshold_counts_only_active_findings() -> None:
    sql = "select 1 union select 2"
    assert RuleEngine().evaluate_sql(sql).summary.passed
    config = GateConfig(fail_on=Severity.WARNING)
    assert not RuleEngine().evaluate_sql(sql, config=config).summary.passed
    info = GateConfig(
        fail_on=Severity.WARNING, rules={"FINOPS-007": RuleOverride(severity=Severity.INFO)}
    )
    summary = RuleEngine().evaluate_sql(sql, config=info).summary
    assert (
        summary.passed and summary.info_count == 1 and summary.by_pillar[Pillar.FINOPS]["info"] == 1
    )


def test_selected_models_and_lineage_computed_once(manifest_dir: Path) -> None:
    loaded = ProjectLoader.load(manifest_dir / "manifest_v11.json", select=["fct_orders"])
    with patch(
        "dbt_agent_gate.rules.base.trace_project_lineage", wraps=trace_project_lineage
    ) as trace:
        engine = RuleEngine()
        engine.evaluate_project(loaded, packs=["finops"])
        engine.evaluate_sql("select email from t")
        trace.assert_not_called()
        report = engine.evaluate_project(loaded)
        trace.assert_called_once()
    assert report.summary.models_scanned == 1
    assert report.summary.sources_scanned == len(loaded.graph.sources) > 0
    assert {f.model_id for f in report.findings} == {"model.shop.fct_orders"}


def test_identical_variants_share_ast() -> None:
    with patch("dbt_agent_gate.rules.base.parse_snowflake_sql", wraps=parse_snowflake_sql) as parse:
        RuleEngine().evaluate_sql("select * from t")
        parse.assert_called_once()


def test_file_suppression_without_location_and_upstream_warnings() -> None:
    uid = "model.shop.output"
    sql = "-- dbt-agent-gate: ignore-file[MED-003]\nselect id from t"
    graph = parse_manifest_data(
        {
            "metadata": {"dbt_schema_version": "v13", "project_name": "shop"},
            "nodes": {
                uid: {"raw_code": sql},
                "model.shop.parent": {"raw_code": "select {{ mystery() }}"},
            },
        }
    )
    loaded = LoadedProject(graph, GateConfig(), (uid,), build_mapping_schema(graph))
    report = RuleEngine().evaluate_project(loaded)
    assert report.suppressed_findings[0].location is None
    assert any("mystery" in w for w in report.parse_warnings)
    assert any("v13" in w for w in report.parse_warnings)


def test_reasoned_line_suppression_overrides_unreasoned_file_directive() -> None:
    sql = """-- dbt-agent-gate: ignore-file[MED-003]
select id
from raw.a -- dbt-agent-gate: ignore[MED-003] reason="approved legacy table"
join raw.b using (id)"""
    report = RuleEngine().evaluate_sql(
        sql, config=load_config(preset="strict"), packs=["medallion"]
    )
    assert len(report.suppressed_findings) == 1
    assert report.suppressed_findings[0].suppression_reason == "approved legacy table"
    assert report.suppressed_findings[0].location
    assert report.suppressed_findings[0].location.start_line == 3
    assert len(report.findings) == 1
    assert report.findings[0].location and report.findings[0].location.start_line == 4
    assert any('requires reason="..."' in w for w in report.parse_warnings)


def test_manifest_draft_checks_source_and_traced_pii() -> None:
    source = "source.shop.raw.users"
    stage = "model.shop.stg_users"
    graph = parse_manifest_data(
        {
            "metadata": {"dbt_schema_version": "v12", "project_name": "shop"},
            "sources": {
                source: {
                    "source_name": "raw",
                    "schema": "raw",
                    "identifier": "people",
                    "columns": {"email": {"tags": ["pii"]}, "id": {}},
                },
            },
            "nodes": {
                stage: {
                    "raw_code": "select email, id from {{ source('raw', 'users') }}",
                    "depends_on": {"nodes": [source]},
                },
                "model.shop.unrelated": {"raw_code": "select {{ mystery() }}"},
            },
        }
    )
    engine = RuleEngine()
    sql = "select email\nfrom {{ source('raw', 'users') }}"
    report = engine.evaluate_sql(sql, graph=graph)
    assert {f.rule_id for f in report.findings} == {"MED-001", "MED-002", "PII-001", "PII-002"}
    assert {f.model_id for f in report.findings} == {"model.shop.draft_model"}
    assert any("mystery" in warning for warning in report.parse_warnings)
    for f in report.findings:
        assert f.location and f.location.start_line == (2 if f.rule_id.startswith("MED") else 1)
    assert [f.rule_id for f in engine.evaluate_sql(sql).findings] == ["PII-004"]

    ref = "select email from {{ ref('stg_users') }}"
    staging = engine.evaluate_sql(ref, graph=graph, layer="staging")
    assert {f.rule_id for f in staging.findings} == {"MED-002", "PII-001"}
    mart = engine.evaluate_sql(ref, graph=graph)
    assert {f.rule_id for f in mart.findings} == {"PII-001", "PII-002"}
    assert [hop.node_id for hop in mart.findings[0].lineage_trace] == [
        source,
        stage,
        "model.shop.draft_model",
    ]
    safe = "select sha2(email, 256) as ssn, id as phone from {{ ref('stg_users') }}"
    (suspected,) = engine.evaluate_sql(safe, graph=graph).findings
    assert suspected.rule_id == "PII-004" and suspected.metadata["column"] == "phone"


@pytest.mark.parametrize(
    ("ref", "expected"),
    [
        ("ref('dim_people')", "model.shop.dim_people.v2"),
        ("ref('dim_people', v=1)", "model.shop.dim_people.v1"),
        ("ref('shop', 'dim_people', version=2)", "model.shop.dim_people.v2"),
        ("ref('external', 'dim_people')", "model.external.dim_people"),
    ],
)
def test_manifest_draft_ref_resolution(ref: str, expected: str) -> None:
    graph = parse_manifest_data(
        {
            "metadata": {"dbt_schema_version": "v12", "project_name": "shop"},
            "nodes": {
                "model.external.dim_people": {"package_name": "external", "schema": "external"},
                "model.shop.dim_people.v1": {
                    "name": "dim_people",
                    "alias": "people_v1",
                    "version": 1,
                    "latest_version": 2,
                },
                "model.shop.dim_people.v2": {
                    "name": "dim_people",
                    "alias": "people_v2",
                    "version": 2,
                    "latest_version": 2,
                },
            },
        }
    )
    sql = " ".join(("select id from {{", ref, "}}"))
    (finding,) = RuleEngine().evaluate_sql(sql, graph=graph, layer="staging").findings
    assert finding.rule_id == "MED-002" and finding.metadata["parent"] == expected


def test_manifest_draft_replaces_only_its_own_edges_and_projections(manifest_dir: Path) -> None:
    loaded = ProjectLoader.load(manifest_dir / "manifest_v11.json")
    graph = loaded.graph
    original = graph.model_copy(deep=True)
    uid = "model.shop.fct_orders"
    old = "model.shop.int_orders"
    new = "source.shop.raw.orders"
    engine = RuleEngine()
    with patch.object(engine, "_evaluate", wraps=engine._evaluate) as evaluate:
        engine.evaluate_sql(
            "select amount as draft_amount from {{ source('raw', 'orders') }}",
            model_name="fct_orders",
            graph=graph,
            mapping_schema=loaded.mapping_schema,
        )
    context = evaluate.call_args.args[0]
    draft = context.graph.models[uid]
    assert draft.fqn == graph.models[uid].fqn
    assert context.graph.relation_index[draft.fqn] == uid
    assert context.graph.parent_map[uid] == draft.depends_on_nodes == (new,)
    assert uid not in context.graph.child_map[old]
    assert uid in context.graph.child_map[new]
    assert context.graph.child_map[uid] == graph.child_map[uid]
    assert context.mapping_schema.column_names(draft.fqn) == ["DRAFT_AMOUNT"]
    assert "DRAFT_AMOUNT" not in loaded.mapping_schema.column_names(draft.fqn)
    assert graph == original

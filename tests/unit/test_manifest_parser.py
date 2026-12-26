"""Manifest normalization, project selection and deterministic reporting."""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from dbt_agent_gate.artifacts.catalog import parse_catalog_data
from dbt_agent_gate.artifacts.loader import ProjectLoader
from dbt_agent_gate.artifacts.manifest import (
    ArtifactParseError,
    parse_manifest,
    parse_manifest_data,
)
from dbt_agent_gate.models.artifacts import (
    ColumnNode,
    DbtProjectGraph,
    ExposureNode,
    HookSpec,
    ModelConfig,
    ModelNode,
    SourceNode,
    format_relation_key,
    normalize_patch_path,
    normalize_posix_path,
    normalize_snowflake_identifier,
)
from dbt_agent_gate.models.config import ConfigError, GateConfig
from dbt_agent_gate.models.diagnostics import (
    Finding,
    GateReport,
    GateSummary,
    LineageHop,
    Location,
    Pillar,
    Severity,
    compute_finding_fingerprint,
    sort_findings,
)

pytestmark = pytest.mark.unit

SOURCE = "source.shop.raw.orders"
STAGE = "model.shop.stg_orders"
INTERMEDIATE = "model.shop.int_orders"
MART = "model.shop.fct_orders"
SEED = "seed.shop.currency"
SNAPSHOT = "snapshot.shop.order_history"
PACKAGE = "model.vendor.orders"
EXPOSURE = "exposure.shop.sales"
ORDER_CHAIN = (MART, INTERMEDIATE, STAGE)


def test_v11_graph(v11_graph: DbtProjectGraph) -> None:
    graph = v11_graph
    assert graph.dbt_schema_version.endswith("/manifest/v11.json")
    assert (graph.project_name, graph.adapter_type, graph.dbt_version) == (
        "shop",
        "snowflake",
        "1.7.9",
    )
    assert not graph.warnings and not graph.has_catalog
    assert {uid: node.layer for uid, node in graph.models.items()} == {
        STAGE: "staging",
        INTERMEDIATE: "intermediate",
        MART: "marts",
        SEED: "seed",
        SNAPSHOT: "snapshot",
    }
    assert graph.models[SEED].resource_type == "seed"
    assert graph.models[SNAPSHOT].resource_type == "snapshot"
    source = graph.sources[SOURCE]
    assert (source.source_name, source.name, source.identifier) == ("raw", "orders", "order_feed")
    assert source.fqn == "WAREHOUSE.RAW.ORDER_FEED"
    assert graph.relation_index[source.fqn] == graph.relation_index["ORDER_FEED"] == SOURCE
    mart = graph.models[MART]
    assert mart.fqn == "WAREHOUSE.MARTS.FCT_ORDERS"
    assert mart.depends_on_nodes == (INTERMEDIATE,)
    assert mart.raw_code == "select * from {{ ref('int_orders') }}"
    assert mart.compiled_code == "select * from warehouse.core.int_orders"
    assert graph.parent_map[INTERMEDIATE] == (STAGE, SEED)
    assert set(graph.child_map[SOURCE]) == {STAGE, SNAPSHOT}
    with pytest.raises(ValidationError, match="frozen"):
        setattr(mart, "name", "edited")  # noqa: B010


def test_v11_model_config(v11_graph: DbtProjectGraph) -> None:
    assert v11_graph.models[MART].config == ModelConfig(
        materialized="incremental",
        incremental_strategy="merge",
        unique_key=("order_id",),
        cluster_by=("ordered_at", "order_id"),
        incremental_predicates=("recent", "bounded"),
        on_schema_change="fail",
        full_refresh=False,
        copy_grants=True,
        secure=True,
        transient=False,
        contract_enforced=True,
        snowflake_warehouse="batch_wh",
        grants={"select": ("readers", "analysts"), "references": ("auditors",)},
        pre_hooks=(HookSpec(sql="call prepare_orders()"),),
        post_hooks=(
            HookSpec(sql="call audit_orders()"),
            HookSpec(sql="call publish_orders()", transaction=False),
        ),
    )
    config = v11_graph.models[STAGE].config
    assert config.unique_key == ("order_id", "ordered_at")
    assert config.cluster_by == ("ordered_at",)
    assert config.incremental_predicates == ("recent",)
    assert config.contract_enforced
    assert config.post_hooks == (HookSpec(sql="call record_run()"),)
    assert config.pre_hooks == (HookSpec(sql="call start_run()"),)


def test_v11_tests_and_exposures(v11_graph: DbtProjectGraph) -> None:
    generic = v11_graph.tests["test.shop.unique_order_id"]
    assert (generic.test_type, generic.column_name, generic.attached_node) == (
        "unique",
        "order_id",
        MART,
    )
    composite = v11_graph.tests["test.shop.order_pair"]
    assert composite.test_type == "dbt_utils.unique_combination_of_columns"
    assert composite.kwargs == {"combination_of_columns": ["order_id", "ordered_at"]}
    assert composite.attached_node == STAGE
    singular = v11_graph.tests["test.shop.positive_amount"]
    assert singular.test_type == "singular" and singular.attached_node is None
    assert singular.depends_on_nodes == (MART,)
    exposure = v11_graph.exposures[EXPOSURE]
    assert (exposure.exposure_type, exposure.maturity) == ("dashboard", "high")
    assert exposure.depends_on_nodes == (MART,)
    assert exposure.tags == {"sales"} and exposure.meta == {"team": "reporting"}


def test_v12_effective_annotations(v12_graph: DbtProjectGraph) -> None:
    stage = v12_graph.models[STAGE]
    source = v12_graph.sources[SOURCE]
    resources: tuple[ModelNode | SourceNode | ExposureNode | ColumnNode, ...] = (
        stage,
        source,
        v12_graph.exposures[EXPOSURE],
        stage.columns["ORDER_ID"],
        source.columns["ORDER_ID"],
    )
    for resource in resources:
        assert resource.tags == {"shared", "declared", "nested"}
        assert resource.meta == {"owner": "declared", "domain": "orders", "tier": "restricted"}
    nested_only: tuple[ColumnNode | ModelNode, ...] = (
        stage.columns["ORDERED_AT"],
        v12_graph.models["model.shop.recent_orders"],
    )
    for resource in nested_only:
        assert resource.meta == {"owner": "nested", "tier": "restricted"}
        assert resource.tags == {"shared", "nested"}


def test_v12_parse_only_paths_and_hooks(v12_graph: DbtProjectGraph) -> None:
    assert not v12_graph.warnings
    node = v12_graph.models[STAGE]
    assert node.compiled_code is None and "{{ source(" in node.raw_code
    assert node.original_file_path == "models/staging/stg_orders.sql"
    assert node.patch_path == "models/staging/schema.yml"
    assert v12_graph.sources[SOURCE].original_file_path == "models/sources.yml"
    assert node.config.event_time == "ordered_at"
    assert node.config.incremental_strategy == "microbatch"
    assert node.config.post_hooks == (HookSpec(sql="call once()"),)
    assert node.config.pre_hooks == (
        HookSpec(sql="call before()", transaction=False),
        HookSpec(sql="call before()", transaction=True),
    )
    assert normalize_posix_path("././models//marts/x.sql") == "models/marts/x.sql"
    assert normalize_patch_path("models//schema.yml") == "models/schema.yml"
    assert normalize_patch_path(None) is None


def test_v12_disabled_resources(v12_graph: DbtProjectGraph) -> None:
    assert "model.shop.inactive" not in v12_graph.models
    assert "source.shop.raw.unused" not in v12_graph.sources
    assert "test.shop.inactive" not in v12_graph.tests
    assert "exposure.shop.inactive" not in v12_graph.exposures
    assert {"INACTIVE", "UNUSED", "WAREHOUSE.STAGE.INACTIVE", "WAREHOUSE.RAW.UNUSED"}.isdisjoint(
        v12_graph.relation_index
    )


def test_v12_relation_ambiguity_and_package_scope(v12_graph: DbtProjectGraph) -> None:
    index = v12_graph.relation_index
    assert index["WAREHOUSE.RAW.ORDERS"] == SOURCE
    assert index["VENDOR_DB.RAW.ORDERS"] == PACKAGE
    assert index["ARCHIVE.ORDERS"] == "model.shop.recent_orders"
    assert "RAW.ORDERS" not in index and "ORDERS" not in index
    assert PACKAGE in v12_graph.models and PACKAGE in v12_graph.parent_map[STAGE]
    assert STAGE in v12_graph.child_map[PACKAGE]
    default = ProjectLoader.select_models(v12_graph, GateConfig())
    assert PACKAGE not in default and STAGE in default
    included = ProjectLoader.select_models(v12_graph, GateConfig(include_packages=("vendor",)))
    assert included == tuple(sorted((*default, PACKAGE)))


def test_snowflake_quoting(v12_graph: DbtProjectGraph) -> None:
    assert normalize_snowflake_identifier("  col  ") == "COL"
    assert normalize_snowflake_identifier('  "Mi""x" ') == 'Mi"x'
    assert normalize_snowflake_identifier('"') == '"'
    quoted = v12_graph.models["model.shop.quoted"]
    assert quoted.fqn == 'WAREHOUSE."Ops"."Order""Line"'
    assert v12_graph.relation_index[quoted.fqn] == quoted.unique_id
    assert quoted.columns["ItemKey"].name == '"ItemKey"'
    assert ColumnNode.model_validate({"name": "value"}).normalized_name == "VALUE"
    assert ColumnNode(name="value", normalized_name="Custom").normalized_name == "Custom"


def test_future_graph_derives_edges(manifest_dir: Path) -> None:
    graph = parse_manifest(manifest_dir / "manifest_v13_future.json")
    assert len(graph.warnings) == 1 and "v13" in graph.warnings[0]
    assert graph.parent_map == {SOURCE: (), STAGE: (SOURCE,), MART: (STAGE,), EXPOSURE: (MART,)}
    assert graph.child_map == {SOURCE: (STAGE,), STAGE: (MART,), MART: (EXPOSURE,), EXPOSURE: ()}


def test_legacy_sql_and_unknown_metadata(manifest_dir: Path) -> None:
    graph = parse_manifest(manifest_dir / "manifest_v9_legacy.json")
    assert graph.warnings and "v9" in graph.warnings[0]
    assert graph.models[STAGE].raw_code == "select {{ 1 }} as order_id"
    assert graph.models[STAGE].compiled_code == "select 1 as order_id"
    shorthand = parse_manifest_data({"metadata": {"dbt_schema_version": "v9"}, "nodes": {}})
    assert "v9" in shorthand.warnings[0]
    assert parse_manifest_data({"nodes": {}}).warnings
    assert not parse_manifest_data(
        {"metadata": {"dbt_schema_version": "v10"}, "nodes": {}}
    ).warnings


def test_catalog_is_not_a_manifest() -> None:
    example = Path(__file__).resolve().parents[2] / "examples" / "fintech_ledger"
    with pytest.raises(ArtifactParseError, match=r"catalog schema.*--catalog.*--manifest"):
        parse_manifest(example / "fixtures" / "bad_agent_pr" / "catalog.json")


@pytest.mark.parametrize(
    "version",
    [
        "https://schemas.getdbt.com/dbt/run-results/v6.json",
        "https://schemas.getdbt.com/dbt/sources/v3.json",
        "https://schemas.getdbt.com/dbt/other-artifact/v1.json",
        "catalog/v1",
        "run-results/v6",
        "run_results/v6",
        "sources/v3",
        "semantic-manifest/v1",
        "semantic_manifest/v1",
    ],
)
def test_wrong_manifest_schema_precedes_missing_nodes(tmp_path: Path, version: str) -> None:
    path = tmp_path / "artifact.json"
    path.write_text(json.dumps({"metadata": {"dbt_schema_version": version}, "results": []}))
    with pytest.raises(ArtifactParseError, match=r"Expected a dbt manifest.*--manifest") as exc:
        parse_manifest(path)
    assert version in str(exc.value)


def test_manifest_is_not_a_catalog(manifest_dir: Path) -> None:
    raw = json.loads((manifest_dir / "manifest_v11.json").read_text(encoding="utf-8"))
    with pytest.raises(ArtifactParseError, match=r"manifest schema.*--manifest"):
        parse_catalog_data(raw)


@pytest.mark.parametrize("version", ["run-results/v6", "sources/v3"])
def test_wrong_catalog_schema(version: str) -> None:
    with pytest.raises(ArtifactParseError, match=r"Expected a dbt catalog.*catalog\.json"):
        parse_catalog_data({"metadata": {"dbt_schema_version": version}, "nodes": {}})


@pytest.mark.parametrize("uid", [STAGE, SEED, SNAPSHOT, SOURCE])
def test_infer_project_from_enabled_relations(uid: str) -> None:
    disabled = {"package_name": "vendor", "config": {"enabled": False}}
    raw: dict[str, Any] = {
        "metadata": {"project_name": "  ", "dbt_schema_version": "v12"},
        "nodes": {MART: {}, PACKAGE: disabled, "test.vendor.check": {"package_name": "vendor"}},
        "sources": {SOURCE: {}, "source.vendor.raw.other": disabled},
    }
    raw["sources" if uid == SOURCE else "nodes"][uid] = {"package_name": "shop"}
    graph = parse_manifest_data(raw)
    assert (
        graph.project_name
        == graph.models[MART].package_name
        == graph.sources[SOURCE].package_name
        == "shop"
    )
    assert graph.warnings == (
        "Manifest metadata.project_name is missing; inferred root package 'shop'.",
    )
    assert MART in ProjectLoader.select_models(graph, GateConfig())


def test_missing_project_with_multiple_packages() -> None:
    with pytest.raises(ArtifactParseError, match=r"metadata\.project_name.*shop, vendor"):
        parse_manifest_data(
            {"nodes": {PACKAGE: {"package_name": "vendor"}, STAGE: {"package_name": "shop"}}}
        )


def test_model_selection_requires_project_for_packaged_models(v11_graph: DbtProjectGraph) -> None:
    graph = v11_graph.model_copy(update={"project_name": ""})
    with pytest.raises(ArtifactParseError, match=r"project_name.*shop"):
        ProjectLoader.select_models(graph, GateConfig())
    with pytest.raises(ArtifactParseError, match=r"project_name.*shop"):
        ProjectLoader.select_models(graph, GateConfig(include_packages=("vendor",)))
    assert STAGE in ProjectLoader.select_models(graph, GateConfig(include_packages=("shop",)))


def test_explicit_edges_and_ignored_nodes() -> None:
    graph = parse_manifest_data(
        {
            "nodes": {
                STAGE: {},
                MART: {},
                SEED: {"config": {"enabled": False}},
                "analysis.shop.audit": {},
            },
            "parent_map": {MART: [STAGE, SEED], SEED: []},
            "child_map": {STAGE: [MART], SEED: [MART]},
        }
    )
    assert set(graph.models) == {STAGE, MART}
    assert graph.parent_map == {MART: (STAGE,)}
    assert graph.child_map == {STAGE: (MART,)}


@pytest.mark.parametrize("name", ["manifest_malformed.json", "missing.json"])
def test_manifest_file_errors(manifest_dir: Path, name: str) -> None:
    with pytest.raises(ArtifactParseError, match=name):
        parse_manifest(manifest_dir / name)


@pytest.mark.parametrize(
    "raw",
    [
        [],
        {},
        {"nodes": []},
        {"metadata": {"project_name": 42}, "nodes": {}},
        {"nodes": {STAGE: 42}},
        {"nodes": {STAGE: {"tags": 42}}},
        {"nodes": {STAGE: {"name": 42}}},
    ],
)
def test_invalid_manifest_structure(raw: Any) -> None:
    with pytest.raises(ArtifactParseError):
        parse_manifest_data(raw)


@pytest.mark.parametrize(
    ("selectors", "expected"),
    [
        (["stg_orders"], (STAGE,)),
        ([INTERMEDIATE], (INTERMEDIATE,)),
        (["fct_*"], (MART,)),
        (["models/**/int_*.sql"], (INTERMEDIATE,)),
        (["stg_orders+"], ORDER_CHAIN),
        (["int_orders+", "currency"], (MART, INTERMEDIATE, SEED)),
    ],
)
def test_selectors(
    v11_graph: DbtProjectGraph, selectors: list[str], expected: tuple[str, ...]
) -> None:
    assert ProjectLoader.select_models(v11_graph, GateConfig(), select=selectors) == expected


@pytest.mark.parametrize("selector", ["no_match", "missing_*+", "int_orders", "", " ", "+"])
def test_selectors_must_match_before_git_filter(v11_graph: DbtProjectGraph, selector: str) -> None:
    config = GateConfig(exclude_models=("int_orders",))
    with pytest.raises(ConfigError, match="Model selector"):
        ProjectLoader.select_models(
            v11_graph, config, select=["stg_orders", selector], changed_files=set()
        )


def test_selection_filters(v11_graph: DbtProjectGraph) -> None:
    config = GateConfig(
        exclude_paths=("models/intermediate/**",), exclude_models=("order_*", "seed.shop.*")
    )
    assert ProjectLoader.select_models(v11_graph, config) == (MART, STAGE)
    assert ProjectLoader.select_models(v11_graph, config, select=["stg_orders+"]) == (MART, STAGE)
    assert ProjectLoader.select_models(v11_graph, config, changed_files=set()) == ()
    assert (
        ProjectLoader.select_models(
            v11_graph, config, select=["fct_orders"], changed_files={"models/staging/schema.yml"}
        )
        == ()
    )


@pytest.mark.parametrize(
    ("changed", "direct", "expanded"),
    [
        ("models/staging/stg_orders.sql", (STAGE,), ORDER_CHAIN),
        ("models/staging/schema.yml", (STAGE,), ORDER_CHAIN),
        ("models/sources.yml", (), (*ORDER_CHAIN, SNAPSHOT)),
    ],
)
def test_changed_only(
    manifest_dir: Path,
    git_repo: Callable[[str], Path],
    changed: str,
    direct: tuple[str, ...],
    expanded: tuple[str, ...],
) -> None:
    root = git_repo(changed)
    manifest = manifest_dir / "manifest_v11.json"
    assert ProjectLoader.get_changed_files("HEAD~1", root) == {changed}
    for downstream, expected in ((False, direct), (True, expanded)):
        project = ProjectLoader.load(
            manifest,
            changed_only=True,
            repo_root=root,
            base_ref="HEAD~1",
            include_downstream=downstream,
        )
        assert project.selected_model_ids == expected
        assert not project.graph.has_catalog


def test_changed_only_nested_project(manifest_dir: Path, git_repo: Callable[[str], Path]) -> None:
    subdir = Path("subdir/dbt_project")
    changed = "models/staging/stg_orders.sql"
    project_dir = git_repo((subdir / changed).as_posix()) / subdir
    assert ProjectLoader.get_changed_files("HEAD~1", project_dir) == {changed}
    project = ProjectLoader.load(
        manifest_dir / "manifest_v11.json",
        changed_only=True,
        repo_root=project_dir,
        base_ref="HEAD~1",
    )
    assert project.selected_model_ids == (STAGE,)


@pytest.mark.parametrize("ref", ["", "  ", "--output=bad", " -p"])
def test_invalid_base_ref(tmp_path: Path, ref: str) -> None:
    with pytest.raises(ArtifactParseError, match="base_ref"):
        ProjectLoader.get_changed_files(ref, tmp_path)


def test_git_errors(git_repo: Callable[[str], Path]) -> None:
    root = git_repo("models/sources.yml")
    with pytest.raises(ArtifactParseError, match="git diff failed"):
        ProjectLoader.get_changed_files("missing-branch", root)
    with pytest.raises(ArtifactParseError, match="git diff"):
        ProjectLoader.get_changed_files("HEAD", root / "absent")


def test_severity_and_fingerprints() -> None:
    levels = (Severity.ERROR, Severity.WARNING, Severity.INFO)
    assert [s.rank for s in levels] == [0, 1, 2]
    for index, threshold in enumerate(levels):
        assert tuple(s for s in levels if s.meets_threshold(threshold)) == levels[: index + 1]
    fingerprint = compute_finding_fingerprint("MED-001", MART, "models/m.sql", 2)
    assert len(fingerprint) == 16 and int(fingerprint, 16) >= 0
    assert fingerprint == compute_finding_fingerprint("MED-001", MART, r".\models\m.sql", 2)
    assert fingerprint != compute_finding_fingerprint("MED-001", MART, "models/m.sql", 3)
    assert fingerprint != compute_finding_fingerprint("MED-001", MART, "models/m.sql", 2, "id")
    assert len(compute_finding_fingerprint("MED-001", None, None, None)) == 16


def test_findings_sort_and_report_roundtrip() -> None:
    finding = Finding(
        rule_id="PII-001",
        rule_name="Classification",
        pillar=Pillar.PII,
        severity=Severity.ERROR,
        message="Check key",
        remediation="Apply policy",
        model_id=MART,
        location=Location(file_path="a.sql", start_line=2),
        lineage_trace=(
            LineageHop(
                node_id=SOURCE,
                relation="RAW.ORDER_FEED",
                column="ORDER_ID",
                classification="passthrough",
            ),
        ),
    )
    ordered = (
        finding.model_copy(update={"location": None, "model_id": None}),
        finding,
        finding.model_copy(update={"message": "Review key"}),
        finding.model_copy(update={"model_id": STAGE}),
        finding.model_copy(update={"rule_id": "PII-002"}),
        finding.model_copy(update={"location": Location(file_path="a.sql", start_line=3)}),
        finding.model_copy(update={"location": Location(file_path="b.sql")}),
        finding.model_copy(update={"severity": Severity.WARNING, "location": None}),
    )
    assert sort_findings(reversed(ordered)) == ordered
    report = GateReport(
        tool_version="0.1.0",
        project_name="shop",
        findings=ordered,
        summary=GateSummary(
            passed=False,
            fail_on=Severity.ERROR,
            models_scanned=2,
            sources_scanned=1,
            evals_executed=0,
            error_count=7,
            warning_count=1,
            info_count=0,
            suppressed_count=0,
            by_pillar={Pillar.PII: {"error": 7, "warning": 1}},
            duration_ms=1.5,
        ),
    )
    payload = report.model_dump_json()
    assert json.loads(payload)["summary"]["by_pillar"]["pii"]["error"] == 7
    assert GateReport.model_validate_json(payload) == report


def test_canonical_relation_keys() -> None:
    assert format_relation_key(("DB", "_SCHEMA", "TBL$1")) == "DB._SCHEMA.TBL$1"
    assert format_relation_key(("DB", "S.T", "U")) == 'DB."S.T".U'
    assert format_relation_key(("DB", "S", "T.U")) == 'DB.S."T.U"'
    assert format_relation_key(("1DB", 'A"B', "Mixed")) == '"1DB"."A""B"."Mixed"'


def test_duplicate_full_relation_across_model_and_source() -> None:
    common = {"database": "db", "schema": "raw"}
    graph = parse_manifest_data(
        {
            "nodes": {STAGE: {**common, "alias": "ORDERS"}},
            "sources": {SOURCE: {**common, "identifier": "orders"}},
        }
    )
    assert graph.relation_index == {}


@pytest.mark.parametrize("rendered", ['"Other"."stage"."orders"', '"Db"."stage"', '"invalid'])
def test_unusable_relation_name_does_not_override_fields(rendered: str) -> None:
    graph = parse_manifest_data(
        {
            "nodes": {
                STAGE: {
                    "database": "db",
                    "schema": "stage",
                    "alias": "orders",
                    "relation_name": rendered,
                }
            }
        }
    )
    assert graph.models[STAGE].fqn == "DB.STAGE.ORDERS"
    assert graph.relation_index["DB.STAGE.ORDERS"] == STAGE


@pytest.mark.parametrize("keys", [("post-hook",), ("post_hook",), ("post-hook", "post_hook")])
def test_repeated_masking_hooks_preserve_order(keys: tuple[str, ...]) -> None:
    unset = "ALTER TABLE users MODIFY COLUMN email UNSET MASKING POLICY"
    apply = "ALTER TABLE users MODIFY COLUMN email SET MASKING POLICY mask_email"
    config = {key: [unset, apply, unset] for key in keys}
    graph = parse_manifest_data({"nodes": {STAGE: {"config": config}}})
    assert tuple(h.sql for h in graph.models[STAGE].config.post_hooks) == (unset, apply, unset)


def test_partially_mirrored_hooks_preserve_final_unset() -> None:
    unset = "ALTER TABLE users MODIFY COLUMN email UNSET MASKING POLICY"
    apply = "ALTER TABLE users MODIFY COLUMN email SET MASKING POLICY mask_email"
    config = {"post-hook": [unset], "post_hook": [apply, unset]}
    graph = parse_manifest_data({"nodes": {STAGE: {"config": config}}})
    assert tuple(h.sql for h in graph.models[STAGE].config.post_hooks) == (unset, apply, unset)


def test_hook_merge_keeps_unmatched_repeats_in_secondary_order() -> None:
    config = {"pre-hook": "call a()", "pre_hook": ["call a()", "call b()", "call a()"]}
    graph = parse_manifest_data({"nodes": {STAGE: {"config": config}}})
    assert tuple(h.sql for h in graph.models[STAGE].config.pre_hooks) == (
        "call a()",
        "call b()",
        "call a()",
    )


def test_hooks_merge_both_spellings_in_order() -> None:
    config = {
        "post-hook": ["call first()", {"sql": "call second()"}],
        "post_hook": [
            {"sql": "call first()", "transaction": True},
            "call third()",
            {"sql": "call second()", "transaction": False},
        ],
        "pre-hook": {"sql": "call first()"},
        "pre_hook": ["call first()", "call next()"],
    }
    parsed = parse_manifest_data({"nodes": {STAGE: {"config": config}}}).models[STAGE].config
    assert parsed.post_hooks == (
        HookSpec(sql="call first()"),
        HookSpec(sql="call second()"),
        HookSpec(sql="call third()"),
        HookSpec(sql="call second()", transaction=False),
    )
    assert parsed.pre_hooks == (HookSpec(sql="call first()"), HookSpec(sql="call next()"))


def test_null_maps_derive_from_dependencies() -> None:
    graph = parse_manifest_data(
        {
            "nodes": {STAGE: {}, MART: {"depends_on": {"nodes": [STAGE]}}},
            "parent_map": None,
            "child_map": None,
        }
    )
    assert graph.parent_map == {STAGE: (), MART: (STAGE,)}
    assert graph.child_map == {STAGE: (MART,), MART: ()}


@pytest.mark.parametrize("path", ["models/métrique.sql", "models/with spaces/lignes\net\ttabs.sql"])
def test_git_verbatim_paths(git_repo: Callable[[str], Path], path: str) -> None:
    root = git_repo(path)
    changed = ProjectLoader.get_changed_files("HEAD~1", root)
    assert changed == {path}
    graph = parse_manifest_data({"nodes": {STAGE: {"original_file_path": path}}})
    assert ProjectLoader.select_models(graph, GateConfig(), changed_files=changed) == (STAGE,)


def test_loader_uses_injected_config(manifest_dir: Path) -> None:
    custom = GateConfig(include_packages=("vendor",), exclude_models=("stg_orders",))
    project = ProjectLoader.load(
        manifest_dir / "manifest_v12_dbt110_meta.json",
        config=custom,
        config_path=manifest_dir / "missing.yml",
        preset="unavailable",
    )
    assert project.config is custom
    assert PACKAGE in project.selected_model_ids and STAGE not in project.selected_model_ids


def test_normalize_paths_and_location() -> None:
    assert normalize_posix_path("models/sandbox/../marts/x.sql") == "models/marts/x.sql"
    assert normalize_posix_path("") == normalize_posix_path("./") == ""
    loc = Location(file_path=r".\models\.\sandbox\..\marts\x.sql", start_line=2, end_line=2)
    assert loc.file_path == "models/marts/x.sql"


@pytest.mark.parametrize(
    "fields",
    [
        {"file_path": "/project/x.sql"},
        {"file_path": r"C:\project\x.sql"},
        {"file_path": "C:x.sql"},
        {"file_path": r"\\server\project\x.sql"},
        {"start_line": 0},
        {"start_column": 0},
        {"end_column": 0},
        {"start_line": 4, "end_line": 3},
    ],
)
def test_invalid_diagnostic_location(fields: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        Location.model_validate({"file_path": "model.sql", **fields})

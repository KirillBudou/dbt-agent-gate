"""Rule pack inheritance, validation, layer classification and path matching."""

import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from dbt_agent_gate.artifacts.loader import ProjectLoader
from dbt_agent_gate.models.config import (
    ConfigError,
    FinOpsConfig,
    GateConfig,
    LayerConfig,
    LayerDefinition,
    PiiConfig,
    deep_merge_dicts,
    list_builtin_presets,
    load_config,
    load_raw_preset,
    match_posix_glob,
)
from dbt_agent_gate.models.diagnostics import Severity

pytestmark = pytest.mark.unit

MED = {f"MED-{n:03}" for n in range(1, 6)}
PII = {f"PII-{n:03}" for n in range(1, 6)}
FINOPS = {f"FINOPS-{n:03}" for n in range(1, 9)}
STANDARD_ERRORS = {
    "MED-001",
    "MED-002",
    "MED-003",
    "PII-001",
    "PII-002",
    "FINOPS-001",
    "FINOPS-003",
    "FINOPS-005",
    "FINOPS-008",
}


def test_standard_defaults() -> None:
    assert list_builtin_presets() == ("standard", "strict", "finops", "gdpr")
    assert "extends" not in load_raw_preset("standard")
    config = load_config()
    assert config == load_config(preset="builtin:standard")
    assert config.extends == ("builtin:standard",)
    assert config.layers == LayerConfig()
    assert config.pii == PiiConfig()
    assert config.finops == FinOpsConfig()
    assert config.fail_on is Severity.ERROR
    assert not config.require_suppression_reason and not config.allow_wildcard_ignore
    assert config.exclude_paths == ("models/sandbox/**",)
    assert config.exclude_models == ("tmp_*",)
    assert config.pii.heuristic_ignore_prefixes == ("has_", "is_")
    assert config.pii.heuristic_ignore_suffixes == ("_hash", "_count", "_flag", "_is_valid")
    assert config.finops.large_table_meta_values == ("large", "xlarge")


@pytest.mark.parametrize(
    ("preset", "disabled", "promoted"),
    [
        ("standard", set(), set()),
        ("strict", set(), {"MED-004", "PII-003", "PII-004", "FINOPS-004", "FINOPS-006"}),
        ("finops", MED | PII, set()),
        ("gdpr", FINOPS | {"MED-005"}, {"PII-003", "PII-004"}),
    ],
)
def test_preset_rule_matrix(preset: str, disabled: set[str], promoted: set[str]) -> None:
    config = load_config(preset=preset)
    assert set(config.rules) == MED | PII | FINOPS
    assert config.require_suppression_reason is (preset == "strict")
    for rule_id, rule in config.rules.items():
        assert rule.enabled is (rule_id not in disabled), rule_id
        expected = Severity.ERROR if rule_id in STANDARD_ERRORS | promoted else Severity.WARNING
        assert rule.severity is expected, rule_id
    params = config.rules["FINOPS-003"].params
    assert params["allow_in_layers"] == ["staging"]
    assert params["allow_ephemeral"] is True
    assert params.get("check_ctes") is (True if preset == "strict" else None)


@pytest.mark.parametrize("header", ["", "extends: ['builtin:standard']\n"])
def test_user_config_inherits_standard(tmp_path: Path, header: str) -> None:
    path = tmp_path / "dbt-agent-gate.yml"
    path.write_text(
        header
        + """
fail_on: warning
include_packages: [vendor]
rules:
  FINOPS-003:
    severity: warning
    params:
      allow_in_layers: [intermediate]
""",
        encoding="utf-8",
    )
    config = load_config(path)
    assert config.fail_on is Severity.WARNING and config.include_packages == ("vendor",)
    assert config.extends == ("builtin:standard",)
    assert config.rules["MED-001"].enabled
    rule = config.rules["FINOPS-003"]
    assert rule.enabled and rule.severity is Severity.WARNING
    assert rule.params == {"allow_in_layers": ["intermediate"], "allow_ephemeral": True}


def test_explicit_empty_extends(tmp_path: Path) -> None:
    path = tmp_path / "local.yml"
    path.write_text("", encoding="utf-8")
    assert load_config(path) == load_config()
    path.write_text("extends: []\n", encoding="utf-8")
    config = load_config(path)
    assert config.extends == () and config.rules == {}
    assert config.exclude_models == () and config.exclude_paths == ()


def test_nested_relative_paths_and_override_order(tmp_path: Path) -> None:
    packs = tmp_path / "packs"
    packs.mkdir()
    (packs / "base.yml").write_text(
        "extends: [builtin:strict]\nfinops: {max_cluster_keys: 3}\n", encoding="utf-8"
    )
    (packs / "team.yml").write_text(
        "extends: [base.yml]\nexclude_paths: [models/team/**]\n", encoding="utf-8"
    )
    (tmp_path / "override.yml").write_text(
        "extends: []\nexclude_paths: [models/private/**]\nfail_on: error\n", encoding="utf-8"
    )
    path = tmp_path / "project.yml"
    path.write_text("extends: [packs/team.yml, override.yml]\nfail_on: warning\n", encoding="utf-8")
    config = load_config(path)
    assert config.rules["FINOPS-003"].params["check_ctes"] is True
    assert config.finops.max_cluster_keys == 3
    assert config.exclude_paths == ("models/private/**",)
    assert config.fail_on is Severity.WARNING


def test_deep_merge_replaces_lists_and_isolates_inputs() -> None:
    base: dict[str, Any] = {"rules": {"a": [1], "b": [2]}, "value": {"old": True}}
    override: dict[str, Any] = {"rules": {"b": [3]}, "value": False}
    merged = deep_merge_dicts(base, override)
    assert merged == {"rules": {"a": [1], "b": [3]}, "value": False}
    merged["rules"]["a"].append(4)
    merged["rules"]["b"].append(5)
    assert base == {"rules": {"a": [1], "b": [2]}, "value": {"old": True}}
    assert override == {"rules": {"b": [3]}, "value": False}


def test_circular_extends_reports_chain(tmp_path: Path) -> None:
    first = tmp_path / "first.yml"
    second = tmp_path / "second.yml"
    first.write_text("extends: [second.yml]", encoding="utf-8")
    second.write_text("extends: [./first.yml]", encoding="utf-8")
    with pytest.raises(ConfigError, match=r"Circular extends.*first\.yml.*second\.yml.*first\.yml"):
        load_config(first)


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ("version: 2", "version"),
        ("fail_onn: warning", "fail_onn"),
        ("rules: {MED-001: {severty: error}}", "severty"),
        ("rules: {FINOP-003: {enabled: false}}", "FINOP-003"),
        ("rules: {EVAL-006: {params: {typo: 0}}}", "typo"),
        ("rules: {MED-001: {params: {allowed_source_layers: null}}}", "allowed_source_layers"),
        ("rules: {MED-003: {params: {allow_tables: [1]}}}", "allow_tables"),
        ("rules: {PII-002: {params: {exclude_schemas: raw}}}", "exclude_schemas"),
        ("rules: {PII-003: {params: {check_views: 1}}}", "check_views"),
        ("rules: {FINOPS-003: {params: {check_ctes: 'false'}}}", "check_ctes"),
        ("rules: {FINOPS-003: {params: {allow_ephemeral: null}}}", "allow_ephemeral"),
        ("rules: {FINOPS-003: {params: {layer_severities: null}}}", "layer_severities"),
        ("rules: {FINOPS-003: {params: {layer_severities: {1: error}}}}", "layer_severities"),
        ("rules: {FINOPS-003: {params: {layer_severities: {marts: bad}}}}", "layer_severities"),
        ("rules: {FINOPS-002: {params: {large_table_severity: null}}}", "large_table_severity"),
        ("rules: {FINOPS-002: {params: {large_table_severity: bad}}}", "large_table_severity"),
        ("finops: {max_cluster_key: 2}", "max_cluster_key"),
        ("pii: {heuristic_column_patterns: ['(']}", "Invalid regex"),
        ("extends: [builtin:unknown]", "Unknown preset"),
        ("extends: [absent.yml]", "absent"),
        ("extends: builtin:strict", "extends"),
        ("[1, 2]", "mapping"),
        ("rules: [", "YAML"),
    ],
)
def test_invalid_yaml_config(tmp_path: Path, content: str, message: str) -> None:
    path = tmp_path / "invalid.yml"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(ConfigError, match=message):
        load_config(path)


def test_missing_config_and_unknown_preset(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="missing"):
        load_config(tmp_path / "missing.yml")
    with pytest.raises(ConfigError, match="Unknown preset"):
        load_config(preset="nonexistent")


def test_schema_and_frozen_settings() -> None:
    schema = GateConfig.model_json_schema()
    assert schema["additionalProperties"] is False
    assert schema["properties"]["version"]["const"] == 1
    assert schema["$defs"]["PiiConfig"]["additionalProperties"] is False
    assert json.loads(json.dumps(schema)) == schema
    with pytest.raises(ValidationError, match="frozen"):
        setattr(GateConfig(), "version", 2)  # noqa: B010


@pytest.mark.parametrize(
    ("path", "pattern", "expected"),
    [
        ("models/staging/stg.sql", "models/staging/**", True),
        ("models/staging/a/b.sql", "models/staging/**", True),
        ("models/staging", "models/staging/**", True),
        ("models/stg_a.sql", "models/**/stg_?.sql", True),
        ("models/staging/stg_a.sql", "models/**/stg_?.sql", True),
        ("models/staging/nested/stg_a.sql", "models/**/stg_?.sql", True),
        (r".\models\\staging\stg_a.sql", "models//**/stg_[ab].sql", True),
        ("models/staging/a.sql", "models/*.sql", False),
        ("models/Staging/a.sql", "models/staging/**", False),
        ("models/staging2/a.sql", "models/staging/**", False),
        ("models/marts/a.yml", "**/*.sql", False),
        ("a.sql", "**/**/a.sql", True),
    ],
)
def test_path_globs(path: str, pattern: str, expected: bool) -> None:
    assert match_posix_glob(path, pattern) is expected


@pytest.mark.parametrize(
    ("path", "name", "tags", "resource", "expected"),
    [
        ("models/staging/a.sql", "int_a", ("marts",), "model", "marts"),
        ("models/marts/a.sql", "stg_a", (), "model", "marts"),
        ("models/other/a.sql", "stg_a", (), "model", "staging"),
        ("models/other/a.sql", "int_a", (), "model", "intermediate"),
        ("models/other/a.sql", "dim_a", (), "model", "marts"),
        ("models/other/a.sql", "other", (), "model", "unknown"),
        ("models/staging/a.sql", "stg_a", (), "seed", "seed"),
        ("models/marts/a.sql", "dim_a", (), "snapshot", "snapshot"),
        ("models/staging/a.sql", "stg_a", ("marts",), "seed", "marts"),
        ("models/marts/a.sql", "dim_a", ("staging",), "snapshot", "staging"),
    ],
)
def test_layer_priority(
    path: str, name: str, tags: tuple[str, ...], resource: str, expected: str
) -> None:
    assert LayerConfig().resolve_layer(path, name, tags, resource) == expected


def test_nested_override_does_not_reapply_standard(tmp_path: Path) -> None:
    path = tmp_path / "project.yml"
    path.write_text('extends: ["builtin:finops", "./overrides.yml"]', encoding="utf-8")
    (tmp_path / "overrides.yml").write_text("finops: {max_cluster_keys: 2}", encoding="utf-8")
    config = load_config(path)
    assert config.finops.max_cluster_keys == 2
    assert all(config.rules[rule].enabled is False for rule in MED | PII)


def test_layer_order_and_case_insensitive_tags_and_prefixes() -> None:
    shared = LayerDefinition(tags=("StAgInG",), name_prefixes=("StG_",), path_globs=("models/**",))
    layers = LayerConfig(
        order=("source", "preferred", "fallback"),
        definitions={
            "fallback": shared,
            "preferred": shared,
            "extra": LayerDefinition(tags=("CuStOm",), name_prefixes=("EXT_",)),
        },
    )
    assert layers.resolve_layer("x", "other", ["STAGING"]) == "preferred"
    assert layers.resolve_layer("models/x.sql", "other", []) == "preferred"
    assert layers.resolve_layer("x", "sTg_orders", []) == "preferred"
    assert layers.resolve_layer("models/x.sql", "stg_x", ["custom"]) == "extra"
    assert layers.resolve_layer("x", "ext_orders", []) == "extra"


@pytest.mark.parametrize(("key", "value"), [("version", "true"), ("fail_on", "info")])
def test_gate_rejects_invalid_version_and_threshold(tmp_path: Path, key: str, value: str) -> None:
    path = tmp_path / "invalid.yml"
    path.write_text(f"{key}: {value}\n", encoding="utf-8")
    with pytest.raises(ConfigError, match=key):
        load_config(path)


def test_config_root_checks_initial_path_and_every_parent(tmp_path: Path) -> None:
    root = tmp_path / "workspace"
    root.mkdir()
    nested = root / "packs"
    nested.mkdir()
    config = nested / "gate.yml"
    parent = root / "base.yml"
    outside = tmp_path / "outside.yml"
    outside.write_text("fail_on: warning")
    config.write_text("extends: [../base.yml]")
    parent.write_text("extends: [builtin:strict]")
    assert load_config(config, root_dir=root).require_suppression_reason
    with pytest.raises(ConfigError, match="escapes allowed root"):
        load_config(outside, root_dir=root)
    (root / "link.yml").symlink_to(outside)
    for ref in ("../outside.yml", "link.yml", "../missing.yml"):
        parent.write_text(f"extends: [{ref}]")
        with pytest.raises(ConfigError, match="escapes allowed root") as exc:
            load_config(config, root_dir=root)
        assert str(exc.value).endswith(ref)


def test_absolute_extends_rejected_even_under_root(tmp_path: Path) -> None:
    config = tmp_path / "gate.yml"
    parent = tmp_path / "base.yml"
    parent.write_text("fail_on: warning")
    config.write_text(f"extends: ['{parent}']")
    assert load_config(config).fail_on is Severity.WARNING
    for root in (tmp_path, Path(tmp_path.anchor)):
        with pytest.raises(ConfigError, match="escapes allowed root"):
            load_config(config, root_dir=root)


def test_yaml_error_does_not_echo_input(tmp_path: Path) -> None:
    config = tmp_path / "gate.yml"
    config.write_text("rules: [synthetic_private_value, }")
    with pytest.raises(ConfigError, match=r"Invalid YAML.*line 1, column \d+") as exc:
        load_config(config)
    assert "synthetic_private_value" not in str(exc.value)


def test_yaml_constructor_error_only_reports_location(tmp_path: Path) -> None:
    config = tmp_path / "gate.yml"
    config.write_text("version: 1\nrules: !top_secret_token {}")
    with pytest.raises(ConfigError) as error:
        load_config(config)
    assert str(error.value) == f"Invalid YAML syntax in {config.resolve()} (line 2, column 8)"


def test_loader_respects_explicit_config_root_and_cwd(
    tmp_path: Path, manifest_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest = manifest_dir / "manifest_v11.json"
    nested = tmp_path / "nested"
    nested.mkdir()
    config = nested / "gate.yml"
    config.write_text("extends: [../base.yml]")
    (tmp_path / "base.yml").write_text("fail_on: warning")
    monkeypatch.chdir(tmp_path)
    loaded = ProjectLoader.load(manifest, config_path=config)
    assert loaded.config.fail_on == Severity.WARNING
    with pytest.raises(ConfigError, match="escapes allowed root"):
        ProjectLoader.load(manifest, config_path=config, config_root=nested)

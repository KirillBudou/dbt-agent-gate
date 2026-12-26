"""Validated rule settings and recursive, offline YAML preset loading."""

import re
from collections.abc import Iterable, Mapping
from copy import deepcopy
from fnmatch import fnmatchcase
from functools import cache
from importlib.resources import files
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from .artifacts import normalize_posix_path
from .diagnostics import Severity

if TYPE_CHECKING:
    from dbt_agent_gate.rules.registry import RuleRegistry

BUILTIN_PRESETS = ("standard", "strict", "finops", "gdpr")


class ConfigError(Exception):
    """The configuration or one of its dependencies could not be loaded."""


def match_posix_glob(path: str, pattern: str) -> bool:
    """Match full paths segment by segment, including zero-depth globstars."""
    parts = normalize_posix_path(path).split("/")
    patterns = normalize_posix_path(pattern).split("/")

    @cache
    def matches(i: int, j: int) -> bool:
        if j == len(patterns):
            return i == len(parts)
        if patterns[j] == "**":
            return matches(i, j + 1) or (i < len(parts) and matches(i + 1, j))
        return i < len(parts) and fnmatchcase(parts[i], patterns[j]) and matches(i + 1, j + 1)

    return matches(0, 0)


class _Settings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class LayerDefinition(_Settings):
    path_globs: tuple[str, ...] = ()
    name_prefixes: tuple[str, ...] = ()
    tags: tuple[str, ...] = ()


def _default_layers() -> dict[str, LayerDefinition]:
    return {
        name: LayerDefinition(
            path_globs=(f"models/{name}/**",), name_prefixes=prefixes, tags=(name,)
        )
        for name, prefixes in (
            ("staging", ("stg_",)),
            ("intermediate", ("int_",)),
            ("marts", ("fct_", "dim_", "mart_")),
        )
    }


class LayerConfig(_Settings):
    order: tuple[str, ...] = ("source", "staging", "intermediate", "marts")
    definitions: dict[str, LayerDefinition] = Field(default_factory=_default_layers)
    allowed_upstreams: dict[str, tuple[str, ...]] = Field(
        default_factory=lambda: {
            "staging": ("source", "seed"),
            "intermediate": ("staging", "intermediate", "seed"),
            "marts": ("staging", "intermediate", "marts", "seed"),
        }
    )

    def resolve_layer(
        self, file_path: str, model_name: str, tags: Iterable[str], resource_type: str = "model"
    ) -> str:
        names = dict.fromkeys((*self.order, *self.definitions))
        layers = [(name, self.definitions[name]) for name in names if name in self.definitions]
        tag_set = {tag.casefold() for tag in tags}
        for name, definition in layers:
            if any(tag.casefold() in tag_set for tag in definition.tags):
                return name
        if resource_type in ("seed", "snapshot"):
            return resource_type
        for name, definition in layers:
            if any(match_posix_glob(file_path, g) for g in definition.path_globs):
                return name
        folded = model_name.casefold()
        for name, definition in layers:
            if any(folded.startswith(prefix.casefold()) for prefix in definition.name_prefixes):
                return name
        return "unknown"


class PiiConfig(_Settings):
    pii_tags: tuple[str, ...] = ("pii", "pii_high", "pii_restricted", "gdpr", "sensitive")
    pii_meta_keys: dict[str, tuple[Any, ...]] = Field(
        default_factory=lambda: {
            "pii": (True,),
            "contains_pii": (True,),
            "classification": ("pii", "confidential", "restricted", "secret"),
            "gdpr_category": (),
        }
    )
    masking_meta_keys: tuple[str, ...] = (
        "masking_policy",
        "snowflake_masking_policy",
        "policy_tag",
        "snowflake_tag",
    )
    masking_tags: tuple[str, ...] = ("masked", "snowflake_masked")
    masking_hook_macros: tuple[str, ...] = (
        "apply_masking_policy",
        "apply_snowflake_tags",
        "dbt_snow_mask",
        "apply_meta_as_tags",
    )
    anonymization_functions: tuple[str, ...] = (
        "SHA2",
        "SHA2_HEX",
        "SHA1",
        "MD5",
        "HASH",
        "MASK_PII",
    )
    heuristic_column_patterns: tuple[str, ...] = (
        "(^|_)email($|_)",
        "(^|_)ssn($|_)",
        "(^|_)iban($|_)",
        "(^|_)national_id($|_)",
        "(^|_)phone(_number)?($|_)",
        "(^|_)dob$|(^|_)birth_?date($|_)",
        "(^|_)passport($|_)",
        "(^|_)credit_card|card_number",
        "(^|_)ip_address($|_)",
    )
    heuristic_ignore_suffixes: tuple[str, ...] = ("_hash", "_count", "_flag", "_is_valid")
    heuristic_ignore_prefixes: tuple[str, ...] = ("has_", "is_")

    @field_validator("heuristic_column_patterns")
    @classmethod
    def validate_patterns(cls, patterns: tuple[str, ...]) -> tuple[str, ...]:
        for pattern in patterns:
            try:
                re.compile(pattern)
            except (re.error, OverflowError) as exc:
                raise ValueError(f"Invalid regex {pattern!r}: {exc}") from exc
        return patterns


class FinOpsConfig(_Settings):
    large_table_row_threshold: int = 10_000_000
    large_table_bytes_threshold: int = 1_073_741_824
    large_table_tags: tuple[str, ...] = ("large_table", "ledger", "high_volume", "fact_large")
    large_table_meta_key: str = "table_size_tier"
    large_table_meta_values: tuple[str, ...] = ("large", "xlarge")
    max_cluster_keys: int = 4
    sargable_sensitive_functions: tuple[str, ...] = (
        "DATE_TRUNC",
        "TO_DATE",
        "DATE",
        "YEAR",
        "MONTH",
        "DAY",
        "CAST",
        "TRY_CAST",
        "COALESCE",
        "LOWER",
        "UPPER",
        "SUBSTR",
        "SUBSTRING",
        "LEFT",
    )


class RuleOverride(_Settings):
    enabled: bool | None = None
    severity: Severity | None = None
    params: dict[str, Any] = Field(default_factory=dict)


class GateConfig(_Settings):
    version: Literal[1] = 1
    extends: tuple[str, ...] = ("builtin:standard",)
    fail_on: Literal[Severity.ERROR, Severity.WARNING] = Severity.ERROR
    require_suppression_reason: bool = False
    allow_wildcard_ignore: bool = False
    include_packages: tuple[str, ...] = ()
    exclude_paths: tuple[str, ...] = ()
    exclude_models: tuple[str, ...] = ()
    layers: LayerConfig = Field(default_factory=LayerConfig)
    pii: PiiConfig = Field(default_factory=PiiConfig)
    finops: FinOpsConfig = Field(default_factory=FinOpsConfig)
    rules: dict[str, RuleOverride] = Field(default_factory=dict)

    @field_validator("version", mode="before")
    @classmethod
    def reject_boolean_version(cls, value: object) -> object:
        if isinstance(value, bool):
            raise ValueError("version must be integer 1, not bool")
        return value


def list_builtin_presets() -> tuple[str, ...]:
    return BUILTIN_PRESETS


def _parse_yaml(content: str, source: str) -> dict[str, Any]:
    try:
        raw = yaml.safe_load(content)
    except yaml.YAMLError as exc:
        message = f"Invalid YAML syntax in {source}"
        if isinstance(exc, yaml.MarkedYAMLError) and (mark := exc.problem_mark) is not None:
            message += f" (line {mark.line + 1}, column {mark.column + 1})"
        raise ConfigError(message) from None
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ConfigError(f"Expected a YAML mapping in {source}")
    return raw


def load_raw_preset(name: str) -> dict[str, Any]:
    name = name.removeprefix("builtin:")
    if name not in BUILTIN_PRESETS:
        raise ConfigError(f"Unknown preset {name!r}. Choose from {', '.join(BUILTIN_PRESETS)}")
    resource = files("dbt_agent_gate.rules.presets").joinpath(f"{name}.yml")
    try:
        return _parse_yaml(resource.read_text(encoding="utf-8"), f"builtin:{name}")
    except (OSError, UnicodeError) as exc:
        raise ConfigError(f"Cannot read builtin:{name}: {exc}") from exc


def deep_merge_dicts(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    merged = deepcopy(dict(base))
    for key, value in override.items():
        current = merged.get(key)
        if isinstance(current, Mapping) and isinstance(value, Mapping):
            merged[key] = deep_merge_dicts(current, value)
        else:
            merged[key] = deepcopy(value)
    return merged


def _resolve(
    source: Path | str,
    stack: tuple[str, ...],
    defaults: tuple[str, ...],
    boundary: Path | None,
    reference: str | None = None,
) -> dict[str, Any]:
    label = str(source)
    if (
        isinstance(source, Path)
        and boundary is not None
        and (
            not source.is_relative_to(boundary)
            or (reference is not None and Path(reference).is_absolute())
        )
    ):
        raise ConfigError(
            f"Configuration path escapes allowed root {boundary}: {reference or label}"
        )
    if label in stack:
        raise ConfigError(f"Circular extends: {' -> '.join((*stack, label))}")
    if isinstance(source, Path):
        try:
            raw = _parse_yaml(source.read_text(encoding="utf-8"), label)
        except (OSError, UnicodeError) as exc:
            raise ConfigError(f"Cannot read configuration {source}: {exc}") from exc
        extends = raw.get("extends", defaults)
    else:
        raw = load_raw_preset(source)
        extends = raw.get("extends", ())
    if not isinstance(extends, (list, tuple)) or not all(isinstance(s, str) and s for s in extends):
        raise ConfigError(f"Expected 'extends' in {label} to be a list of preset names or paths")
    merged: dict[str, Any] = {}
    for ref in extends:
        parent: str | Path
        if ref.startswith("builtin:"):
            parent = ref
        elif isinstance(source, Path):
            parent = (source.parent / ref).resolve()
        else:
            raise ConfigError(f"Invalid builtin preset reference {ref!r} in {label}")
        merged = deep_merge_dicts(merged, _resolve(parent, (*stack, label), (), boundary, ref))
    return deep_merge_dicts(merged, {**raw, "extends": extends})


def default_config_root(config_path: Path | None) -> Path | None:
    if config_path is None:
        return None
    cwd = Path.cwd().resolve()
    path = config_path.resolve()
    return cwd if path.is_relative_to(cwd) else path.parent


def load_config(
    config_path: Path | None = None,
    *,
    preset: str | None = None,
    root_dir: Path | None = None,
    registry: "RuleRegistry | None" = None,
) -> GateConfig:
    # Rule implementations import these settings during module initialization.
    from dbt_agent_gate.rules.registry import build_default_registry

    boundary = root_dir.resolve() if root_dir is not None else None
    default = "builtin:standard" if preset is None else f"builtin:{preset.removeprefix('builtin:')}"
    if config_path is None:
        raw = _resolve(default, (), (), boundary)
        raw["extends"] = (default,)
    else:
        raw = _resolve(config_path.resolve(), (), (default,), boundary)
    try:
        config = GateConfig.model_validate(raw)
        if registry is None:
            registry = build_default_registry()
        registry.validate_config(config)
        return config
    except (ValidationError, ConfigError) as exc:
        raise ConfigError(f"Invalid configuration in {config_path or default}: {exc}") from exc

"""Offline project assembly, git change detection, and model selection."""

import subprocess
from collections import deque
from collections.abc import Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from fnmatch import fnmatchcase
from pathlib import Path

from sqlglot.schema import MappingSchema

from dbt_agent_gate.models.artifacts import (
    DbtProjectGraph,
    ModelNode,
    SourceNode,
    normalize_posix_path,
)
from dbt_agent_gate.models.config import (
    ConfigError,
    GateConfig,
    default_config_root,
    load_config,
    match_posix_glob,
)

from .catalog import merge_catalog, parse_catalog
from .manifest import ArtifactParseError, parse_manifest
from .schema_builder import build_mapping_schema


@dataclass(frozen=True)
class LoadedProject:
    graph: DbtProjectGraph
    config: GateConfig
    selected_model_ids: tuple[str, ...]
    mapping_schema: MappingSchema
    selected_source_ids: tuple[str, ...] | None = None


def eligible_source(source: SourceNode, graph: DbtProjectGraph, config: GateConfig) -> bool:
    return source.package_name in (graph.project_name, *config.include_packages) and not any(
        match_posix_glob(source.original_file_path, pattern) for pattern in config.exclude_paths
    )


def _selected_sources(
    graph: DbtProjectGraph,
    config: GateConfig,
    models: tuple[str, ...],
    changed_files: AbstractSet[str] | None,
) -> tuple[str, ...]:
    ancestors = set(models)
    pending = list(models)
    while pending:
        for parent in graph.parent_map.get(pending.pop(), ()):
            if parent not in ancestors:
                ancestors.add(parent)
                pending.append(parent)
    paths = {normalize_posix_path(path) for path in changed_files or ()}
    return tuple(
        sorted(
            uid
            for uid, source in graph.sources.items()
            if (uid in ancestors or source.original_file_path in paths)
            and eligible_source(source, graph, config)
        )
    )


def _downstream(graph: DbtProjectGraph, seeds: set[str]) -> set[str]:
    seen = seeds.copy()
    queue = deque(seeds)
    while queue:
        for child in graph.child_map.get(queue.popleft(), ()):
            if child not in seen:
                seen.add(child)
                queue.append(child)
    return seen


def _matches(model: ModelNode, pattern: str) -> bool:
    return (
        model.unique_id == pattern
        or model.name == pattern
        or fnmatchcase(model.name, pattern)
        or match_posix_glob(model.original_file_path, pattern)
    )


class ProjectLoader:
    @staticmethod
    def get_changed_files(base_ref: str, repo_root: Path) -> frozenset[str]:
        if not base_ref.strip() or base_ref.lstrip().startswith("-"):
            raise ArtifactParseError(
                "Invalid base_ref. Supply a nonempty git ref without a leading '-'"
            )
        try:
            # Pass the validated ref as a single argument without invoking a shell.
            result = subprocess.run(  # noqa: S603
                [  # noqa: S607
                    "git",
                    "-c",
                    "core.quotepath=false",
                    "diff",
                    "--name-only",
                    "--relative",
                    "-z",
                    f"{base_ref}...HEAD",
                ],
                cwd=repo_root,
                check=True,
                capture_output=True,
                text=True,
            )
        except subprocess.CalledProcessError as exc:
            raise ArtifactParseError(
                f"git diff failed for {base_ref}: {exc.stderr or exc}"
            ) from exc
        except (OSError, ValueError) as exc:
            raise ArtifactParseError(f"Cannot run git diff in {repo_root}: {exc}") from exc
        return frozenset(normalize_posix_path(path) for path in result.stdout.split("\0") if path)

    @staticmethod
    def select_models(
        graph: DbtProjectGraph,
        config: GateConfig,
        *,
        select: Sequence[str] | None = None,
        changed_files: AbstractSet[str] | None = None,
        include_downstream: bool = False,
    ) -> tuple[str, ...]:
        if not graph.project_name.strip():
            model_packages = {m.package_name for m in graph.models.values() if m.package_name}
            if model_packages and not model_packages.intersection(config.include_packages):
                raise ArtifactParseError(
                    "Manifest metadata.project_name is missing. Models belong to "
                    f"package(s) {', '.join(sorted(model_packages))}. "
                    "Set metadata.project_name in the manifest."
                )
        packages = {graph.project_name, *config.include_packages}
        eligible = {
            uid
            for uid, model in graph.models.items()
            if model.package_name in packages
            and not any(match_posix_glob(model.original_file_path, p) for p in config.exclude_paths)
            and not any(
                fnmatchcase(model.name, p) or fnmatchcase(uid, p) for p in config.exclude_models
            )
        }
        if select:
            selected: set[str] = set()
            for selector in select:
                pattern = selector.removesuffix("+")
                if not pattern.strip():
                    raise ConfigError("Model selector must not be empty")
                seeds = {uid for uid in eligible if _matches(graph.models[uid], pattern)}
                if not seeds:
                    raise ConfigError(f"Model selector {selector!r} matched no models in project")
                if include_downstream or selector.endswith("+"):
                    seeds = _downstream(graph, seeds)
                selected.update(seeds)
            eligible.intersection_update(selected)

        if changed_files is not None:
            paths = {normalize_posix_path(path) for path in changed_files}
            changed = {
                uid
                for uid, model in graph.models.items()
                if model.original_file_path in paths or model.patch_path in paths
            }
            if include_downstream:
                changed.update(
                    uid
                    for uid, source in graph.sources.items()
                    if source.original_file_path in paths
                )
                changed = _downstream(graph, changed)
            eligible.intersection_update(changed)
        return tuple(sorted(eligible))

    @classmethod
    def load(
        cls,
        manifest_path: Path,
        *,
        catalog_path: Path | None = None,
        config_path: Path | None = None,
        config_root: Path | None = None,
        config: GateConfig | None = None,
        preset: str | None = None,
        select: Sequence[str] | None = None,
        changed_files: AbstractSet[str] | None = None,
        changed_only: bool = False,
        base_ref: str = "origin/main",
        repo_root: Path | None = None,
        include_downstream: bool = False,
        infer_ast_projections: bool = True,
    ) -> LoadedProject:
        if config is None:
            if config_root is None:
                config_root = default_config_root(config_path)
            config = load_config(config_path, preset=preset, root_dir=config_root)
        graph = parse_manifest(manifest_path, layer_config=config.layers)
        if catalog_path is not None:
            graph = merge_catalog(graph, parse_catalog(catalog_path))
        if changed_only and changed_files is None:
            changed_files = cls.get_changed_files(base_ref, repo_root or Path.cwd())
        selected = cls.select_models(
            graph,
            config,
            select=select,
            changed_files=changed_files,
            include_downstream=include_downstream,
        )
        return LoadedProject(
            graph=graph,
            config=config,
            selected_model_ids=selected,
            selected_source_ids=_selected_sources(
                graph, config, selected, changed_files if changed_only else None
            )
            if select or changed_only
            else None,
            mapping_schema=build_mapping_schema(graph, infer_ast_projections=infer_ast_projections),
        )

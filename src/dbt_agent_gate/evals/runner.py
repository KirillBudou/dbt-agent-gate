"""Plan and execute the selected portion of a dbt graph in isolated DuckDB sessions."""

from collections.abc import Iterator, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from decimal import DecimalException
from graphlib import CycleError, TopologicalSorter
from math import isfinite
from pathlib import Path
from time import perf_counter

import duckdb

from dbt_agent_gate import __version__
from dbt_agent_gate.models.artifacts import (
    DbtProjectGraph,
    ModelNode,
    SourceNode,
    normalized_relation_parts,
)
from dbt_agent_gate.models.diagnostics import (
    GateReport,
    GateSummary,
    Pillar,
    Severity,
    sort_findings,
)
from dbt_agent_gate.models.eval_spec import (
    AssertionSpec,
    BaselineDiffAssertion,
    ConservationAssertion,
    EvalConfigError,
    EvalSuite,
    FixtureSpec,
    GrainInvariantAssertion,
    MetricToleranceAssertion,
    RowsetSnapshotAssertion,
)
from dbt_agent_gate.sql.ast import extract_table_references, parse_snowflake_sql
from dbt_agent_gate.sql.jinja import (
    _CTE_PREFIX,
    _rewrite_dbt_ctes,
    ephemeral_ancestors,
    needs_analysis_render,
    render_model_sql,
    select_analysis_sql,
)

from .assertions import (
    EvalCaseResult,
    EvalRunResult,
    build_execution_error_finding,
    evaluate_baseline_diff,
    evaluate_conservation,
    evaluate_grain_invariant,
    evaluate_metric_tolerance,
    evaluate_rowset_snapshot,
    relation,
)
from .fixtures import (
    Snapshot,
    TimedConnection,
    ensure_namespace,
    load_fixture_into_duckdb,
    read_snapshot,
    resolve_contained_path,
)
from .transpiler import (
    TranspilationError,
    format_duckdb_relation,
    register_snowflake_compat_macros,
    transpile_snowflake_to_duckdb,
)


def _external_relations(compiled: str) -> set[tuple[str, ...]]:
    return {
        ref.parts
        for stmt in parse_snowflake_sql(compiled).expressions
        for ref in extract_table_references(stmt)
        if not ref.is_cte
    }


def _targets(case: AssertionSpec) -> tuple[str, ...]:
    if isinstance(case, ConservationAssertion):
        return case.left_model, case.right_model
    return (case.model,)


def _check_relation_collisions(relation_owners: dict[str, dict[str, str]]) -> None:
    collisions = sorted(
        (physical, owners) for physical, owners in relation_owners.items() if len(owners) > 1
    )
    if collisions:
        physical, owners = collisions[0]
        ordered = sorted(owners.items())
        fqns = set(owners.values())
        if len(fqns) == 1:
            ids = ", ".join(uid for uid, _ in ordered)
            entries = f"{ids} ({next(iter(fqns))})"
        else:
            entries = ", ".join(f"{uid} ({fqn})" for uid, fqn in ordered)
        raise EvalConfigError(f"DuckDB relation collision: {entries} map to {physical}")


class _Failure(Exception):
    def __init__(
        self, reason: str, node: ModelNode | SourceNode | None = None, sql: str | None = None
    ) -> None:
        super().__init__(reason)
        self.node = node
        self.sql = sql


@dataclass
class _Session:
    conn: TimedConnection
    graph: DbtProjectGraph
    errors: dict[str, _Failure] = field(default_factory=dict)
    snapshots: dict[str, Snapshot | _Failure] = field(default_factory=dict)
    names: dict[str, list[str]] = field(default_factory=dict, init=False)

    def __post_init__(self) -> None:
        for uid, model in self.graph.models.items():
            self.names.setdefault(model.name, []).append(uid)

    def resolve(self, key: str) -> str:
        if key in self.graph.models:
            return key
        matches = self.names.get(key, [])
        if len(matches) != 1:
            reason = "Ambiguous" if matches else "Unknown"
            raise _Failure(f"{reason} model {key!r}. Use a manifest unique_id.")
        return matches[0]

    def target(self, key: str) -> ModelNode:
        if key in self.errors:
            raise self.errors[key]
        uid = self.resolve(key)
        if uid in self.errors:
            raise self.errors[uid]
        return self.graph.models[uid]

    def prepare(
        self,
        cases: Sequence[AssertionSpec],
        suite: EvalSuite,
        base: Path,
        suite_root: Path,
    ) -> None:
        fixtures: dict[str, FixtureSpec] = {}
        for key, spec in suite.fixtures.items():
            if key in self.graph.sources:
                fixtures[key] = spec
            else:
                try:
                    fixtures[self.resolve(key)] = spec
                except _Failure as exc:
                    # Unrelated mocks need not exist in both manifests.
                    for uid in self.names.get(key, []):
                        self.errors[uid] = exc

        pending = []
        for case in cases:
            for key in _targets(case):
                try:
                    pending.append(self.resolve(key))
                except _Failure as exc:
                    self.errors[key] = exc

        parents: dict[str, tuple[str, ...]] = {}
        nodes_by_uid: dict[str, ModelNode | SourceNode] = {}
        relation_owners: dict[str, dict[str, str]] = {}
        while pending:
            uid = pending.pop()
            if uid in parents:
                continue
            node = self.graph.models.get(uid) or self.graph.sources.get(uid)
            parents[uid] = ()
            try:
                if node is None:
                    raise ValueError(f"Missing fixture or manifest dependency: {uid}")
                name = node.alias if isinstance(node, ModelNode) else node.identifier
                # Distinct nodes can share an FQN or collide in DuckDB's default schema.
                physical = format_duckdb_relation(node.database, node.schema_name or "main", name)
                relation_owners.setdefault(physical, {})[uid] = node.fqn
                nodes_by_uid[uid] = node
                if uid in fixtures:
                    continue
                if isinstance(node, ModelNode) and not node.is_sql:
                    raise ValueError(f"Provide a fixture for {node.language} model {uid}")
                if isinstance(node, SourceNode) or not (
                    (node.compiled_code or "").strip() or node.raw_code.strip()
                ):
                    raise ValueError(f"Missing fixture for {uid}")
                parents[uid] = self.graph.parent_map.get(uid, node.depends_on_nodes)
                pending.extend(parents[uid])
            except ValueError as exc:
                self.errors[uid] = _Failure(str(exc), node)

        _check_relation_collisions(relation_owners)

        for case in cases:
            if isinstance(case, RowsetSnapshotAssertion) and case.expected_file is not None:
                try:
                    self.snapshots[case.id] = read_snapshot(
                        self.conn,
                        case.expected_file,
                        base_dir=base,
                        root_dir=suite_root,
                    )
                except (OSError, ValueError, duckdb.Error) as exc:
                    self.snapshots[case.id] = _Failure(str(exc))

        for uid, node in nodes_by_uid.items():
            if uid in self.errors:
                continue
            try:
                if uid in fixtures:
                    load_fixture_into_duckdb(
                        self.conn,
                        database=node.database,
                        schema=node.schema_name,
                        table_name=node.alias if isinstance(node, ModelNode) else node.identifier,
                        spec=fixtures[uid],
                        fixtures_base_dir=base,
                        suite_root=suite_root,
                    )
                else:
                    ensure_namespace(self.conn, node.database, node.schema_name)
            except (OSError, ValueError, duckdb.Error) as exc:
                self.errors[uid] = _Failure(str(exc), node)

        self.conn.connection.execute("SET enable_external_access = false")
        self._materialize(parents, fixtures)

    def _materialize(
        self,
        parents: dict[str, tuple[str, ...]],
        fixtures: dict[str, FixtureSpec],
    ) -> None:
        # TopologicalSorter exposes Kahn's ready queue even when a different branch cycles.
        sorter = TopologicalSorter(parents)
        try:
            sorter.prepare()
        except CycleError as exc:
            cycle = " -> ".join(exc.args[1])
        while sorter.is_active():
            for uid in sorter.get_ready():
                upstream = next((self.errors[p] for p in parents[uid] if p in self.errors), None)
                if upstream:
                    # A missing leaf has no SQL. Point to the first model requiring it.
                    if not isinstance(upstream.node, ModelNode):
                        model = self.graph.models[uid]
                        upstream = _Failure(
                            str(upstream), model, model.compiled_code or model.raw_code
                        )
                    self.errors[uid] = upstream
                elif uid not in fixtures and uid not in self.errors:
                    self._materialize_model(self.graph.models[uid], fixtures)
                sorter.done(uid)
                del parents[uid]
        for uid in parents:
            model = self.graph.models[uid]
            self.errors[uid] = _Failure(
                f"DAG cycle: {cycle}", model, model.compiled_code or model.raw_code
            )

    def _has_mocked_ephemeral_ancestor(
        self, model: ModelNode, fixtures: dict[str, FixtureSpec]
    ) -> bool:
        return any(node.unique_id in fixtures for node in ephemeral_ancestors(model, self.graph))

    def _select_model_sql(self, model: ModelNode, fixtures: dict[str, FixtureSpec]) -> str:
        if not model.raw_code.strip():
            return select_analysis_sql(model, graph=self.graph)
        rendered = render_model_sql(model.raw_code, graph=self.graph, model=model)
        full = rendered.full_refresh_sql
        compiled = model.compiled_code or ""
        if not compiled.strip() or self._has_mocked_ephemeral_ancestor(model, fixtures):
            return full
        incomplete = not full.strip() or "__dbt_stub_" in full or bool(rendered.warnings)
        if not incomplete and (
            rendered.has_is_incremental_call or needs_analysis_render(model, self.graph)
        ):
            return full
        if incomplete or model.config.materialized.lower() == "incremental":
            external = _external_relations(compiled)
            parts = normalized_relation_parts(model.database, model.schema_name, model.alias)
            if external.intersection((parts, parts[-2:], parts[-1:])):
                return full
            # Keep complete macro expansions intact. Ephemeral models can also
            # compile to bare references that need the staged DuckDB relation.
            if any(ref and ref[-1].lower().startswith(_CTE_PREFIX) for ref in external):
                return _rewrite_dbt_ctes(compiled, self.graph, model=model)
        return compiled

    def _materialize_model(self, model: ModelNode, fixtures: dict[str, FixtureSpec]) -> None:
        sql = self._select_model_sql(model, fixtures)
        try:
            query = transpile_snowflake_to_duckdb(sql)
            self.conn.execute(f"CREATE OR REPLACE TABLE {relation(model)} AS {query}")
        except (TranspilationError, duckdb.Error) as exc:
            self.errors[model.unique_id] = _Failure(str(exc), model, sql or model.raw_code)


@contextmanager
def _session(graph: DbtProjectGraph, timeout: float) -> Iterator[_Session]:
    conn = duckdb.connect(":memory:")
    try:
        conn.execute("SET memory_limit = '512MB'")
        conn.execute("SET threads = 2")
        conn.execute("SET python_enable_replacements = false")
        conn.execute("SET temp_directory = ''")
        register_snowflake_compat_macros(conn)
        yield _Session(TimedConnection(conn, timeout), graph)
    finally:
        conn.close()


def _evaluate(
    case: AssertionSpec,
    candidate: _Session,
    baseline: _Session | None,
) -> EvalCaseResult:
    model = None
    try:
        model = candidate.target(_targets(case)[0])
        conn = candidate.conn
        if isinstance(case, ConservationAssertion):
            return evaluate_conservation(conn, case, model, candidate.target(case.right_model))
        if isinstance(case, MetricToleranceAssertion):
            return evaluate_metric_tolerance(conn, case, model)
        if isinstance(case, GrainInvariantAssertion):
            return evaluate_grain_invariant(conn, case, model)
        if isinstance(case, RowsetSnapshotAssertion):
            snapshot = candidate.snapshots.get(case.id)
            if isinstance(snapshot, _Failure):
                raise snapshot
            return evaluate_rowset_snapshot(conn, case, model, snapshot)
        if baseline is None:
            raise _Failure("Missing baseline manifest")
        return evaluate_baseline_diff(
            baseline.conn,
            conn,
            case,
            baseline.target(case.model),
            model,
        )
    except (
        _Failure,
        TranspilationError,
        duckdb.Error,
        DecimalException,
        TypeError,
        ValueError,
    ) as exc:
        node: ModelNode | SourceNode | None = model
        sql = None
        if isinstance(exc, _Failure):
            node = exc.node or model
            sql = exc.sql
        elif isinstance(exc, TranspilationError):
            sql = exc.sql_snippet
        elif model:
            sql = model.compiled_code or model.raw_code
        finding = build_execution_error_finding(
            assertion_id=case.id,
            model=node,
            reason=str(exc),
            sql_snippet=sql,
        )
        return EvalCaseResult(
            assertion_id=case.id,
            assertion_type=case.type,
            description=case.description,
            rule_id=finding.rule_id,
            model_id=finding.model_id,
            passed=False,
            finding=finding,
        )


class DuckDBEvalRunner:
    def __init__(self, *, query_timeout_seconds: float | None = None) -> None:
        if query_timeout_seconds is not None and (
            isinstance(query_timeout_seconds, bool)
            or not isfinite(query_timeout_seconds)
            or query_timeout_seconds <= 0
        ):
            raise EvalConfigError("query_timeout_seconds must be a finite positive number")
        self.query_timeout_seconds = query_timeout_seconds

    def run(
        self,
        graph: DbtProjectGraph,
        suite: EvalSuite,
        *,
        suite_dir: Path,
        baseline_graph: DbtProjectGraph | None = None,
        select: Sequence[str] | None = None,
        strict_select: bool = False,
    ) -> EvalRunResult:
        start = perf_counter()
        suite_root = suite_dir.resolve()
        base = resolve_contained_path(
            suite.fixtures_dir,
            base_dir=suite_root,
            root_dir=suite_root,
            label="fixtures_dir",
        )
        selectors = set(select or ())
        if strict_select and select is not None:
            if not select:
                raise EvalConfigError("Eval selector list must not be empty")
            # Validate against the entire suite, including skipped baseline comparisons.
            targets = {key for case in suite.assertions for key in _targets(case)}
            valid = targets | {case.id for case in suite.assertions}
            for uid, model in graph.models.items():
                if uid in targets or model.name in targets:
                    valid.update((uid, model.name))
            for selector in select:
                if not selector.strip() or selector not in valid:
                    raise EvalConfigError(
                        f"Eval selector {selector!r} matched no assertions in suite"
                    )
        selected = selectors.copy()
        for uid, model in graph.models.items():
            if uid in selectors or model.name in selectors:
                selected.update((uid, model.name))
        cases = [
            case
            for case in suite.assertions
            if (baseline_graph is not None or not isinstance(case, BaselineDiffAssertion))
            and (select is None or case.id in selectors or selected.intersection(_targets(case)))
        ]
        results = []
        timeout = self.query_timeout_seconds or suite.query_timeout_seconds
        with ExitStack() as stack:
            candidate = stack.enter_context(_session(graph, timeout))
            candidate.prepare(cases, suite, base, suite_root)
            comparisons = [c for c in cases if isinstance(c, BaselineDiffAssertion)]
            baseline = None
            if baseline_graph is not None and comparisons:
                baseline = stack.enter_context(_session(baseline_graph, timeout))
                baseline.prepare(comparisons, suite, base, suite_root)
            for case in cases:
                then = perf_counter()
                result = _evaluate(case, candidate, baseline)
                results.append(
                    result.model_copy(update={"duration_ms": (perf_counter() - then) * 1000})
                )

        findings = sort_findings(r.finding for r in results if r.finding)
        return EvalRunResult(
            suite_name=suite.name,
            evals_executed=len(results),
            evals_passed=len(results) - len(findings),
            evals_failed=len(findings),
            results=tuple(results),
            findings=findings,
            metric_deltas={
                r.assertion_id: r.delta.get("metric_deltas", r.delta)
                for r in results
                if r.rule_id in ("EVAL-001", "EVAL-004", "EVAL-005")
            },
            duration_ms=(perf_counter() - start) * 1000,
        )


def eval_result_to_gate_report(
    result: EvalRunResult,
    *,
    project_name: str,
    fail_on: Severity = Severity.ERROR,
) -> GateReport:
    errors = len(result.findings)
    by_pillar = {pillar: {"error": 0, "warning": 0, "info": 0} for pillar in Pillar}
    by_pillar[Pillar.EVAL]["error"] = errors
    return GateReport(
        tool_version=__version__,
        project_name=project_name,
        findings=result.findings,
        summary=GateSummary(
            passed=not any(f.severity.meets_threshold(fail_on) for f in result.findings),
            fail_on=fail_on,
            models_scanned=len({r.model_id for r in result.results if r.model_id}),
            sources_scanned=0,
            evals_executed=result.evals_executed,
            error_count=errors,
            warning_count=0,
            info_count=0,
            suppressed_count=0,
            by_pillar=by_pillar,
            duration_ms=result.duration_ms,
        ),
    )

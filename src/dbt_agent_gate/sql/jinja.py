"""Offline dbt template rendering and static call metadata."""

from collections.abc import Iterator
from dataclasses import dataclass
from typing import ClassVar, Self

import sqlglot
from jinja2 import TemplateError, Undefined, nodes
from jinja2.exceptions import SecurityError
from jinja2.sandbox import SandboxedEnvironment
from sqlglot import TokenType, exp
from sqlglot.errors import SqlglotError
from sqlglot.optimizer.scope import traverse_scope

from dbt_agent_gate.models.artifacts import (
    DbtProjectGraph,
    ModelNode,
    format_relation_key,
    normalize_snowflake_identifier,
    normalized_relation_parts,
)

from .ast import parse_snowflake_sql


@dataclass(frozen=True)
class RefCall:
    package: str | None
    model: str
    line: int
    version: str | None = None


@dataclass(frozen=True)
class SourceCall:
    source_name: str
    table_name: str
    line: int


@dataclass(frozen=True)
class MacroCall:
    name: str
    line: int


@dataclass(frozen=True)
class RenderedSql:
    raw_code: str
    full_refresh_sql: str
    incremental_sql: str | None
    sentinel_sql: str
    has_is_incremental_call: bool
    ref_calls: tuple[RefCall, ...]
    source_calls: tuple[SourceCall, ...]
    macro_calls: tuple[MacroCall, ...]
    warnings: tuple[str, ...]
    incremental_sentinel_sql: str | None = None
    executed_macro_calls: tuple[str, ...] = ()
    parse_failed: bool = False


class _SilentMacroUndefined(Undefined):
    _warnings: ClassVar[dict[str, None]]
    _calls: ClassVar[list[str] | None] = None

    def __str__(self) -> str:
        if self._undefined_exception is SecurityError:
            raise SecurityError(self._undefined_message)
        name = str(self._undefined_name)
        safe = "".join(c if c.isascii() and c.isalnum() else "_" for c in name)
        self._warnings[f"Unknown Jinja macro or variable: {name}"] = None
        return f"__dbt_stub_{safe}__"

    def __call__(self, *args: object, **kwargs: object) -> Self:  # type: ignore[override]
        if self._undefined_exception is SecurityError:
            raise SecurityError(self._undefined_message)
        if self._calls is not None:
            self._calls.append(str(self._undefined_name))
        self._warnings[f"Unknown Jinja macro or variable: {self._undefined_name}"] = None
        return type(self)(name=self._undefined_name, exc=self._undefined_exception)

    def __getattr__(self, attr: str) -> "_SilentMacroUndefined":
        if attr.startswith("__") and attr.endswith("__"):
            raise AttributeError(attr)
        return type(self)(name=f"{self._undefined_name}.{attr}", exc=self._undefined_exception)

    def __bool__(self) -> bool:
        return False

    def __iter__(self) -> Iterator[object]:
        return iter(())


@dataclass(frozen=True)
class _RelationStub:
    database: str | None
    schema: str
    identifier: str
    sentinel_prefix: str | None = None

    @property
    def name(self) -> str:
        return self.identifier

    def include(self, database: bool = True, schema: bool = True, identifier: bool = True) -> str:
        if self.sentinel_prefix:
            return format_relation_key(
                normalized_relation_parts(
                    self.sentinel_prefix,
                    self.schema if schema else self.sentinel_prefix,
                    self.identifier if identifier else self.sentinel_prefix,
                )
            )
        return format_relation_key(
            normalized_relation_parts(
                self.database if database else None,
                self.schema if schema else None,
                self.identifier if identifier else None,
            )
        )

    def __str__(self) -> str:
        return self.include()


@dataclass(frozen=True)
class _FlagsStub:
    FULL_REFRESH: bool = False


@dataclass(frozen=True)
class _TargetStub:
    name: str = "ci"
    schema: str = "analytics"
    database: str = "analytics_db"
    type: str = "snowflake"


class _AdapterStub:
    def quote(self, x: str) -> str:
        return '"' + x.replace('"', '""') + '"'

    def get_relation(self, *args: object, **kwargs: object) -> None:
        return None


_MISSING = object()


def _bounded_range(*args: int) -> range:
    values = range(*args)
    # Slicing also handles ranges whose lengths overflow Python's len().
    if values[10_000:]:
        raise ValueError("range() exceeds offline render limit")
    return values


def _call_name(node: nodes.Expr) -> str:
    if isinstance(node, nodes.Name):
        return node.name
    if isinstance(node, nodes.Getattr):
        return f"{_call_name(node.node)}.{node.attr}"
    return ""


def _block_tag(begin: str, tokens: Iterator[tuple[int, str, str]]) -> tuple[str, str]:
    span = [begin]
    tag = ""
    for _, part, text in tokens:
        span.append(text)
        if part == "block_end":
            break
        if not tag and part != "whitespace":
            tag = text
    return tag, "".join(span)


def _strip_snapshots(env: SandboxedEnvironment, raw: str) -> str:
    if "snapshot" not in raw:
        return raw
    pieces: list[str] = []
    sql: list[str] = []
    tags: dict[int, int] = {}
    offset = 0
    tokens = iter(env.lex(raw))
    line = 1
    for start, kind, value in tokens:
        gap = "\n" * (start - line)
        pieces.append(gap)
        sql.append(gap)
        offset += len(gap)
        if kind == "block_begin":
            tag, value = _block_tag(value, tokens)
            if tag in ("snapshot", "endsnapshot"):
                tags[len(pieces)] = offset
        line = start + value.count("\n")
        pieces.append(value)
        # Jinja treats a tag inside a SQL literal as a block too. Mask template
        # syntax so quotes inside e.g. ref('...') cannot affect SQL lexing.
        sql.append(value if kind == "data" else " " + "\n" * value.count("\n"))
        offset += len(sql[-1])
    if not tags:
        return raw
    try:
        literals = [
            (t.start, t.end)
            for t in sqlglot.tokenize("".join(sql), read="snowflake")
            if "STRING" in t.token_type.name
        ]
    except SqlglotError:
        literals = []
    for index, position in tags.items():
        span_text = pieces[index]
        if any(left <= position <= right for left, right in literals):
            pieces[index] = "{% raw %}" + span_text + "{% endraw %}"
        else:
            pieces[index] = "\n" * span_text.count("\n")
    return "".join(pieces)


def _preserve_lines(env: SandboxedEnvironment, raw: str) -> str:
    """Use lexer boundaries so quoted delimiters and raw blocks stay intact."""
    pieces: list[str] = []
    lines = raw.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    blocks: list[list[tuple[int, int]]] = []
    tokens = iter(env.lex(raw))
    line = 1
    for start, kind, value in tokens:
        # A left whitespace-control marker may have swallowed newlines.
        pieces.append("\n" * (start - line))
        if kind == "block_begin":
            tag, value = _block_tag(value, tokens)
            if tag in ("if", "for"):
                # A for-loop can have its own else.
                blocks.append([(len(pieces), start)] if tag == "if" else [])
            elif tag in ("elif", "else") and blocks and blocks[-1]:
                blocks[-1].append((len(pieces), start))
            elif tag in ("endif", "endfor") and blocks:
                branches = blocks.pop()
                # For standalone control lines, pad each branch with the lines
                # skipped before and after it. Leave inline SQL expressions alone.
                if (
                    len(branches) > 1
                    and lines[start - 1].strip() == value
                    and all(lines[n - 1].strip() == pieces[i] for i, n in branches)
                ):
                    first = branches[0][1]
                    for i, n in branches[1:]:
                        pieces[i] = "\n" * (start - n) + pieces[i] + "\n" * (n - first)
        elif kind in ("comment_begin", "variable_begin"):
            span = [value]
            for _, token, text in tokens:
                span.append(text)
                if token in ("comment_end", "variable_end"):
                    break
            value = "".join(span)
            blank = kind == "comment_begin"
            if not blank and "\n" in value:
                parsed_body = env.parse(value).body
                body = parsed_body[0] if parsed_body else None
                blank = (
                    isinstance(body, nodes.Output)
                    and len(body.nodes) == 1
                    and isinstance(body.nodes[0], nodes.Call)
                    and _call_name(body.nodes[0].node) == "config"
                )
            if blank:
                value = "\n" * value.count("\n")
        line = start + value.count("\n")
        pieces.append(value)
    return "".join(pieces)


def render_model_sql(
    raw_code: str, *, graph: DbtProjectGraph | None = None, model: ModelNode | None = None
) -> RenderedSql:
    warnings: dict[str, None] = {}
    refs: list[RefCall] = []
    sources: list[SourceCall] = []
    macros: list[MacroCall] = []
    executed: list[str] = []
    incremental = False
    parse_failed = False

    class LocalUndefined(_SilentMacroUndefined):
        pass

    LocalUndefined._warnings = warnings
    env = SandboxedEnvironment(undefined=LocalUndefined, keep_trailing_newline=True)
    env.globals.pop("lipsum", None)
    env.globals.update(
        range=_bounded_range,
        config=lambda *args, **kwargs: "",
        var=lambda name, default=_MISSING: (
            f"__dbt_var_{name}__" if default is _MISSING else default
        ),
        env_var=lambda name, default=_MISSING: (
            f"__dbt_env_{name}__" if default is _MISSING else default
        ),
        target=_TargetStub(),
        adapter=_AdapterStub(),
        flags=_FlagsStub(),
        execute=False,
        log=lambda msg, info=False: "",
    )
    this = (
        _RelationStub(model.database, model.schema_name, model.alias)
        if model
        else _RelationStub("ANALYTICS_DB", "PUBLIC", "THIS_MODEL")
    )

    def render(is_incremental: bool = False, sentinel: bool = False) -> str:
        nonlocal parse_failed

        def ref(a: str, b: str | None = None, **kwargs: object) -> _RelationStub:
            name = b or a
            if sentinel:
                return _RelationStub("__DBT_REF__", "__DBT_REF__", name, "__DBT_REF__")
            if graph:
                requested = kwargs.get("v") if "v" in kwargs else kwargs.get("version")
                candidates = [
                    m
                    for m in graph.models.values()
                    if m.name == name and (b is None or m.package_name == a)
                ]
                if requested is not None:
                    candidates = [
                        m
                        for m in candidates
                        if m.version is not None and str(m.version) == str(requested)
                    ]
                else:
                    candidates = [
                        m
                        for m in candidates
                        if m.version is None
                        or (
                            m.latest_version is not None and str(m.version) == str(m.latest_version)
                        )
                    ] or candidates
                match = min(
                    candidates,
                    key=lambda m: (m.package_name != graph.project_name, m.unique_id),
                    default=None,
                )
                if match:
                    return _RelationStub(match.database, match.schema_name, match.alias)
            return _RelationStub("ANALYTICS_DB", "PUBLIC", name)

        def source(src: str, tbl: str) -> _RelationStub:
            if sentinel:
                return _RelationStub("__DBT_SOURCE__", src, tbl, "__DBT_SOURCE__")
            if graph:
                for s in graph.sources.values():
                    if (s.source_name, s.name) == (src, tbl):
                        return _RelationStub(s.database, s.schema_name, s.identifier)
            return _RelationStub("RAW_DB", src, tbl)

        try:
            return template.render(
                ref=ref,
                source=source,
                is_incremental=lambda: is_incremental,
                flags=_FlagsStub(),
                this=_RelationStub(
                    "__DBT_THIS__", "__DBT_THIS__", this.identifier, sentinel_prefix="__DBT_THIS__"
                )
                if sentinel
                else this,
            )
        except (
            TemplateError,
            ArithmeticError,
            LookupError,
            TypeError,
            ValueError,
            AttributeError,
            RecursionError,
        ) as exc:
            if not sentinel:
                parse_failed = True
            warnings[f"{type(exc).__name__}: {exc}"] = None
            return ""

    full = sentinel_sql = ""
    delta: str | None = None
    delta_sentinel: str | None = None
    try:
        template_sql = _strip_snapshots(env, raw_code)
        for call in env.parse(template_sql).find_all(nodes.Call):
            name = _call_name(call.node)
            if name:
                macros.append(MacroCall(name, call.lineno))
            if name == "is_incremental":
                incremental = True
            args = [
                arg.value
                for arg in call.args
                if isinstance(arg, nodes.Const) and isinstance(arg.value, str)
            ]
            if len(args) != len(call.args) or call.dyn_args is not None:
                continue
            if name == "ref" and len(args) in (1, 2):
                kwargs = {kw.key: kw.value for kw in call.kwargs}
                version = kwargs.get("v", kwargs.get("version"))
                refs.append(
                    RefCall(
                        args[0] if len(args) == 2 else None,
                        args[-1],
                        call.lineno,
                        str(version.value)
                        if isinstance(version, nodes.Const) and version.value is not None
                        else None,
                    )
                )
            elif name == "source" and len(args) == 2:
                sources.append(SourceCall(args[0], args[1], call.lineno))
        template = env.from_string(_preserve_lines(env, template_sql))
        LocalUndefined._calls = executed
        full = render()
        LocalUndefined._calls = None
        delta = render(True) if incremental else None
        sentinel_sql = render(sentinel=True)
        delta_sentinel = render(True, sentinel=True) if incremental else None
    except (TemplateError, RecursionError, ValueError) as exc:
        parse_failed = True
        warnings[f"{type(exc).__name__}: {exc}"] = None
    return RenderedSql(
        raw_code,
        full,
        delta,
        sentinel_sql,
        incremental,
        tuple(refs),
        tuple(sources),
        tuple(macros),
        tuple(warnings),
        delta_sentinel,
        tuple(executed),
        parse_failed=parse_failed,
    )


def ephemeral_ancestors(model: ModelNode, graph: DbtProjectGraph) -> Iterator[ModelNode]:
    """Walk the dependency chains dbt can inline into this model."""
    seen = {model.unique_id}
    pending = list(graph.parent_map.get(model.unique_id) or model.depends_on_nodes)
    while pending:
        uid = pending.pop()
        if uid in seen:
            continue
        seen.add(uid)
        parent = graph.models.get(uid)
        if parent is None or parent.config.materialized.lower() != "ephemeral":
            continue
        yield parent
        pending.extend(graph.parent_map.get(uid) or parent.depends_on_nodes)


def has_ephemeral_upstream(model: ModelNode, graph: DbtProjectGraph | None) -> bool:
    return graph is not None and next(ephemeral_ancestors(model, graph), None) is not None


_CTE_PREFIX = "__dbt__cte__"


def _has_dbt_cte_reference(sql: str) -> bool:
    if _CTE_PREFIX not in sql.lower():
        return False
    try:
        return any(
            t.token_type in (TokenType.VAR, TokenType.IDENTIFIER)
            and t.text.lower().startswith(_CTE_PREFIX)
            for t in sqlglot.tokenize(sql, read="snowflake")
        )
    except SqlglotError:
        return True


def needs_analysis_render(model: ModelNode, graph: DbtProjectGraph | None) -> bool:
    compiled = model.compiled_code or ""
    return (
        not compiled.strip()
        or has_ephemeral_upstream(model, graph)
        or _has_dbt_cte_reference(compiled)
    )


def _rewrite_dbt_ctes(
    sql: str, graph: DbtProjectGraph | None, *, model: ModelNode | None = None
) -> str:
    """Recover physical graph edges when only dbt's expanded SQL is available."""
    if not graph or not _has_dbt_cte_reference(sql):
        return sql
    relations: dict[str, str | None] = {}
    if model is not None and (graph.parent_map.get(model.unique_id) or model.depends_on_nodes):
        candidates = ephemeral_ancestors(model, graph)
    else:
        candidates = (
            node
            for node in graph.models.values()
            if node.config.materialized.lower() == "ephemeral"
        )
    for node in candidates:
        for name in (node.name, normalize_snowflake_identifier(node.alias)):
            key = _CTE_PREFIX + name.lower()
            # A name can still be ambiguous within the dependency chain.
            if relations.setdefault(key, node.fqn) != node.fqn:
                relations[key] = None
    try:
        statements = [s for s in sqlglot.parse(sql, read="snowflake") if s is not None]
        changed = False
        for query in statements:
            if with_ := query.args.get("with_"):
                keep = [cte for cte in with_.expressions if not relations.get(cte.alias.lower())]
                if len(keep) != len(with_.expressions):
                    changed = True
                    if keep:
                        with_.set("expressions", keep)
                    else:
                        query.set("with_", None)
            for scope in traverse_scope(query):
                for table in scope.tables:
                    fqn = relations.get(table.name.lower())
                    if not fqn or table.db or scope.sources.get(table.alias_or_name) is not table:
                        continue
                    replacement = exp.to_table(fqn, dialect="snowflake")
                    # Preserve qualifiers such as __dbt__cte__orders.id.
                    if not table.alias and any(
                        isinstance(col, exp.Column) and col.table.lower() == table.name.lower()
                        for col in (*scope.columns, *scope.stars)
                    ):
                        table.set("alias", exp.TableAlias(this=table.this.copy()))
                    for part in ("catalog", "db", "this"):
                        table.set(part, replacement.args.get(part))
                    changed = True
        if changed:
            return "; ".join(s.sql("snowflake") for s in statements)
    except (SqlglotError, ValueError, RecursionError):
        return sql
    return sql


def select_analysis_sql(
    model: ModelNode, rendered: RenderedSql | None = None, *, graph: DbtProjectGraph | None = None
) -> str:
    if not model.is_sql:
        return ""
    compiled = model.compiled_code or ""
    if not needs_analysis_render(model, graph):
        return compiled
    if model.raw_code.strip():
        full = (
            rendered or render_model_sql(model.raw_code, graph=graph, model=model)
        ).full_refresh_sql
        # An offline macro stub can be invalid in operator position. Prefer the
        # graph-preserving render only if it parses or there is no compiled alternative.
        if full.strip() and (not compiled.strip() or parse_snowflake_sql(full).expressions):
            return full
    return _rewrite_dbt_ctes(compiled, graph, model=model)

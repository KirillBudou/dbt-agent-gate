"""Snowflake SQL inspection. Locations always refer to one-based source lines."""

from collections import Counter
from collections.abc import Iterator
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from decimal import Decimal, DecimalException, Inexact, localcontext
from difflib import SequenceMatcher
from functools import lru_cache
from typing import Literal

import sqlglot
from sqlglot import Dialect, ErrorLevel, Token, TokenType, exp
from sqlglot.errors import SqlglotError
from sqlglot.parsers.snowflake import SnowflakeParser

from dbt_agent_gate.models.artifacts import (
    format_relation_key,
    normalize_snowflake_identifier,
    normalized_relation_parts,
)

_SNOWFLAKE = Dialect.get_or_raise("snowflake")
_SENTINELS: dict[str, Literal["ref", "source", "this"]] = {
    "__DBT_REF__": "ref",
    "__DBT_SOURCE__": "source",
    "__DBT_THIS__": "this",
}


@dataclass(frozen=True)
class ParsedSql:
    sql: str
    raw_sql: str
    expressions: tuple[exp.Expr, ...]
    parse_warnings: tuple[str, ...]
    parse_failed: bool = False

    @property
    def primary(self) -> exp.Expr | None:
        return self.expressions[0] if self.expressions else None


@dataclass(frozen=True)
class TableRef:
    fqn: str
    parts: tuple[str, ...]
    alias: str | None
    is_cte: bool
    is_sentinel: bool
    sentinel_kind: Literal["ref", "source", "this", "macro_stub"] | None
    is_system: bool
    line: int


@dataclass(frozen=True)
class StarRef:
    qualifier: str | None
    in_cte: bool
    in_subquery: bool
    is_outermost: bool
    line: int


@dataclass(frozen=True)
class JoinInfo:
    kind: str
    side: str
    has_on: bool
    has_using: bool
    is_natural: bool
    is_cross: bool
    is_comma_join: bool
    is_lateral_flatten: bool
    target_name: str
    target_is_scalar_cte: bool
    has_correlating_where: bool
    line: int
    has_tautological_on: bool = False


@dataclass(frozen=True)
class NonSargableRef:
    column: str
    function: str
    clause: Literal["where", "on"]
    expression_sql: str
    line: int


@dataclass(frozen=True)
class OrderByRef:
    expression_sql: str
    line: int


@dataclass(frozen=True)
class UnionRef:
    expression_sql: str
    line: int


@dataclass(frozen=True)
class HookMaskingTarget:
    column: str
    kind: Literal["masking_policy", "tag"]
    target_name: str
    action: Literal["set", "unset"] = "set"
    table_relation: str | None = None


class _ModelParser(SnowflakeParser):
    # SAMPLE can name a relation in FROM position as well as introduce a sampling clause.
    ID_VAR_TOKENS = SnowflakeParser.ID_VAR_TOKENS | {TokenType.TABLE_SAMPLE}


def parse_snowflake_sql(sql: str, *, raw_sql: str | None = None) -> ParsedSql:
    raw = sql if raw_sql is None else raw_sql
    try:
        statements = _ModelParser(dialect=_SNOWFLAKE).parse(_SNOWFLAKE.tokenize(sql), sql=sql)
    except (SqlglotError, ValueError, RecursionError) as exc:
        return ParsedSql(sql, raw, (), (str(exc),), parse_failed=bool(sql.strip()))
    expressions = tuple(e for e in statements if e is not None)
    for expression in expressions:
        expression.meta["parsed_sql"] = sql
        expression.meta["raw_sql"] = raw
    return ParsedSql(sql, raw, expressions, ())


@lru_cache(maxsize=32)
def _tokens(sql: str) -> tuple[Token, ...]:
    try:
        return tuple(_SNOWFLAKE.tokenize(sql))
    except SqlglotError:
        return ()


def _key(token: Token) -> str:
    if token.token_type == TokenType.IDENTIFIER:
        return token.text
    if "STRING" in token.token_type.name:
        return "'" + token.text + "'"
    return token.text.upper()


@lru_cache(maxsize=16)
def _aligned_offsets(parsed_sql: str, raw_sql: str) -> dict[int, int]:
    """Align surviving token runs across Jinja expansion and compiled SQL."""
    parsed, raw = _tokens(parsed_sql), _tokens(raw_sql)
    same_lines = parsed_sql.count("\n") == raw_sql.count("\n")

    def key(token: Token) -> tuple[int, str]:
        return (token.line if same_lines else 0, _key(token))

    matcher = SequenceMatcher(None, tuple(map(key, parsed)), tuple(map(key, raw)), autojunk=False)
    return {
        parsed[a + i].start: raw[b + i].start
        for a, b, length in matcher.get_matching_blocks()
        for i in range(length)
    }


def find_expression_line(expr: exp.Expr, raw_sql: str, parsed_sql: str | None = None) -> int:
    """Prefer the nearest matching token span to the AST's original offset."""
    anchor = expr.expression if isinstance(expr, exp.Union) else expr
    starts = sorted({n.meta["start"] for n in anchor.walk() if "start" in n.meta})
    first = starts[0] if starts else 0
    meta = expr.root().meta
    parsed_sql = parsed_sql or meta.get("parsed_sql")
    raw_sql = raw_sql or meta.get("raw_sql", "")
    tokens = _tokens(raw_sql or parsed_sql or "")
    if not tokens:
        return next((n.meta["line"] for n in anchor.walk() if "line" in n.meta), 1)

    offset: int | None = first if starts else None
    if parsed_sql and parsed_sql != raw_sql:
        aligned = _aligned_offsets(parsed_sql, raw_sql)
        offset = next((aligned[s] for s in starts if s in aligned), None)
        # An expanded relation often has no surviving tokens. Use FROM/JOIN
        # nearby, but don't attribute generated functions to unrelated calls.
        if offset is None and starts and aligned and isinstance(expr, (exp.Join, exp.Table)):
            previous = max((p for p in aligned if p <= first), default=None)
            offset = aligned[previous if previous is not None else min(aligned)]

    needle: tuple[str, ...]
    if isinstance(expr, exp.Union):
        needle = ("UNION",)
    elif isinstance(expr, exp.Join):
        if isinstance(expr.this, exp.Lateral):
            needle = ("LATERAL",)
        elif expr.method or expr.side or expr.kind or expr.args.get("on") or expr.args.get("using"):
            prefix = tuple(w.upper() for w in (expr.method, expr.side, expr.kind) if w)
            needle = (*prefix, "JOIN")
        else:
            needle = (",",)
    elif isinstance(expr, exp.Table):
        needle = tuple(_key(t) for t in _tokens(".".join(p.sql("snowflake") for p in expr.parts)))
    else:
        needle = tuple(_key(t) for t in _tokens(expr.sql("snowflake", comments=False)))
    keys = tuple(map(_key, tokens))
    if needle:
        matches = [i for i, key in enumerate(keys) if key == needle[0]]
        if isinstance(expr, exp.Union):
            boundary = first if offset is None else offset
            matches = [i for i in matches if tokens[i].start < boundary] or matches
        exact = [i for i in matches if keys[i : i + len(needle)] == needle]
        if not exact and isinstance(expr, exp.Join) and needle[-1] == "JOIN":
            exact = [i for i, key in enumerate(keys) if key == "JOIN"]
        if exact or (matches and offset is not None):
            target = first if offset is None else offset
            candidates = exact or matches
            if isinstance(expr, exp.Join):
                # An aligned alias or ON predicate can be closer to the next join.
                candidates = [i for i in candidates if tokens[i].start <= target] or candidates
            pos = min(candidates, key=lambda i: abs(tokens[i].start - target))
            return tokens[pos].line
    if offset is not None:
        return min(tokens, key=lambda t: abs(t.start - offset)).line
    return 1


def extract_sql_snippet(raw_sql: str, line: int, context_lines: int = 1) -> str:
    return "\n".join(raw_sql.splitlines()[max(0, line - 1 - context_lines) : line + context_lines])


def _name(identifier: exp.Expr) -> str:
    return normalize_snowflake_identifier(identifier.sql("snowflake", comments=False))


def _alias(node: exp.Expr) -> str:
    alias = node.args.get("alias")
    return _name(alias.this) if alias else ""


def extract_cte_names(expr: exp.Expr) -> frozenset[str]:
    return frozenset(_alias(cte) for cte in expr.find_all(exp.CTE))


def _cte(table: exp.Expr) -> exp.CTE | None:
    if isinstance(table, exp.Table) and not table.db and not table.catalog:
        parent = table.parent
        enclosing: exp.CTE | None = None
        while parent:
            if isinstance(parent, exp.CTE):
                enclosing = parent
            for cte in parent.ctes if isinstance(parent, exp.Query) else ():
                # Only earlier siblings are visible inside a CTE definition,
                # except for self-references in a recursive union.
                if cte is enclosing and not isinstance(cte.this, exp.Union):
                    break
                if _alias(cte) == _name(table.this):
                    return cte
                if cte is enclosing:
                    break
            parent = parent.parent
    return None


def extract_table_references(expr: exp.Expr, *, raw_sql: str = "") -> tuple[TableRef, ...]:
    tables = []
    for table in expr.find_all(exp.Table):
        if not isinstance(table.this, exp.Identifier):
            continue
        parts = normalized_relation_parts(
            *(p.sql("snowflake", comments=False) for p in table.parts)
        )
        sentinel: Literal["ref", "source", "this", "macro_stub"] | None = _SENTINELS.get(parts[0])
        if sentinel is None and any(
            part.startswith("__DBT_STUB_") and part.endswith("__") for part in parts
        ):
            sentinel = "macro_stub"
        tables.append(
            TableRef(
                format_relation_key(parts),
                parts,
                _alias(table) or None,
                _cte(table) is not None,
                sentinel is not None,
                sentinel,
                bool({"INFORMATION_SCHEMA", "ACCOUNT_USAGE"}.intersection(parts[:-1])),
                find_expression_line(table, raw_sql),
            )
        )
    return tuple(tables)


def _unwrap_outer(expr: exp.Expr) -> Iterator[exp.Expr]:
    yield expr
    while isinstance(expr, exp.Subquery) and not expr.alias and isinstance(expr.this, exp.Query):
        expr = expr.this
        yield expr


def _has_nested_subquery(select: exp.Select) -> bool:
    parent: exp.Expr | None = select.find_ancestor(exp.Subquery)
    while isinstance(parent, (exp.Subquery, exp.SetOperation)):
        if isinstance(parent, exp.Subquery) and parent.alias:
            return True
        parent = parent.parent
    return parent is not None


def _is_exists_select(select: exp.Select) -> bool:
    parent = select.parent
    while isinstance(parent, (exp.SetOperation, exp.Subquery)):
        if isinstance(parent, exp.Subquery) and isinstance(parent.parent, (exp.From, exp.Join)):
            return False
        parent = parent.parent
    return isinstance(parent, exp.Exists)


def find_star_projections(
    expr: exp.Expr, *, include_ctes: bool = False, raw_sql: str = ""
) -> tuple[StarRef, ...]:
    stars = []
    for select in expr.find_all(exp.Select):
        if _is_exists_select(select):
            continue
        cte = select.find_ancestor(exp.CTE) is not None
        subquery = _has_nested_subquery(select)
        outer = not (cte or subquery or select.find_ancestor(exp.Select))
        if not include_ctes and not outer:
            continue
        for projection in select.expressions:
            col = projection if isinstance(projection, exp.Column) else None
            star = col.this if col else projection
            if isinstance(star, exp.Star):
                qualifier = _name(col.args["table"]) if col and col.table else None
                stars.append(
                    StarRef(qualifier, cte, subquery, outer, find_expression_line(star, raw_sql))
                )
    return tuple(stars)


def _scalar(source: exp.CTE | exp.Subquery) -> bool:
    select = source.this
    if not isinstance(select, exp.Select) or select.args.get("group"):
        return False
    limit = select.args.get("limit")
    if isinstance(limit, exp.Limit) and limit.expression and limit.expression.name == "1":
        return True
    if isinstance(limit, exp.Fetch):
        count = limit.args.get("count")
        options = limit.args.get("limit_options")
        is_percent = bool(options and options.args.get("percent"))
        with_ties = bool(options and options.args.get("with_ties"))
        if count and count.name == "1" and not is_percent and not with_ties:
            return True
    has_agg = False
    for projection in select.expressions:
        if isinstance(projection.unalias(), exp.Literal):
            continue
        if projection.find(exp.Window) or not projection.find(exp.AggFunc):
            return False
        if any(not col.find_ancestor(exp.AggFunc) for col in projection.find_all(exp.Column)):
            return False
        has_agg = True
    return has_agg or not (select.args.get("from_") or select.args.get("joins"))


_COMPARISONS = (exp.EQ, exp.GTE, exp.GT, exp.LTE, exp.LT)


def _conjuncts(condition: exp.Expr) -> list[exp.Expr]:
    result: list[exp.Expr] = []
    pending = [condition]
    while pending:
        item = pending.pop().unnest()
        if isinstance(item, exp.And):
            pending.extend((item.expression, item.this))
        else:
            result.append(item)
    return result


def _correlates(join: exp.Join) -> bool:
    select = join.parent
    if not isinstance(select, exp.Select) or not (where := select.args.get("where")):
        return False
    target = join.this.alias_or_name.upper()
    others = {
        node.this.alias_or_name.upper() for node in [select.args["from_"], *select.args["joins"]]
    } - {target}
    for test in _conjuncts(where.this):
        if not isinstance(test, (*_COMPARISONS, exp.NEQ)):
            continue
        left, right = (
            {
                c.table.upper()
                for c in side.find_all(exp.Column)
                if c.find_ancestor(exp.Select) is select
            }
            for side in (test.this, test.expression)
        )
        if (target in left and others & right) or (target in right and others & left):
            return True
    return False


def _is_flatten_source(node: exp.Expr | None) -> bool:
    if isinstance(node, exp.Lateral):
        return _is_flatten_source(node.this)
    if isinstance(node, (exp.TableFromRows, exp.Table)):
        inner = node.this
        return isinstance(inner, exp.Explode) or (
            isinstance(inner, exp.Anonymous) and inner.name.upper() == "FLATTEN"
        )
    return isinstance(node, exp.Explode) or (
        isinstance(node, exp.Anonymous) and node.name.upper() == "FLATTEN"
    )


def find_joins(expr: exp.Expr, *, raw_sql: str = "") -> tuple[JoinInfo, ...]:
    joins = []
    for join in expr.find_all(exp.Join):
        cte = _cte(join.this)
        scalar_source = cte or (join.this if isinstance(join.this, exp.Subquery) else None)
        lateral_flatten = _is_flatten_source(join.this)
        on_expr = join.args.get("on")
        match_expr = join.args.get("match_condition")
        on = bool(on_expr) or match_expr is not None
        predicates = [p for p in (on_expr, match_expr) if p is not None]
        using = bool(join.args.get("using"))
        comma = not (join.kind or join.side or join.method or lateral_flatten or on or using)
        joins.append(
            JoinInfo(
                join.kind,
                join.side,
                on,
                using,
                join.method == "NATURAL",
                join.kind == "CROSS",
                comma,
                lateral_flatten,
                join.this.name.upper() or join.this.alias.upper(),
                scalar_source is not None and _scalar(scalar_source),
                comma and _correlates(join),
                find_expression_line(join, raw_sql),
                has_tautological_on=bool(predicates) and all(_is_tautology(p) for p in predicates),
            )
        )
    return tuple(joins)


def extract_predicates(expr: exp.Expr) -> tuple[exp.Expr, ...]:
    predicates: list[exp.Expr] = []
    for clause in expr.find_all(exp.Where, exp.Qualify):
        predicates.extend(_conjuncts(clause.this))
    return tuple(predicates)


def _reachable_queries(root: exp.Expr) -> list[exp.Query]:
    """Follow live CTEs and subqueries that can restrict the main input."""
    visited_ctes: set[exp.CTE] = set()
    reachable: list[exp.Query] = []

    def walk_query(node: exp.Expr) -> None:
        if isinstance(node, exp.Query):
            reachable.append(node)
        for child in node.iter_expressions():
            if isinstance(child, exp.With):
                continue
            if isinstance(child, exp.Join) and child.side in ("LEFT", "RIGHT", "FULL"):
                continue
            if isinstance(child, exp.Table):
                target_cte = _cte(child)
                if target_cte is not None and target_cte not in visited_ctes:
                    visited_ctes.add(target_cte)
                    walk_query(target_cte.this)
            walk_query(child)

    walk_query(root)
    return reachable


def _scope_signature(query: exp.Query) -> tuple[str, ...]:
    from_ = query.args.get("from_")
    if from_ and from_.this:
        return (from_.this.sql("snowflake", normalize=True, comments=False),)
    return ()


def _constant_number(expr: exp.Expr) -> Decimal | None:
    expr = expr.unnest()
    if isinstance(expr, exp.Literal) and expr.is_number:
        # Snowflake treats scientific-notation literals as binary FLOAT, not exact NUMBER.
        if "e" in expr.this.lower():
            return None
        return Decimal(expr.this)
    if isinstance(expr, exp.Neg):
        value = _constant_number(expr.this)
        return -value if value is not None else None
    if isinstance(expr, (exp.Add, exp.Sub, exp.Mul)):
        left = _constant_number(expr.this)
        right = _constant_number(expr.expression)
        if left is not None and right is not None:
            if isinstance(expr, exp.Add):
                return left + right
            if isinstance(expr, exp.Sub):
                return left - right
            return left * right
    return None


def _constant_predicate(expr: exp.Expr) -> bool | None:
    """Return None for unknown truth values, including inexact arithmetic."""
    if isinstance(expr, exp.Boolean):
        return bool(expr.this)
    if isinstance(expr, exp.Is):
        if isinstance(expr.this.unnest(), exp.Null) and isinstance(
            expr.expression.unnest(), exp.Null
        ):
            return True
        return None
    if not isinstance(expr, (*_COMPARISONS, exp.NEQ, exp.Between)):
        return None
    if isinstance(expr, (exp.EQ, exp.NEQ, exp.GTE, exp.LTE)):
        literal = expr.this.unnest()
        if isinstance(literal, (exp.Literal, exp.Boolean)) and literal == expr.expression.unnest():
            return not isinstance(expr, exp.NEQ)
    try:
        with localcontext(prec=38) as ctx:
            ctx.traps[Inexact] = True
            left = _constant_number(expr.this)
            if left is None:
                return None
            if isinstance(expr, exp.Between):
                low = _constant_number(expr.args["low"])
                high = _constant_number(expr.args["high"])
                return low <= left <= high if low is not None and high is not None else None
            right = _constant_number(expr.expression)
            if right is None:
                return None
            return {
                exp.EQ: left == right,
                exp.NEQ: left != right,
                exp.GT: left > right,
                exp.GTE: left >= right,
                exp.LT: left < right,
                exp.LTE: left <= right,
            }[type(expr)]
    except (DecimalException, RecursionError):
        return None


def _is_contradiction(expr: exp.Expr) -> bool:
    expr = expr.unnest()
    if isinstance(expr, exp.Not):
        return _is_tautology(expr.this)
    if isinstance(expr, exp.And):
        return any(_is_contradiction(term) for term in _conjuncts(expr))
    if isinstance(expr, exp.Or):
        return all(_is_contradiction(term) for term in expr.flatten())
    return _constant_predicate(expr) is False


def _is_tautology(expr: exp.Expr) -> bool:
    expr = expr.unnest()
    if isinstance(expr, exp.Not):
        return _is_contradiction(expr.this)
    if isinstance(expr, exp.And):
        return all(_is_tautology(term) for term in _conjuncts(expr))
    if isinstance(expr, exp.Or):
        return any(_is_tautology(term) for term in expr.flatten())
    return _constant_predicate(expr) is True


def _restrictions(query: exp.Query) -> Iterator[exp.Expr]:
    for name in ("where", "qualify", "having"):
        if clause := query.args.get(name):
            yield from _conjuncts(clause.this)
    for join in query.args.get("joins") or ():
        if join.side or join.kind not in ("", "INNER", "SEMI"):
            continue
        if on := join.args.get("on"):
            yield from _conjuncts(on)
        elif join.args.get("using") or join.method == "NATURAL":
            yield join
    if limit := query.args.get("limit"):
        yield limit


def has_incremental_filter(full_refresh: ParsedSql, incremental: ParsedSql) -> bool:
    def filters(parsed: ParsedSql) -> Counter[tuple[tuple[str, ...], str]]:
        counts: Counter[tuple[tuple[str, ...], str]] = Counter()
        for stmt in parsed.expressions:
            for query in _reachable_queries(stmt):
                sig = _scope_signature(query)
                for pred in _restrictions(query):
                    if not _is_tautology(pred):
                        counts[(sig, pred.sql("snowflake", normalize=True, comments=False))] += 1
        return counts

    return bool(filters(incremental) - filters(full_refresh))


def _function_name(func: exp.Func, sensitive: AbstractSet[str]) -> str:
    if isinstance(func, (exp.TimestampTrunc, exp.DateTrunc)):
        return "DATE_TRUNC"
    if isinstance(func, exp.TsOrDsToDate):
        sql = func.root().meta.get("parsed_sql", "")
        start = func.meta.get("start")
        if start is not None and sql[start : start + 4].upper() == "DATE":
            return "DATE"
        return "TO_DATE"
    if isinstance(func, exp.Substring):
        return "SUBSTR" if "SUBSTR" in sensitive else "SUBSTRING"
    return func.name.upper() if isinstance(func, exp.Anonymous) else func.sql_name().upper()


def find_non_sargable_predicates(
    expr: exp.Expr,
    sensitive_functions: AbstractSet[str],
    *,
    flag_join_functions: bool = False,
    raw_sql: str = "",
) -> tuple[NonSargableRef, ...]:
    sensitive = {fn.upper() for fn in sensitive_functions}
    results = []
    for test in expr.find_all(*_COMPARISONS, exp.Between, exp.In):
        parent = test.find_ancestor(exp.Where, exp.Join, exp.Select)
        clause: Literal["where", "on"]
        if isinstance(parent, exp.Where):
            clause = "where"
        elif flag_join_functions and isinstance(parent, exp.Join) and parent.args.get("on"):
            clause = "on"
        else:
            continue
        enclosing = test.find_ancestor(exp.Select)
        sides = [
            side
            for side in test.iter_expressions()
            if any(c.find_ancestor(exp.Select) is enclosing for c in side.find_all(exp.Column))
        ]
        if clause == "where" and len(sides) != 1:
            continue
        for side in sides:
            if side.find(exp.Select):
                continue
            for func in side.find_all(exp.Func):
                name = _function_name(func, sensitive)
                if name not in sensitive:
                    continue
                for column in func.find_all(exp.Column):
                    results.append(
                        NonSargableRef(
                            _name(column.this),
                            name,
                            clause,
                            test.sql("snowflake", comments=False),
                            find_expression_line(func, raw_sql),
                        )
                    )
    return tuple(results)


def find_redundant_top_level_order_by(
    expr: exp.Expr, *, raw_sql: str = ""
) -> tuple[OrderByRef, ...]:
    for outer in _unwrap_outer(expr):
        # This limit bounds every sort further inside the grouping wrappers.
        if outer.args.get("limit"):
            break
        if order := outer.args.get("order"):
            return (OrderByRef(order.sql("snowflake"), find_expression_line(order, raw_sql)),)
    return ()


def find_distinct_unions(expr: exp.Expr, *, raw_sql: str = "") -> tuple[UnionRef, ...]:
    return tuple(
        UnionRef(u.sql("snowflake"), find_expression_line(u, raw_sql))
        for u in expr.find_all(exp.Union)
        if u.args.get("distinct", True)
    )


class _HookParser(SnowflakeParser):
    # unsupported_level is a generator option. SQLGlot's parser logs its
    # Command fallback independently, even with error_level=IGNORE.
    def _warn_unsupported(self) -> None:
        pass


def _is_valid_identifier(token: Token, word: str) -> bool:
    if token.token_type == TokenType.IDENTIFIER:
        return bool(word)
    if token.token_type == TokenType.NUMBER or "STRING" in token.token_type.name:
        return False
    return bool(word) and (word[0].isalpha() or word[0] == "_")


def _hook_identifier(
    statement: tuple[Token, ...], words: list[str], idx: int
) -> tuple[str, int] | None:
    if idx >= len(words) or not _is_valid_identifier(statement[idx], words[idx]):
        return None
    parts = [words[idx]]
    idx += 1
    while (
        idx + 1 < len(words)
        and words[idx] == "."
        and _is_valid_identifier(statement[idx + 1], words[idx + 1])
    ):
        parts.append(words[idx + 1])
        idx += 2
    return format_relation_key(tuple(parts)), idx


def extract_hook_masking_targets(hook_sql: str) -> tuple[HookMaskingTarget, ...]:
    tokens = _tokens(hook_sql)
    parser = _HookParser(dialect=_SNOWFLAKE, error_level=ErrorLevel.IGNORE)
    targets: list[HookMaskingTarget] = []
    start = 0
    for end in [
        *(i for i, t in enumerate(tokens) if t.token_type == TokenType.SEMICOLON),
        len(tokens),
    ]:
        statement = tokens[start:end]
        start = end + 1
        words = [_key(t) for t in statement]
        if words[:2] not in (["ALTER", "TABLE"], ["ALTER", "VIEW"]):
            continue
        try:
            parsed = parser.parse(list(statement), hook_sql)[0]
        except (SqlglotError, ValueError):
            continue
        if not isinstance(parsed, (exp.Alter, exp.Command)):
            continue
        table = _hook_identifier(statement, words, 4 if words[2:4] == ["IF", "EXISTS"] else 2)
        table_relation = table[0] if table else None
        # MODIFY lists may contain either COLUMN-prefixed or bare names.
        modifying = False
        for i in range(3, len(words) - 1):
            if words[i] in ("MODIFY", "ALTER"):
                modifying = True
            if not modifying or words[i] not in ("SET", "UNSET"):
                continue
            action: Literal["set", "unset"] = "set" if words[i] == "SET" else "unset"
            if words[i - 2] not in (
                "MODIFY",
                "ALTER",
                "COLUMN",
                "(",
                ",",
            ) or not _is_valid_identifier(statement[i - 1], words[i - 1]):
                continue
            kind: Literal["masking_policy", "tag"]
            if words[i + 1 : i + 3] == ["MASKING", "POLICY"]:
                kind = "masking_policy"
                j = i + 3
            elif i + 1 < len(words) and words[i + 1] == "TAG":
                kind = "tag"
                j = i + 2
            else:
                continue
            if action == "unset" and kind == "masking_policy":
                targets.append(
                    HookMaskingTarget(
                        words[i - 1], kind, "", action="unset", table_relation=table_relation
                    )
                )
                continue
            unset_list = action == "unset" and words[j : j + 1] == ["("]
            if unset_list:
                j += 1
            while identifier := _hook_identifier(statement, words, j):
                target_name, j = identifier
                if kind == "tag" and action == "set":
                    # A comma may start the next column in MODIFY, not another assignment.
                    if j + 1 >= len(words) or words[j] != "=" or words[j + 1] in (",", ")"):
                        break
                    j += 2
                targets.append(
                    HookMaskingTarget(
                        words[i - 1],
                        kind,
                        target_name,
                        action=action,
                        table_relation=table_relation,
                    )
                )
                if kind != "tag":
                    break
                if j >= len(words) or words[j] != ",":
                    break
                if action == "unset" and not unset_list:
                    next_ident = _hook_identifier(statement, words, j + 1)
                    if words[j + 1 : j + 2] == ["COLUMN"] or (
                        next_ident is not None
                        and words[next_ident[1] : next_ident[1] + 1] in (["SET"], ["UNSET"])
                    ):
                        break
                j += 1
    return tuple(targets)


def extract_expression_columns(sql_expr: str) -> tuple[str, ...]:
    try:
        expr = sqlglot.parse_one(sql_expr, read="snowflake")
    except SqlglotError:
        return ()
    return tuple(dict.fromkeys(_name(c.this) for c in expr.find_all(exp.Column)))

"""Inline SQL comment directives with one-based source locations."""

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class SuppressionDirective:
    rule_ids: tuple[str, ...]
    line: int
    target_line: int | None
    file_level: bool
    reason: str | None
    is_wildcard: bool


@dataclass(frozen=True)
class SuppressionMatch:
    rule_id: str
    line: int
    directive: SuppressionDirective

    @property
    def reason(self) -> str | None:
        return self.directive.reason


@dataclass(frozen=True)
class SuppressionMap:
    directives: tuple[SuppressionDirective, ...]
    warnings: tuple[str, ...]
    allow_wildcard_ignore: bool

    def matches(self, rule_id: str, line: int) -> tuple[SuppressionMatch, ...]:
        normalized = rule_id.upper()
        return tuple(
            SuppressionMatch(normalized, line, item)
            for item in self.directives
            if (not item.is_wildcard or self.allow_wildcard_ignore)
            and (item.file_level or item.target_line == line)
            and (item.is_wildcard or normalized in item.rule_ids)
        )

    def match(self, rule_id: str, line: int) -> SuppressionMatch | None:
        all_matches = self.matches(rule_id, line)
        return all_matches[0] if all_matches else None


def _scan(line: str, state: str) -> tuple[bool, str, str]:
    """Return SQL presence, trailing line comment and any open delimiter."""
    sql = state in ("'", '"', "$$")
    i = 0
    while i < len(line):
        char = line[i]
        pair = line[i : i + 2]
        if state:
            if line.startswith(state, i):
                i += len(state)
                if len(state) == 1 and pair == state * 2:
                    i += 1
                else:
                    state = ""
                continue
            if state == "'" and char == "\\":
                i += 1
        elif pair == "--":
            return sql, line[i + 2 :].strip(), ""
        elif pair == "/*":
            state = "*/"
            i += 1
        elif pair == "{#":
            state = "#}"
            i += 1
        elif not char.isspace():
            sql = True
            if char in ("'", '"'):
                state = char
            elif pair == "$$":
                state = pair
                i += 1
        i += 1
    return sql, "", state


_PREFIX = "dbt-agent-gate:"
_DIRECTIVE = re.compile(
    r"""ignore(-file)?\s*\[\s*((?:[\w-]+|\*)(?:\s*,\s*(?:[\w-]+|\*))*)\s*\]"""
    r"""(?:\s+reason\s*=\s*(?:"([^"]*)"|'([^']*)'))?""",
    re.I,
)


def parse_suppressions(sql: str, *, allow_wildcard_ignore: bool = False) -> SuppressionMap:
    directives: list[SuppressionDirective] = []
    warnings: list[str] = []
    state = ""
    lines = []
    for number, line in enumerate(sql.splitlines(), 1):
        has_sql, comment, state = _scan(line, state)
        if has_sql or comment.lower().startswith(_PREFIX):
            lines.append((number, has_sql, comment))

    # Scan backwards so stacked directives share the same next SQL line.
    target = None
    for number, has_sql, comment in reversed(lines):
        if has_sql:
            target = number
        if not comment.lower().startswith(_PREFIX):
            continue
        parsed = _DIRECTIVE.fullmatch(comment[len(_PREFIX) :].strip())
        if not parsed:
            warnings.append(f"Line {number}: malformed suppression directive")
            continue
        file_level = bool(parsed[1])
        ids = tuple(part.strip().upper() for part in parsed[2].split(","))
        wildcard = bool({"*", "ALL"}.intersection(ids))
        if wildcard and not allow_wildcard_ignore:
            warnings.append(
                f"Line {number}: wildcard suppression rejected (allow_wildcard_ignore is false)"
            )
        directives.append(
            SuppressionDirective(
                ids,
                number,
                None if file_level else target,
                file_level,
                parsed[3] if parsed[3] is not None else parsed[4],
                wildcard,
            )
        )
    return SuppressionMap(
        tuple(reversed(directives)), tuple(reversed(warnings)), allow_wildcard_ignore
    )

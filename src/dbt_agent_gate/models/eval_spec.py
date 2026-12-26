"""Offline golden-query suite schema and YAML loader."""

import math
from decimal import Decimal, InvalidOperation, localcontext
from pathlib import Path
from typing import Annotated, Any, Literal, Self

import yaml
from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    ValidationError,
    ValidationInfo,
    field_validator,
    model_validator,
)


class EvalConfigError(Exception):
    """The suite could not be read or validated."""


class _DecimalSafeLoader(yaml.SafeLoader):
    def construct_decimal(self, node: yaml.ScalarNode) -> Decimal | float:
        value = self.construct_scalar(node).replace("_", "")
        try:
            if ":" not in value:
                return Decimal(value)
            with localcontext() as ctx:
                # Each base-60 component adds at most two integer digits.
                parts = value.lstrip("+-").split(":")
                ctx.prec = max(ctx.prec, len(value) + len(parts))
                total = Decimal(0)
                for part in parts:
                    total = total * 60 + Decimal(part)
                return -total if value.startswith("-") else total
        except InvalidOperation:
            return super().construct_yaml_float(node)


_FLOAT_TAG = "tag:yaml.org,2002:float"
_DecimalSafeLoader.add_constructor(_FLOAT_TAG, _DecimalSafeLoader.construct_decimal)


class _Spec(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)


_FilePath = Annotated[str, Field(pattern=r"\S")]


def _inline_value(value: Any, info: ValidationInfo) -> Any:
    # Untyped row cells cannot recover a Decimal from its JSON string representation.
    # Keep the original YAML float behavior for fixture and snapshot data.
    if not info.context or not info.context.get("from_yaml"):
        return value
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, list):
        return [_inline_value(item, info) for item in value]
    if isinstance(value, dict):
        return {key: _inline_value(item, info) for key, item in value.items()}
    return value


_InlineRow = dict[str, Annotated[Any, BeforeValidator(_inline_value)]]


class _Fixture(_Spec):
    types: dict[str, str] = Field(default_factory=dict)


class CsvFixtureSpec(_Fixture):
    format: Literal["csv"]
    path: _FilePath
    delimiter: str = ","
    header: bool = True


class ParquetFixtureSpec(_Fixture):
    format: Literal["parquet"]
    path: _FilePath


class JsonFixtureSpec(_Fixture):
    format: Literal["json", "jsonl"]
    path: _FilePath


def _fixed_point_columns(types: Any) -> set[str]:
    if not isinstance(types, dict):
        return set()
    return {
        str(col).lower()
        for col, decl in types.items()
        if isinstance(decl, str)
        and decl.strip().upper().startswith(("DECIMAL", "NUMERIC", "NUMBER"))
    }


def _inline_fixture_value(value: Any, *, preserve_decimal: bool) -> Any:
    if isinstance(value, Decimal):
        if preserve_decimal and value.is_finite():
            as_float = float(value)
            if not math.isfinite(as_float) or Decimal(str(as_float)) != value:
                return str(value)
            return as_float
        return float(value)
    if isinstance(value, list):
        return [_inline_fixture_value(item, preserve_decimal=False) for item in value]
    if isinstance(value, dict):
        return {
            key: _inline_fixture_value(item, preserve_decimal=False) for key, item in value.items()
        }
    return value


class InlineFixtureSpec(_Fixture):
    format: Literal["inline"]
    rows: tuple[dict[str, Any], ...] = ()

    @model_validator(mode="before")
    @classmethod
    def coerce_yaml_inline_rows(cls, data: Any, info: ValidationInfo) -> Any:
        if not isinstance(data, dict) or not info.context or not info.context.get("from_yaml"):
            return data
        rows = data.get("rows")
        if not isinstance(rows, (list, tuple)):
            return data
        fixed_cols = _fixed_point_columns(data.get("types"))
        coerced = [
            {
                k: _inline_fixture_value(v, preserve_decimal=str(k).lower() in fixed_cols)
                for k, v in row.items()
            }
            if isinstance(row, dict)
            else row
            for row in rows
        ]
        return {**data, "rows": coerced}


FixtureSpec = Annotated[
    CsvFixtureSpec | ParquetFixtureSpec | JsonFixtureSpec | InlineFixtureSpec,
    Field(discriminator="format"),
]


class _Assertion(_Spec):
    id: str
    description: str = ""

    @field_validator(
        "expected",
        "abs_tol",
        "rel_tol",
        "expected_row_count",
        "min_rows",
        "max_rows",
        "float_decimals",
        "max_diff_rows",
        mode="before",
        check_fields=False,
    )
    @classmethod
    def reject_boolean_numbers(cls, value: object) -> object:
        if isinstance(value, bool):
            raise ValueError("Boolean values cannot be used as numbers")
        return value


class _Tolerance(_Assertion):
    abs_tol: Decimal = Field(default=Decimal(0), ge=0)
    rel_tol: Decimal = Field(default=Decimal(0), ge=0)


class MetricToleranceAssertion(_Tolerance):
    type: Literal["metric_tolerance"]
    model: str
    query: str
    expected: Decimal


class GrainInvariantAssertion(_Assertion):
    type: Literal["grain_invariant"]
    model: str
    grain_columns: tuple[str, ...] = Field(min_length=1)
    expected_row_count: int | None = Field(default=None, ge=0)
    min_rows: int | None = Field(default=None, ge=0)
    max_rows: int | None = Field(default=None, ge=0)
    allow_null_grain: bool = False

    @model_validator(mode="after")
    def check_bounds(self) -> Self:
        if (
            self.min_rows is not None
            and self.max_rows is not None
            and self.min_rows > self.max_rows
        ):
            raise ValueError("min_rows must be <= max_rows")
        if self.expected_row_count is not None:
            if self.min_rows is not None and self.expected_row_count < self.min_rows:
                raise ValueError("expected_row_count must be >= min_rows")
            if self.max_rows is not None and self.expected_row_count > self.max_rows:
                raise ValueError("expected_row_count must be <= max_rows")
        return self


class RowsetSnapshotAssertion(_Assertion):
    type: Literal["rowset_snapshot"]
    model: str
    expected_file: _FilePath | None = None
    expected_rows: tuple[_InlineRow, ...] | None = None
    order_sensitive: bool = False
    float_decimals: int | None = Field(default=2, ge=0)
    ignore_columns: tuple[str, ...] = ()
    max_diff_rows: int = Field(default=20, ge=0)

    @model_validator(mode="after")
    def check_snapshot(self) -> Self:
        if (self.expected_file is None) == (self.expected_rows is None):
            raise ValueError("Specify exactly one of expected_file or expected_rows")
        return self


class ConservationAssertion(_Tolerance):
    type: Literal["conservation"]
    left_model: str
    left_query: str
    right_model: str
    right_query: str


class BaselineDiffAssertion(_Tolerance):
    type: Literal["baseline_diff"]
    model: str
    grain_columns: tuple[str, ...] = ()
    metric_columns: tuple[str, ...] = ()
    ignore_columns: tuple[str, ...] = ()
    compare_rowset: bool = True
    float_decimals: int | None = Field(default=4, ge=0)
    max_diff_rows: int = Field(default=20, ge=0)


AssertionSpec = Annotated[
    MetricToleranceAssertion
    | GrainInvariantAssertion
    | RowsetSnapshotAssertion
    | ConservationAssertion
    | BaselineDiffAssertion,
    Field(discriminator="type"),
]


class EvalSuite(_Spec):
    version: Literal[1] = 1
    name: str
    query_timeout_seconds: float = Field(default=30.0, gt=0, strict=True)
    fixtures_dir: _FilePath = "."
    fixtures: dict[str, FixtureSpec] = Field(default_factory=dict)
    assertions: tuple[AssertionSpec, ...] = ()

    @field_validator("query_timeout_seconds", mode="before")
    @classmethod
    def decimal_timeout(cls, value: object) -> object:
        if isinstance(value, Decimal) and value.is_finite():
            return float(value)
        return value

    @field_validator("version", mode="before")
    @classmethod
    def integer_version(cls, value: object) -> object:
        if type(value) is not int:
            raise ValueError("version must be an integer")
        return value

    @model_validator(mode="after")
    def unique_ids(self) -> Self:
        seen: set[str] = set()
        for case in self.assertions:
            if case.id in seen:
                raise ValueError(f"Duplicate assertion ID: {case.id}")
            seen.add(case.id)
        return self


def load_eval_suite(path: Path) -> EvalSuite:
    try:
        text = path.read_text(encoding="utf-8")
        data = yaml.load(text, Loader=_DecimalSafeLoader)  # noqa: S506 - SafeLoader subclass
        return EvalSuite.model_validate(data, context={"from_yaml": True})
    except (OSError, UnicodeError, yaml.YAMLError, ValidationError) as exc:
        raise EvalConfigError(f"Cannot load eval suite {path}: {exc}") from exc

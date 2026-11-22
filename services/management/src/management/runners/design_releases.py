"""The closed results of signed Local Node table releases with named-column arguments."""

from __future__ import annotations

import re
from typing import Annotated, Literal

from logos_contract.jobs import LEAKAGE_FLAG, LEAKAGE_NODE_FAMILY, MAX_LEAKAGE_COLUMNS
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

Count = Annotated[int, Field(ge=0, le=4_194_304, multiple_of=10)]
Probability = Annotated[float, Field(ge=0, le=1)]
Position = Annotated[str, Field(pattern=r"^v[1-9][0-9]{0,3}$")]
Reason = Literal[
    "too_few_rows", "constant", "many_levels", "mostly_missing", "no_exposure_variation"
]
COLUMNS = 24


class Closed(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class Quantiles(Closed):
    levels: list[float] = Field(min_length=99, max_length=99)
    values: list[float] = Field(min_length=99, max_length=99)

    @field_validator("levels")
    @classmethod
    def fixed_levels(cls, levels: list[float]) -> list[float]:
        if levels != [i / 100 for i in range(1, 100)]:
            raise ValueError("quantile levels")
        return levels

    @field_validator("values")
    @classmethod
    def ordered_values(cls, values: list[float]) -> list[float]:
        if values != sorted(values):
            raise ValueError("quantile order")
        return values


class Numeric(Closed):
    kind: Literal["numeric"]
    n_missing: Count | None
    quantiles: Quantiles
    mean: float
    sd: Annotated[float, Field(ge=0)]
    integer: bool


class Level(Closed):
    label: str = Field(min_length=1, max_length=80)
    count: Count = Field(ge=10)

    @field_validator("label")
    @classmethod
    def safe_label(cls, label: str) -> str:
        if (
            any(ord(c) < 32 or 127 <= ord(c) <= 159 or c in "@\\<>" for c in label)
            or "://" in label
            or re.search(r"[0-9]{8}", label)
        ):
            raise ValueError("unsafe level")
        return label


class Merged(Closed):
    levels: Literal[1]
    count: Count = Field(ge=10)


class Categorical(Closed):
    kind: Literal["categorical"]
    n_missing: Count | None
    levels: list[Level] = Field(max_length=50)
    merged: Merged | None


class Correlation(Closed):
    columns: list[Position] = Field(max_length=COLUMNS)
    matrix: list[list[Annotated[float, Field(ge=-1, le=1)] | None]] = Field(max_length=COLUMNS)
    n_min: Count | None
    method: Literal["spearman"]


class Fit(Closed):
    exposure: Position
    r2: Probability | None
    n: Count | None


class Relations(Closed):
    n: Count = Field(ge=100)
    complete: Count = Field(ge=10)
    complete_within: Count | None = None
    columns: dict[Position, Numeric | Categorical] = Field(min_length=1, max_length=COLUMNS)
    correlation: Correlation
    exposure_r2: Fit | None = None


class Test(Closed):
    column: Position
    n: Count = Field(ge=10)
    p_value: Probability


class Skipped(Closed):
    column: Position
    reason: Reason


class Screen(Closed):
    exposure: Position
    tests: list[Test] = Field(max_length=COLUMNS)
    skipped: list[Skipped] = Field(max_length=COLUMNS)


class Vif(Closed):
    column: Position
    vif: Annotated[float, Field(ge=1, le=1_000_000)]


class Check(Closed):
    n: Count | None
    vif: list[Vif] = Field(max_length=COLUMNS)
    skipped: list[Skipped] = Field(max_length=COLUMNS)
    reason: Reason | None = None


class Icc(Closed):
    column: Position
    unit: Position
    n_rows: Count = Field(ge=100)
    n_units: Count = Field(ge=10)
    icc: Probability | None = None
    reason: Reason | None = None


class ScreenAnswer(Closed):
    covariate_screen: Screen


class CheckAnswer(Closed):
    collinearity: Check


class IccAnswer(Closed):
    unit_icc: Icc


class LeakageFlag(Closed):
    column: Position
    flag: Literal[LEAKAGE_FLAG]


class LeakageAnswer(Closed):
    flags: list[LeakageFlag] = Field(max_length=MAX_LEAKAGE_COLUMNS)

    @field_validator("flags")
    @classmethod
    def ordered_positions(cls, flags: list[LeakageFlag]) -> list[LeakageFlag]:
        positions = [int(flag.column[1:]) for flag in flags]
        if positions != sorted(set(positions)) or any(p > MAX_LEAKAGE_COLUMNS for p in positions):
            raise ValueError("leakage positions")
        return flags


MODELS = {
    LEAKAGE_NODE_FAMILY: LeakageAnswer,
    "design_relations": Relations,
    "covariate_screen": ScreenAnswer,
    "collinearity": CheckAnswer,
    "unit_icc": IccAnswer,
}


def valid_design(result: dict) -> bool:
    if set(result) != {"family", "answer"}:
        return False
    try:
        MODELS[result["family"]].model_validate(result["answer"])
    except ValidationError:
        return False
    return True


def restore_names(result: dict, args: dict, registered: list[str]) -> dict:
    """Resolve signed positions only against the associated job and dataset version.

    An invalid scope, column, or count raises ValueError and aborts the receipt.
    """

    def name(alias: str) -> str:
        position = int(alias[1:]) - 1
        if position >= len(registered):
            raise ValueError("column position")
        return registered[position] or alias

    def entries(values: list[dict], asked: set[str], *, exact: bool = False) -> list[dict]:
        restored = [{**item, "column": name(item["column"])} for item in values]
        names = {item["column"] for item in restored}
        if len(names) != len(values) or not names <= asked or (exact and names != asked):
            raise ValueError("requested columns")
        return restored

    family, answer = result["family"], result["answer"]
    if family == LEAKAGE_NODE_FAMILY:
        return {"flags": entries(answer["flags"], set(args["columns"]))}
    floor = max(5, args.get("min_cell", 1))
    if family == "design_relations":
        columns = {name(alias): stats for alias, stats in answer["columns"].items()}
        asked = {column["name"]: column["kind"] for column in args["columns"]}
        related = answer["correlation"]
        names = [name(alias) for alias in related["columns"]]
        matrix = related["matrix"]
        fit, expected_fit = answer.get("exposure_r2"), args.get("exposure_fit")
        total = answer["n"]
        if (
            len(columns) != len(answer["columns"])
            or {n: c["kind"] for n, c in columns.items()} != asked
            or names != args.get("related", [])
            or len(matrix) != len(names)
            or any(len(row) != len(names) or row[i] != 1 for i, row in enumerate(matrix))
            or any(matrix[i][j] != matrix[j][i] for i in range(len(names)) for j in range(i))
            or total < 20 * floor
            or not floor // 10 * 10 <= answer["complete"] <= total
            or bool(args.get("complete_within")) != ("complete_within" in answer)
            or answer.get("complete_within", 0) > answer["complete"]
            or (fit is None) != (expected_fit is None)
        ):
            raise ValueError("relations answer")
        out = {**answer, "columns": columns, "correlation": {**related, "columns": names}}
        if fit is not None:
            exposure = name(fit["exposure"])
            if exposure != expected_fit["exposure"]:
                raise ValueError("fit column")
            out["exposure_r2"] = {**fit, "exposure": exposure}
        return out

    found = answer[family]
    if family == "covariate_screen":
        exposure = name(found["exposure"])
        if exposure != args["exposure"]["name"]:
            raise ValueError("screen exposure")
        asked = {c["name"] for c in args["candidates"]}
        tests = entries(found["tests"], asked)
        skipped = entries(found["skipped"], asked)
        # Skipped candidates still have a result. The two lists partition the call.
        entries(found["tests"] + found["skipped"], asked, exact=True)
        if any(t["n"] < max(1, floor // 10) * 10 for t in tests):
            raise ValueError("screen count")
        return {family: {**found, "exposure": exposure, "tests": tests, "skipped": skipped}}
    if family == "collinearity":
        asked = {c["name"] for c in [args["exposure"], *args["covariates"]]}
        entries(found["vif"] + found["skipped"], asked)
        return {
            family: {
                **found,
                "vif": entries(found["vif"], asked),
                "skipped": entries(found["skipped"], asked),
            }
        }
    column, unit = name(found["column"]), name(found["unit"])
    if column != args["column"]["name"] or unit != args["unit"] or column == unit:
        raise ValueError("ICC columns")
    if found["n_units"] > found["n_rows"]:
        raise ValueError("ICC counts")
    return {family: {**found, "column": column, "unit": unit}}

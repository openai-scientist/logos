"""Closed signed exposure-scan answers and their request binding."""

from typing import Annotated

from logos_contract import ExposureScanArgs
from logos_contract.jobs import (
    MAX_EXPOSURE_CALLS,
    MAX_EXPOSURE_PAIRS,
    MAX_SCAN_LEVELS,
    MAX_SCAN_ROWS,
)
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

Position = Annotated[str, Field(pattern=r"^v(?:[1-9][0-9]{0,2}|1[0-9]{3}|2000)$")]
Count = Annotated[int, Field(ge=10, le=MAX_SCAN_ROWS, multiple_of=10)]
Magnitude = Annotated[float, Field(ge=0, le=1e12)]


class Closed(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class Signed(Closed):
    abs: Magnitude
    negative: bool


class Test(Closed):
    exposure: Position
    outcome: Position
    estimate: Signed | None
    se: Magnitude | None
    p_value: float = Field(ge=0, le=1)
    n: Count
    effect: Magnitude
    levels: int | None = Field(None, ge=2, le=MAX_SCAN_LEVELS)
    statistic: Magnitude | None = None

    @model_validator(mode="after")
    def _shape(self) -> "Test":
        if self.outcome == self.exposure:
            raise ValueError("exposure is the outcome")
        fields = self.model_fields_set
        numeric = self.estimate is not None and self.se and not fields & {"levels", "statistic"}
        categorical = (
            self.estimate is None
            and self.se is None
            and self.levels is not None
            and self.statistic is not None
        )
        if not (numeric or categorical):
            raise ValueError("exposure test shape")
        return self


class Scan(Closed):
    tests: list[Test] = Field(max_length=MAX_EXPOSURE_PAIRS)
    skipped: int = Field(ge=0, le=MAX_EXPOSURE_PAIRS)
    n_rows: Count

    @model_validator(mode="after")
    def _tests(self) -> "Scan":
        if len({(t.outcome, t.exposure) for t in self.tests}) != len(self.tests) or any(
            t.n > self.n_rows for t in self.tests
        ):
            raise ValueError("exposure tests")
        return self


class Answer(Closed):
    exposure_scan: Scan


def valid_result(result: dict) -> bool:
    answers = result.get("answers")
    if (
        set(result) != {"family", "answers"}
        or not isinstance(answers, list)
        or not 1 <= len(answers) <= MAX_EXPOSURE_CALLS
    ):
        return False
    try:
        scans = [Answer.model_validate(a).exposure_scan for a in answers]
    except ValidationError:
        return False
    return sum(len(s.tests) + s.skipped for s in scans) <= MAX_EXPOSURE_PAIRS and all(
        s.n_rows == scans[0].n_rows for s in scans
    )


def calls_for_job(request: dict, stage: str) -> list[ExposureScanArgs] | None:
    ask = request.get("table") or {}
    calls = ask.get("calls") or []
    if (
        stage != "hypothesis"
        or request.get("kind") != "table"
        or not 1 <= len(calls) <= MAX_EXPOSURE_CALLS
        or any(call.get("op") != "exposure_scan" for call in calls)
        or any(
            ask.get(k)
            for k in (
                "outcome",
                "exposure",
                "unsealed",
                "scramble_exposure",
                "scramble_within",
                "scramble_seed",
                "blind_outcomes",
            )
        )
    ):
        return None
    try:
        batch = [ExposureScanArgs.model_validate(call.get("args")) for call in calls]
    except ValidationError:
        return None
    if (
        batch[0].rows.seed_sha256 != request.get("snapshot_sha256")
        or any(c.rows != batch[0].rows or c.mask_digest != batch[0].mask_digest for c in batch)
        or sum(len(c.pairs()) for c in batch) > MAX_EXPOSURE_PAIRS
    ):
        return None
    return batch


def restore_names(
    answers: list[dict], batch: list[ExposureScanArgs], registered: list[str]
) -> list[dict]:
    def name(alias: str) -> str:
        position = int(alias[1:]) - 1
        if not 0 <= position < len(registered):
            raise ValueError("exposure column position")
        return registered[position] or alias

    restored = []
    for answer, call in zip(answers, batch, strict=True):
        scan = answer["exposure_scan"]
        tests = [
            {**t, "outcome": name(t["outcome"]), "exposure": name(t["exposure"])}
            for t in scan["tests"]
        ]
        pairs = call.pairs()
        remaining = iter(pairs)
        if len(tests) + scan["skipped"] != len(pairs) or any(
            not any((t["outcome"], t["exposure"]) == p for p in remaining)
            or t.get("levels", 0) > call.max_levels
            or t["n"] < call.min_rows // 10 * 10
            for t in tests
        ):
            raise ValueError("exposure answer does not match its call")
        restored.append({"exposure_scan": {**scan, "tests": tests}})
    return restored

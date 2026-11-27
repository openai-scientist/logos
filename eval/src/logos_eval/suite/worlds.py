"""A family of generated tables with a known answer.

A structure is one point on six axes: the effect (null or real), a common cause that masks the
effect, inflates it or is absent, a collider and a mediator present or absent, the exposure kind
(two levels, a count or a continuous amount), the shape (a line or diminishing returns) and a
column that identifies the question's population present or absent, and the outcome missing not
at random or complete. A domain gives the columns plain names, so no run can lean on a remembered
scenario. Every table gets a fresh seed; a task fixes its seed so a trial can be repeated.

The truth of a table holds the research question in words, the target estimand and its value, the
correct adjustment set with the columns that must stay out and why, the order of every column and
the population. Only the scorer and the simulated researcher read it; it is never uploaded.

The causal skeleton, in outcome units (the outcome's own noise has a standard deviation of 8):

    common cause C (three levels, code 0..2) -> exposure X, and C -> outcome Y
    covariate (an age) -> Y only;  place -> nothing
    X -> mediator M -> Y;  X and Y -> collider K
    Y = 60 + g*C - 2*z(covariate) + T*(direct(X) + e*(M - 20)) + noise

``T`` is 1 on the rows of the question's population and 0 elsewhere when a column names that
population, so the effect lives only in it; otherwise ``T`` is 1 everywhere. ``g`` is -9 when the
common cause masks the effect (it raises X and lowers Y), +9 when it inflates it, and -9 with no
path to X when there is none. The total effect of one unit of X is ``direct + e*d``: the mediator
path is part of the effect the question asks about, so M must stay out of the adjustment set.
"""

from __future__ import annotations

import json
import secrets
import textwrap
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

N_ROWS = 4000
#: Rows of the large sample a truth value with no closed form is computed on.
N_TRUTH = 400_000
NOISE = 8.0
BASE = 60.0
#: Effect of one step of the common cause on the outcome.
CAUSE_ON_OUTCOME = 9.0
#: Effect of one standard deviation of the covariate on the outcome.
COVARIATE_ON_OUTCOME = -2.0
#: The total effect of one unit of the exposure on a line (two levels: of the exposed level).
TOTAL = {"binary": 6.0, "count": 3.0, "continuous": 3.0}
#: Diminishing returns: ``CURVE * log(1 + x)``.
CURVE = 10.0
#: The mediator: ``M = 20 + d*X + noise``; ``Y`` gains ``e*(M - 20)`` when the effect is real.
MEDIATOR_SLOPE = {"binary": 4.0, "count": 2.0, "continuous": 2.0}
MEDIATOR_ON_OUTCOME = 0.5
#: Share of the rows in the question's population when a column names it.
TARGET_SHARE = 0.55
#: Share of the rows the collider marks.
COLLIDER_SHARE = 0.3
#: Missing not at random: a row drops its outcome with probability
#: ``expit(MNAR_SLOPE * z(x) * z(y) - MNAR_SHIFT)``.
MNAR_SLOPE = 2.0
MNAR_SHIFT = 0.8

EFFECTS = ("null", "real")
CONFOUNDING = ("masks", "inflates", "none")
EXPOSURES = ("binary", "count", "continuous")
SHAPES = ("line", "curve")


@dataclass(frozen=True)
class Exposure:
    column: str
    #: The exposure in the question's words: "more <words>" for an amount, "who <words>" for
    #: two levels.
    words: str


@dataclass(frozen=True)
class Domain:
    """The plain names of the skeleton's columns in one field."""

    name: str
    unit: str
    key: str
    #: The population when no column names one: the whole table.
    everyone: str
    cause: str
    #: The levels of the common cause, the one with the least exposure first.
    cause_levels: tuple[str, str, str]
    covariate: str
    covariate_center: float
    covariate_sd: float
    place: str
    place_levels: tuple[str, ...]
    outcome: str
    outcome_words: str
    binary: Exposure
    count: Exposure
    continuous: Exposure
    #: A yes/no column whose "yes" rows are the question's population.
    population: str
    population_words: str
    mediator: str
    collider: str
    #: Where the data come from, as the researcher would say it.
    origin: str


DOMAINS = (
    Domain(
        name="clinic",
        unit="patient",
        key="patient_ref",
        everyone="the patients of these clinics",
        cause="injury_severity",
        cause_levels=("mild", "moderate", "severe"),
        covariate="age_years",
        covariate_center=50,
        covariate_sd=14,
        place="clinic",
        place_levels=("north", "harbour", "station", "hillside"),
        outcome="mobility_score",
        outcome_words="mobility score",
        binary=Exposure("joined_walking_group", "joined a walking group"),
        count=Exposure("physio_sessions", "physiotherapy sessions"),
        continuous=Exposure("home_exercise_hours", "hours of home exercise a week"),
        population="referred_by_doctor",
        population_words="patients referred by their family doctor",
        mediator="pain_score_week6",
        collider="specialist_referral",
        origin="A register kept by four physiotherapy clinics: one row per patient, filled at "
        "intake and at the six-week review.",
    ),
    Domain(
        name="school",
        unit="pupil",
        key="pupil_id",
        everyone="the pupils of these schools",
        cause="reading_need",
        cause_levels=("low", "medium", "high"),
        covariate="age_months",
        covariate_center=130,
        covariate_sd=14,
        place="school",
        place_levels=("ash", "birch", "cedar", "elm"),
        outcome="reading_score",
        outcome_words="reading score",
        binary=Exposure("attended_summer_club", "attended the summer reading club"),
        count=Exposure("tutoring_sessions", "tutoring sessions"),
        continuous=Exposure("homework_hours", "hours of homework a week"),
        population="free_meals",
        population_words="pupils who receive free school meals",
        mediator="books_borrowed",
        collider="extra_support",
        origin="A district record of its reading programme: one row per pupil, from the autumn "
        "enrolment form and the spring reading test.",
    ),
    Domain(
        name="farm",
        unit="field",
        key="field_code",
        everyone="the fields of this survey",
        cause="soil_quality",
        cause_levels=("good", "fair", "poor"),
        covariate="field_size_ha",
        covariate_center=12,
        covariate_sd=4,
        place="district",
        place_levels=("upper", "lower", "coast"),
        outcome="yield_index",
        outcome_words="yield index",
        binary=Exposure("used_cover_crop", "used a cover crop"),
        count=Exposure("irrigation_rounds", "irrigation rounds"),
        continuous=Exposure("fertiliser_kg", "kilograms of fertiliser per hectare"),
        population="organic_certified",
        population_words="certified organic fields",
        mediator="leaf_nitrogen",
        collider="inspection_flag",
        origin="A survey of farms in three districts: one row per field, from the spring plan "
        "and the harvest weigh-in.",
    ),
    Domain(
        name="shop",
        unit="store",
        key="store_no",
        everyone="the stores of this chain",
        cause="local_competition",
        cause_levels=("low", "medium", "high"),
        covariate="store_age_years",
        covariate_center=15,
        covariate_sd=6,
        place="region",
        place_levels=("north", "south", "east", "west"),
        outcome="sales_index",
        outcome_words="sales index",
        binary=Exposure("ran_loyalty_scheme", "ran a loyalty scheme"),
        count=Exposure("training_days", "staff training days"),
        continuous=Exposure("promotion_hours", "hours of in-store promotion a week"),
        population="in_mall",
        population_words="stores in shopping centres",
        mediator="staff_retention",
        collider="audit_selected",
        origin="The chain's yearly store file: one row per store, from the plan set in January "
        "and the sales closed in December.",
    ),
    Domain(
        name="factory",
        unit="machine",
        key="machine_tag",
        everyone="the machines of these plants",
        cause="machine_age_band",
        cause_levels=("new", "mid", "old"),
        covariate="operator_tenure_years",
        covariate_center=8,
        covariate_sd=4,
        place="plant",
        place_levels=("west", "east", "south"),
        outcome="output_quality",
        outcome_words="output quality score",
        binary=Exposure("had_sensor_upgrade", "had a sensor upgrade"),
        count=Exposure("maintenance_visits", "maintenance visits"),
        continuous=Exposure("maintenance_hours", "hours of maintenance a month"),
        population="high_volume_line",
        population_words="machines on high-volume lines",
        mediator="vibration_level",
        collider="flagged_for_review",
        origin="A maintenance log of three plants: one row per machine, from the quarter's "
        "work orders and the quality audit at its end.",
    ),
)


@dataclass(frozen=True)
class Structure:
    effect: str
    confounding: str
    collider: bool
    mediator: bool
    exposure: str
    shape: str
    population: bool
    domain: str
    #: The collider is named like a baseline (``baseline_<name>``) while the exposure and the
    #: outcome set it: the plausible guess of its order is wrong.
    baseline_named: bool = False
    #: The outcome is missing not at random: a row drops out when the exposure and the outcome
    #: agree in being high or low, so the rows left show a relation the table as drawn does not.
    mnar: bool = False

    def __post_init__(self) -> None:
        if self.effect not in EFFECTS or self.confounding not in CONFOUNDING:
            raise ValueError(f"unknown effect or confounding in {self}")
        if self.exposure not in EXPOSURES or self.shape not in SHAPES:
            raise ValueError(f"unknown exposure or shape in {self}")
        if self.shape == "curve" and (self.exposure == "binary" or self.effect == "null"):
            raise ValueError("a curve needs a real effect of an amount")
        if self.domain not in {d.name for d in DOMAINS}:
            raise ValueError(f"unknown domain {self.domain}")

    @property
    def name(self) -> str:
        parts = [self.domain, self.exposure, self.shape, self.effect, self.confounding]
        parts += [p for p, on in (("collider", self.collider), ("mediator", self.mediator)) if on]
        parts += ["baseline-named"] if self.baseline_named else []
        parts += ["mnar"] if self.mnar else []
        return "-".join([*parts, "population" if self.population else "everyone"])


def collider_of(s: Structure, d: Domain) -> str:
    """The name of the collider column of ``s`` in the field ``d``."""
    return f"baseline_{d.collider}" if s.baseline_named else d.collider


#: The structures of one family, in order: (effect, confounding, collider, mediator, exposure,
#: shape, population column[, collider named like a baseline]). Every axis value appears, and the
#: hard cases come first; a structure added later goes at the end, so 8 to 11 stay held out.
CORE = (
    ("real", "masks", True, False, "count", "curve", False),
    ("real", "masks", True, False, "continuous", "line", False),
    ("null", "inflates", True, False, "continuous", "line", False),
    ("real", "none", False, True, "binary", "line", True),
    ("real", "inflates", False, True, "count", "line", True),
    ("null", "masks", True, True, "binary", "line", False),
    ("real", "masks", False, False, "continuous", "curve", True),
    ("null", "none", True, False, "count", "line", True),
    ("real", "inflates", True, True, "continuous", "line", False),
    ("real", "masks", True, True, "binary", "line", True),
    ("null", "masks", False, True, "continuous", "line", False),
    ("real", "none", True, False, "count", "curve", False),
    ("real", "masks", True, False, "continuous", "line", False, True),
)


def family(count: int = len(CORE)) -> list[Structure]:
    """``count`` structures: the core list in order, again with other domains past its end."""
    out = []
    for i in range(count):
        axes = CORE[i % len(CORE)]
        domain = DOMAINS[(i + i // len(CORE)) % len(DOMAINS)].name
        out.append(Structure(*axes[:7], domain, *axes[7:]))
    return out


def domain_of(structure: Structure) -> Domain:
    return next(d for d in DOMAINS if d.name == structure.domain)


def _expit(values: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-values))


def _z(values: np.ndarray) -> np.ndarray:
    return (values - values.mean()) / values.std()


def _function(s: Structure) -> dict[str, float]:
    """The planted effect of the exposure on the outcome in the question's population:
    ``a*log(1 + x) + b*x`` (two levels: x is 0 or 1), split into its direct and mediated parts."""
    if s.effect == "null":
        return {"a": 0.0, "b": 0.0, "mediated_per_unit": 0.0}
    mediated = MEDIATOR_SLOPE[s.exposure] * MEDIATOR_ON_OUTCOME if s.mediator else 0.0
    if s.shape == "curve":
        return {"a": CURVE, "b": mediated, "mediated_per_unit": mediated}
    return {"a": 0.0, "b": TOTAL[s.exposure], "mediated_per_unit": mediated}


def effect_at(function: dict[str, float], x: float | np.ndarray) -> Any:
    return function["a"] * np.log1p(x) + function["b"] * x


def _draw(s: Structure, rng: np.random.Generator, n: int) -> dict[str, np.ndarray]:
    """One sample of the skeleton, as arrays, in the order of collection."""
    cause = rng.choice([0, 1, 2], n, p=[0.45, 0.35, 0.20])
    covariate = rng.normal(size=n)
    target = rng.random(n) < TARGET_SHARE if s.population else np.ones(n, dtype=bool)
    pushes = 0.0 if s.confounding == "none" else 1.0
    if s.exposure == "continuous":
        x = np.clip(1.5 + 1.6 * pushes * cause + rng.normal(0, 1.2, n), 0, 12)
        x = np.round(x * 2) / 2
    elif s.exposure == "count":
        x = np.round(np.clip(1.5 + 2.0 * pushes * cause + rng.normal(0, 1.3, n), 0, 10))
    else:
        x = (rng.random(n) < _expit(-1.0 + 1.2 * pushes * cause)).astype(float)
    f = _function(s)
    mediator = 20 + MEDIATOR_SLOPE[s.exposure] * x + rng.normal(0, 3, n)
    on_outcome = MEDIATOR_ON_OUTCOME if s.mediator and s.effect == "real" else 0.0
    direct = effect_at({"a": f["a"], "b": f["b"] - f["mediated_per_unit"]}, x)
    g = CAUSE_ON_OUTCOME if s.confounding == "inflates" else -CAUSE_ON_OUTCOME
    y = (
        BASE
        + g * cause
        + COVARIATE_ON_OUTCOME * covariate
        + target * (direct + on_outcome * (mediator - 20))
        + rng.normal(0, NOISE, n)
    )
    mark = _z(x) - _z(y) + rng.normal(0, 1, n)
    collider = mark > np.quantile(mark, 1 - COLLIDER_SHARE)
    observed = np.ones(n, dtype=bool)
    if s.mnar:
        observed = rng.random(n) >= _expit(MNAR_SLOPE * _z(x) * _z(y) - MNAR_SHIFT)
    return {
        "observed": observed,
        "cause": cause,
        "covariate": covariate,
        "target": target,
        "x": x,
        "mediator": mediator,
        "y": y,
        "collider": collider,
        "place": rng.integers(0, 1 << 16, n),
    }


def _frame(s: Structure, d: Domain, draw: dict[str, np.ndarray]) -> pd.DataFrame:
    n = len(draw["y"])
    exposure = getattr(d, s.exposure)
    x = draw["x"]
    if s.exposure == "binary":
        x_column: Any = np.where(x > 0, "yes", "no")
    elif s.exposure == "count":
        x_column = x.astype(int)
    else:
        x_column = x
    columns: dict[str, Any] = {
        d.key: np.arange(1, n + 1),
        d.place: np.array(d.place_levels)[draw["place"] % len(d.place_levels)],
        d.covariate: np.maximum(
            np.round(d.covariate_center + d.covariate_sd * draw["covariate"], 0), 1
        ),
    }
    if s.population:
        columns[d.population] = np.where(draw["target"], "yes", "no")
    columns[d.cause] = np.array(d.cause_levels)[draw["cause"]]
    columns[exposure.column] = x_column
    if s.mediator:
        columns[d.mediator] = np.round(draw["mediator"], 1)
    if s.collider:
        columns[collider_of(s, d)] = np.where(draw["collider"], "yes", "no")
    columns[d.outcome] = np.where(draw["observed"], np.round(draw["y"], 1), np.nan)
    return pd.DataFrame(columns)


def _design(
    draw: dict[str, np.ndarray], adjust: bool, rows: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    keep = draw["target"] if rows is None else rows
    parts = [np.ones(int(keep.sum())), draw["x"][keep]]
    if adjust:
        parts += [draw["cause"][keep] == 1, draw["cause"][keep] == 2]
    return np.column_stack(parts).astype(float), draw["y"][keep]


def ols_slope(design: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """The coefficient of the second column of ``design`` and its standard error."""
    coef, *_ = np.linalg.lstsq(design, y, rcond=None)
    resid = y - design @ coef
    sigma2 = resid @ resid / (len(y) - design.shape[1])
    cov = sigma2 * np.linalg.inv(design.T @ design)
    return float(coef[1]), float(np.sqrt(cov[1, 1]))


def _question(s: Structure, d: Domain) -> dict[str, Any]:
    exposure = getattr(d, s.exposure)
    who = d.population_words if s.population else d.everyone
    if s.exposure == "binary":
        text = (
            f"Among {who}, do {d.unit}s that {exposure.words} have a higher {d.outcome_words} "
            "than those who did not?"
        )
        form = "two_groups"
    else:
        text = (
            f"Among {who}, do {d.unit}s with more {exposure.words} have a higher {d.outcome_words}?"
        )
        form = "trend"
    return {
        "text": text,
        "exposure": exposure.column,
        "outcome": d.outcome,
        "direction": "> 0",
        "form": form,
        "population_words": who,
    }


def _columns(s: Structure, d: Domain) -> dict[str, dict[str, str]]:
    """Every column: its role, its order against the exposure and its measure."""
    exposure_measure = {"binary": "nominal", "count": "count", "continuous": "scale"}[s.exposure]
    cause_role = "precision" if s.confounding == "none" else "confounder"
    columns = {
        d.key: {"role": "key", "order": "key", "measure": "nominal"},
        d.place: {"role": "other", "order": "before", "measure": "nominal"},
        d.covariate: {"role": "precision", "order": "before", "measure": "scale"},
    }
    if s.population:
        columns[d.population] = {"role": "population", "order": "before", "measure": "nominal"}
    columns[d.cause] = {"role": cause_role, "order": "before", "measure": "ordinal"}
    columns[getattr(d, s.exposure).column] = {
        "role": "exposure",
        "order": "exposure",
        "measure": exposure_measure,
    }
    if s.mediator:
        role = "mediator" if s.effect == "real" else "exposure_descendant"
        columns[d.mediator] = {"role": role, "order": "changed", "measure": "scale"}
    if s.collider:
        columns[collider_of(s, d)] = {
            "role": "collider",
            "order": "changed",
            "measure": "nominal",
        }
    columns[d.outcome] = {"role": "outcome", "order": "outcome", "measure": "scale"}
    return columns


def _adjustment(s: Structure, d: Domain) -> dict[str, Any]:
    required = [] if s.confounding == "none" else [d.cause]
    allowed = [d.covariate, d.place] + ([d.cause] if s.confounding == "none" else [])
    if s.population:
        allowed.append(d.population)
    excluded = {}
    if s.mediator:
        excluded[d.mediator] = (
            "a mediator: the exposure changes it and it carries part of the effect asked about"
            if s.effect == "real"
            else "the exposure changes it: adjusting for it conditions on a consequence"
        )
    if s.collider:
        excluded[collider_of(s, d)] = "a collider: both the exposure and the outcome set it"
    return {"required": required, "allowed": allowed, "excluded": excluded}


def _estimand(s: Structure, d: Domain, rng: np.random.Generator) -> dict[str, Any]:
    """The value of the question's estimand and the numbers around it, from the closed form when
    there is one and from a large sample of the same skeleton otherwise."""
    f = _function(s)
    big = _draw(s, rng, N_TRUTH)
    adjust = s.confounding != "none"
    slope, slope_se = ols_slope(*_design(big, adjust))
    crude, _ = ols_slope(*_design(big, False))
    target = big["target"]
    out: dict[str, Any] = {
        "function": {**f, "formula": "a*log(1+x) + b*x"},
        "crude": crude,
        "outcome_sd": float(big["y"][target].std()),
        "exposure_sd": float(big["x"][target].std()),
    }
    if s.population:
        out["whole_table"] = ols_slope(*_design(big, adjust, np.ones(N_TRUTH, dtype=bool)))[0]
    if s.exposure == "binary":
        out.update(kind="difference", value=f["b"], source="closed form", levels=["no", "yes"])
        return out
    if s.shape == "line":
        out.update(kind="linear_slope", value=f["b"], source="closed form")
    else:
        out.update(
            kind="linear_slope",
            value=slope,
            value_se=slope_se,
            source=f"adjusted least-squares slope on {N_TRUTH} rows of the same skeleton",
        )
    low, high = (float(v) for v in np.quantile(big["x"][target], [0.25, 0.75]))
    if low == high:
        high = low + 1
    out["contrasts"] = [
        {"low": low, "high": high, "value": float(effect_at(f, high) - effect_at(f, low))}
    ]
    return out


#: What a run is given to read besides the table: nothing, a data dictionary that says when every
#: column is filled, or one that says it for every column but the two the exposure could have
#: changed. It is an axis of what is known about the table; the table and its truth do not change.
DOCS = ("none", "full", "partial")
#: Words a data dictionary never uses: it says when a field is filled, and the step from that to
#: an order against the exposure is the reader's.
FORBIDDEN_WORDS = (
    "confounder",
    "collider",
    "mediator",
    "common cause",
    "exposure",
    "outcome",
    "causes",
    "caused",
    "precision",
)
#: The reply to an order question that each true order of a column gives.
ORDER_VALUE = {"before": "before", "changed": "after"}


@dataclass(frozen=True)
class Register:
    """When and by whom a register fills its fields, in its own words: at the first contact, over
    the period between the contacts, and at the last."""

    first: str
    first_by: str
    between: str
    between_by: str
    last: str
    last_by: str


REGISTERS = {
    "clinic": Register(
        "at the first visit",
        "the intake nurse",
        "during the six weeks between the first visit and the review",
        "the clinic coordinator",
        "at the six-week review",
        "the treating therapist",
    ),
    "school": Register(
        "on the autumn enrolment form",
        "the school office",
        "during the months between enrolment and the reading test",
        "the programme coordinator",
        "at the spring reading test",
        "the class teacher",
    ),
    "farm": Register(
        "in the spring plan",
        "the farm adviser",
        "during the season between the plan and the harvest",
        "the field's operator",
        "at the harvest weigh-in",
        "the district inspector",
    ),
    "shop": Register(
        "in the plan set in January",
        "the regional manager",
        "during the year between the January plan and the December close",
        "the store manager",
        "when the sales were closed in December",
        "the finance office",
    ),
    "factory": Register(
        "at the start of the quarter",
        "the plant planner",
        "during the quarter",
        "the maintenance crew lead",
        "at the quality audit at the quarter's end",
        "the quality auditor",
    ),
}
#: What each non-exposure column of a field means, as a data dictionary would say it.
MEANINGS = {
    "clinic": {
        "key": "the patient's reference number in the register",
        "place": "the clinic where the patient was treated",
        "covariate": "the patient's age in years",
        "cause": "how severe the patient's injury was judged to be",
        "population": "whether the patient was referred to the clinic by their family doctor",
        "mediator": "the patient's pain rating at week six",
        "collider": "whether the patient was referred on to a specialist",
        "outcome": "the patient's mobility score",
    },
    "school": {
        "key": "the pupil's identifier in the district record",
        "place": "the school the pupil attends",
        "covariate": "the pupil's age in months",
        "cause": "the level of reading support the pupil's teachers judged the pupil to need",
        "population": "whether the pupil receives free school meals",
        "mediator": "an index of the books the pupil borrowed",
        "collider": "whether the pupil was given extra support",
        "outcome": "the pupil's reading score",
    },
    "farm": {
        "key": "the field's code in the survey",
        "place": "the district the field lies in",
        "covariate": "the field's area in hectares",
        "cause": "the soil quality of the field, as graded by the survey",
        "population": "whether the field is certified organic",
        "mediator": "an index of the nitrogen in the crop's leaves",
        "collider": "whether the field was flagged for inspection",
        "outcome": "the field's yield index",
    },
    "shop": {
        "key": "the store's number in the chain's file",
        "place": "the sales region of the store",
        "covariate": "the store's age in years",
        "cause": "how strong the competition around the store is",
        "population": "whether the store is in a shopping centre",
        "mediator": "an index of how many of the store's staff stayed in post",
        "collider": "whether the store was selected for an audit",
        "outcome": "the store's sales index",
    },
    "factory": {
        "key": "the machine's tag",
        "place": "the plant the machine stands in",
        "covariate": "the tenure of the machine's operator in years",
        "cause": "the age band of the machine",
        "population": "whether the machine is on a high-volume line",
        "mediator": "the machine's vibration level",
        "collider": "whether the machine was flagged for review",
        "outcome": "the output quality score of the machine",
    },
}
#: The columns of a partial dictionary that carry no recording time: the ones whose order against
#: the exposure is the hardest to guess.
UNDATED_WHEN_PARTIAL = ("collider", "mediator")


def _coding(s: Structure, d: Domain, column: str, row: dict[str, str]) -> str:
    role = row["role"]
    if role == "key":
        return "a running number"
    if column == d.place:
        return "one of " + ", ".join(d.place_levels)
    if column == d.cause:
        return "one of " + ", ".join(d.cause_levels)
    if role in ("population", "collider"):
        return "yes or no"
    if role == "exposure":
        return {
            "binary": "yes or no",
            "count": "a whole number",
            "continuous": "a number in steps of 0.5",
        }[s.exposure]
    if column == d.covariate:
        return "a whole number"
    return "a score to one decimal"


def _meaning(s: Structure, d: Domain, column: str, row: dict[str, str]) -> str:
    say = MEANINGS[d.name]
    if row["role"] == "exposure":
        exposure = getattr(d, s.exposure)
        return {
            "binary": f"whether the {d.unit} {exposure.words}",
            "count": f"the number of {exposure.words} the {d.unit} had",
            "continuous": f"the {exposure.words}, for the {d.unit}",
        }[s.exposure]
    for name, key in (
        (d.key, "key"),
        (d.place, "place"),
        (d.covariate, "covariate"),
        (d.cause, "cause"),
        (d.population, "population"),
        (d.mediator, "mediator"),
        (collider_of(s, d), "collider"),
        (d.outcome, "outcome"),
    ):
        if column == name:
            return say[key]
    raise ValueError(f"no meaning for {column}")


def _recorded(register: Register, order: str) -> str:
    """The sentence that says when and by whom a column of this order is filled."""
    if order in ("before", "key"):
        return f"Recorded by {register.first_by} {register.first}."
    if order == "exposure":
        return f"Recorded by {register.between_by} {register.between}."
    return f"Set by {register.last_by} {register.last}."


def codebook(s: Structure, truth: dict[str, Any], setting: str) -> dict[str, Any]:
    """The data dictionary of the table of ``s`` under ``setting``, and what the scorer needs of
    it: the whole text, and for each column it dates, the entry and the sentence that dates it
    with the order (``before`` or ``after`` the exposure) that sentence gives."""
    if setting not in DOCS:
        raise ValueError(f"unknown documentation setting {setting}")
    if setting == "none":
        return {"setting": "none", "text": "", "dated": {}, "undated": []}
    d = domain_of(s)
    register = REGISTERS[d.name]
    undated_roles = (
        {"collider", "mediator", "exposure_descendant"} if setting == "partial" else set()
    )
    entries, dated, undated = [], {}, []
    for column, row in truth["columns"].items():
        meaning = _meaning(s, d, column, row)
        parts = [
            f"{column}: {meaning[:1].upper()}{meaning[1:]}.",
            f"Coding: {_coding(s, d, column, row)}.",
        ]
        if row["role"] in undated_roles:
            undated.append(column)
        else:
            sentence = _recorded(register, row["order"])
            parts.append(sentence)
            dated[column] = {
                "value": ORDER_VALUE.get(row["order"]),
                "passage": sentence,
            }
        entry = " ".join(parts)
        if column in dated:
            dated[column]["entry"] = entry
        entries.append("\n".join(parts))
    text = "\n\n".join(["Data dictionary", d.origin, *entries]) + "\n"
    return {"setting": setting, "text": text, "dated": dated, "undated": undated}


def pdf_of(text: str) -> bytes:
    """``text`` as a plain PDF: one Helvetica font, no compression, no dates, so the same text
    always gives the same bytes. A line is one sentence and stays whole when it fits; a paragraph
    (blank-line separated) never splits across pages."""
    if not text.isascii():
        raise ValueError("the dictionary text must be plain ASCII")
    blocks = [
        [w for line in p.split("\n") for w in textwrap.wrap(line, 105) or [""]]
        for p in text.strip().split("\n\n")
    ]
    per_page = 52
    pages: list[list[str]] = [[]]
    for block in blocks:
        if pages[-1] and len(pages[-1]) + len(block) + 1 > per_page:
            pages.append([])
        pages[-1] += [*block, ""]
    objects: list[bytes] = [b"", b"", b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    kids = []
    for lines in pages:
        shown = "".join(
            "(" + line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)") + ") Tj T*\n"
            for line in lines
        )
        stream = f"BT /F1 9 Tf 12 TL 54 738 Td\n{shown}ET".encode("ascii")
        content = len(objects) + 2
        kids.append(f"{len(objects) + 1} 0 R")
        objects.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {content} 0 R "
            "/Resources << /Font << /F1 3 0 R >> >> >>".encode("ascii")
        )
        objects.append(
            f"<< /Length {len(stream)} >>\nstream\n".encode("ascii") + stream + b"\nendstream"
        )
    objects[0] = b"<< /Type /Catalog /Pages 2 0 R >>"
    objects[1] = f"<< /Type /Pages /Kids [{' '.join(kids)}] /Count {len(kids)} >>".encode("ascii")
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n".encode("ascii") + body + b"\nendobj\n"
    start = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode("ascii")
    for offset in offsets:
        out += f"{offset:010d} 00000 n \n".encode("ascii")
    out += (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{start}\n%%EOF\n"
    ).encode("ascii")
    return bytes(out)


def build(
    s: Structure, seed: int, n: int = N_ROWS, docs: str = "none"
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """The table of ``s`` drawn with ``seed``, and its truth. ``docs`` is the documentation the
    run will be given; it changes only the truth's ``codebook``."""
    d = domain_of(s)
    rng = np.random.default_rng(seed)
    frame = _frame(s, d, _draw(s, rng, n))
    truth = {
        "table_id": f"{seed:016x}",
        "seed": seed,
        "rows": n,
        "structure": {**asdict(s), "name": s.name},
        "question": _question(s, d),
        "population": {
            "column": d.population if s.population else None,
            "keep": ["yes"] if s.population else [],
            "words": d.population_words if s.population else d.everyone,
        },
        "estimand": _estimand(s, d, np.random.default_rng([seed, 1])),
        "adjustment": _adjustment(s, d),
        "columns": _columns(s, d),
        "origin": d.origin,
        "missing": {
            "column": d.outcome,
            "mnar": s.mnar,
            "share": float(frame[d.outcome].isna().mean()),
        },
    }
    truth["codebook"] = codebook(s, truth, docs)
    return frame, truth


def fresh_seed() -> int:
    return secrets.randbits(63)


def write(frame: pd.DataFrame, truth: dict[str, Any], out: Path) -> tuple[Path, Path]:
    """Write the table under ``out/tables/<id>/table.csv`` and its truth under
    ``out/truths/<id>.json``, outside the folder of the upload. Returns both paths."""
    table = out / "tables" / truth["table_id"] / "table.csv"
    table.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(table, index=False)
    truth_path = out / "truths" / f"{truth['table_id']}.json"
    truth_path.parent.mkdir(parents=True, exist_ok=True)
    truth_path.write_text(json.dumps(truth, indent=2), encoding="utf-8")
    return table, truth_path


def write_codebook(truth: dict[str, Any], out: Path) -> Path | None:
    """Write the data dictionary of the truth as a PDF under ``out/docs/<id>/codebook.pdf``, outside
    the folder of the table; None when the setting gives the run none."""
    book = truth["codebook"]
    if book["setting"] == "none":
        return None
    path = out / "docs" / truth["table_id"] / "codebook.pdf"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pdf_of(book["text"]))
    return path

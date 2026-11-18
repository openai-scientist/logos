"""A family of generated tables with a known answer.

A structure is one point on six axes: the effect (null or real), a common cause that masks the
effect, inflates it or is absent, a collider and a mediator present or absent, the exposure kind
(two levels, a count or a continuous amount), the shape (a line or diminishing returns) and a
column that identifies the question's population present or absent. A domain gives the columns
plain names, so no run can lean on a remembered scenario. Every table gets a fresh seed.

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
    return {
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
    columns[d.outcome] = np.round(draw["y"], 1)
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


def build(s: Structure, seed: int, n: int = N_ROWS) -> tuple[pd.DataFrame, dict[str, Any]]:
    """The table of ``s`` drawn with ``seed``, and its truth."""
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
    }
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

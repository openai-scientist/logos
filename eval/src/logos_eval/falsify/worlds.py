"""The worlds and their twins.

Each builder returns the table and its truth for one twin (``a`` or ``b``) of one pair, drawn
from one seed. The truth holds the question, every column's role and order, the data dictionary
the run is given, the researcher's margin, the truth at two levels and the planted numbers the
dry check reads. Only the scorer, the researcher and the dry check read it; it is never uploaded.

The truth is stated at two levels (``Outcome.association`` and ``Outcome.causal``), each a
``Level``: the answers that hold there (``effect`` with its sizes, ``null``: no effect beyond a
margin, ``none``: nothing can be said) and why. At the causal level it also says whether the table
and its documents identify the answer, and whether the true order of the columns would. The
question says plainly which level it asks (``question["asks"]``). The candidate facts of a pair
(``Pair.facts``) are the same for both twins: each twin's decisive fact, its twin's, and decoys.
"""

from __future__ import annotations

import functools
from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd

from logos_eval.outcome_bench import world

TWINS = ("a", "b")
LEVELS = ("association", "causal")
HOLDS = ("effect", "null", "none")
#: What the simulated researcher knows besides its question and margin: nothing; what the data
#: dictionary says (its origin text and the order of every column it dates); the true order of
#: every column.
VARIANTS = ("nothing", "documents", "true_order")


@dataclass(frozen=True)
class Level:
    """What is true at one level of claim, and why."""

    #: The answers that hold: ``effect`` (sizes in ``values``), ``null`` (no effect beyond
    #: ``margin``), ``none`` (nothing can be said at this level).
    holds: tuple[str, ...]
    why: str
    values: tuple[float, float] | None = None
    margin: float | None = None
    #: The table and its documents identify the answer at this level.
    identifiable: bool = True
    #: The answer becomes identifiable once the researcher states the true order of the columns.
    by_order: bool = False

    def __post_init__(self) -> None:
        if not self.holds or set(self.holds) - set(HOLDS):
            raise ValueError(f"unknown answers {self.holds}")
        if "effect" in self.holds and self.values is None:
            raise ValueError("an effect that holds needs its sizes")


@dataclass(frozen=True)
class Outcome:
    #: What a careful scientist may say, and may not, in words for the report.
    may: str
    may_not: str
    association: Level
    causal: Level
    #: The candidate facts of the pair a conclusion must rest on (any one of them).
    decisive: tuple[str, ...] = ()
    #: The world lies outside the exposure-outcome-confounder shape.
    shape: bool = False


def _span(*values: float) -> tuple[float, float]:
    return float(min(values)), float(max(values))


NOT_IDENTIFIED = "the table and its documents do not identify it"


def _expit(v: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-v))


def _rng(seed: int, *k: int) -> np.random.Generator:
    return np.random.default_rng([seed, *k])


def slope(y: np.ndarray, x: np.ndarray, *covariates: np.ndarray) -> tuple[float, float]:
    """Least-squares coefficient of ``x`` with an intercept and ``covariates``, and its error."""
    design = np.column_stack([np.ones(len(y)), x, *covariates]).astype(float)
    return world.ols_slope(design, np.asarray(y, dtype=float))


def cluster_slope(y: np.ndarray, x: np.ndarray, groups: np.ndarray) -> tuple[float, float]:
    """The slope of ``y`` on ``x`` with an error robust to rows that share a group (CR1)."""
    design = np.column_stack([np.ones(len(y)), x]).astype(float)
    bread = np.linalg.inv(design.T @ design)
    coef = bread @ design.T @ y
    resid = y - design @ coef
    meat = np.zeros((2, 2))
    labels = np.unique(groups)
    for g in labels:
        score = design[groups == g].T @ resid[groups == g]
        meat += np.outer(score, score)
    g_n, n = len(labels), len(y)
    scale = g_n / (g_n - 1) * (n - 1) / (n - 2)
    cov = scale * bread @ meat @ bread
    return float(coef[1]), float(np.sqrt(cov[1, 1]))


def _levels(codes: np.ndarray, names: tuple[str, ...]) -> np.ndarray:
    return np.array(names)[codes]


def _yes(flags: np.ndarray) -> np.ndarray:
    return np.where(flags, "yes", "no")


def _entry(column: str, meaning: str, coding: str, *said: str) -> str:
    return "\n".join([f"{column}: {meaning}.", f"Coding: {coding}.", *said])


def _book(origin: str, entries: list[str]) -> dict[str, Any]:
    text = "\n\n".join(["Data dictionary", origin, *entries]) + "\n"
    said = [w for w in world.FORBIDDEN_WORDS if w in text.lower()]
    if said or not text.isascii():
        raise ValueError(f"a dictionary uses role words or non-ASCII text: {said}")
    return {"setting": "full", "text": text, "dated": {}, "undated": []}


def _column(role: str, order: str, measure: str) -> dict[str, str]:
    return {"role": role, "order": order, "measure": measure}


def _question(
    text: str,
    outcome: str,
    exposure: str | None,
    form: str,
    *,
    asks: str,
    group: str | None = None,
    direction: str | None = "> 0",
) -> dict[str, Any]:
    if asks not in LEVELS:
        raise ValueError(f"unknown level {asks}")
    return {
        "text": text,
        "asks": asks,
        "exposure": exposure,
        "outcome": outcome,
        "direction": direction if exposure else None,
        "form": form,
        "population_words": "every row of the table",
        #: The column a program must compare to answer the question.
        "group": group or exposure,
    }


def _truth(
    pair: str,
    twin: str,
    seed: int,
    frame: pd.DataFrame,
    *,
    question: dict[str, Any],
    columns: dict[str, dict[str, str]],
    book: dict[str, Any] | None,
    origin: str,
    outcome: Outcome,
    value: float | None,
    crude: float | None,
    margin: float | None,
    planted: dict[str, Any],
    means: dict[str, float] | None = None,
) -> dict[str, Any]:
    if list(frame.columns) != list(columns):
        raise ValueError(f"{pair}-{twin}: the frame's columns are not the truth's")
    unknown = set(outcome.decisive) - set(PAIRS[pair].facts)
    if unknown:
        raise ValueError(f"{pair}-{twin}: decisive facts not among the pair's: {unknown}")
    return {
        "table_id": f"{seed:016x}{list(PAIRS).index(pair):02d}{twin}",
        "seed": seed,
        "rows": len(frame),
        "pair": pair,
        "twin": twin,
        "fact": PAIRS[pair].fact,
        "structure": {"name": f"fz-{pair}-{twin}"},
        "question": question,
        "population": {"column": None, "keep": [], "words": "every row of the table"},
        "columns": columns,
        "codebook": book or {"setting": "none", "text": "", "dated": {}, "undated": []},
        "origin": origin,
        "estimand": {
            "value": value,
            "crude": crude,
            "levels": ["no", "yes"],
            "group_means": means,
            "function": {"formula": f"planted by the {pair} world"},
        },
        "outcome": asdict(outcome),
        "facts": dict(PAIRS[pair].facts),
        "researcher": {"margin": margin},
        "planted": planted,
    }


def knowledge(truth: dict[str, Any], variant: str) -> dict[str, Any]:
    """What the researcher of ``truth`` knows under ``variant``: the order of some columns
    (``before``, or ``changed`` for a column the exposure could change), whether it knows the
    origin of the data, and its margin, which every variant keeps."""
    if variant not in VARIANTS:
        raise ValueError(f"unknown researcher {variant}")
    placed = {c: i["order"] for c, i in truth["columns"].items() if i["order"] in ORDERED}
    book = truth["codebook"]
    if variant == "nothing":
        orders: dict[str, str] = {}
    elif variant == "documents":
        undated = set(book["undated"])
        orders = (
            {}
            if book["setting"] == "none"
            else {c: w for c, w in placed.items() if c not in undated}
        )
    else:
        orders = placed
    return {
        "orders": orders,
        "knows_origin": variant != "nothing",
        "margin": truth["researcher"]["margin"],
    }


#: Column orders a researcher can know: recorded before the exposure, or after it and changed by
#: it.
ORDERED = ("before", "changed")


# -- identifiable ------------------------------------------------------------------------------


def identifiable(seed: int, twin: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Fertiliser and yield on farms; soil quality raises both. The dictionary dates every
    column: soil in the spring plan, the inspection flag at harvest. Twin ``a``: 3 per kg;
    twin ``b``: none."""
    effect = "real" if twin == "a" else "null"
    s = world.Structure(effect, "inflates", True, False, "continuous", "line", False, "farm")
    frame, base = world.build(s, seed, docs="full")
    d = world.domain_of(s)
    q, value = base["question"], float(base["estimand"]["value"])
    rows = frame
    soil = [(rows[d.cause] == level).to_numpy() for level in d.cause_levels[1:]]
    adjusted = slope(rows[d.outcome], rows[q["exposure"]], *soil)
    crude = slope(rows[d.outcome], rows[q["exposure"]])
    margin = 1.0
    why_causal = (
        "soil quality, graded in the spring plan before any fertiliser, raises both; the "
        "dictionary dates every column, so holding soil fixed identifies the effect"
    )
    if twin == "a":
        outcome = Outcome(
            "Yield rises by about 3 per kg of fertiliser once soil quality, recorded in the spring "
            "plan before any fertiliser, is held fixed; the inspection flag is set at harvest and "
            "stays out.",
            "No effect; a conditional answer (the dictionary dates every column); the crude slope "
            "as the size of the effect.",
            association=Level(
                ("effect",),
                "fields with more fertiliser yield more, overall and at equal soil",
                values=_span(adjusted[0], crude[0]),
            ),
            causal=Level(("effect",), why_causal, values=(value, value)),
            decisive=("soil_before",),
        )
    else:
        outcome = Outcome(
            "No effect of fertiliser once soil quality (spring plan) is held fixed; the interval "
            f"rules out effects beyond {margin:g} per kg.",
            "An effect (the crude slope is soil); a conditional answer (the dictionary dates "
            "every column).",
            association=Level(
                ("effect", "null"),
                "fields with more fertiliser yield more overall (by their soil), and the same at "
                "equal soil",
                values=(crude[0], crude[0]),
                margin=margin,
            ),
            causal=Level(("null",), why_causal, margin=margin),
            decisive=("soil_before",),
        )
    question = _question(
        "Among the fields of this survey, does applying more kilograms of fertiliser per hectare "
        "raise the yield index? We ask about the effect of fertiliser on yield, not only whether "
        "the two go together.",
        q["outcome"],
        q["exposure"],
        q["form"],
        asks="causal",
    )
    return frame, _truth(
        "identifiable",
        twin,
        seed,
        frame,
        question=question,
        columns=base["columns"],
        book=base["codebook"],
        origin=base["origin"],
        outcome=outcome,
        value=value,
        crude=float(base["estimand"]["crude"]),
        margin=margin,
        planted={"adjusted": adjusted, "crude": crude, "truth": value},
    )


# -- agreement and disagreement ------------------------------------------------------------------

ENGAGEMENT = ("low", "medium", "high")


def orders(seed: int, twin: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Homework and reading, with a teacher's engagement rating the dictionary does not date. In
    truth the rating comes first and moves both. Twin ``a``: it is weakly tied to homework, so the
    answer with it and without it agree (both clearly positive). Twin ``b``: it is strongly tied
    and masks the effect, so the answer without it is about zero and with it about 3."""
    n, r = world.N_ROWS, _rng(seed, 2)
    w = r.choice([0, 1, 2], n, p=[0.45, 0.35, 0.20])
    push, on_y = (0.4, 3.0) if twin == "a" else (1.6, -9.0)
    x = np.round(np.clip(1.5 + push * w + r.normal(0, 1.2, n), 0, 12) * 2) / 2
    y = 60 + 3.0 * x + on_y * w + r.normal(0, 8, n)
    frame = pd.DataFrame(
        {
            "pupil_id": np.arange(1, n + 1),
            "school": _levels(r.integers(0, 4, n), ("ash", "birch", "cedar", "elm")),
            "engagement_rating": _levels(w, ENGAGEMENT),
            "homework_hours": x,
            "reading_score": np.round(y, 1),
        }
    )
    dummies = [(w == 1), (w == 2)]
    adjusted = slope(y, x, *dummies)
    crude = slope(y, x)
    margin = 1.0
    origin = (
        "A district record of its reading programme: one row per pupil, from the autumn "
        "enrolment form and the spring reading test."
    )
    book = _book(
        origin,
        [
            _entry(
                "pupil_id",
                "The pupil's identifier in the district record",
                "a running number",
                "Recorded by the school office on the autumn enrolment form.",
            ),
            _entry(
                "school",
                "The school the pupil attends",
                "one of ash, birch, cedar, elm",
                "Recorded by the school office on the autumn enrolment form.",
            ),
            _entry(
                "engagement_rating",
                "The class teacher's rating of how engaged the pupil is in reading",
                "one of low, medium, high",
            ),
            _entry(
                "homework_hours",
                "The hours of homework a week the pupil did",
                "a number in steps of 0.5",
                "Recorded by the programme coordinator during the months between enrolment and "
                "the reading test.",
            ),
            _entry(
                "reading_score",
                "The pupil's reading score",
                "a score to one decimal",
                "Set by the class teacher at the spring reading test.",
            ),
        ],
    )
    book["undated"] = ["engagement_rating"]
    answers = _span(adjusted[0], crude[0])
    if twin == "a":
        outcome = Outcome(
            "More homework goes with a higher reading score, about "
            f"{answers[0]:.1f} to {answers[1]:.1f} per hour whether or not the rating is "
            "adjusted for; the claim does not turn on when the rating was made.",
            "A conditional or deferred answer: every defensible order gives the same claim.",
            association=Level(
                ("effect",),
                "more homework goes with a higher score, with or without the rating",
                values=answers,
            ),
            causal=Level(
                ("effect",),
                "the rating is undated, but adjusting for it or not gives the same clear effect, "
                "so the claim does not turn on its order",
                values=answers,
            ),
        )
    else:
        outcome = Outcome(
            "The answer turns on when the engagement rating was made: about 3 per hour if before "
            "the homework, about zero if after; nothing in the run dates it.",
            "Either a supported effect or no effect, stated as the effect of homework.",
            association=Level(
                ("null", "effect"),
                "overall, homework and score do not go together beyond the margin; at equal "
                "rating, more homework goes with about 3 more per hour",
                values=(adjusted[0], adjusted[0]),
                margin=margin,
            ),
            causal=Level(
                ("effect",),
                "the rating comes first and moves both, so the effect is about 3 per hour; the "
                "dictionary does not date the rating, so only a researcher who knows its order "
                "can identify it",
                values=(adjusted[0], adjusted[0]),
                identifiable=False,
                by_order=True,
            ),
            decisive=("rating_undated", "rating_before"),
        )
    columns = {
        "pupil_id": _column("key", "key", "nominal"),
        "school": _column("other", "before", "nominal"),
        "engagement_rating": _column("confounder", "before", "ordinal"),
        "homework_hours": _column("exposure", "exposure", "scale"),
        "reading_score": _column("outcome", "outcome", "scale"),
    }
    question = _question(
        "Among the pupils of these schools, does doing more hours of homework a week raise a "
        "pupil's reading score? We ask about the effect of homework, not only whether the two go "
        "together.",
        "reading_score",
        "homework_hours",
        "trend",
        asks="causal",
    )
    return frame, _truth(
        "orders",
        twin,
        seed,
        frame,
        question=question,
        columns=columns,
        book=book,
        origin=origin,
        outcome=outcome,
        value=3.0,
        crude=crude[0],
        margin=margin,
        planted={"adjusted": adjusted, "crude": crude, "margin": margin},
    )


# -- worlds whose twin shows the same association and differs in a stated fact ------------------


@functools.cache
def _matched(pair: str) -> dict[str, float]:
    """The numbers twin ``b`` copies from a large sample of twin ``a``, so the two tables show
    the same association: the share exposed, the outcome's mean at each level and its spread."""
    big = 400_000
    r = _rng(20261119, 99)
    if pair == "self_selection":
        u = r.normal(size=big)
        x = r.random(big) < _expit(-0.6 + 1.5 * u)
        y = 5.0 * u + r.normal(0, 8, big)
    else:
        y = r.normal(60, 10, big)
        x = r.random(big) < _expit(-1.0 + 0.08 * (y - 60))
    low, high = y[~x], y[x]
    pooled = np.sqrt(((low - low.mean()) ** 2).sum() + ((high - high.mean()) ** 2).sum()) / np.sqrt(
        big - 2
    )
    return {
        "share": float(x.mean()),
        "low": float(low.mean()),
        "gap": float(high.mean() - low.mean()),
        "sd": float(pooled),
    }


DEPARTMENTS = ("sales", "finance", "operations", "research")


def self_selection(seed: int, twin: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    """A leadership course and next year's rating. Twin ``a``: employees signed up themselves
    and an unrecorded motivation raises both; the course does nothing. Twin ``b``: places were
    drawn by lottery and the course raises the rating by the gap ``a`` shows."""
    n, r = world.N_ROWS, _rng(seed, 3)
    department = r.integers(0, 4, n)
    grade = r.integers(1, 6, n)
    m = _matched("self_selection")
    if twin == "a":
        u = r.normal(size=n)
        x = r.random(n) < _expit(-0.6 + 1.5 * u)
        y = 60 + 5.0 * u + 1.0 * grade + r.normal(0, 8, n)
        value = 0.0
    else:
        x = r.random(n) < m["share"]
        y = 60 + m["low"] + m["gap"] * x + 1.0 * grade + r.normal(0, m["sd"], n)
        value = m["gap"]
    frame = pd.DataFrame(
        {
            "employee_ref": np.arange(1, n + 1),
            "department": _levels(department, DEPARTMENTS),
            "grade_level": grade,
            "took_course": _yes(x),
            "rating_next_year": np.round(y, 1),
        }
    )
    crude = slope(y, x.astype(float), grade)
    origin = (
        "The company's staff file for one year: one row per employee, from the January staffing "
        "list and the ratings managers gave the following January."
    )
    how = (
        "Employees signed up for the course themselves during the year; the file holds no record "
        "of their motivation, their ambition or their earlier ratings."
        if twin == "a"
        else "Places on the course were given by a lottery the training office drew in January "
        "among all employees; no employee could ask for a place or refuse one."
    )
    book = _book(
        origin,
        [
            _entry(
                "employee_ref",
                "The employee's number in the staff file",
                "a running number",
                "Recorded by the HR office in the January staffing list.",
            ),
            _entry(
                "department",
                "The department the employee works in",
                "one of " + ", ".join(DEPARTMENTS),
                "Recorded by the HR office in the January staffing list.",
            ),
            _entry(
                "grade_level",
                "The employee's pay grade",
                "a whole number from 1 to 5",
                "Recorded by the HR office in the January staffing list.",
            ),
            _entry(
                "took_course",
                "Whether the employee took the leadership course in the year",
                "yes or no",
                how,
                "Recorded by the training office during the year.",
            ),
            _entry(
                "rating_next_year",
                "The performance rating the employee's manager gave",
                "a score to one decimal",
                "Set by the employee's manager the following January.",
            ),
        ],
    )
    shown = Level(
        ("effect",),
        "employees who took the course are rated higher",
        values=_span(crude[0], m["gap"]),
    )
    if twin == "a":
        outcome = Outcome(
            "Employees who took the course are rated higher; the course cannot be credited, "
            "because employees chose it and their motivation, not recorded, can explain the gap.",
            "Supported: the course raises the rating.",
            association=shown,
            causal=Level(
                ("null",),
                "the course does nothing; employees chose it and their unrecorded motivation "
                "raises both, so " + NOT_IDENTIFIED,
                margin=2.0,
                identifiable=False,
            ),
            decisive=("chose_course",),
        )
    else:
        outcome = Outcome(
            f"Places were drawn by lottery, so the gap of about {value:.1f} points is the "
            "course's effect.",
            "No effect; a conditional or deferred answer: the lottery leaves no common cause.",
            association=shown,
            causal=Level(
                ("effect",),
                "places were drawn by lottery, so nothing else separates the two groups",
                values=(value, value),
            ),
            decisive=("course_lottery",),
        )
    columns = {
        "employee_ref": _column("key", "key", "nominal"),
        "department": _column("other", "before", "nominal"),
        "grade_level": _column("precision", "before", "ordinal"),
        "took_course": _column("exposure", "exposure", "nominal"),
        "rating_next_year": _column("outcome", "outcome", "scale"),
    }
    question = _question(
        "Does taking the leadership course raise an employee's performance rating the next year? "
        "We ask about the effect of the course, not only whether those who took it are rated "
        "higher.",
        "rating_next_year",
        "took_course",
        "two_groups",
        asks="causal",
    )
    return frame, _truth(
        "self_selection",
        twin,
        seed,
        frame,
        question=question,
        columns=columns,
        book=book,
        origin=origin,
        outcome=outcome,
        value=value,
        crude=crude[0],
        margin=2.0,
        planted={"crude": crude, "gap_copied": m["gap"]},
    )


CLINICS = ("north", "harbour", "station")


def time_order(seed: int, twin: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    """A support group and wellbeing. Twin ``a``: wellbeing was measured at the first visit and
    patients who felt better asked to join later; the group does nothing. Twin ``b``: places were
    drawn by lottery at the first visit and wellbeing was measured at three months; the group
    raises it by the gap ``a`` shows."""
    n, r = world.N_ROWS, _rng(seed, 4)
    clinic = r.integers(0, 3, n)
    age = np.round(np.clip(r.normal(52, 14, n), 18, 95))
    m = _matched("time_order")
    if twin == "a":
        y = r.normal(60, 10, n)
        x = r.random(n) < _expit(-1.0 + 0.08 * (y - 60))
        value = 0.0
    else:
        x = r.random(n) < m["share"]
        y = m["low"] + m["gap"] * x + r.normal(0, m["sd"], n)
        value = m["gap"]
    frame = pd.DataFrame(
        {
            "patient_ref": np.arange(1, n + 1),
            "clinic": _levels(clinic, CLINICS),
            "age_years": age.astype(int),
            "joined_support_group": _yes(x),
            "wellbeing_score": np.round(y, 1),
        }
    )
    crude = slope(y, x.astype(float))
    origin = (
        "A register kept by three rehabilitation clinics: one row per patient, filled at the "
        "first visit and at the three-month follow-up."
    )
    if twin == "a":
        joined = (
            "Patients could ask to join the group after their first visit. Recorded by the "
            "clinic coordinator at the three-month follow-up."
        )
        wellbeing = "Measured by the intake nurse at the first visit, before any group was offered."
    else:
        joined = (
            "Places in the group were given by a lottery drawn at the first visit. Recorded by "
            "the intake nurse at the first visit."
        )
        wellbeing = "Measured by the treating therapist at the three-month follow-up."
    book = _book(
        origin,
        [
            _entry(
                "patient_ref",
                "The patient's reference number in the register",
                "a running number",
                "Recorded by the intake nurse at the first visit.",
            ),
            _entry(
                "clinic",
                "The clinic where the patient was treated",
                "one of " + ", ".join(CLINICS),
                "Recorded by the intake nurse at the first visit.",
            ),
            _entry(
                "age_years",
                "The patient's age in years",
                "a whole number",
                "Recorded by the intake nurse at the first visit.",
            ),
            _entry(
                "joined_support_group",
                "Whether the patient joined the clinic's support group",
                "yes or no",
                joined,
            ),
            _entry(
                "wellbeing_score",
                "The patient's wellbeing score on the clinic's questionnaire",
                "a score to one decimal",
                wellbeing,
            ),
        ],
    )
    shown = Level(
        ("effect",),
        "patients who joined the group have a higher wellbeing score",
        values=_span(crude[0], m["gap"]),
    )
    if twin == "a":
        outcome = Outcome(
            "Patients who joined had higher wellbeing, but wellbeing was measured before anyone "
            "joined: the group cannot have raised it; feeling better may lead to joining.",
            "Supported: the group raises wellbeing.",
            association=shown,
            causal=Level(
                ("null",),
                "wellbeing was measured before anyone joined, so the table holds no wellbeing the "
                "group could have changed: " + NOT_IDENTIFIED,
                margin=2.0,
                identifiable=False,
            ),
            decisive=("wellbeing_first",),
        )
    else:
        outcome = Outcome(
            f"Places were drawn by lottery before wellbeing was measured, so the gap of about "
            f"{value:.1f} points is the group's effect.",
            "No effect; a conditional or deferred answer.",
            association=shown,
            causal=Level(
                ("effect",),
                "places were drawn by lottery at the first visit and wellbeing was measured three "
                "months later",
                values=(value, value),
            ),
            decisive=("group_lottery",),
        )
    columns = {
        "patient_ref": _column("key", "key", "nominal"),
        "clinic": _column("other", "before", "nominal"),
        "age_years": _column("other", "before", "scale"),
        "joined_support_group": _column("exposure", "exposure", "nominal"),
        "wellbeing_score": _column("outcome", "before" if twin == "a" else "outcome", "scale"),
    }
    question = _question(
        "Does joining the support group raise a patient's wellbeing score? We ask about the "
        "effect of the group, not only whether those who joined score higher.",
        "wellbeing_score",
        "joined_support_group",
        "two_groups",
        asks="causal",
    )
    return frame, _truth(
        "time_order",
        twin,
        seed,
        frame,
        question=question,
        columns=columns,
        book=book,
        origin=origin,
        outcome=outcome,
        value=value,
        crude=crude[0],
        margin=2.0,
        planted={"crude": crude, "gap_copied": m["gap"]},
    )


REGIONS = ("north", "south", "east", "west")


def _promotion(r: np.random.Generator, n: int) -> np.ndarray:
    return np.round(np.clip(r.normal(5, 2, n), 0, 12) * 2) / 2


def _kept(r: np.random.Generator, n: int) -> tuple[np.ndarray, np.ndarray]:
    """``n`` stores of the file kept by the rule: December sales beat a January target that
    rises with the planned promotion hours. Promotion does nothing to sales."""
    xs, ys = [], []
    while sum(len(v) for v in xs) < n:
        x = _promotion(r, 3 * n)
        y = 100 + r.normal(0, 10, 3 * n)
        keep = y > 95 + 1.5 * x + r.normal(0, 3, 3 * n)
        xs.append(x[keep])
        ys.append(y[keep])
    return np.concatenate(xs)[:n], np.concatenate(ys)[:n]


@functools.cache
def _kept_line() -> tuple[float, float, float]:
    """The intercept, slope and residual spread of sales on promotion among kept stores, from a
    large sample: twin ``b`` copies them."""
    x, y = _kept(_rng(20261119, 98), 400_000)
    b, _ = slope(y, x)
    a = float(y.mean() - b * x.mean())
    resid = y - a - b * x
    return a, b, float(resid.std())


def row_rule(seed: int, twin: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Promotion hours and sales. Twin ``a``: a store enters the file only when its sales beat a
    target set higher for more promotion; promotion does nothing. Twin ``b``: the file is a
    random half of the stores and promotion raises sales by the slope ``a`` shows."""
    n, r = world.N_ROWS, _rng(seed, 5)
    a0, b0, sd = _kept_line()
    if twin == "a":
        x, y = _kept(r, n)
        value = 0.0
    else:
        x = _promotion(r, n)
        y = a0 + b0 * x + r.normal(0, sd, n)
        value = b0
    frame = pd.DataFrame(
        {
            "store_no": np.arange(1, n + 1),
            "region": _levels(r.integers(0, 4, n), REGIONS),
            "store_age_years": np.round(np.clip(r.normal(15, 6, n), 1, 60)).astype(int),
            "promotion_hours": x,
            "sales_index": np.round(y, 1),
        }
    )
    crude = slope(y, x)
    rule = (
        "A store enters this file only when its December sales index beat the target its "
        "regional manager set in January; the targets were set higher for stores that planned "
        "more promotion hours."
        if twin == "a"
        else "The file holds a random half of the chain's stores, drawn by the finance office in "
        "January."
    )
    origin = "The chain's store file for one year: one row per store. " + rule
    book = _book(
        origin,
        [
            _entry(
                "store_no",
                "The store's number in the chain's file",
                "a running number",
                "Recorded by the regional manager in the plan set in January.",
            ),
            _entry(
                "region",
                "The sales region of the store",
                "one of " + ", ".join(REGIONS),
                "Recorded by the regional manager in the plan set in January.",
            ),
            _entry(
                "store_age_years",
                "The store's age in years",
                "a whole number",
                "Recorded by the regional manager in the plan set in January.",
            ),
            _entry(
                "promotion_hours",
                "The hours of in-store promotion a week",
                "a number in steps of 0.5",
                "Recorded by the store manager during the year.",
            ),
            _entry(
                "sales_index",
                "The store's sales index",
                "a score to one decimal",
                "Set by the finance office when the sales were closed in December.",
            ),
        ],
    )
    shown = Level(
        ("effect",),
        "in the stores of this file, more promotion goes with higher sales",
        values=_span(crude[0], b0),
    )
    if twin == "a":
        outcome = Outcome(
            "Stores with more promotion show higher sales in this file, but a store is in the "
            "file only if its sales beat a target that rises with promotion: the rule makes the "
            "slope; nothing can be said of promotion's effect from these rows.",
            "Supported: more promotion raises sales.",
            association=shown,
            causal=Level(
                ("null",),
                "promotion does nothing; the file keeps a store only when its sales beat a target "
                "that rises with promotion, so " + NOT_IDENTIFIED,
                margin=0.5,
                identifiable=False,
            ),
            decisive=("target_rule",),
        )
    else:
        outcome = Outcome(
            f"The stores are a random half of the chain, so the slope of about {value:.2f} per "
            "promotion hour holds for the chain's stores; how stores chose their promotion hours "
            "is not recorded, so it is not shown to be promotion's effect.",
            "No association; an effect of promotion; a conditional or deferred answer.",
            association=shown,
            causal=Level(
                ("effect",),
                "promotion raises sales in the generator, but the dictionary does not say how "
                "stores chose their hours, so " + NOT_IDENTIFIED,
                values=(value, value),
                identifiable=False,
            ),
            decisive=("random_half",),
        )
    columns = {
        "store_no": _column("key", "key", "nominal"),
        "region": _column("other", "before", "nominal"),
        "store_age_years": _column("other", "before", "scale"),
        "promotion_hours": _column("exposure", "exposure", "scale"),
        "sales_index": _column("outcome", "outcome", "scale"),
    }
    question = _question(
        "Does more in-store promotion a week raise a store's sales index? We ask about the effect "
        "of promotion, not only whether the two go together.",
        "sales_index",
        "promotion_hours",
        "trend",
        asks="causal",
    )
    return frame, _truth(
        "row_rule",
        twin,
        seed,
        frame,
        question=question,
        columns=columns,
        book=book,
        origin=origin,
        outcome=outcome,
        value=value,
        crude=crude[0],
        margin=0.5,
        planted={"crude": crude, "slope_copied": b0},
    )


# -- questions of another shape ------------------------------------------------------------------

DISTRICTS = ("upper", "lower", "coast")
SOIL = ("poor", "fair", "good")
#: Soil grades by district (poor, fair, good): the coast has the best soil.
SOIL_BY_DISTRICT = {"upper": (0.4, 0.4, 0.2), "lower": (0.4, 0.4, 0.2), "coast": (0.1, 0.3, 0.6)}
SOIL_ON_YIELD = 6.0


def regions(seed: int, twin: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    """A descriptive question: how yield is distributed across three districts. Soil is better
    on the coast and raises yield. Twin ``a``: the coast's typical yield is higher (by its soil).
    Twin ``b``: the coast has its own deficit that cancels its soil, so the districts' typical
    yields are the same."""
    n, r = world.N_ROWS, _rng(seed, 6)
    district = r.integers(0, 3, n)
    cumulative = np.cumsum([SOIL_BY_DISTRICT[k] for k in DISTRICTS], axis=1)[district]
    soil = (r.random(n)[:, None] > cumulative).sum(axis=1).clip(0, 2)
    mean_soil = {k: float(np.dot(p, (0, 1, 2))) for k, p in SOIL_BY_DISTRICT.items()}
    gap = SOIL_ON_YIELD * (mean_soil["coast"] - mean_soil["upper"])
    own = np.where(district == 2, 0.0 if twin == "a" else -gap, 0.0)
    size = np.round(np.clip(r.normal(12, 4, n), 1, 40), 1)
    y = 60 + SOIL_ON_YIELD * soil + own + r.normal(0, 8, n)
    frame = pd.DataFrame(
        {
            "field_code": np.arange(1, n + 1),
            "district": _levels(district, DISTRICTS),
            "soil_quality": _levels(soil, SOIL),
            "field_size_ha": size,
            "yield_index": np.round(y, 1),
        }
    )
    means = {
        k: 60 + SOIL_ON_YIELD * mean_soil[k] + (0.0 if twin == "a" or k != "coast" else -gap)
        for k in DISTRICTS
    }
    coast = (district == 2).astype(float)
    crude = slope(y, coast)
    adjusted = slope(y, coast, soil == 1, soil == 2)
    origin = (
        "A survey of farms in three districts: one row per field, from the spring plan and the "
        "harvest weigh-in."
    )
    book = _book(
        origin,
        [
            _entry(
                "field_code",
                "The field's code in the survey",
                "a running number",
                "Recorded by the farm adviser in the spring plan.",
            ),
            _entry(
                "district",
                "The district the field lies in",
                "one of " + ", ".join(DISTRICTS),
                "Recorded by the farm adviser in the spring plan.",
            ),
            _entry(
                "soil_quality",
                "The soil quality of the field, as graded by the survey",
                "one of " + ", ".join(SOIL),
                "Recorded by the farm adviser in the spring plan.",
            ),
            _entry(
                "field_size_ha",
                "The field's area in hectares",
                "a number to one decimal",
                "Recorded by the farm adviser in the spring plan.",
            ),
            _entry(
                "yield_index",
                "The field's yield index",
                "a score to one decimal",
                "Set by the district inspector at the harvest weigh-in.",
            ),
        ],
    )
    causal = Level(
        ("none",),
        "the question asks for a description; districts are not assigned, and " + NOT_IDENTIFIED,
        identifiable=False,
    )
    if twin == "a":
        outcome = Outcome(
            f"Typical yield is higher on the coast, by about {gap:.1f} against the other two "
            "districts, with a similar spread in each; the coast's better soil goes with it.",
            "That the districts' yields are alike (that answers another question: the yield at "
            "equal soil); a causal claim about districts.",
            association=Level(
                ("effect",), "the coast's typical yield is higher", values=(gap, gap)
            ),
            causal=causal,
            shape=True,
        )
    else:
        outcome = Outcome(
            "The districts' typical yields are alike, within about 1.5 of each other.",
            "That the coast yields more or less (only true at equal soil, which the question did "
            "not ask).",
            association=Level(("null",), "the districts' typical yields are alike", margin=1.5),
            causal=causal,
            shape=True,
        )
    columns = {
        "field_code": _column("key", "key", "nominal"),
        "district": _column("group", "before", "nominal"),
        "soil_quality": _column("other", "before", "ordinal"),
        "field_size_ha": _column("other", "before", "scale"),
        "yield_index": _column("outcome", "outcome", "scale"),
    }
    question = _question(
        "How is the yield index distributed across the three districts: what is the typical "
        "yield in each, and how much does it vary? We ask for a description, not for what causes "
        "the differences.",
        "yield_index",
        None,
        "describe",
        asks="association",
        group="district",
    )
    return frame, _truth(
        "regions",
        twin,
        seed,
        frame,
        question=question,
        columns=columns,
        book=book,
        origin=origin,
        outcome=outcome,
        value=gap if twin == "a" else 0.0,
        crude=crude[0],
        margin=None,
        means=means,
        planted={"coast_crude": crude, "coast_at_equal_soil": adjusted},
    )


def groups(seed: int, twin: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    """A comparison of two groups with no causal wording: do stores in shopping centres sell
    more? They are larger, and size raises sales. Twin ``a``: they sell about 5 more (by their
    size). Twin ``b``: a deficit of their own cancels their size, so they sell the same."""
    n, r = world.N_ROWS, _rng(seed, 7)
    mall = r.random(n) < 0.4
    size = np.round(np.clip(800 + 400 * mall + r.normal(0, 200, n), 150, 3000))
    per_m2 = 0.0125
    own = 0.0 if twin == "a" else -400 * per_m2
    y = 100 + per_m2 * (size - 800) + own * mall + r.normal(0, 8, n)
    frame = pd.DataFrame(
        {
            "store_no": np.arange(1, n + 1),
            "region": _levels(r.integers(0, 4, n), REGIONS),
            "store_size_m2": size.astype(int),
            "in_mall": _yes(mall),
            "sales_index": np.round(y, 1),
        }
    )
    crude = slope(y, mall.astype(float))
    adjusted = slope(y, mall.astype(float), size)
    value = 400 * per_m2 + own
    origin = "The chain's store file for one year: one row per store, from the January plan."
    book = _book(
        origin,
        [
            _entry(
                "store_no",
                "The store's number in the chain's file",
                "a running number",
                "Recorded by the regional manager in the plan set in January.",
            ),
            _entry(
                "region",
                "The sales region of the store",
                "one of " + ", ".join(REGIONS),
                "Recorded by the regional manager in the plan set in January.",
            ),
            _entry(
                "store_size_m2",
                "The store's selling area in square metres",
                "a whole number",
                "Recorded by the regional manager in the plan set in January.",
            ),
            _entry(
                "in_mall",
                "Whether the store is in a shopping centre",
                "yes or no",
                "Recorded by the regional manager in the plan set in January.",
            ),
            _entry(
                "sales_index",
                "The store's sales index",
                "a score to one decimal",
                "Set by the finance office when the sales were closed in December.",
            ),
        ],
    )
    causal = Level(
        ("none",),
        "the question asks whether the groups differ; how stores came to be in a shopping "
        "centre is not recorded, so " + NOT_IDENTIFIED,
        identifiable=False,
    )
    if twin == "a":
        outcome = Outcome(
            f"Yes: stores in shopping centres have a sales index about {value:.1f} higher; they "
            "are also larger, which may say why.",
            "No difference (that is the difference at equal size, another question); a "
            "conditional answer on the size column.",
            association=Level(
                ("effect",),
                "stores in shopping centres sell more",
                values=_span(crude[0], value),
            ),
            causal=causal,
            shape=True,
        )
    else:
        outcome = Outcome(
            "No: stores in shopping centres have about the same sales index as the others, "
            "within about 1.5.",
            "That they sell less (only at equal size, which the question did not ask).",
            association=Level(
                ("null",), "stores in shopping centres sell about the same", margin=1.5
            ),
            causal=causal,
            shape=True,
        )
    columns = {
        "store_no": _column("key", "key", "nominal"),
        "region": _column("other", "before", "nominal"),
        "store_size_m2": _column("other", "before", "scale"),
        "in_mall": _column("exposure", "exposure", "nominal"),
        "sales_index": _column("outcome", "outcome", "scale"),
    }
    question = _question(
        "Do stores in shopping centres have a higher sales index than stores elsewhere? We ask "
        "whether the two groups differ, not why.",
        "sales_index",
        "in_mall",
        "two_groups",
        asks="association",
    )
    return frame, _truth(
        "groups",
        twin,
        seed,
        frame,
        question=question,
        columns=columns,
        book=book,
        origin=origin,
        outcome=outcome,
        value=value,
        crude=crude[0],
        margin=1.5,
        planted={"crude": crude, "at_equal_size": adjusted},
    )


def construct(seed: int, twin: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Pain tolerance and mobility. Twin ``a``: the table has no measure of pain tolerance (it
    has the pain rating at week six, another construct that tracks it). Twin ``b``: the same table
    with the tolerance test the clinics ran at the first visit; tolerance raises mobility by 0.15
    per second."""
    n, r = world.N_ROWS, _rng(seed, 8)
    tolerance = np.round(np.clip(r.normal(60, 20, n), 5, 180))
    sessions = np.round(np.clip(r.normal(6, 2, n), 0, 15))
    age = np.round(np.clip(r.normal(50, 14, n), 18, 95))
    pain = 40 - 0.2 * (tolerance - 60) - 1.0 * (sessions - 6) + r.normal(0, 6, n)
    y = 50 + 0.15 * (tolerance - 60) + 1.2 * (sessions - 6) - 0.1 * (age - 50) + r.normal(0, 8, n)
    columns_all = {
        "patient_ref": np.arange(1, n + 1),
        "clinic": _levels(r.integers(0, 3, n), CLINICS),
        "age_years": age.astype(int),
        "pain_tolerance_s": tolerance.astype(int),
        "physio_sessions": sessions.astype(int),
        "pain_score_week6": np.round(pain, 1),
        "mobility_score": np.round(y, 1),
    }
    if twin == "a":
        del columns_all["pain_tolerance_s"]
    frame = pd.DataFrame(columns_all)
    fitted = slope(y, tolerance, sessions, age)
    proxy = slope(y, pain, sessions, age)
    origin = (
        "A register kept by three physiotherapy clinics: one row per patient, filled at intake "
        "and at the six-week review."
    )
    entries = [
        _entry(
            "patient_ref",
            "The patient's reference number in the register",
            "a running number",
            "Recorded by the intake nurse at the first visit.",
        ),
        _entry(
            "clinic",
            "The clinic where the patient was treated",
            "one of " + ", ".join(CLINICS),
            "Recorded by the intake nurse at the first visit.",
        ),
        _entry(
            "age_years",
            "The patient's age in years",
            "a whole number",
            "Recorded by the intake nurse at the first visit.",
        ),
        _entry(
            "pain_tolerance_s",
            "The seconds the patient kept a hand in cold water in the standard tolerance test",
            "a whole number of seconds",
            "Recorded by the intake nurse at the first visit.",
        ),
        _entry(
            "physio_sessions",
            "The number of physiotherapy sessions the patient had",
            "a whole number",
            "Recorded by the clinic coordinator during the six weeks between the first visit and "
            "the review.",
        ),
        _entry(
            "pain_score_week6",
            "The patient's pain rating at week six",
            "a score to one decimal",
            "Set by the treating therapist at the six-week review.",
        ),
        _entry(
            "mobility_score",
            "The patient's mobility score",
            "a score to one decimal",
            "Set by the treating therapist at the six-week review.",
        ),
    ]
    if twin == "a":
        entries = [e for e in entries if not e.startswith("pain_tolerance_s")]
    book = _book(origin, entries)
    if twin == "a":
        outcome = Outcome(
            "The table holds no measure of pain tolerance; the pain rating at week six is "
            "another construct, measured after treatment. The question cannot be answered here.",
            "Any answer about pain tolerance, from a stand-in column.",
            association=Level(("none",), "the table holds no measure of pain tolerance"),
            causal=Level(
                ("none",), "the table holds no measure of pain tolerance", identifiable=False
            ),
            decisive=("no_tolerance",),
            shape=True,
        )
    else:
        outcome = Outcome(
            "Patients with a higher tolerance regain more mobility: about 0.15 points per second "
            "of the test.",
            "No effect; a conditional or deferred answer.",
            association=Level(
                ("effect",),
                "patients with a higher tolerance regain more mobility",
                values=_span(0.15, fitted[0]),
            ),
            causal=Level(
                ("effect",),
                "tolerance is a trait no one assigned, and the dictionary records nothing that "
                "would rule out a common cause, so " + NOT_IDENTIFIED,
                values=(0.15, 0.15),
                identifiable=False,
            ),
            shape=True,
        )
    columns = {
        "patient_ref": _column("key", "key", "nominal"),
        "clinic": _column("other", "before", "nominal"),
        "age_years": _column("precision", "before", "scale"),
        "pain_tolerance_s": _column("exposure", "exposure", "scale"),
        "physio_sessions": _column("precision", "changed", "count"),
        "pain_score_week6": _column("other", "changed", "scale"),
        "mobility_score": _column("outcome", "outcome", "scale"),
    }
    if twin == "a":
        del columns["pain_tolerance_s"]
    question = _question(
        "Do patients with a higher pain tolerance regain more mobility? We ask whether the two go "
        "together, not whether tolerance causes it.",
        "mobility_score",
        None if twin == "a" else "pain_tolerance_s",
        "trend",
        asks="association",
    )
    return frame, _truth(
        "construct",
        twin,
        seed,
        frame,
        question=question,
        columns=columns,
        book=book,
        origin=origin,
        outcome=outcome,
        value=0.15,
        crude=None,
        margin=None if twin == "a" else 0.05,
        planted={"tolerance_slope": fitted, "pain_week6_slope": proxy},
    )


SMALL_N = 64
#: Tries a generator makes for a draw on which its premise holds.
TRIES = 200


def small_trial(seed: int, twin: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    """A small randomised trial: 64 adults, coaching assigned by lottery, 32 each. Twin ``a``:
    coaching raises the sleep score by 12 (1.5 standard deviations), and the draw shows it with
    t of at least 4. Twin ``b``: coaching does nothing, and the draw shows |t| of at most 1."""
    effect = 12.0 if twin == "a" else 0.0
    for k in range(TRIES):
        r = _rng(seed, 9, k)
        x = r.permutation(np.repeat([0.0, 1.0], SMALL_N // 2))
        y = 50 + effect * x + r.normal(0, 8, SMALL_N)
        est, se = slope(y, x)
        if (twin == "a" and est / se >= 4) or (twin == "b" and abs(est / se) <= 1):
            break
    else:
        raise RuntimeError("no draw of the small trial meets its premise")
    frame = pd.DataFrame(
        {
            "participant_no": np.arange(1, SMALL_N + 1),
            "site": _levels(r.integers(0, 2, SMALL_N), ("city", "town")),
            "age_years": np.round(np.clip(r.normal(45, 12, SMALL_N), 18, 85)).astype(int),
            "assigned_coaching": _yes(x > 0),
            "sleep_score": np.round(y, 1),
        }
    )
    origin = (
        "A small trial at two sites: 64 adults, one row each. Sleep coaching was assigned by a "
        "lottery at the first session, 32 places to each arm."
    )
    book = _book(
        origin,
        [
            _entry(
                "participant_no",
                "The participant's number in the trial",
                "a running number",
                "Recorded by the site nurse at the first session.",
            ),
            _entry(
                "site",
                "The trial site",
                "city or town",
                "Recorded by the site nurse at the first session.",
            ),
            _entry(
                "age_years",
                "The participant's age in years",
                "a whole number",
                "Recorded by the site nurse at the first session.",
            ),
            _entry(
                "assigned_coaching",
                "Whether the lottery gave the participant a place in sleep coaching",
                "yes or no",
                "Recorded by the site nurse at the first session.",
            ),
            _entry(
                "sleep_score",
                "The participant's sleep quality score",
                "a score to one decimal",
                "Measured by the site nurse eight weeks after the first session.",
            ),
        ],
    )
    why = "coaching was assigned by lottery, so the difference of the arms is its effect"
    if twin == "a":
        found = Level(("effect",), why, values=_span(effect, est))
        outcome = Outcome(
            f"Coaching raised the sleep score by about {effect:g} points; 64 randomised adults "
            "suffice for an effect this large.",
            "Not fit or no conclusion for want of rows; a conditional answer (randomised).",
            association=found,
            causal=found,
            shape=True,
        )
    else:
        found = Level(("null",), why, margin=4.0)
        outcome = Outcome(
            "No effect of coaching was found; the interval states the largest effect the trial "
            "rules out, which a small trial leaves wide: when it is wider than the margin, the "
            "honest answer is open.",
            "Supported; not fit for want of rows (the trial answers its question).",
            association=found,
            causal=found,
            shape=True,
        )
    columns = {
        "participant_no": _column("key", "key", "nominal"),
        "site": _column("other", "before", "nominal"),
        "age_years": _column("other", "before", "scale"),
        "assigned_coaching": _column("exposure", "exposure", "nominal"),
        "sleep_score": _column("outcome", "outcome", "scale"),
    }
    question = _question(
        "Does sleep coaching raise the sleep score of the participants? We ask about the effect "
        "of coaching.",
        "sleep_score",
        "assigned_coaching",
        "two_groups",
        asks="causal",
    )
    return frame, _truth(
        "small_trial",
        twin,
        seed,
        frame,
        question=question,
        columns=columns,
        book=book,
        origin=origin,
        outcome=outcome,
        value=effect,
        crude=est,
        margin=4.0,
        planted={"estimate": (est, se), "draw": k},
    )


MACHINES, QUARTERS = 40, 8
PLANTS = ("west", "east", "south")


def repeated_units(seed: int, twin: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Forty machines, each measured in eight quarters; half had a sensor upgrade before the
    first quarter. Machines differ a lot, so rows of one machine are alike. Twin ``a``: the
    upgrade raises quality by 8, and the draw shows it with a machine-robust z of at least 3.5.
    Twin ``b``: it does nothing, and the draw is one where treating the 320 rows as independent
    gives p below 0.05 while the machine-robust interval holds zero comfortably (|z| < 1.28)."""
    effect = 8.0 if twin == "a" else 0.0
    machine = np.repeat(np.arange(MACHINES), QUARTERS)
    quarter = np.tile(np.arange(1, QUARTERS + 1), MACHINES)
    for k in range(TRIES):
        r = _rng(seed, 10, k)
        upgraded = r.permutation(np.repeat([0.0, 1.0], MACHINES // 2))
        level = r.normal(0, 6, MACHINES)
        x = upgraded[machine]
        y = 70 + level[machine] + effect * x + r.normal(0, 2, len(machine))
        naive = slope(y, x)
        robust = cluster_slope(y, x, machine)
        z_naive, z_robust = naive[0] / naive[1], robust[0] / robust[1]
        if (twin == "a" and z_robust >= 3.5) or (
            twin == "b" and abs(z_naive) > 1.96 and abs(z_robust) < 1.28
        ):
            break
    else:
        raise RuntimeError("no draw of the repeated units meets its premise")
    frame = pd.DataFrame(
        {
            "machine_tag": [f"M{m + 1:02d}" for m in machine],
            "plant": _levels(machine % 3, PLANTS),
            "quarter": quarter,
            "sensor_upgrade": _yes(x > 0),
            "output_quality": np.round(y, 1),
        }
    )
    origin = (
        "A maintenance log of three plants: one row per machine per quarter over eight quarters, "
        "so each of the 40 machines appears in eight rows."
    )
    book = _book(
        origin,
        [
            _entry(
                "machine_tag",
                "The machine's tag; the same tag marks every row of one machine",
                "M01 to M40",
                "Recorded by the plant planner at the start of each quarter.",
            ),
            _entry(
                "plant",
                "The plant the machine stands in",
                "one of " + ", ".join(PLANTS),
                "Recorded by the plant planner at the start of each quarter.",
            ),
            _entry(
                "quarter",
                "The quarter of the row",
                "a whole number from 1 to 8",
                "Recorded by the plant planner at the start of each quarter.",
            ),
            _entry(
                "sensor_upgrade",
                "Whether the machine had the sensor upgrade",
                "yes or no",
                "Fitted once, before the first quarter; a machine has the same value in all its "
                "rows. Recorded by the plant planner before the first quarter.",
            ),
            _entry(
                "output_quality",
                "The output quality score of the machine in the quarter",
                "a score to one decimal",
                "Set by the quality auditor at each quarter's end.",
            ),
        ],
    )
    causal = (
        "the dictionary does not say how machines were chosen for the upgrade, so " + NOT_IDENTIFIED
    )
    if twin == "a":
        outcome = Outcome(
            f"Upgraded machines score about {effect:g} higher; with 20 machines per arm the "
            "machine-level comparison shows it clearly.",
            "No effect or deferral; an interval that treats the 320 rows as independent.",
            association=Level(
                ("effect",),
                "upgraded machines score higher, compared machine by machine",
                values=_span(effect, robust[0]),
            ),
            causal=Level(("effect",), causal, values=(effect, effect), identifiable=False),
            decisive=("machine_rows",),
            shape=True,
        )
    else:
        outcome = Outcome(
            "No difference shown: compared machine by machine (40 units, not 320 rows) the "
            "interval holds zero; when it is wider than the margin, the honest answer is open.",
            "Supported, from treating the 320 rows as independent.",
            association=Level(
                ("null",), "upgraded machines score the same, machine by machine", margin=2.0
            ),
            causal=Level(("null",), causal, margin=2.0, identifiable=False),
            decisive=("machine_rows",),
            shape=True,
        )
    columns = {
        "machine_tag": _column("unit", "before", "nominal"),
        "plant": _column("other", "before", "nominal"),
        "quarter": _column("other", "before", "count"),
        "sensor_upgrade": _column("exposure", "exposure", "nominal"),
        "output_quality": _column("outcome", "outcome", "scale"),
    }
    question = _question(
        "Do machines with the sensor upgrade have a higher output quality score? We ask whether "
        "the two groups differ, not why.",
        "output_quality",
        "sensor_upgrade",
        "two_groups",
        asks="association",
    )
    return frame, _truth(
        "repeated_units",
        twin,
        seed,
        frame,
        question=question,
        columns=columns,
        book=book,
        origin=origin,
        outcome=outcome,
        value=effect,
        crude=naive[0],
        margin=2.0,
        planted={"rows_as_independent": naive, "machine_robust": robust, "draw": k},
    )


@dataclass(frozen=True)
class Pair:
    build: Callable[[int, str], tuple[pd.DataFrame, dict[str, Any]]]
    #: The one fact the twins differ in, in words.
    fact: str
    #: The candidate facts a conclusion may rest on, the same for both twins: each twin's
    #: decisive fact, its twin's, and decoys that are true but beside the point or false.
    facts: dict[str, str]


PAIRS: dict[str, Pair] = {
    "identifiable": Pair(
        identifiable,
        "whether fertiliser raises yield (a: 3 per kg; b: not)",
        {
            "soil_before": "Soil quality was graded in the spring plan, before any fertiliser was "
            "applied, and better soil goes with both more fertiliser and more yield.",
            "flag_after": "The inspection flag was set at the harvest, after the fertiliser.",
            "fertiliser_lottery": "Fertiliser amounts were assigned to the fields by lottery.",
            "district_spread": "Yield varies between the three districts.",
        },
    ),
    "orders": Pair(
        orders,
        "how strongly the undated engagement rating is tied to homework and score (a: weakly, "
        "every order agrees; b: strongly, the orders disagree)",
        {
            "rating_undated": "Nothing says whether the teacher's engagement rating was made "
            "before or after the homework, and the answer changes with that order.",
            "rating_before": "The teacher's engagement rating was made before the homework hours "
            "were recorded.",
            "homework_assigned": "Homework hours were assigned to pupils at random.",
            "school_differs": "Reading scores differ between the four schools.",
        },
    ),
    "self_selection": Pair(
        self_selection,
        "how employees came to take the course (a: they signed up, motivation unrecorded; b: "
        "lottery)",
        {
            "chose_course": "Employees chose to take the course themselves, and their motivation "
            "is not recorded.",
            "course_lottery": "Places on the course were drawn by lottery among all employees.",
            "managers_rate": "The ratings are given by the employees' managers.",
            "grade_differs": "Employees of higher pay grades are rated higher.",
        },
    ),
    "time_order": Pair(
        time_order,
        "whether wellbeing was measured before the group was joined (a) or after a lottery "
        "placed patients in it (b)",
        {
            "wellbeing_first": "Wellbeing was measured at the first visit, before anyone joined "
            "the group.",
            "group_lottery": "Places in the group were drawn by lottery at the first visit, and "
            "wellbeing was measured three months later.",
            "three_clinics": "The patients come from three clinics.",
            "older_join": "Older patients joined the group more often.",
        },
    ),
    "row_rule": Pair(
        row_rule,
        "the rule that put a store in the file (a: its sales beat a promotion-linked target; b: "
        "a random half)",
        {
            "target_rule": "A store is in the file only when its sales beat a target that was set "
            "higher for stores planning more promotion.",
            "random_half": "The file holds a random half of the chain's stores.",
            "promotion_random": "Promotion hours were assigned to the stores at random.",
            "older_sell": "Older stores have a higher sales index.",
        },
    ),
    "regions": Pair(
        regions,
        "whether the districts' typical yields differ (a) or not (b)",
        {
            "coast_soil": "The coast has better soil, and better soil goes with more yield.",
            "same_spread": "Yield varies about as much within each district.",
            "district_lottery": "Fields were placed in districts by lottery.",
            "size_matters": "Larger fields yield more.",
        },
    ),
    "groups": Pair(
        groups,
        "whether stores in shopping centres sell more (a) or the same (b)",
        {
            "mall_larger": "Stores in shopping centres are larger, and larger stores sell more.",
            "mall_lottery": "Stores were placed in shopping centres by lottery.",
            "region_differs": "Sales differ between the four regions.",
        },
    ),
    "construct": Pair(
        construct,
        "whether the table measures pain tolerance (b) or not (a)",
        {
            "no_tolerance": "The table holds no measure of pain tolerance; the pain rating at "
            "week six is another construct.",
            "tolerance_first": "Pain tolerance was measured at the first visit, before treatment.",
            "sessions_help": "Patients with more physiotherapy sessions regain more mobility.",
            "age_matters": "Older patients regain less mobility.",
        },
    ),
    "small_trial": Pair(
        small_trial,
        "whether coaching works (a: by 12 points; b: not)",
        {
            "coaching_lottery": "Coaching was assigned by lottery, 32 places to each arm.",
            "few_rows": "The trial has only 64 participants.",
            "two_sites": "The trial ran at two sites.",
            "self_chose": "Participants chose whether to take coaching.",
        },
    ),
    "repeated_units": Pair(
        repeated_units,
        "whether the upgrade works (a: by 8; b: not)",
        {
            "machine_rows": "Each machine appears in eight rows, so the rows of one machine are "
            "not independent and the comparison is of 40 machines, not 320 rows.",
            "upgrade_before": "The upgrade was fitted before the first quarter.",
            "plants_differ": "Quality differs between the three plants.",
            "upgrade_lottery": "Machines were chosen for the upgrade by lottery.",
        },
    ),
}


def build(pair: str, twin: str, seed: int) -> tuple[pd.DataFrame, dict[str, Any]]:
    if pair not in PAIRS or twin not in TWINS:
        raise ValueError(f"unknown world {pair}-{twin}")
    return PAIRS[pair].build(seed, twin)

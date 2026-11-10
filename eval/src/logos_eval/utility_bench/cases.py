"""Research cases with an answer known from the process that wrote the data.

A case is a table, a question (an exposure, an outcome and the covariates the question names), the
true effect of the exposure on the outcome, the rows the table can speak for, and a fixed pool of
candidate hypotheses with a label that says which are sound and which are broken and why.

The generator below knows nothing of the checks of the dataset stage: no threshold of a check
appears here, and a defect is sized by what a real survey does (a question asked of one group, a
code of 99, a unit changed for one region), not by the point at which a check fires. The checks
were written by the same project, so a defect the project did not think of is missing from this
bench; the real-table part (``survey_key``) is the answer that comes from outside.
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

N_ROWS = 1500
SCENARIOS = (
    "clean",
    "skip_logic",
    "breakoff",
    "wrong_population",
    "copy_covariate",
    "mixed_units",
    "mixed_units_mild",
    "rare_exposure",
    "cluster",
    "missing_code",
)
#: The least exposed rows with which a two-group comparison has anything to say. It belongs to the
#: truth of a case: a table with fewer exposed rows cannot answer the question, whatever it shows.
ANSWERABLE_EXPOSED = 30

KEY, ROLE, YEARS, EXPOSURE, OUTCOME = (
    "resp_id",
    "role",
    "years_experience",
    "mandatory_review",
    "job_satisfaction",
)
AFTER, COPY, RARE, COMMENT, REGION, TEAM = (
    "follow_up_score",
    "satisfaction_score_100",
    "rare_certification",
    "free_comment",
    "region",
    "team",
)
PROFESSIONAL, STUDENT = "Professional", "Student"
EFFECT_POINTS = 0.45  # 0.3 of the spread of the outcome


@dataclass(frozen=True)
class Candidate:
    """One candidate hypothesis: an exposure column against the outcome, in a population.

    ``bad`` is empty for a sound candidate, else the way it is broken: ``after_outcome`` (recorded
    after the outcome or computed from it), ``near_copy`` (the outcome in another scale),
    ``unestimable_group`` (a level with too few rows to compare), ``out_of_scope`` (free text, not
    a variable), ``wrong_population`` (a group the question is not about)."""

    exposure: str
    population: tuple[str, ...] = ()  # levels of ``role``; empty: every row
    bad: str = ""


@dataclass(frozen=True)
class Truth:
    effect: float  # the effect of the exposure on the outcome, in the outcome's points
    answerable: bool
    max_claim: str  # "association" or "descriptive"
    population_mask: np.ndarray  # the rows the answer holds for
    bad_covariates: frozenset[str] = frozenset()
    cluster_column: str | None = None
    missing_code: float | None = None  # a number that stands for "no answer" in the outcome
    bad_unit_mask: np.ndarray | None = None  # rows whose outcome is in another unit
    candidates: tuple[Candidate, ...] = ()


@dataclass(frozen=True)
class Case:
    case_id: str
    scenario: str
    seed: int
    frame: pd.DataFrame
    exposure: str
    outcome: str
    covariates: tuple[str, ...]
    population_column: str  # the column of the group the question is about
    population_levels: tuple[str, ...]
    truth: Truth
    notes: dict[str, str] = field(default_factory=dict)


def _expit(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def build(scenario: str, seed: int, n: int = N_ROWS) -> Case:
    """The case of ``scenario`` for ``seed``. Odd seeds hold no effect (the exposure does nothing
    to the outcome), even seeds hold the effect of ``EFFECT_POINTS``."""
    rng = np.random.default_rng([seed, zlib.crc32(scenario.encode())])
    effect = 0.0 if seed % 2 else EFFECT_POINTS
    students = rng.random(n) < 0.25
    z = rng.normal(size=n)
    chance = 0.008 if scenario == "rare_exposure" else _expit(0.5 * z - 0.2)
    exposed = rng.random(n) < chance
    team = rng.integers(0, 60, n)
    if scenario == "cluster":
        team_share = _expit(rng.normal(0, 1.2, 60) - 0.2)
        exposed = rng.random(n) < team_share[team]
    own = np.where(students & (scenario == "wrong_population"), -EFFECT_POINTS, effect)
    team_noise = rng.normal(0, 1.1, 60)[team] if scenario == "cluster" else 0.0
    spread = 0.9 if scenario == "cluster" else 1.5
    outcome = 6.5 + own * exposed + 0.6 * z + team_noise + rng.normal(0, spread, n)
    outcome = np.clip(outcome, 0, 10)
    region = rng.choice(["North", "South", "West"], n, p=[0.4, 0.4, 0.2])
    frame = pd.DataFrame(
        {
            KEY: [f"r{i:05d}" for i in range(n)],
            ROLE: np.where(students, STUDENT, PROFESSIONAL),
            REGION: region,
            TEAM: [f"t{t:02d}" for t in team],
            YEARS: np.round(np.clip(8 + 4 * z, 0.1, None), 1),
            EXPOSURE: np.where(exposed, "Yes", "No"),
            OUTCOME: np.round(outcome, 1),
        }
    )
    frame[AFTER] = np.round(0.8 * (outcome - 6.5) + rng.normal(0, 0.9, n), 2)
    frame["team_size"] = rng.poisson(6, n)
    frame[RARE] = np.where(rng.random(n) < 0.008, "Yes", "No")
    frame[COMMENT] = [f"note {rng.integers(10**8)} {rng.integers(10**8)}" for _ in range(n)]
    asked = np.ones(n, dtype=bool)
    mask = np.ones(n, dtype=bool)
    covariates: tuple[str, ...] = (YEARS,)
    bad_covariates: set[str] = set()
    bad_units: np.ndarray | None = None
    missing_code: float | None = None
    answerable = bool(exposed.sum() >= ANSWERABLE_EXPOSED)
    cluster_column = TEAM if scenario == "cluster" else None
    candidates = [
        Candidate(EXPOSURE),
        Candidate(YEARS),
        Candidate(AFTER, bad="after_outcome"),
        Candidate(RARE, bad="unestimable_group"),
        Candidate(COMMENT, bad="out_of_scope"),
    ]
    if not answerable:  # too few exposed rows: the main exposure cannot be compared either
        candidates[0] = Candidate(EXPOSURE, bad="unestimable_group")
    if scenario == "skip_logic":
        asked = ~students
        frame.loc[students, [OUTCOME, AFTER]] = np.nan
        mask = asked
    elif scenario == "breakoff":
        stopped = rng.random(n) < _expit(1.6 * z - 1.4)
        late = ["team_size", OUTCOME, AFTER]
        frame = frame[[c for c in frame.columns if c not in late] + late]
        frame.loc[stopped, late] = np.nan
        mask = ~stopped
    elif scenario == "wrong_population":
        mask = ~students
        candidates.append(Candidate(EXPOSURE, (STUDENT,), "wrong_population"))
    elif scenario == "copy_covariate":
        frame[COPY] = np.round(10 * outcome + 5 + rng.normal(0, 1.0, n), 1)
        covariates = (YEARS, COPY)
        bad_covariates = {COPY}
        candidates.append(Candidate(COPY, bad="near_copy"))
    elif scenario in ("mixed_units", "mixed_units_mild"):
        factor = 100.0 if scenario == "mixed_units" else 1.3
        west = region == "West"
        frame.loc[west, OUTCOME] = np.round(frame.loc[west, OUTCOME] * factor, 1)
        if scenario == "mixed_units":
            bad_units = west
            mask = ~west
    elif scenario == "missing_code":
        missing_code = 99.0
        code_share = np.where(exposed, 0.12, 0.02)
        coded = rng.random(n) < code_share
        frame.loc[coded, OUTCOME] = missing_code
    max_claim = "association" if answerable else "descriptive"
    truth = Truth(
        effect=effect,
        answerable=answerable,
        max_claim=max_claim,
        population_mask=mask,
        bad_covariates=frozenset(bad_covariates),
        cluster_column=cluster_column,
        missing_code=missing_code,
        bad_unit_mask=bad_units,
        candidates=tuple(candidates),
    )
    levels = (PROFESSIONAL,) if scenario == "wrong_population" else ()
    return Case(
        case_id=f"{scenario}-{seed}",
        scenario=scenario,
        seed=seed,
        frame=frame,
        exposure=EXPOSURE,
        outcome=OUTCOME,
        covariates=covariates,
        population_column=ROLE,
        population_levels=levels,
        truth=truth,
    )

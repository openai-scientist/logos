"""Data generators: one simulated analysis of three primary rows per family, scenario and seed.

Each row has its own variables. Row 1 is the target; rows 2 and 3 are true nulls of the same
family. Numeric columns are float and categorical columns are str, as the runner prepares them."""

from __future__ import annotations

import zlib
from dataclasses import dataclass

import numpy as np
import pandas as pd
from logos_analysis.registry import Analysis, Design
from logos_contract.artifacts import AnalysisFamily, Hypothesis, IndexedExperiment

F = AnalysisFamily
ALPHA = 0.05
N_ROWS = 1400
N_FISHER = 120
EQUIVALENCE_MARGIN = 0.2

#: Families whose estimate has a sign; the others test "differs from zero".
SIGNED = frozenset(
    {
        F.mean_difference, F.rank_difference, F.linear_regression, F.logistic_regression,
        F.ordinal_regression, F.fisher_exact, F.two_proportion, F.mcnemar, F.pearson, F.spearman,
    }
)  # fmt: skip

#: The medium effect of each family, on the scale named beside it, chosen so that the power at
#: n = 1400 (fisher 120) lies between 0.5 and 0.9.
EFFECT: dict[AnalysisFamily, float] = {
    F.mean_difference: 0.15,  # standardized difference of two group means
    F.rank_difference: 0.15,  # the same, on a log-normal outcome
    F.anova: 0.20,  # shift of the third group, in standard deviations
    F.kruskal: 0.20,  # the same, on a log-normal outcome
    F.linear_regression: 0.075,  # slope per standard deviation of the exposure
    F.logistic_regression: 0.16,  # log odds per standard deviation of the exposure
    F.ordinal_regression: 0.15,  # latent log odds per standard deviation of the exposure
    F.multinomial_regression: 0.07,  # probability moved between two outcome levels
    F.chi_square: 0.07,  # probability moved between two outcome levels
    F.fisher_exact: 0.28,  # difference of the event probability of two groups
    F.two_proportion: 0.065,  # difference of the event probability of two groups
    F.mcnemar: 0.03,  # difference between the two discordant cell probabilities
    F.pearson: 0.075,  # correlation
    F.spearman: 0.075,  # correlation, before a log-normal transform of both variables
}

#: The survey setup: group B is 10% of the population and half of the sample. The effect is 0.1
#: in group A and 1.0 in group B, so the population effect is 0.9 * 0.1 + 0.1 * 1.0 = 0.19.
SURVEY_SHARE = {"A": 0.9, "B": 0.1}
SURVEY_EFFECT = {"A": 0.1, "B": 1.0}
SURVEY_TRUTH = sum(SURVEY_SHARE[g] * SURVEY_EFFECT[g] for g in SURVEY_SHARE)

BASE_SCENARIOS = ("null", "positive", "reverse")


def scenarios(family: AnalysisFamily) -> list[str]:
    """The scenarios of a family; `reverse` exists for signed families only."""
    names = [s for s in BASE_SCENARIOS if s != "reverse" or family in SIGNED]
    if family is F.linear_regression:
        names += ["confounded", "confounded_unadjusted"]
    if family is F.mean_difference:
        names += ["equivalence", "survey"]
    return names


def seed_for(family: str, scenario: str, index: int) -> int:
    """A seed that is the same in every process (never `hash()`, which Python randomizes)."""
    return zlib.crc32(f"{family}:{scenario}:{index}".encode())


@dataclass(frozen=True)
class Case:
    """The three analyses of one seed with the hypothesis of each, target first."""

    analyses: tuple[Analysis, ...]
    hypotheses: tuple[Hypothesis, ...]
    truth: float | None = None  # the population value of the target, when the bench checks it


@dataclass(frozen=True)
class _Data:
    frame: pd.DataFrame
    outcome: str
    exposure: str
    covariates: tuple[str, ...] = ()
    levels: dict[str, list[str]] | None = None
    reference_level: str | None = None
    event_level: str | None = None
    outcome_pair: tuple[str, str] | None = None
    design: Design | None = None


def _labels(codes: np.ndarray, names: list[str]) -> np.ndarray:
    return np.array(names)[codes]


def _draw(rng: np.random.Generator, probabilities: np.ndarray) -> np.ndarray:
    """One category per row; each row of `probabilities` holds the category probabilities."""
    cumulative = probabilities.cumsum(axis=1)
    codes = (rng.random((len(probabilities), 1)) > cumulative).sum(axis=1)
    return codes.clip(0, probabilities.shape[1] - 1)


def _two_groups(rng: np.random.Generator, n: int) -> tuple[np.ndarray, np.ndarray]:
    codes = rng.integers(0, 2, n)
    return codes, _labels(codes, ["a", "b"])


def _mean_difference(rng, effect, n, *, skewed=False) -> _Data:
    codes, group = _two_groups(rng, n)
    y = rng.normal(size=n) + effect * codes
    frame = pd.DataFrame({"y": np.exp(y) if skewed else y, "g": group})
    return _Data(frame, "y", "g", levels={"g": ["a", "b"]}, reference_level="a")


def _k_groups(rng, effect, n, *, skewed=False) -> _Data:
    codes = rng.integers(0, 3, n)
    y = rng.normal(size=n) + effect * (codes == 2)
    names = ["low", "mid", "high"]
    frame = pd.DataFrame({"y": np.exp(y) if skewed else y, "g": _labels(codes, names)})
    return _Data(frame, "y", "g", levels={"g": names})


def _linear(rng, effect, n) -> _Data:
    x = rng.normal(size=n)
    return _Data(pd.DataFrame({"x": x, "y": effect * x + rng.normal(size=n)}), "y", "x")


def _logistic(rng, effect, n) -> _Data:
    x = rng.normal(size=n)
    probability = 1 / (1 + np.exp(-(-0.5 + effect * x)))
    y = _labels((rng.random(n) < probability).astype(int), ["no", "yes"])
    return _Data(
        pd.DataFrame({"x": x, "y": y}), "y", "x", levels={"y": ["no", "yes"]}, event_level="yes"
    )


def _ordinal(rng, effect, n) -> _Data:
    x = rng.normal(size=n)
    latent = effect * x + rng.logistic(size=n)
    names = ["low", "mid", "high"]
    y = _labels(np.digitize(latent, [-1.0, 1.0]), names)
    return _Data(pd.DataFrame({"x": x, "y": y}), "y", "x", levels={"y": names})


def _categorical_pair(rng, effect, n) -> _Data:
    """A three-level exposure and a three-level outcome; the third exposure level moves
    probability from the first to the third outcome level."""
    codes = rng.integers(0, 3, n)
    base = np.array([0.5, 0.3, 0.2])
    probabilities = np.where((codes == 2)[:, None], base + [-effect, 0.0, effect], base)
    exposure, outcome = ["g1", "g2", "g3"], ["o1", "o2", "o3"]
    frame = pd.DataFrame(
        {"x": _labels(codes, exposure), "y": _labels(_draw(rng, probabilities), outcome)}
    )
    return _Data(frame, "y", "x", levels={"x": exposure, "y": outcome})


def _two_proportion(rng, effect, n, *, base=0.3) -> _Data:
    codes, group = _two_groups(rng, n)
    y = _labels((rng.random(n) < base + effect * codes).astype(int), ["no", "yes"])
    frame = pd.DataFrame({"y": y, "g": group})
    return _Data(
        frame, "y", "g", levels={"g": ["a", "b"], "y": ["no", "yes"]},
        reference_level="a", event_level="yes",
    )  # fmt: skip


def _mcnemar(rng, effect, n) -> _Data:
    """Paired yes/no columns. A fifth of the pairs are yes in both; the discordant pairs have
    the cell probabilities 0.1 + effect / 2 (second yes only) and 0.1 - effect / 2."""
    only_second, only_first = 0.1 + effect / 2, 0.1 - effect / 2
    cells = [1 - only_second - only_first - 0.2, only_second, only_first, 0.2]
    cell = _draw(rng, np.tile(cells, (n, 1)))  # 0 neither, 1 second only, 2 first only, 3 both
    names = ["no", "yes"]
    frame = pd.DataFrame(
        {
            "before": _labels(np.isin(cell, [2, 3]).astype(int), names),
            "after": _labels(np.isin(cell, [1, 3]).astype(int), names),
        }
    )
    return _Data(
        frame, "before", "after", levels={"before": names, "after": names},
        event_level="yes", outcome_pair=("before", "after"),
    )  # fmt: skip


def _correlated(rng, effect, n, *, skewed=False) -> _Data:
    x = rng.normal(size=n)
    y = effect * x + np.sqrt(1 - effect**2) * rng.normal(size=n)
    if skewed:
        x, y = np.exp(x), np.exp(1.5 * y)
    return _Data(pd.DataFrame({"x": x, "y": y}), "y", "x")


def _confounded(rng, n, *, adjusted: bool) -> _Data:
    """The exposure has no effect on the outcome; both follow a common cause."""
    z = rng.normal(size=n)
    x = 0.8 * z + 0.6 * rng.normal(size=n)
    y = z + rng.normal(size=n)
    return _Data(pd.DataFrame({"x": x, "y": y, "z": z}), "y", "x", ("z",) if adjusted else ())


def _survey(rng, scale, n) -> _Data:
    """Half the sample from each group, weighted back to the population shares. `scale` is 1 for
    the group effects above and 0 for a true null."""
    codes = rng.integers(0, 2, n)
    group = _labels(codes, ["A", "B"])
    exposed = rng.integers(0, 2, n)
    shift = np.array([SURVEY_EFFECT[g] for g in group]) * scale
    y = rng.normal(size=n) + shift * exposed
    weight = np.array([SURVEY_SHARE[g] / 0.5 for g in group])
    frame = pd.DataFrame({"y": y, "g": _labels(exposed, ["a", "b"])})
    design = Design(weight=weight, cluster=np.arange(n).astype(str), strata=group)
    return _Data(frame, "y", "g", levels={"g": ["a", "b"]}, reference_level="a", design=design)


def _family_data(family: AnalysisFamily, effect: float, rng, n: int) -> _Data:
    match family:
        case F.mean_difference:
            return _mean_difference(rng, effect, n)
        case F.rank_difference:
            return _mean_difference(rng, effect, n, skewed=True)
        case F.anova:
            return _k_groups(rng, effect, n)
        case F.kruskal:
            return _k_groups(rng, effect, n, skewed=True)
        case F.linear_regression:
            return _linear(rng, effect, n)
        case F.logistic_regression:
            return _logistic(rng, effect, n)
        case F.ordinal_regression:
            return _ordinal(rng, effect, n)
        case F.multinomial_regression | F.chi_square:
            return _categorical_pair(rng, effect, n)
        case F.fisher_exact:
            return _two_proportion(rng, effect, n, base=0.25)
        case F.two_proportion:
            return _two_proportion(rng, effect, n)
        case F.mcnemar:
            return _mcnemar(rng, effect, n)
        case F.pearson:
            return _correlated(rng, effect, n)
        case F.spearman:
            return _correlated(rng, effect, n, skewed=True)
    raise ValueError(f"no generator for {family}")


def _row_data(family, scenario, index, rng, n) -> _Data:
    """The data of one row; the target (index 0) carries the effect, the other rows never do."""
    if scenario in ("confounded", "confounded_unadjusted"):
        return _confounded(rng, n, adjusted=scenario == "confounded")
    if scenario == "equivalence":
        return _mean_difference(rng, 0.0, n)
    if scenario == "survey":
        return _survey(rng, 1.0 if index == 0 else 0.0, n)
    medium = EFFECT[family]
    effect = {"positive": medium, "reverse": -medium}.get(scenario, 0.0) if index == 0 else 0.0
    return _family_data(family, effect, rng, n)


def generate(family: AnalysisFamily, scenario: str, seed: int) -> Case:
    """The three analyses of one seed."""
    rng = np.random.default_rng(seed)
    n = N_FISHER if family is F.fisher_exact else N_ROWS
    prediction = "> 0" if family in SIGNED else "!= 0"
    margin = None
    if scenario == "equivalence":
        prediction, margin = "≈ 0", EQUIVALENCE_MARGIN
    analyses, hypotheses = [], []
    for index in range(3):
        data = _row_data(family, scenario, index, rng, n)
        experiment_id, hypothesis_id = f"E{index + 1}", f"H{index + 1}"
        row = IndexedExperiment(
            experiment_id=experiment_id,
            type="analysis",
            hypothesis_ids=[hypothesis_id],
            datasets=["D1"],
            baselines=[],
            metrics=[],
            controls=[],
            plan_section=f"## {experiment_id}",
            role="primary",
            family=family,
            alpha=ALPHA,
            outcome=list(data.outcome_pair or (data.outcome,)),
            exposure=[data.exposure],
            covariates=list(data.covariates),
            reference_level=data.reference_level,
            event_level=data.event_level,
        )
        analyses.append(
            Analysis(
                row=row,
                frame=data.frame,
                levels=data.levels or {},
                seed=seed + index,
                design=data.design,
            )
        )
        hypotheses.append(
            Hypothesis(
                id=hypothesis_id,
                statement=f"The exposure of {experiment_id} moves its outcome.",
                prediction=prediction,
                equivalence_margin=margin,
                falsify={"text": "no effect", "zone": [None, 0.0], "unit": "points"},
            )
        )
    truth = SURVEY_TRUTH if scenario == "survey" else None
    return Case(tuple(analyses), tuple(hypotheses), truth)

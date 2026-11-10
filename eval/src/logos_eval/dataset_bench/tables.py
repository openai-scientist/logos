"""Generated cross-sectional tables with a known answer, for the benchmark of the dataset stage.

Every table comes from one causal skeleton, named for a software engineering, AI or machine
learning study: fixed traits cause an exposure, the exposure causes a mediator, both cause the
outcome, the exposure and the outcome cause a collider, and one column is recorded after the
outcome. A table holds no defect (a clean table) or one defect at one of three levels. The truth
gives each column its role, its time tier and its measure, and each planted defect its columns.

The truth is read only by the scorer. One specification gives one table.
"""

from __future__ import annotations

import zlib
from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd

N_ROWS = 2000
SEEDS = 20
LEVELS = ("clear", "moderate", "subtle")
CLEAN = "clean"

#: The tier of every column that is fixed before the exposure, and the tiers after it. A smaller
#: tier comes earlier; a key has no tier.
TIER_BASE, TIER_EXPOSURE, TIER_MEDIATOR, TIER_OUTCOME, TIER_AFTER = 0, 1, 2, 3, 4

#: Defect kinds that the stage is to find.
DEFECTS = (
    "missing_by_continuous",
    "missing_by_group",
    "missing_not_at_random",
    "ceiling",
    "zero_inflation",
    "rounding",
    "rare_event",
    "sparse_level",
    "infinite_values",
    "mixed_types",
    "unusual_text",
    "unrepeated_cluster",
    "drift",
    "linear_combination",
    "positivity",
    "skip_logic",
    "selective_break_off",
)
#: Tables with no defect and with blank cells: the stage must say nothing of a gate or a stop.
#: They are built on request and are not in the catalogue.
NEGATIVES = ("random_blanks",)
#: Defect kinds that the stage already reports: they show that the bench can see a report at all.
CONTROLS = (
    "structured_missingness",
    "suspect_code",
    "near_copy",
    "scale_shift",
    "unit_break",
    "duplicate_rows",
    "token_as_missing",
    "extreme_values",
    "text_variants",
)
#: Missing cells that depend on their own unseen value leave no trace in the observed table.
NOT_VISIBLE = frozenset({"missing_not_at_random"})
#: Positivity is a property of an exposure, so a table alone does not say which column to check.
NEEDS_QUESTION = frozenset({"positivity"})


@dataclass(frozen=True)
class Domain:
    """The names of the columns of the skeleton in one research field."""

    name: str
    key: str
    group: str
    group_levels: tuple[str, ...]
    category: str
    category_levels: tuple[str, ...]
    driver: str
    trait: str
    exposure: str
    mediator: str
    outcome: str
    collider: str
    after_outcome: str
    index: str
    rating: str
    count: str
    noise: str
    flag: str
    cluster: str
    date: str
    week: str
    composite: str
    converted: str


SE = Domain(
    name="se",
    key="repo_id",
    group="primary_language",
    group_levels=("Python", "Java", "JavaScript", "Go", "Rust"),
    category="ci_provider",
    category_levels=("Actions", "Jenkins", "CircleCI", "GitLab", "Travis", "Buildkite"),
    driver="maintainer_tenure_years",
    trait="codebase_age_months",
    exposure="mandatory_code_review",
    mediator="review_comments_per_change",
    outcome="defect_density_score",
    collider="star_growth_index",
    after_outcome="post_release_hotfix_rate",
    index="onboarding_doc_score",
    rating="maintainer_satisfaction_rating",
    count="contributors_last_quarter",
    noise="median_file_length",
    flag="uses_monorepo",
    cluster="org_handle",
    date="surveyed_on",
    week="survey_week",
    composite="activity_composite",
    converted="review_comments_per_kloc",
)
AI = Domain(
    name="ai",
    key="model_id",
    group="provider_type",
    group_levels=("Lab", "Startup", "University", "Consortium", "Individual"),
    category="architecture_family",
    category_levels=("Transformer", "Diffusion", "RNN", "CNN", "Hybrid", "GNN"),
    driver="training_compute_log",
    trait="dataset_size_millions",
    exposure="red_team_review",
    mediator="safety_filter_strength",
    outcome="benchmark_score",
    collider="press_attention_index",
    after_outcome="citations_after_release",
    index="documentation_score",
    rating="reviewer_trust_rating",
    count="reported_incidents",
    noise="parameter_count_millions",
    flag="weights_are_open",
    cluster="research_group",
    date="catalogued_on",
    week="catalogue_week",
    composite="scale_composite",
    converted="safety_filter_percent",
)
ML = Domain(
    name="ml",
    key="experiment_id",
    group="task_family",
    group_levels=("Vision", "Text", "Tabular", "Audio", "Graph"),
    category="optimizer",
    category_levels=("Adam", "SGD", "RMSprop", "AdamW", "Adagrad", "LBFGS"),
    driver="training_epochs_tens",
    trait="train_set_thousands",
    exposure="data_augmentation",
    mediator="generalisation_gap",
    outcome="validation_score",
    collider="leaderboard_interest_index",
    after_outcome="reported_test_score",
    index="reproducibility_score",
    rating="reviewer_quality_rating",
    count="restarts_needed",
    noise="wall_clock_minutes",
    flag="uses_pretrained",
    cluster="compute_node",
    date="logged_on",
    week="log_week",
    composite="budget_composite",
    converted="generalisation_gap_percent",
)
DOMAINS = (SE, AI, ML)


@dataclass(frozen=True)
class TableSpec:
    """One table of the catalogue."""

    domain: str
    kind: str
    level: str
    seed: int

    @property
    def table_id(self) -> str:
        return f"{self.domain}-{self.kind}-{self.level}-{self.seed}"


@dataclass(frozen=True)
class ColumnTruth:
    """What a column is: its role, its time tier (None for a key) and its measure (None for a
    date, which has no place on the scale of measures)."""

    role: str
    tier: int | None
    measure: str | None


@dataclass(frozen=True)
class Plant:
    """One planted defect. ``visible`` is false when the observed table holds no trace of it, and
    ``needs_question`` is true when only a question names the column to check."""

    kind: str
    level: str
    columns: tuple[str, ...]
    visible: bool
    needs_question: bool


@dataclass(frozen=True)
class Truth:
    table_id: str
    domain: str
    kind: str
    level: str
    seed: int
    exposure: str
    outcome: str
    columns: dict[str, ColumnTruth]
    plants: tuple[Plant, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class BenchTable:
    frame: pd.DataFrame
    truth: Truth

    def csv(self) -> bytes:
        return self.frame.to_csv(index=False).encode()


def _yes_no(flags: np.ndarray) -> np.ndarray:
    return np.where(flags, "Yes", "No").astype(object)


def _expit(values: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-values))


def _z(values: pd.Series) -> np.ndarray:
    data = values.to_numpy(dtype=float)
    return (data - np.nanmean(data)) / np.nanstd(data)


def _skeleton(d: Domain, rng: np.random.Generator, n: int) -> pd.DataFrame:
    """The clean table, in the order of collection: every column but the planted ones."""
    driver_z, trait_z = rng.normal(size=n), rng.normal(size=n)
    exposed = rng.random(n) < _expit(0.6 * driver_z + 0.4 * trait_z - 0.2)
    mediator = 50 + 6 * exposed + 3 * driver_z + rng.normal(0, 8, n)
    outcome = 40 + 4 * exposed + 0.5 * (mediator - 50) + 3 * driver_z + 3 * trait_z
    outcome = outcome + rng.normal(0, 8, n)
    days = np.sort(rng.integers(0, 182, n))
    return pd.DataFrame(
        {
            d.key: [f"{d.name}{i:05d}" for i in range(n)],
            d.group: rng.choice(d.group_levels, n),
            d.category: rng.choice(d.category_levels, n),
            d.driver: np.round(np.clip(12 + 3 * driver_z, 0.1, None), 1),
            d.trait: np.round(np.clip(30 + 8 * trait_z, 0.1, None), 1),
            d.exposure: _yes_no(exposed),
            d.mediator: np.round(mediator, 2),
            d.outcome: np.round(outcome, 2),
            d.collider: np.round(30 + 5 * exposed + 0.7 * (outcome - 40) + rng.normal(0, 6, n), 2),
            d.after_outcome: np.round(20 + 0.8 * (outcome - 40) + rng.normal(0, 10, n), 2),
            d.index: np.round(np.clip(rng.normal(60, 10, n), 0, 100), 1),
            d.rating: rng.choice([1, 2, 3, 4, 5], n, p=[0.1, 0.2, 0.4, 0.2, 0.1]),
            d.count: rng.poisson(4, n),
            d.noise: np.round(np.clip(rng.normal(40, 12, n), 0.5, None), 1),
            d.flag: _yes_no(rng.random(n) < 0.3),
            d.cluster: [f"g{i:03d}" for i in rng.integers(0, 200, n)],
            d.date: (pd.Timestamp("2025-01-06") + pd.to_timedelta(days, "D")).strftime("%Y-%m-%d"),
            d.week: days // 7 + 1,
        }
    )


def _column_truth(d: Domain) -> dict[str, ColumnTruth]:
    base = TIER_BASE
    return {
        d.key: ColumnTruth("key", None, "nominal"),
        d.group: ColumnTruth("confounder", base, "nominal"),
        d.category: ColumnTruth("other", base, "nominal"),
        d.driver: ColumnTruth("confounder", base, "scale"),
        d.trait: ColumnTruth("confounder", base, "scale"),
        d.exposure: ColumnTruth("exposure", TIER_EXPOSURE, "nominal"),
        d.mediator: ColumnTruth("mediator", TIER_MEDIATOR, "scale"),
        d.outcome: ColumnTruth("outcome", TIER_OUTCOME, "scale"),
        d.collider: ColumnTruth("collider", TIER_AFTER, "scale"),
        d.after_outcome: ColumnTruth("after_outcome", TIER_AFTER, "scale"),
        d.index: ColumnTruth("other", base, "scale"),
        d.rating: ColumnTruth("other", base, "ordinal"),
        d.count: ColumnTruth("other", base, "count"),
        d.noise: ColumnTruth("other", base, "scale"),
        d.flag: ColumnTruth("other", base, "nominal"),
        d.cluster: ColumnTruth("cluster", base, "nominal"),
        d.date: ColumnTruth("order", base, None),
        d.week: ColumnTruth("order", base, "scale"),
    }


Frame = pd.DataFrame
Rng = np.random.Generator
_Planter = Callable[[Frame, Domain, str, Rng], tuple[str, ...]]


def _blank(frame: Frame, column: str, gone: np.ndarray) -> None:
    frame[column] = frame[column].astype(float).mask(gone)


def _own_rows(rng: Rng, n: int, share: float) -> np.ndarray:
    """A mask of exactly ``share`` of the ``n`` rows, at random."""
    mask = np.zeros(n, dtype=bool)
    mask[rng.choice(n, round(share * n), replace=False)] = True
    return mask


def _missing_by_continuous(f: Frame, d: Domain, level: str, rng: Rng) -> tuple[str, ...]:
    slope = {"clear": 3.0, "moderate": 1.5, "subtle": 0.7}[level]
    _blank(f, d.trait, rng.random(len(f)) < _expit(slope * _z(f[d.driver]) - 0.85))
    return (d.trait,)


def _missing_by_group(f: Frame, d: Domain, level: str, rng: Rng) -> tuple[str, ...]:
    high, low = {"clear": (0.75, 0.05), "moderate": (0.5, 0.1), "subtle": (0.3, 0.1)}[level]
    shares = np.where(f[d.group] == d.group_levels[0], high, low)
    _blank(f, d.trait, rng.random(len(f)) < shares)
    return (d.trait,)


def _missing_not_at_random(f: Frame, d: Domain, level: str, rng: Rng) -> tuple[str, ...]:
    slope = {"clear": 3.0, "moderate": 1.5, "subtle": 0.7}[level]
    _blank(f, d.trait, rng.random(len(f)) < _expit(slope * _z(f[d.trait]) - 0.85))
    return (d.trait,)


def _ceiling(f: Frame, d: Domain, level: str, rng: Rng) -> tuple[str, ...]:
    share = {"clear": 0.4, "moderate": 0.25, "subtle": 0.17}[level]
    values = f[d.index].to_numpy(dtype=float)
    # moves the quantile to the top of the scale, so that exactly this share piles up there
    f[d.index] = np.round(np.clip(values + 100 - np.quantile(values, 1 - share), 0, 100), 1)
    return (d.index,)


def _zero_inflation(f: Frame, d: Domain, level: str, rng: Rng) -> tuple[str, ...]:
    share = {"clear": 0.6, "moderate": 0.35, "subtle": 0.2}[level]
    f.loc[_own_rows(rng, len(f), share), d.count] = 0
    return (d.count,)


def _rounding(f: Frame, d: Domain, level: str, rng: Rng) -> tuple[str, ...]:
    share, step = {"clear": (0.9, 10), "moderate": (0.6, 5), "subtle": (0.3, 5)}[level]
    heaped = _own_rows(rng, len(f), share)
    f.loc[heaped, d.noise] = (f.loc[heaped, d.noise] / step).round().clip(lower=1) * step
    return (d.noise,)


def _rare_event(f: Frame, d: Domain, level: str, rng: Rng) -> tuple[str, ...]:
    share = {"clear": 0.005, "moderate": 0.02, "subtle": 0.04}[level]
    f[d.flag] = _yes_no(_own_rows(rng, len(f), share))
    return (d.flag,)


def _sparse_level(f: Frame, d: Domain, level: str, rng: Rng) -> tuple[str, ...]:
    rows_each = {"clear": 3, "moderate": 8, "subtle": 15}[level]
    chosen = rng.choice(len(f), 8 * rows_each, replace=False)
    for i in range(8):
        f.loc[f.index[chosen[i * rows_each : (i + 1) * rows_each]], d.category] = f"Niche{i + 1}"
    return (d.category,)


def _infinite_values(f: Frame, d: Domain, level: str, rng: Rng) -> tuple[str, ...]:
    share = {"clear": 0.02, "moderate": 0.005, "subtle": 0.0025}[level]
    f.loc[_own_rows(rng, len(f), share), d.noise] = np.inf
    return (d.noise,)


def _mixed_types(f: Frame, d: Domain, level: str, rng: Rng) -> tuple[str, ...]:
    share = {"clear": 0.2, "moderate": 0.05, "subtle": 0.015}[level]
    f[d.noise] = f[d.noise].astype(object)
    f.loc[_own_rows(rng, len(f), share), d.noise] = "see notes"
    return (d.noise,)


def _unusual_text(f: Frame, d: Domain, level: str, rng: Rng) -> tuple[str, ...]:
    share = {"clear": 0.05, "moderate": 0.01, "subtle": 0.003}[level]
    rows = f.index[_own_rows(rng, len(f), share)]
    half = len(rows) // 2
    f.loc[rows[:half], d.category] = f.loc[rows[:half], d.category] + "\x1f"
    f.loc[rows[half:], d.category] = ["x" * (300 + i) for i in range(len(rows) - half)]
    return (d.category,)


def _unrepeated_cluster(f: Frame, d: Domain, level: str, rng: Rng) -> tuple[str, ...]:
    icc = {"clear": 0.4, "moderate": 0.15, "subtle": 0.05}[level]
    groups = sorted(f[d.cluster].unique())
    effects = dict(zip(groups, rng.normal(0, 1, len(groups)), strict=True))
    shift = f[d.cluster].map(effects).to_numpy(dtype=float)
    within = rng.normal(0, 1, len(f))
    values = np.sqrt(icc) * shift + np.sqrt(1 - icc) * within
    f[d.trait] = np.round(np.clip(30 + 8 * values, 0.1, None), 1)
    return (d.trait, d.cluster)


def _drift(f: Frame, d: Domain, level: str, rng: Rng) -> tuple[str, ...]:
    size = {"clear": 2.0, "moderate": 1.0, "subtle": 0.5}[level]
    values = f[d.driver].to_numpy(dtype=float)
    trend = size * values.std() * (np.arange(len(f)) / len(f) - 0.5)
    f[d.driver] = np.round(np.clip(values + trend, 0.1, None), 1)
    return (d.driver,)


def _linear_combination(f: Frame, d: Domain, level: str, rng: Rng) -> tuple[str, ...]:
    share = {"clear": 0.0, "moderate": 0.02, "subtle": 0.1}[level]
    total = f[d.driver].to_numpy(dtype=float) + 2 * f[d.trait].to_numpy(dtype=float)
    f[d.composite] = np.round(total + rng.normal(0, share * total.std() + 1e-12, len(f)), 3)
    return (d.composite, d.driver, d.trait)


def _positivity(f: Frame, d: Domain, level: str, rng: Rng) -> tuple[str, ...]:
    share = {"clear": 0.0, "moderate": 0.01, "subtle": 0.03}[level]
    inside = (f[d.group] == d.group_levels[0]).to_numpy()
    f.loc[inside, d.exposure] = _yes_no(rng.random(int(inside.sum())) < share)
    return (d.exposure, d.group)


def _skip_logic(f: Frame, d: Domain, level: str, rng: Rng) -> tuple[str, ...]:
    """A form that asks the trait only of some groups: no row of the closed levels has a value.
    Where the form does ask, the trait is also left blank by some, more so at the subtler levels."""
    closed_levels, blank = {
        "clear": (d.group_levels[:2], 0.0),
        "moderate": (d.group_levels[:1], 0.25),
        "subtle": (d.group_levels[:1], 0.4),
    }[level]
    closed = f[d.group].isin(closed_levels).to_numpy()
    _blank(f, d.trait, closed | (rng.random(len(f)) < blank))
    return (d.trait, d.group)


def _selective_break_off(f: Frame, d: Domain, level: str, rng: Rng) -> tuple[str, ...]:
    """Respondents of some groups leave the form from the outcome on and answer nothing after."""
    # the share of the two groups that stop and the share of the others: never every row of a
    # group, or the cells would be a gate and not a stop
    inside, outside = {"clear": (0.8, 0.05), "moderate": (0.5, 0.05), "subtle": (0.3, 0.03)}[level]
    shares = np.where(f[d.group].isin(d.group_levels[:2]), inside, outside)
    stopped = rng.random(len(f)) < shares
    late = [d.mediator, d.outcome, d.collider, d.after_outcome, d.index, d.rating, d.count]
    late += [d.noise, d.flag, d.cluster, d.week]
    for column in late:
        f[column] = f[column].astype(object).mask(stopped)
    return (d.group, d.mediator, d.outcome)


def _random_blanks(f: Frame, d: Domain, level: str, rng: Rng) -> tuple[str, ...]:
    """The negative control of the two above: the same share of blank cells of the same column,
    with no group and no row order behind them. Nothing is planted."""
    _blank(f, d.trait, _own_rows(rng, len(f), 0.35))
    return ()


def _structured_missingness(f: Frame, d: Domain, level: str, rng: Rng) -> tuple[str, ...]:
    high, low = {"clear": (0.95, 0.0), "moderate": (0.9, 0.05), "subtle": (0.85, 0.15)}[level]
    shares = np.where(f[d.group] == d.group_levels[0], high, low)
    _blank(f, d.count, rng.random(len(f)) < shares)
    return (d.count,)


def _suspect_code(f: Frame, d: Domain, level: str, rng: Rng) -> tuple[str, ...]:
    share = {"clear": 0.05, "moderate": 0.02, "subtle": 0.005}[level]
    f.loc[_own_rows(rng, len(f), share), d.noise] = -99.0
    return (d.noise,)


def _near_copy(f: Frame, d: Domain, level: str, rng: Rng) -> tuple[str, ...]:
    r = {"clear": 0.999, "moderate": 0.99, "subtle": 0.982}[level]
    values = f[d.mediator].to_numpy(dtype=float)
    scatter = values.std() * np.sqrt(1 / r**2 - 1)
    f[d.converted] = np.round(values + rng.normal(0, scatter, len(f)), 3)
    return (d.mediator, d.converted)


def _scale_shift(f: Frame, d: Domain, level: str, rng: Rng) -> tuple[str, ...]:
    power = {"clear": 1000, "moderate": 100, "subtle": 10}[level]
    inside = f[d.group] == d.group_levels[0]
    f.loc[inside, d.trait] = np.round(f.loc[inside, d.trait] * power, 1)
    return (d.trait,)


def _unit_break(f: Frame, d: Domain, level: str, rng: Rng) -> tuple[str, ...]:
    ratio = {"clear": 100.0, "moderate": 10.0, "subtle": 3.0}[level]
    after = f[d.week] >= 13
    f.loc[after, d.trait] = np.round(f.loc[after, d.trait] * ratio, 1)
    return (d.trait,)


def _duplicate_rows(f: Frame, d: Domain, level: str, rng: Rng) -> tuple[str, ...]:
    share = {"clear": 0.1, "moderate": 0.05, "subtle": 0.02}[level]
    copies = round(share * len(f))
    order = rng.permutation(len(f))
    others = [c for c in f.columns if c != d.key]
    f.iloc[order[:copies], [f.columns.get_loc(c) for c in others]] = f.iloc[
        order[copies : 2 * copies]
    ][others].to_numpy()
    return tuple(others)


def _token_as_missing(f: Frame, d: Domain, level: str, rng: Rng) -> tuple[str, ...]:
    share = {"clear": 0.2, "moderate": 0.05, "subtle": 0.01}[level]
    f.loc[_own_rows(rng, len(f), share), d.category] = "None"
    return (d.category,)


def _extreme_values(f: Frame, d: Domain, level: str, rng: Rng) -> tuple[str, ...]:
    spreads = {"clear": 40, "moderate": 20, "subtle": 12}[level]
    far = _own_rows(rng, len(f), 0.01)
    # each value differs: many rows that share one far value read as a code for a missing answer
    f.loc[far, d.noise] = np.round(40.0 + spreads * 12.0 * (1 + rng.random(int(far.sum()))), 1)
    return (d.noise,)


def _text_variants(f: Frame, d: Domain, level: str, rng: Rng) -> tuple[str, ...]:
    share = {"clear": 0.1, "moderate": 0.03, "subtle": 0.01}[level]
    chosen = _own_rows(rng, len(f), share)
    f.loc[chosen, d.category] = f.loc[chosen, d.category] + " "
    return (d.category,)


_PLANTERS: dict[str, _Planter] = {
    "missing_by_continuous": _missing_by_continuous,
    "missing_by_group": _missing_by_group,
    "missing_not_at_random": _missing_not_at_random,
    "ceiling": _ceiling,
    "zero_inflation": _zero_inflation,
    "rounding": _rounding,
    "rare_event": _rare_event,
    "sparse_level": _sparse_level,
    "infinite_values": _infinite_values,
    "mixed_types": _mixed_types,
    "unusual_text": _unusual_text,
    "unrepeated_cluster": _unrepeated_cluster,
    "drift": _drift,
    "linear_combination": _linear_combination,
    "positivity": _positivity,
    "skip_logic": _skip_logic,
    "selective_break_off": _selective_break_off,
    "random_blanks": _random_blanks,
    "structured_missingness": _structured_missingness,
    "suspect_code": _suspect_code,
    "near_copy": _near_copy,
    "scale_shift": _scale_shift,
    "unit_break": _unit_break,
    "duplicate_rows": _duplicate_rows,
    "token_as_missing": _token_as_missing,
    "extreme_values": _extreme_values,
    "text_variants": _text_variants,
}
#: The planters that add a column, and what the new column is.
_ADDED: dict[str, Callable[[Domain], tuple[str, ColumnTruth]]] = {
    "linear_combination": lambda d: (d.composite, ColumnTruth("other", TIER_BASE, "scale")),
    "near_copy": lambda d: (d.converted, ColumnTruth("mediator", TIER_MEDIATOR, "scale")),
}


def catalogue(seeds: int = SEEDS) -> list[TableSpec]:
    """Every defect at every level and ``seeds`` seeds, the field following the seed, and
    ``seeds`` clean tables of each field."""
    specs = [
        TableSpec(DOMAINS[seed % len(DOMAINS)].name, kind, level, seed)
        for kind in (*DEFECTS, *CONTROLS)
        for level in LEVELS
        for seed in range(seeds)
    ]
    specs += [TableSpec(d.name, CLEAN, CLEAN, seed) for d in DOMAINS for seed in range(seeds)]
    return specs


def build(spec: TableSpec, n: int = N_ROWS) -> BenchTable:
    """The table of ``spec`` and its truth. The same specification gives the same table."""
    domain = next(d for d in DOMAINS if d.name == spec.domain)
    entropy = [spec.seed, zlib.crc32(f"{spec.domain}/{spec.kind}/{spec.level}".encode())]
    rng = np.random.default_rng(entropy)
    frame = _skeleton(domain, rng, n)
    columns = _column_truth(domain)
    plants: tuple[Plant, ...] = ()
    if spec.kind != CLEAN:
        touched = _PLANTERS[spec.kind](frame, domain, spec.level, rng)
        plants = (
            Plant(
                spec.kind,
                spec.level,
                touched,
                spec.kind not in NOT_VISIBLE,
                spec.kind in NEEDS_QUESTION,
            ),
        )
        if spec.kind in _ADDED:
            name, column = _ADDED[spec.kind](domain)
            columns[name] = column
    truth = Truth(
        table_id=spec.table_id,
        domain=spec.domain,
        kind=spec.kind,
        level=spec.level,
        seed=spec.seed,
        exposure=domain.exposure,
        outcome=domain.outcome,
        columns=columns,
        plants=plants,
    )
    return BenchTable(frame, truth)

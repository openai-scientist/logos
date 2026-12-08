"""Typed body of the experiment index that experiment design publishes beside its plan.

Every model forbids extra fields and non-finite numbers, because the indexer's structured call
uses these models as a strict schema.
"""

from enum import StrEnum
from typing import Any, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SerializerFunctionWrapHandler,
    model_serializer,
    model_validator,
)

from logos_contract.base import EXPERIMENT_DESIGN_EXPERIMENT_INDEX

__all__ = [
    "EXPERIMENT_DESIGN_EXPERIMENT_INDEX",
    "SURVEY_FAMILIES",
    "AnalysisFamily",
    "ExperimentIndex",
    "Fallback",
    "IndexedExperiment",
    "DropRows",
    "MissingCodes",
    "RowFilter",
    "Transform",
]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, populate_by_name=True)


class AnalysisFamily(StrEnum):
    mean_difference = "mean_difference"
    rank_difference = "rank_difference"
    anova = "anova"
    kruskal = "kruskal"
    linear_regression = "linear_regression"
    logistic_regression = "logistic_regression"
    ordinal_regression = "ordinal_regression"
    multinomial_regression = "multinomial_regression"
    chi_square = "chi_square"
    fisher_exact = "fisher_exact"
    two_proportion = "two_proportion"
    mcnemar = "mcnemar"
    pearson = "pearson"
    spearman = "spearman"


#: The families that have a design-based estimator when the data card records a survey design.
SURVEY_FAMILIES: frozenset[AnalysisFamily] = frozenset(
    {
        AnalysisFamily.mean_difference,
        AnalysisFamily.two_proportion,
        AnalysisFamily.linear_regression,
        AnalysisFamily.logistic_regression,
    }
)


#: The transforms that derive a column from two others.
PAIR_KINDS = ("ratio", "difference", "product")


class Transform(_Strict):
    """A change to variables made before the analysis. ``ratio``, ``difference`` and ``product``
    derive a new numeric column from two columns, ``variables[0]`` and ``variables[1]`` in that
    order (a over b, a minus b, a times b); a ratio is undefined where the divisor is 0.
    ``at_least`` derives a 0/1 column from one numeric column: 1 where it is at least ``cut``, 0
    below it, empty where it is empty. The cut is a number fixed in the plan before the lock (a
    quantile of the exploration rows), never learned from the rows the analysis reads.
    ``binarize`` makes ``levels`` "1" and every other label "0"; with ``against`` it makes those
    labels "0" and leaves a row of any third label empty, so the comparison is the named labels
    against those, and the rows of the others are left out of it."""

    kind: Literal[
        "reverse",
        "collapse",
        "binarize",
        "scale_sum",
        "scale_mean",
        "log",
        "zscore",
        "ratio",
        "difference",
        "product",
        "at_least",
    ]
    variables: list[str] = Field(min_length=1)
    levels: list[str] = Field(default_factory=list)  # collapse and binarize
    into: str | None = None  # name of the derived variable
    scores: dict[str, float] = Field(default_factory=dict, exclude_if=lambda scores: not scores)
    cut: float | None = Field(None, allow_inf_nan=False, exclude_if=lambda cut: cut is None)
    against: list[str] = Field(default_factory=list, exclude_if=lambda against: not against)

    @model_validator(mode="after")
    def pair_names_its_output(self) -> Self:
        if self.kind in PAIR_KINDS and (len(self.variables) != 2 or not self.into):
            raise ValueError(f"a {self.kind} transform needs two variables and an into name")
        if self.kind in PAIR_KINDS and self.into in self.variables:
            raise ValueError(f"a {self.kind} transform writes a new column, not one it reads")
        if self.scores and (self.kind != "scale_mean" or len(self.variables) != 1 or not self.into):
            raise ValueError("scores need a scale_mean transform with one input and an output")
        if (self.cut is not None) != (self.kind == "at_least"):
            raise ValueError("an at_least transform needs a cut, and only it takes one")
        if self.against and (self.kind != "binarize" or set(self.against) & set(self.levels)):
            raise ValueError("against belongs to a binarize transform and names other labels")
        if self.kind == "at_least" and (
            len(self.variables) != 1 or not self.into or self.into in self.variables
        ):
            raise ValueError("an at_least transform reads one variable and writes a new column")
        return self


class Fallback(_Strict):
    """The family to use instead when the primary one cannot run."""

    when: Literal["not_converged", "expected_cell_below_5", "separation"]
    use: AnalysisFamily


class RowFilter(_Strict):
    """One condition on the rows of the table: a set of levels, or a numeric range."""

    variable: str = Field(min_length=1)
    levels: list[str] = Field(default_factory=list)
    min: float | None = None
    max: float | None = None

    @model_validator(mode="after")
    def exactly_one_kind(self) -> Self:
        bounded = self.min is not None or self.max is not None
        if bool(self.levels) == bounded:
            raise ValueError("a row filter gives either levels or a bound, not both and not none")
        if self.min is not None and self.max is not None and self.min > self.max:
            raise ValueError("a row filter needs min <= max")
        return self


class DropRows(_Strict):
    """Rows a program does not read because a value stands for a measure nobody took: the rows
    where ``variable`` equals ``value`` and any of the ``when_above`` columns is above 0. It is the
    researcher's reading of a code, set before the lock and fixed blind to the confirmation rows;
    ``source`` names the answer it rests on."""

    variable: str = Field(min_length=1)
    value: float
    when_above: list[str] = Field(min_length=1)
    source: str = Field(min_length=1)


class MissingCodes(_Strict):
    """Values of one column a program reads as missing, not as numbers: the researcher's reading
    of a code that stands for a measure nobody took (a 0 of a glucose reading). The cells of
    ``variable`` equal to any of ``codes`` are set to missing before the complete cases are
    taken; ``source`` names the answer it rests on."""

    variable: str = Field(min_length=1)
    codes: list[float] = Field(min_length=1)
    source: str = Field(min_length=1)


class IndexedExperiment(_Strict):
    experiment_id: str
    type: Literal["base", "comparative_benchmark", "controlled_experiment", "ablation", "analysis"]
    hypothesis_ids: list[str] = Field(min_length=1)
    datasets: list[str]
    baselines: list[str]
    metrics: list[str]
    controls: list[str]
    seeds: int | None = None
    compute_budget: str | None = None
    # Data role "analysis": the variables of the data card an analysis uses, and its plan.
    outcome: list[str] = Field(default_factory=list)
    exposure: list[str] = Field(default_factory=list)
    reference_level: str | None = None
    event_level: str | None = None
    covariates: list[str] = Field(default_factory=list)
    rows: Literal["confirmation", "exploration", "all"] | None = None
    plan_section: str
    role: Literal["primary", "secondary", "exploratory"] | None = None
    family: AnalysisFamily | None = None
    alpha: float = Field(default=0.05, gt=0, lt=1)
    # The smallest effect worth acting on, on the metric's scale, and where the plan got it.
    sesoi: float | None = Field(default=None, gt=0)
    sesoi_source: str | None = None
    missing_data: Literal["complete_case"] = "complete_case"
    # Rows kept when every filter holds; levels: the cell is one of them; bounds are inclusive.
    population: list[RowFilter] = Field(default_factory=list)
    transforms: list[Transform] = Field(default_factory=list)
    fallbacks: list[Fallback] = Field(default_factory=list, max_length=3)
    # For a row no registry family fits: the analysis in words and what its estimate measures.
    method: str | None = None
    metric: str | None = None
    # The version of the family's method contract the program was planned on; None for a family
    # without a contract.
    method_version: int | None = Field(default=None, ge=1)
    # Variables a row must also have a value in to be read, beyond the ones this program uses: a
    # main program and its forks list the same set, so they read the same complete-case rows.
    complete_on: list[str] = Field(default_factory=list)
    # Rows left out because the researcher read a code as an unmeasured value (after the
    # population filters, before the complete cases).
    drop_rows: list[DropRows] = Field(default_factory=list)
    # Codes of a column the researcher read as missing (after the population filters and the
    # rows left out, before the complete cases).
    missing_codes: list[MissingCodes] = Field(default_factory=list)

    @model_serializer(mode="wrap")
    def _drop_absent_fields(self, handler: SerializerFunctionWrapHandler) -> Any:
        # a program without these fields dumps as it did before they existed, so its digest and
        # the hash of a plan that holds it stay the same
        data = handler(self)
        if isinstance(data, dict):
            if data.get("method_version") is None:
                data.pop("method_version", None)
            for name in ("complete_on", "drop_rows", "missing_codes"):
                if not data.get(name):
                    data.pop(name, None)
        return data


class ExperimentIndex(_Strict):
    schema_id: Literal["experiment_design.experiment_index/v2"] = Field(
        EXPERIMENT_DESIGN_EXPERIMENT_INDEX, alias="schema"
    )
    plan_sha256: str
    experiments: list[IndexedExperiment] = Field(min_length=1)

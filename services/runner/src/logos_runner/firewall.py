"""The output firewall: the last check before a result leaves the runner.

A result holds numbers about the rows, never the rows. Every string must be an id from the
request or a fixed word, so free text cannot carry a cell of the data out. The rules for a table
answer are ``logos_tables.firewall``, which the engine applies too."""

from __future__ import annotations

import re
import sys

from logos_contract import JobRequest, JobResult
from logos_contract.artifacts import Variable
from logos_contract.disclosure import DEFAULT_MIN_CELL, small_cells
from logos_contract.jobs import RefusalCause
from logos_tables.firewall import (
    TABLE_WORDS,
    FirewallError,
    TableNames,
    check_answers,
    check_sealed,
)
from pydantic import ValidationError

from logos_runner import __version__
from logos_runner.environment import runtime

__all__ = ["TABLE_WORDS", "FirewallError", "TableNames", "check"]

_ERROR = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,60} in [a-z_]{1,30}$")

#: The module names a failed import may name: the standard library and the packages that code
#: written for a data analysis plausibly reaches for. The list is closed, so a bundle that imports
#: a name built from a cell of the data cannot carry the cell out as the module of its failure.
KNOWN_MODULES = frozenset(sys.stdlib_module_names) | frozenset(
    """arviz attr bayes_opt boto3 bottleneck bs4 catboost causalinference causalml cv2 cvxpy dask
    dowhy duckdb econml flask formulaic gensim h5py hyperopt imblearn jax joblib keras lifelines
    lightgbm linearmodels lxml matplotlib mlflow mlxtend nbformat networkx nltk numba numexpr numpy
    ngboost openpyxl optuna ortools pandas patsy pingouin plotly pmdarima polars prophet psmpy
    pyarrow pydantic pygam pyglmnet pymc pyreadstat pytest requests rpy2 scikit_posthocs scipy
    seaborn shap skimage skopt sklearn sktime spacy sqlalchemy statsmodels sympy tabulate
    tensorflow threadpoolctl torch torchvision tqdm transformers wandb xgboost xlrd yaml
    """.split()  # noqa: SIM905  # a list of names, one place to read and extend
)


def known_module(name: str | None) -> str | None:
    """``name`` when it is on the closed list of module names, else None."""
    return name if name in KNOWN_MODULES else None


def check(result: JobResult, request: JobRequest, names: TableNames | None = None) -> JobResult:
    """``result`` itself; ``FirewallError`` when a string or a number is not allowed. A ``table``
    result needs the ``names`` of its table."""
    try:
        # Rebuilding from a dump checks the enums and that every number is finite.
        result = JobResult.model_validate(result.model_dump(mode="json", by_alias=True))
    except ValidationError as error:
        raise FirewallError("the result does not match the contract") from error
    _check_strings(result, request)
    if request.kind == "profile":
        _check_profile(result, request)
    elif request.kind == "bundle":
        _check_bundle(result, request)
    else:
        _check_table(result, request, names or TableNames())
    return result


def _check_strings(result: JobResult, request: JobRequest) -> None:
    if result.cause is not None:
        _check_cause(result.cause, result.status, request)
    if result.error is not None and not _ERROR.match(result.error):
        raise FirewallError("the error text is not '<ExceptionType> in <phase>'")
    if result.runner_version != __version__:
        raise FirewallError("the runner version is not this runner's version")
    _check_environment(result.environment)


def _check_cause(cause: RefusalCause, status: str, request: JobRequest) -> None:
    """A cause names a column of the request, a level of it and a count only when the count is no
    small cell; it belongs to a job that computed nothing."""
    if status != "not_computed":
        raise FirewallError("only a job that computed nothing carries a cause")
    ask = request.bundle
    named = (
        {
            *ask.columns,
            *ask.split.outcomes,
            *([ask.split.unit_column] if ask.split.unit_column else []),
        }
        if ask is not None
        else set()
    )
    if cause.column is not None and cause.column not in named:
        raise FirewallError("a cause names a column the request did not")
    if cause.count is not None and small_cells({"count": cause.count}, request_min_cell(request)):
        raise FirewallError("a cause shows a count below min_cell")


def request_min_cell(request: JobRequest) -> int:
    return request.bundle.min_cell if request.bundle is not None else DEFAULT_MIN_CELL


def _check_environment(environment: dict[str, str] | None) -> None:
    """The environment names this runner's own build and versions."""
    if environment is None:
        return
    own = runtime()
    for key, value in environment.items():
        if key not in own or own[key] != value:
            raise FirewallError("the environment holds a key or a value that is not allowed")


def _check_profile(result: JobResult, request: JobRequest) -> None:
    """A profile holds names, labels and aggregates. A free-text, identifier or personal-data
    variable lists no value, and a listed level has at least ``min_cell`` rows."""
    ask = request.profile
    if result.profile is not None:
        for v in result.profile.variables:
            _check_values(v, ask.options.min_cell)
    if result.recomputed is not None:
        known = {v.name: v for v in ask.variables}
        for item in result.recomputed:
            if item.name not in known:
                raise FirewallError("a recomputed summary names a variable that was not asked")
            if not set(item.absent_codes) <= set(known[item.name].missing_values):
                raise FirewallError("an absent code is not a missing code of the request")


def _check_values(v: Variable, min_cell: int) -> None:
    if v.values and (v.kind in ("identifier", "free_text") or "possible_pii" in v.flags):
        raise FirewallError(f"{v.name} lists values but holds free text, an id or personal data")
    if small := small_cells([x.model_dump(mode="json") for x in v.values], min_cell):
        raise FirewallError(
            f"{v.name} lists a level with fewer rows than min_cell: {small[0].path}"
        )


def _check_bundle(result: JobResult, request: JobRequest) -> None:
    """A bundle result holds the typed fields of ``BundleResult`` and nothing else: an estimate
    only when the job is done, no more rows used than it was given, and a failure line that is a
    line of the bundle. The contract already holds the exception type to a fixed list, and a
    module named by a failed import must be on ``KNOWN_MODULES``."""
    if result.profile is not None or result.recomputed is not None or result.table is not None:
        raise FirewallError("a bundle result holds the fields of another job")
    found = result.bundle
    if result.receipt is not None:
        raise FirewallError("a runner sets no receipt; the Platform does")
    searching = request.bundle.purpose == "search"
    if result.status == "done":
        if found is None or found.error is not None:
            raise FirewallError("a done bundle result holds an error or nothing")
        if searching and (found.estimate is not None or found.diagnostics is None):
            raise FirewallError("a search result holds diagnostics and no estimate")
        if not searching and (found.estimate is None or found.diagnostics is not None):
            raise FirewallError("a done bundle result holds no estimate")
    if found is None:
        return
    if result.status != "done" and (
        found.estimate is not None
        or found.negative_control is not None
        or found.diagnostics is not None
    ):
        raise FirewallError("a bundle that did not finish returns a number")
    if found.estimate is not None and found.estimate.n_used > found.n_rows:
        raise FirewallError("a bundle used more rows than it was given")
    if found.estimate is not None and small_cells(
        found.estimate.model_dump(mode="json"), request.bundle.min_cell
    ):
        raise FirewallError("a bundle estimate rests on fewer rows than min_cell")
    if (found.estimate is None) != (found.support is None):
        raise FirewallError("a bundle estimate carries who vouches for its support, and only it")
    lines = request.bundle.code.count("\n") + 1
    if found.error is not None and found.error.line is not None and found.error.line > lines:
        raise FirewallError("a bundle failure names a line the bundle does not have")
    if found.error is not None and found.error.module is not None:
        if found.error.type not in ("ImportError", "ModuleNotFoundError"):
            raise FirewallError("a bundle failure names a module but is not an import failure")
        if known_module(found.error.module) is None:
            raise FirewallError("a bundle failure names a module that is not on the closed list")
    if found.error is not None and found.error.hook and found.error.type != "AttributeError":
        raise FirewallError("a bundle failure names a hook but is not a missing attribute")


def _check_table(result: JobResult, request: JobRequest, names: TableNames) -> None:
    """One answer per call, each inside the rules of ``logos_tables.firewall``. While the results
    of the request's analysis are sealed, a call that is not outcome-blind must answer the
    refusal, whatever the computation gave."""
    calls = request.table.calls
    if result.status == "done" and (result.table is None or len(result.table) != len(calls)):
        raise FirewallError("the table answers do not match the calls of the request")
    check_sealed(result.table or [], request.table)
    check_answers(result.table or [], request.table, names)

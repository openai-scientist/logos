"""The output firewall: the last check before a result leaves the runner.

A result holds numbers about the rows, never the rows. Every string must be an id from the
request or a fixed word, so free text cannot carry a cell of the data out. The rules for a table
answer are ``logos_tables.firewall``, which the engine applies too."""

from __future__ import annotations

import re
import sys
import typing

from logos_contract import JobRequest, JobResult
from logos_contract.artifacts import Summary, Variable
from logos_contract.disclosure import binary_ones_small, small_cells, zero_count_shown
from logos_contract.jobs import BundleAsk, BundleError, BundleErrorType, RefusalCause, input_columns
from logos_tables.firewall import (
    TABLE_WORDS,
    FirewallError,
    TableNames,
    check_answers,
    check_sealed,
)
from pydantic import ValidationError

from logos_runner import __version__
from logos_runner.environment import computation_id, runtime

__all__ = ["TABLE_WORDS", "FirewallError", "TableNames", "check"]

#: The flag of a variable whose listed values the firewall took out.
VALUES_WITHHELD = "values_withheld"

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


_QUOTED = re.compile(r"""(['"`]).*?\1""", re.S)
_NUMBER = re.compile(r"(?<![\w.])\d[\w.]*")
_ALLOWED = re.compile(r"[^A-Za-z0-9_ .,:;()\[\]{}<>=+*/%-]")
_WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_ERROR_TYPES = frozenset(typing.get_args(BundleErrorType))
MESSAGE_CHARS = 200

#: What a word of an exception's text is replaced by when nothing vouches for it.
WITHHELD_WORD = "_"

#: The ordinary words of the exceptions that Python, numpy, pandas, scipy, statsmodels and
#: scikit-learn raise. A word outside this list, the request's columns and the bundle's own code
#: text is withheld, so an unquoted value of the data (a town, a name) cannot ride on a message.
MESSAGE_WORDS = frozenset(
    """a about above across after again against all allowed along already also am an and any are
    argument arguments array arrays as at attribute available axes axis be because been before
    between bool both bound bounds but by cannot cast casting categorical categories category
    column columns compute computed condition conditions contain contains convergence converge
    converged could count data dataframe dtype dtypes duplicate duplicates each either element
    elements empty equal error errors exceed exceeds expected factor fail failed failure fit
    fitted float for found from frame function given has have hessian if illegal import in
    incompatible index indexer infinite inf input inputs int integer invalid is it its key keys
    label labels length level levels like likelihood linear list log long mapping matrix may
    maximum mean method missing model module more must name names nan negative no non none not
    null number numeric numerical object objects of on one only operand operands operation or
    order out outcome overflow parameter parameters perfect positive possible predict prediction
    predictions raised range rank reached reduce regression required reshape result results row
    rows same sample samples seed separation series shape shapes should singular size sized
    singleton slice so some squared start stop string strings sum support supported than that the
    their then there these this to too true false two type types unable unexpected unhashable
    unknown unsupported use used using value values variable variables variance vector warning
    was were when where which while with without wrong zero""".split()  # noqa: SIM905
)


def message_vocabulary(ask: BundleAsk) -> frozenset[str]:
    """The words of an exception's text that are safe to name: the columns the request declared
    and the identifiers of the code the agent wrote, split into words."""
    declared = [
        *ask.columns,
        *ask.split.outcomes,
        *([ask.split.unit_column] if ask.split.unit_column else []),
        *([ask.outcome] if ask.outcome else []),
        *([ask.exposure] if ask.exposure else []),
        ask.code,
        *(step.model_dump_json() for step in ask.derive),
    ]
    return frozenset(word for text in declared for word in _WORD.findall(text))


def scrub_message(text: str, known: frozenset[str] = frozenset()) -> str:
    """An exception's text with each quoted literal and each number taken out and each word that
    is not known to be safe replaced by ``_``, so a value of the data cannot ride on it. A word
    stays when it is in ``known`` (the request's columns and the bundle's own identifiers), on
    ``MESSAGE_WORDS`` or the name of an exception type; the punctuation of a message stays. Only
    plain ASCII stays, and the text is cut to one line."""
    text = _QUOTED.sub("", text)
    text = _NUMBER.sub("", text)
    text = _ALLOWED.sub("", text)

    def keep(match: re.Match[str]) -> str:
        word = match.group()
        if word in known or word.lower() in MESSAGE_WORDS or word in _ERROR_TYPES:
            return word
        return WITHHELD_WORD

    return " ".join(_WORD.sub(keep, text).split())[:MESSAGE_CHARS]


def known_module(name: str | None) -> str | None:
    """``name`` when it is on the closed list of module names, else None."""
    return name if name in KNOWN_MODULES else None


def check(result: JobResult, request: JobRequest, names: TableNames | None = None) -> JobResult:
    """``result`` itself, or a profile with the listed values of a small-level variable taken out;
    ``FirewallError`` when a string or a number is not allowed. A ``table`` result needs the
    ``names`` of its table."""
    try:
        # Rebuilding from a dump checks the enums and that every number is finite.
        result = JobResult.model_validate(result.model_dump(mode="json", by_alias=True))
    except ValidationError as error:
        raise FirewallError("the result does not match the contract") from error
    _check_strings(result, request)
    if request.kind == "profile":
        result = _check_profile(result, request)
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
    if result.computation_id is not None and result.computation_id != computation_id(request):
        raise FirewallError("the computation id is not that of this request")


def _check_cause(cause: RefusalCause, status: str, request: JobRequest) -> None:
    """A cause names a column of the request and the floor, never a level or a count; it belongs
    to a job that computed nothing."""
    if status != "not_computed":
        raise FirewallError("only a job that computed nothing carries a cause")
    ask = request.bundle
    named = input_columns(ask) if ask is not None else set()
    if cause.column is not None and cause.column not in named:
        raise FirewallError("a cause names a column the request did not")


def _check_environment(environment: dict[str, str] | None) -> None:
    """The environment names this runner's own build and versions."""
    if environment is None:
        return
    own = runtime()
    for key, value in environment.items():
        if key not in own or own[key] != value:
            raise FirewallError("the environment holds a key or a value that is not allowed")


def _check_profile(result: JobResult, request: JobRequest) -> JobResult:
    """A profile holds names, labels and aggregates. A free-text, identifier or personal-data
    variable lists no value. A variable that lists a level of fewer than ``min_cell`` rows is
    handed over without its listed values and flagged ``values_withheld``; the rest of the profile
    goes on."""
    ask = request.profile
    if result.profile is not None:
        shown = [_shown_values(v, ask.options.min_cell) for v in result.profile.variables]
        if any(new is not old for new, old in zip(shown, result.profile.variables, strict=True)):
            result = result.model_copy(
                update={"profile": result.profile.model_copy(update={"variables": shown})}
            )
    if result.recomputed is not None:
        known = {v.name: v for v in ask.variables}
        for item in result.recomputed:
            if item.name not in known:
                raise FirewallError("a recomputed summary names a variable that was not asked")
            if not set(item.absent_codes) <= set(known[item.name].missing_values):
                raise FirewallError("an absent code is not a missing code of the request")
        result = result.model_copy(
            update={
                "recomputed": [
                    item.model_copy(
                        update={"summary": _zeros_shown(item.summary, ask.options.min_cell)}
                    )
                    for item in result.recomputed
                ]
            }
        )
    return result


def _zeros_shown(summary: Summary, min_cell: int) -> Summary:
    """``summary`` with no zero count that names few rows, or the few that are left of the filled
    ones, and no mean or sd of a 0/1 column that gives back such a count; the runner counts zeros
    of the whole table and states no other scope."""
    shown = zero_count_shown(summary.n_zero, summary.n_valid, min_cell)
    update: dict = {}
    if shown != summary.n_zero or summary.n_zero_of is not None:
        update |= {"n_zero": shown, "n_zero_of": None}
    ones = binary_ones_small(summary.mean, summary.min, summary.max, summary.n_valid, min_cell)
    if ones and summary.n_distinct in (None, 2):
        update |= {"mean": None, "sd": None}
    return summary.model_copy(update=update) if update else summary


def _shown_values(v: Variable, min_cell: int) -> Variable:
    """``v``, or ``v`` with no listed value when one of its levels has fewer than ``min_cell``
    rows: that level is itself the small cell, so none of its levels is named."""
    if v.values and (v.kind in ("identifier", "free_text") or "possible_pii" in v.flags):
        raise FirewallError(f"{v.name} lists values but holds free text, an id or personal data")
    summary = _zeros_shown(v.summary, min_cell)
    if summary is not v.summary:
        v = v.model_copy(update={"summary": summary})
    if small_cells([x.model_dump(mode="json") for x in v.values], min_cell):
        return v.model_copy(update={"values": [], "flags": [*v.flags, VALUES_WITHHELD]})
    return v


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
    if found.n_units is not None and found.n_units > found.n_rows:
        raise FirewallError("a bundle names more units than rows")
    made = {step.into for step in request.bundle.derive}
    for name, empty in found.derived_empty.items():
        if name not in made or (
            empty is not None and (empty > found.n_rows or 0 < empty < request.bundle.min_cell)
        ):
            raise FirewallError(
                "a bundle counts empty rows of a column it did not derive, or a few"
            )
    if found.estimate is not None and small_cells(
        found.estimate.model_dump(mode="json"), request.bundle.min_cell
    ):
        raise FirewallError("a bundle estimate rests on fewer rows than min_cell")
    if (found.estimate is None) != (found.support is None):
        raise FirewallError("a bundle estimate carries who vouches for its support, and only it")
    known = message_vocabulary(request.bundle)
    lines = request.bundle.code.count("\n") + 1
    for failure in (found.error, found.diagnostics.fold_error if found.diagnostics else None):
        if failure is not None:
            _check_failure(failure, lines, known)


def _check_failure(failure: BundleError, lines: int, known: frozenset[str]) -> None:
    """The failure of a bundle, or of one of its folds, names a line the bundle has, a module on
    the closed list only for a failed import, a hook only for a missing attribute, and a text
    that holds only words known to be safe."""
    if failure.line is not None and failure.line > lines:
        raise FirewallError("a bundle failure names a line the bundle does not have")
    if failure.module is not None:
        if failure.type not in ("ImportError", "ModuleNotFoundError"):
            raise FirewallError("a bundle failure names a module but is not an import failure")
        if known_module(failure.module) is None:
            raise FirewallError("a bundle failure names a module that is not on the closed list")
    if failure.hook and failure.type != "AttributeError":
        raise FirewallError("a bundle failure names a hook but is not a missing attribute")
    if failure.message and failure.message != scrub_message(failure.message, known):
        raise FirewallError("a bundle failure's text holds a value of the data")


def _check_table(result: JobResult, request: JobRequest, names: TableNames) -> None:
    """One answer per call, each inside the rules of ``logos_tables.firewall``. While the results
    of the request's analysis are sealed, a call that is not outcome-blind must answer the
    refusal, whatever the computation gave."""
    calls = request.table.calls
    if result.status == "done" and (result.table is None or len(result.table) != len(calls)):
        raise FirewallError("the table answers do not match the calls of the request")
    check_sealed(result.table or [], request.table)
    check_answers(result.table or [], request.table, names)

"""The jobs that read the whole file for the data card: ``profile`` and ``count``.

Both are pure functions of the request and the file, as ``execute`` is. They return aggregates
only; the disclosure level of a local dataset is applied afterwards, in ``disclosure``."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from logos_contract import JobRequest, JobResult, ProfileOptions
from logos_contract.artifacts import Variable
from logos_contract.jobs import IngestReport, ProfileResult, Recomputed
from logos_tables.counting import complete_cases
from logos_tables.masks import column_cells, occurs, settled_mask, valid_mask
from logos_tables.profiling import profile as profile_columns
from logos_tables.profiling import repeated_units, summarize
from logos_tables.reading import Loaded, read_dataset
from logos_tables.split import coarsest_unit, make_split

from logos_runner import __version__
from logos_runner.execute import file_sha256

#: The 1st and 99th percentile of each numeric variable, by name. They stay in the runner: the
#: ``standard`` level shows them in place of the minimum and the maximum.
Tails = dict[str, tuple[float, float]]
_TAIL_PERCENTILES = (1, 99)


def _snapshot_changed() -> JobResult:
    return JobResult(status="snapshot_changed", runner_version=__version__)


def _tails(numbers: pd.Series | None) -> tuple[float, float] | None:
    if numbers is None or numbers.empty:
        return None
    low, high = np.percentile(numbers.to_numpy(), _TAIL_PERCENTILES)
    return float(f"{low:.6g}"), float(f"{high:.6g}")


def profile(request: JobRequest, path: Path) -> tuple[JobResult, Tails]:
    """The card's variables of the file at ``path``, or the recomputed summaries of the variables
    the request names. An unreadable file raises ``TableError``."""
    ask = request.profile
    if file_sha256(path) != request.snapshot_sha256:
        return _snapshot_changed(), {}
    loaded = read_dataset(path, ask.filename, ask.options.max_unpacked_bytes)
    if ask.variables:
        return _recompute(ask.variables, loaded, ask.options)
    frame = loaded.frame
    variables = profile_columns(frame, loaded, ask.options)
    tails: Tails = {}
    for position, v in enumerate(variables):
        cells = column_cells(frame.iloc[:, position], v.name, loaded, ask.options)
        if (found := _tails(cells.numbers)) is not None:
            tails[v.name] = found
    unit = coarsest_unit(repeated_units(variables))
    profiled = ProfileResult(
        report=IngestReport.model_validate(loaded.to_report()),
        variables=variables,
        n_rows=len(frame),
        split=make_split(
            loaded.source.sha256, len(frame), ask.options, None if unit is None else frame[unit]
        ),
        disclosure=request.disclosure,
    )
    return JobResult(status="done", profile=profiled, runner_version=__version__), tails


def _recompute(
    variables: list[Variable], loaded: Loaded, options: ProfileOptions
) -> tuple[JobResult, Tails]:
    recomputed: list[Recomputed] = []
    tails: Tails = {}
    for v in variables:
        column = loaded.frame[v.name]
        cells = column_cells(column, v.name, loaded, options)
        settled = settled_mask(column, v, valid_mask(column, v.name, loaded, options))
        numbers = (
            None if cells.numbers is None else cells.numbers[settled.reindex(cells.numbers.index)]
        )
        if (found := _tails(numbers)) is not None:
            tails[v.name] = found
        recomputed.append(
            Recomputed(
                name=v.name,
                summary=summarize(column, v, loaded, options),
                absent_codes=[c for c in v.missing_values if not occurs(column, c)],
            )
        )
    return JobResult(status="done", recomputed=recomputed, runner_version=__version__), tails


def count(request: JobRequest, path: Path) -> JobResult:
    """For each variable set of the request, the rows valid on every variable of it."""
    if file_sha256(path) != request.snapshot_sha256:
        return _snapshot_changed()
    card = request.card
    loaded = read_dataset(path, card.source.filename)
    options = ProfileOptions(min_cell=card.min_cell)
    counts = complete_cases(loaded.frame, loaded, card, options, request.count)
    return JobResult(status="done", counts=counts, runner_version=__version__)

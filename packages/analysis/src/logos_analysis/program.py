"""Run one analysis program (an ``IndexedExperiment``) on a frame: the digest that pins it, the
prepared frame, the estimate with its declared fallbacks and the golden output."""

from __future__ import annotations

import dataclasses
import hashlib
import json
from importlib.metadata import version

import numpy as np
import pandas as pd
from logos_contract.artifacts import AnalysisFamily, DataCard, IndexedExperiment
from logos_contract.jobs import Estimate

from logos_analysis.frame import build_analysis
from logos_analysis.registry import Analysis, NotComputedError, estimate
from logos_analysis.registry import diagnose as run_diagnostics

_SIGNIFICANT_DIGITS = 10


def program_sha256(program: IndexedExperiment) -> str:
    """The digest of the program (canonical JSON) and of the installed analysis library, so a
    change of either changes the digest."""
    body = {"program": program.model_dump(mode="json"), "logos_analysis": version("logos-analysis")}
    text = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(text.encode()).hexdigest()


def outcome_sources(program: IndexedExperiment | dict) -> list[str]:
    """The columns the outcome of ``program`` is made from, so a twin draws columns of the table
    and the program's own transforms make the outcome on the drawn rows. An outcome that no
    transform makes is its own source; one a transform writes (``into``) is replaced by the columns
    that transform reads, through a chain of transforms. ``into`` counts as the analysis frame
    applies it: a scale of several columns writes it, a transform of one column writes it, and any
    other transform of several columns changes them in place."""
    data = program if isinstance(program, dict) else program.model_dump(mode="json")
    origin: dict[str, list[str]] = {}
    for transform in data.get("transforms") or []:
        names, into = transform["variables"], transform.get("into")
        if not into:
            continue
        if transform["kind"] in ("scale_sum", "scale_mean"):
            read = names
        elif len(names) == 1 or transform["kind"] in ("collapse", "binarize"):
            read = names[:1]
        else:
            continue
        origin[into] = [source for name in read for source in origin.get(name, [name])]
    outcome = data.get("outcome") or []
    return list(dict.fromkeys(source for name in outcome for source in origin.get(name, [name])))


def _try_estimate(analysis: Analysis, name: AnalysisFamily | None) -> Estimate | NotComputedError:
    try:
        return estimate(analysis, name)
    except NotComputedError as error:
        return error
    except Exception:  # a library failure on this data is a row that cannot be computed
        return NotComputedError("error")


def _try_diagnostics(analysis: Analysis, name: AnalysisFamily | None):
    try:
        return run_diagnostics(analysis, name)
    except Exception:  # a diagnostic that cannot run is not a finding
        return []


@dataclasses.dataclass(frozen=True)
class ProgramRun:
    """What ``run_program`` decided: the analysis the answer comes from, the estimate or the reason
    nothing computes, the fallback family that answered, and the covariates whose rare levels
    were merged before the program's own family was fitted again."""

    analysis: Analysis
    result: Estimate | str
    fallback: AnalysisFamily | None = None
    merged: tuple[str, ...] = ()


def _merged_levels(analysis: Analysis, name: str, rows: int) -> list[str]:
    """The levels of the categorical covariate ``name`` to merge: every level with fewer than
    ``rows`` rows, and with one such level also the smallest other one. The first level is the
    reference of the model and stays. Empty when the merge would leave fewer than two levels."""
    counts = analysis.frame[name].value_counts()
    card = [level for level in analysis.levels.get(name, []) if level in counts.index]
    levels = card + sorted(set(counts.index) - set(card))
    others = levels[1:]
    rare = [level for level in others if counts[level] < rows]
    if len(rare) == 1:
        rest = [level for level in others if level != rare[0]]
        if not rest:
            return []
        rare.append(min(rest, key=lambda level: counts[level]))
    return rare if len(rare) >= 2 else []


def _merge_rare_covariates(analysis: Analysis, rows: int) -> tuple[Analysis, tuple[str, ...]]:
    """The analysis with the rare levels of each categorical covariate merged into one level, and
    the covariates that changed."""
    frame, levels, changed = analysis.frame, analysis.levels, []
    for name in analysis.row.covariates:
        if name not in frame.columns or pd.api.types.is_numeric_dtype(frame[name]):
            continue
        rare = _merged_levels(analysis, name, rows)
        if not rare:
            continue
        label = " + ".join(rare)
        frame = frame.assign(**{name: frame[name].where(~frame[name].isin(rare), label)})
        order = [label if level == rare[0] else level for level in levels.get(name, [])]
        levels = {**levels, name: [level for level in order if level not in rare]}
        changed.append(name)
    return dataclasses.replace(analysis, frame=frame, levels=levels), tuple(changed)


def run_program(analysis: Analysis) -> ProgramRun:
    """The one place that decides what answers a program. The estimate of the program's family;
    when that fit separates and the plan registers the branch, the same family again after the
    rare levels of its categorical covariates are merged; when a declared fallback's condition
    holds (the estimate failed for that reason, or the diagnostic is bad) the fallback's family."""
    row = analysis.row
    result = _try_estimate(analysis, row.family)
    separated = isinstance(result, NotComputedError) and result.reason == "separation"
    if separated and analysis.merge_rare_below is not None:
        merged, columns = _merge_rare_covariates(analysis, analysis.merge_rare_below)
        refit = _try_estimate(merged, row.family) if columns else result
        if not isinstance(refit, NotComputedError):
            return ProgramRun(merged, refit, None, columns)
    diagnostics = _try_diagnostics(analysis, row.family) if row.fallbacks else []
    used = None
    for fallback in row.fallbacks:
        failed = isinstance(result, NotComputedError) and result.reason == fallback.when
        bad = any(d.check == fallback.when and d.bad for d in diagnostics)
        if failed or bad:
            result = _try_estimate(analysis, fallback.use)
            used = fallback.use
            break
    return ProgramRun(
        analysis, result.reason if isinstance(result, NotComputedError) else result, used
    )


def estimate_program(analysis: Analysis) -> Estimate | str:
    """The estimate ``run_program`` decides on, or the reason text when nothing computes."""
    return run_program(analysis).result


def prepare(
    program: IndexedExperiment,
    card: DataCard,
    frame: pd.DataFrame,
    seed: int,
    keep: np.ndarray | None = None,
    unit_column: str | None = None,
    merge_rare_below: int | None = None,
) -> Analysis | str:
    """The analysis of ``program`` on the rows ``keep`` selects (all rows by default), or the
    reason it cannot be built. ``unit_column`` names the column that repeats a unit;
    ``merge_rare_below`` is the threshold of the plan's separation branch."""
    rows = np.ones(len(frame), dtype=bool) if keep is None else keep
    try:
        built = build_analysis(frame, card, program, rows, seed, unit_column=unit_column)
        return dataclasses.replace(built, merge_rare_below=merge_rare_below)
    except NotComputedError as error:
        return error.reason
    except Exception:  # a library failure on this data is a program that cannot be computed
        return "error"


def compile_program(
    program: IndexedExperiment, card: DataCard, frame: pd.DataFrame, seed: int
) -> Estimate | str:
    """The estimate of the program on ``frame`` (all rows), or the reason it cannot be computed."""
    analysis = prepare(program, card, frame, seed)
    return analysis if isinstance(analysis, str) else estimate_program(analysis)


def significant(value: object) -> object:
    """A float rounded to 10 significant digits; any other value unchanged."""
    if isinstance(value, float):
        return float(f"{value:.{_SIGNIFICANT_DIGITS}g}")
    return value


def golden(program: IndexedExperiment, card: DataCard, frame: pd.DataFrame, seed: int) -> dict:
    """The program's estimate on ``frame`` with every number rounded to 10 significant digits,
    and the sha256 of its canonical JSON. A program that does not compute gives its reason."""
    result = compile_program(program, card, frame, seed)
    if isinstance(result, str):
        body: dict = {"not_computed": result}
    else:
        body = {k: significant(v) for k, v in result.model_dump(mode="json").items()}
    text = json.dumps(body, sort_keys=True, separators=(",", ":"))
    return {"sha256": hashlib.sha256(text.encode()).hexdigest(), "estimate": body}

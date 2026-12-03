"""What the plan as it stands is likely to conclude, read before the lock from the answers on the
exploration rows.

It is foresight, not a test: no confirmation row is read, and nothing here decides a verdict or
chooses a design. It states the foreseen claim of the plan as built, by the claim function that
judges the result after the unseal (``logos_analysis.verdict.judge_claim``), with the premises it
rests on and the estimate under each comparison the plan already holds. It also states the form of
an exposure with an order (per step over every level, or two levels and only their rows) with the
rows the test reads and the sentence the result will be able to say, and, once the power is
measured, a power below the plan's minimum with what would raise it. The agent and the researcher
read the same sentences."""

from __future__ import annotations

import math
from statistics import NormalDist
from typing import Any

from logos_analysis.rivals import assigned_at_random
from logos_analysis.verdict import (
    CONFIRMED,
    OPEN,
    STANDING,
    judge_claim,
    verdict_at_alpha,
)
from logos_engine.harness import Workspace

from logos_experiment_design import ledger, programs
from logos_experiment_design import timing as order
from logos_experiment_design.report.interpretation import interpretation
from logos_experiment_design.workbench import state
from logos_experiment_design.workspace import (
    diagnosis_alpha,
    hypothesis_of,
    limits_of,
    mapping,
    part_rows,
    population_choice,
    variables_of,
)


def outlook(ws: Workspace, hid: str) -> dict[str, Any] | None:
    """The outlook of ``hid``: the foreseen claim of the plan as built (``foresee``) and the
    sentences that say it. None when the planned design has no answer on the exploration rows."""
    answer = (ws.get(state.FIRST_ANSWERS) or {}).get(hid) or {}
    if "estimate" not in answer:
        return None
    claim = foresee(ws, hid)
    program = mapping(ws, "programs").get(hid) or {}
    lines = [claim["line"]] if claim else []
    lines += [line for line in (form_line(ws, hid, program, answer), power_line(ws, hid)) if line]
    return {
        **({"claim": {k: v for k, v in claim.items() if k != "line"}} if claim else {}),
        "lines": lines,
    }


# -- the foreseen claim of the plan ---------------------------------------------------------------

_Z95, _Z90 = NormalDist().inv_cdf(0.975), NormalDist().inv_cdf(0.95)


def answer_of(ws: Workspace, hid: str, columns: list[str]) -> dict[str, Any] | None:
    """The answer on the exploration rows of the design of ``hid`` that adjusts for ``columns``:
    the first answer for the plan's own set, else the tried design with that set; None when no
    such design was computed."""
    planned = (mapping(ws, "programs").get(hid) or {}).get("covariates") or []
    if set(columns) == set(planned):
        return (ws.get(state.FIRST_ANSWERS) or {}).get(hid)
    return next(
        (
            entry
            for entry in (ws.get(state.TRIED) or {}).get(hid) or []
            if set(entry["covariates"]) == set(columns)
        ),
        None,
    )


def needed(ws: Workspace, hid: str) -> list[list[str]]:
    """The adjustment sets of the timing comparisons the plan of ``hid`` holds that have no
    answer on the exploration rows yet."""
    found: list[list[str]] = []
    for fork in order.timing_forks(ws, hid):
        wanted = list(fork["program"].covariates)
        if answer_of(ws, hid, wanted) is None and all(set(wanted) != set(f) for f in found):
            found.append(wanted)
    return found


def projected(ws: Workspace, answer: dict[str, Any]) -> dict[str, Any] | None:
    """The estimate the confirmation rows would give if they gave the same value as the
    exploration rows: the value of ``answer`` with the standard error its interval implies,
    scaled to the expected number of usable confirmation rows. This assumes the usable fraction
    and information per usable row are similar across the split. None without an estimate."""
    if "estimate" not in answer:
        return None
    se = (answer["ci_high"] - answer["ci_low"]) / (2 * _Z95)
    if not se > 0:
        return None
    exploration = answer.get("n_rows") or part_rows(ws, "exploration", complete=True)
    confirmation = part_rows(ws, "confirmation", complete=True)
    if exploration and confirmation:
        # The ratio of usable counts under the same usable fraction is the split size ratio.
        se *= math.sqrt(exploration / confirmation)
    value = answer["estimate"]
    return {
        "metric": answer.get("metric"),
        "value": value,
        "se": se,
        "ci_low": value - _Z95 * se,
        "ci_high": value + _Z95 * se,
        "ci90_low": value - _Z90 * se,
        "ci90_high": value + _Z90 * se,
        "p_value": 2 * (1 - NormalDist().cdf(abs(value) / se)),
    }


def likely_verdict(ws: Workspace, hid: str, answer: dict[str, Any] | None) -> str | None:
    """The verdict the interpretation table of ``hid`` would give the projected estimate of
    ``answer`` at the level of the worst Holm step: the judge's own rule on the exploration
    estimate. None without an estimate or a decision rule."""
    rule = mapping(ws, "decision_rules").get(hid)
    found = projected(ws, answer) if answer else None
    if rule is None or found is None:
        return None
    table = interpretation(hid, rule, rule.get("label") or "exploratory")
    return verdict_at_alpha(found, table, {**rule, "alpha": diagnosis_alpha(ws, hid)})


def premises_of(ws: Workspace, hid: str) -> dict[str, str]:
    """The state of the order of each column a comparison of ``hid`` moves: ``confirmed`` for a
    researcher's answer, ``standing`` for an agent's order on a ground code checked that nobody
    contradicted, ``open`` otherwise: an agent's reason alone leaves the order open."""
    from logos_experiment_design.tools.dag import order_is_open  # noqa: PLC0415

    found = {c: STANDING for c in ledger.standing_orders(ws, hid) if order_is_open(ws, hid, c)}
    # a planned column whose order only the agent proposed is an open premise of the claim
    found.update(dict.fromkeys(order._agent_ordered(ws, hid), OPEN))  # noqa: SLF001
    found.update({c: CONFIRMED for c in order.words_of(ws, hid)})
    for fork in order.timing_forks(ws, hid):
        for column in _moved_by(ws, hid, fork):
            found.setdefault(column, OPEN)
    return found


def _moved_by(ws: Workspace, hid: str, fork: dict[str, Any]) -> list[str]:
    """The columns a timing comparison of ``hid`` moves."""
    if fork.get("column"):
        return [fork["column"]]
    planned = set((mapping(ws, "programs").get(hid) or {}).get("covariates") or [])
    return [c for c in fork["program"].covariates if c not in planned]


def claim_of(
    hid: str,
    verdict: str,
    comparisons: list[dict[str, Any]],
    premises: dict[str, str],
    rule: dict[str, Any],
    program: dict[str, Any],
    *,
    once: bool = False,
    diagram: bool = True,
) -> dict[str, Any]:
    """The claim the plan of ``hid`` would be allowed, by ``judge_claim``, when its design reads
    ``verdict`` and each timing comparison its own verdict: the foreseen claim, read before the
    lock from the projected exploration answers. ``once`` says no second computation covers the
    family, so the claim stays computed once."""
    table = interpretation(hid, rule, rule.get("label") or "exploratory")
    return judge_claim(
        verdict,
        comparisons=comparisons,
        premises=premises,
        unproven="no second computation covers its family" if once else None,
        planned_step=next((r["next_step"] for r in table if r["verdict"] == verdict), ""),
        premise="the plan as built",
        experiment_id=program.get("experiment_id"),
        exposure=list(program.get("exposure") or []),
        margin=rule.get("sesoi") is not None,
        diagram=diagram,
    )


def diagram_holds(ws: Workspace, hid: str) -> bool:
    """Whether the claim of ``hid`` may rest on its causal diagram: True for a claim that is not
    causal, or one whose exposure the records hold as assigned at random; for another causal one,
    a diagram is stored and no gap says it was not drawn or does not hold."""
    from logos_analysis.finding import DIAGRAM_GAPS  # noqa: PLC0415

    if (hypothesis_of(ws, hid) or {}).get("claim_type") != "causal":
        return True
    if assigned_at_random(ledger.records(ws), hid) is not None:
        return True
    return hid in mapping(ws, "dags") and not any(
        g["kind"] in DIAGRAM_GAPS and g["field"] == hid for g in state.gaps_of(ws)
    )


def foresee(ws: Workspace, hid: str) -> dict[str, Any] | None:
    """The foreseen claim of the plan of ``hid`` as built, by the claim function that judges the
    result after the unseal (``judge_claim``), applied to the projected exploration answers: the
    plan's own design and each timing comparison the plan holds, with the state of each premise
    those comparisons move. A family no second computation covers reads as computed once. It
    states the claim and what it rests on; it chooses nothing. None when the plan's design has no
    answer on the exploration rows. Prediction, not a test: no confirmation row is read."""
    from logos_experiment_design.families import COMPUTED_ONCE, second_path_of  # noqa: PLC0415

    program = mapping(ws, "programs").get(hid) or {}
    rule = mapping(ws, "decision_rules").get(hid) or {}
    columns = list(program.get("covariates") or [])
    answer = answer_of(ws, hid, columns)
    verdict = likely_verdict(ws, hid, answer)
    if answer is None or verdict is None:
        return None
    once = second_path_of(program.get("family") or "") == COMPUTED_ONCE
    comparisons, read = [], []
    for fork in order.timing_forks(ws, hid):
        other = answer_of(ws, hid, list(fork["program"].covariates))
        word = likely_verdict(ws, hid, other)
        entry = {
            "columns": _moved_by(ws, hid, fork),
            "premise": fork["change"],
            "experiment_id": fork["program"].experiment_id,
            **({"estimate": other["estimate"]} if other and "estimate" in other else {}),
            # a fork of a family the second computation covers is computed twice after the lock
            "second_path": "unproven" if once else "equal",
        }
        comparisons.append({**entry, "verdict": word or "not_computed"})
        if word is not None:
            read.append({**entry, "verdict": word})
    found = claim_of(
        hid,
        verdict,
        read,
        premises_of(ws, hid),
        rule,
        program,
        once=once,
        diagram=diagram_holds(ws, hid),
    )
    return {
        "covariates": columns,
        "estimate": answer.get("estimate"),
        "verdict": verdict,
        "comparisons": comparisons,
        **{k: found[k] for k in ("value", "codes", "reason", "next_step") if k in found},
        **({"conditional": found["conditional"]} if found.get("conditional") else {}),
        **({"assumes": found["assumes"]} if found.get("assumes") else {}),
        "line": _claim_line(hid, columns, answer, verdict, found, comparisons),
    }


def _claim_line(
    hid: str,
    columns: list[str],
    answer: dict[str, Any],
    verdict: str,
    found: dict[str, Any],
    comparisons: list[dict[str, Any]],
) -> str:
    adjusts = f"adjusting for {', '.join(columns)}" if columns else "adjusting for nothing"
    line = (
        f"{hid}, the plan as built ({adjusts}): first answer on the exploration rows "
        f"{answer['estimate']:.4g} (interval {answer['ci_low']:.4g} to {answer['ci_high']:.4g}). "
        f"If the confirmation rows agree, the test likely reads {verdict} and the claim is likely "
        f"{found['value']}: {found['reason']}."
    )
    shown = [
        f"{c['premise'].removeprefix('Comparison added by code: ').rstrip('.')}: "
        f"{c['estimate']:.4g} ({c['verdict']})"
        for c in comparisons
        if "estimate" in c
    ]
    return f"{line} Under the comparisons the plan holds: {'; '.join(shown)}." if shown else line


def _pair_of(ws: Workspace, program: dict[str, Any]) -> tuple[str, str] | None:
    """``(reference, compared)`` when the program compares two levels of an ordered exposure of
    numbers on the rows of those two levels only; None otherwise."""
    exposure = (program.get("exposure") or [""])[0]
    reference = program.get("reference_level")
    kept = next(
        (f["levels"] for f in program.get("population") or [] if f["variable"] == exposure),
        None,
    )
    if reference is None or not kept or not programs.ordered_numbers(ws, exposure):
        return None
    others = [str(x) for x in kept if str(x) != str(reference)]
    return (str(reference), others[0]) if len(others) == 1 else None


def form_line(
    ws: Workspace, hid: str, program: dict[str, Any], answer: dict[str, Any]
) -> str | None:
    """The form of an exposure with an order and more than two levels, with what it costs: the
    rows the test reads, and the sentence the result will be able to say."""
    exposure = (program.get("exposure") or [""])[0]
    if not exposure:
        return None
    rows = (
        f" On the exploration rows the design reads {answer['n_used']} of {answer['n_rows']} rows."
        if "n_used" in answer and "n_rows" in answer
        else ""
    )
    row = variables_of(ws).get(exposure) or {}
    if programs.reads_per_step(program):
        return (
            f"{hid}: {exposure} is read per one step of its scale over every level (a trend), so "
            f"every row counts and the result will say what goes with one more step of "
            f"{exposure}.{rows} It assumes each step adds the same amount; a contrast of two "
            "levels (set_comparison with two_levels) would read only the rows of those two."
        )
    if (pair := _pair_of(ws, program)) is not None:
        reference, compared = pair
        return (
            f"{hid}: {exposure} is compared as {compared} against {reference}: the test reads "
            f"only the rows with {exposure} {reference} or {compared}, and the rows of its other "
            f"levels leave it.{rows} The result will say what goes with {compared} against "
            f"{reference}, not with one more step of {exposure}; one step over every level "
            "(set_comparison with per_step) reads every row."
        )
    if row.get("type") == "numeric" and row.get("measure") == "count":
        unit = str(row.get("unit") or "").strip() or "unit"
        return (
            f"{hid}: {exposure} is a count, read as a number: the result will say what goes with "
            f"one more {unit} of {exposure}, over every row.{rows}"
        )
    return None


def power_line(ws: Workspace, hid: str) -> str | None:
    """When the measured power of the design at the margin is below the plan's aim: what it means
    for the result, and what would raise it. None before the power is measured."""
    from logos_experiment_design.plan import current_diagnosis  # noqa: PLC0415

    power = ((current_diagnosis(ws, hid) or {}).get("power") or {}).get("value")
    rule = mapping(ws, "decision_rules").get(hid) or {}
    needed = limits_of(ws).min_power
    if power is None or power >= needed or rule.get("sesoi") is None:
        return None
    program = mapping(ws, "programs").get(hid) or {}
    exposure = (program.get("exposure") or [""])[0]
    raise_by = []
    if _pair_of(ws, program) is not None:
        raise_by.append(
            f"reading {exposure} per step over every level, which takes back the rows the pair "
            "sets aside (set_comparison with per_step)"
        )
    if population_choice(ws, hid) is not None:
        raise_by.append("the rows the agent's population filter sets aside")
    raise_by.append("more rows than this table holds")
    return (
        f"{hid}: the power at the margin of {rule['sesoi']:.4g} is {power:.2f}, below the plan's "
        f"aim of {needed:.2f}: an effect of that size would often go undetected, and a significant "
        f"estimate of it would overstate it. The power sets no label; it is stated beside the "
        f"claim. What would raise it: {'; or '.join(raise_by)}. The "
        "margin is the researcher's and is never changed to raise the power."
    )


def lines(ws: Workspace) -> list[str]:
    """The outlook sentences of every hypothesis with a first answer."""
    found: list[str] = []
    for hid in ws.get(state.FIRST_ANSWERS) or {}:
        found += (outlook(ws, hid) or {}).get("lines") or []
    return found

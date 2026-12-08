"""Layer 1 and layer 3 of a result: the run status of each program and the assessment of each
claim. Layer 2, the verdict, is ``report.judge``.

Both functions are pure and read no model text. The flow is one way: the status reads the result
and the deviation log, the assessment reads the status, the verdict and what code recorded next
to it, and neither writes an earlier layer. A flag, a validity condition or a deviation acts only
here, never on the verdict.
"""

from __future__ import annotations

import typing
from collections.abc import Mapping, Sequence
from itertools import product
from typing import Any

from logos_analysis.rivals import unclosed
from logos_analysis.verdict import judge_claim, unsealed_before, weak_confirmation
from logos_contract.handoff import AnalysisPlan, SplitKind
from logos_contract.handoff_decisions import Decision
from logos_contract.jobs import NotComputed
from logos_engine.harness import Actor

from logos_execution.programs import FORK, MAIN, slots
from logos_execution.report.bundle import (
    RESULT_NOT_USED,
    SECOND_PATH_NOT_RUN,
    deviation_type,
    names_id,
)
from logos_execution.report.flags import FLAGS
from logos_execution.report.judge import claim_inputs, fork_verdict, forks_crossing_zero
from logos_execution.report.rivals import name_of

NOT_POSTED = "not_posted"
_LIBRARY_CODES = frozenset(typing.get_args(NotComputed))
_STANDS = ("computed", "deviated")
#: The ``actor`` of a deviation that code recorded.
CODE = Actor.code.value


def _not_computed_code(result: Mapping[str, Any] | None) -> str:
    """The code of a program without an estimate: the library's code, ``not_posted`` when it has
    no released result, ``error`` for a computation that failed twice."""
    if result is None:
        return NOT_POSTED
    found = result.get("not_computed")
    return found if found in _LIBRARY_CODES else "error"


def execution_status(
    experiment_id: str,
    result: Mapping[str, Any] | None,
    deviations: Sequence[Mapping[str, Any]],
    blind_end: Sequence[str],
) -> dict[str, Any]:
    """Layer 1 of one program, as ``ExecutionStatus`` holds it.

    The first that holds: the run ended before the unseal (``blind_end``); a deviation says the
    released result did not match the receipt of its post (``control_failed``); the result has no
    estimate (``not_computed`` with its code); a deviation of the log names the program by its id
    (``deviated``); else ``computed``. Only a deviation code wrote (``actor`` is ``code``) counts:
    the words of the agent change no layer."""
    if blind_end:
        return {"state": "blind_end", "code": None, "reason": "; ".join(blind_end)}
    named = [
        d
        for d in deviations
        if d.get("actor") == CODE and names_id(str(d.get("what") or ""), experiment_id)
    ]
    dropped = [d for d in named if deviation_type(str(d.get("what") or "")) == RESULT_NOT_USED]
    if dropped:
        return {"state": "control_failed", "code": None, "reason": str(dropped[0].get("why"))}
    if (result or {}).get("estimate") is None:
        why = (result or {}).get("not_computed") or "no result was posted for this program"
        return {"state": "not_computed", "code": _not_computed_code(result), "reason": str(why)}
    if named:
        return {
            "state": "deviated",
            "code": None,
            "reason": "; ".join(f"{d.get('what')}: {d.get('why')}" for d in named),
        }
    return {"state": "computed", "code": None, "reason": None}


def grade_flags(flags: Sequence[str]) -> list[str]:
    """The flags that bear on the claim: a flag of ``FLAGS`` with points, or one it does not hold
    (``report.grade`` lists that one too)."""
    return [f for f in flags if (entry := FLAGS.get(f)) is None or entry.points > 0]


def second_path_unproven(result: Mapping[str, Any] | None) -> str | None:
    """The reason the second computation of a main result with an estimate did not run; None when
    it ran (``equal`` or ``differs``) or the result has no estimate. A result that carries no
    second computation at all counts as one that did not run: the claim is never confirmed on
    the strength of a path that nobody checked."""
    if result is None or result.get("estimate") is None:
        return None
    found = result.get("second_path") or {}
    if found.get("status") in ("equal", "differs"):
        return None
    return str(found.get("reason") or SECOND_PATH_NOT_RUN)


def second_path_differs(result: Mapping[str, Any] | None) -> str | None:
    """The reason of a second computation that gave another number than the first; None when the
    two agree, the second did not run or the result has no estimate."""
    if result is None or result.get("estimate") is None:
        return None
    found = result.get("second_path") or {}
    if found.get("status") != "differs":
        return None
    return str(found.get("reason") or "the second computation gave another number")


def computed_once(result: Mapping[str, Any] | None) -> bool:
    """Whether a main result has an estimate that only one computation produced."""
    return second_path_unproven(result) is not None


def _lowering(
    flags: Sequence[str], identification: Mapping[str, Any] | None, crossing: Sequence[str]
) -> list[tuple[str, str]]:
    """The ``(code, reason)`` of each warning that lowers a supported claim. ``not_robust`` lowers
    it only when the sensitivity evidence is given and does not say ``robust``; the others
    (``crossing`` is the forks whose interval holds zero, under the code ``not_robust``: the
    wire holds no other code for it) always do."""
    found: list[tuple[str, str]] = []
    if crossing:
        found.append(("not_robust", "; ".join(crossing)))
    if (
        "not_robust" in flags
        and identification is not None
        and identification.get("status") != "robust"
    ):
        found.append(
            (
                "not_robust",
                "a robustness fork reaches another verdict and the sensitivity to an unmeasured "
                f"confounder does not carry the claim ({identification.get('reason')})",
            )
        )
    for flag in ("negative_control_associated", "adjustment_flips"):
        if flag in flags:
            found.append((flag, FLAGS[flag].words))
    return found


def assess(
    status: Mapping[str, Any],
    verdict: str,
    *,
    flags: Sequence[str] = (),
    not_fresh: bool = False,
    rivals: Sequence[Mapping[str, Any]] | None = None,
    unproven: str | None = None,
    differs: str | None = None,
    claim: Mapping[str, Any] | None = None,
    records: Sequence[Decision] = (),
    hypothesis_id: str = "",
    all_rows: bool = False,
    exposure_outcome: Sequence[tuple[str, str]] = (),
    evalue_computed: bool = False,
    weak: str | None = None,
    identification: Mapping[str, Any] | None = None,
    crossing: Sequence[str] = (),
) -> dict[str, Any]:
    """Layer 3 of the claim of one main program, as ``ClaimAssessment`` holds it.

    ``identification`` is the sensitivity of the main result to an unmeasured confounder
    (``report.grade.identification``; None when the caller has none). A ``not_robust`` flag
    lowers a supported claim to exploratory only when it is given and does not say ``robust``:
    a robustness fork that reaches another verdict, with no sensitivity evidence that carries the
    claim.

    ``status`` is layer 1 of the program and ``verdict`` its layer 2 word (the judge's words).
    ``not_fresh`` says
    that earlier runs on the same rows saw the claim; ``rivals`` are the rival explanations the
    plan names, each with its ``statement``, ``kind``, ``columns`` and whether the design
    ``handled`` it (None when the plan names none); ``unproven`` is the reason the second
    computation of the estimate did not run (None when it ran); ``differs`` is the reason of a
    second computation that gave another number (None when the two agree); ``claim`` is what
    ``report.judge.claim_inputs`` reads of the plan and the fork verdicts: the comparisons that
    move a column of unconfirmed timing and the state of each column's order.

    The rule table is ``logos_analysis.verdict.judge_claim``, the one the experiment design stage
    applies before the lock to state the foreseen claim; this function turns the confirmation
    results into its inputs. A handled rival does not close another one: an adjustment for two
    measured causes says nothing of a cause no column measures. Only a rival that can produce the
    relation without the exposure causing the outcome is open, and the records close one by a
    random assignment of the exposure of ``hypothesis_id`` or by rows not cut on its columns
    (``logos_analysis.rivals``, the rule the finding's claim kind reads too)."""
    state = status["state"]
    if state not in (*_STANDS, "blind_end", "control_failed", "not_computed"):
        raise ValueError(f"{state} is not a run status")
    found = judge_claim(
        verdict,
        **(claim or {}),
        status=status,
        unproven=unproven,
        differs=differs,
        graded=grade_flags(flags),
        not_fresh=not_fresh,
        open_rivals=[
            name_of(r)
            for r in unclosed(
                records,
                hypothesis_id,
                rivals or (),
                pairs=exposure_outcome,
                evalue_computed=evalue_computed,
            )
        ],
        all_rows=all_rows,
        weak=weak,
        lowered=_lowering(flags, identification, crossing),
    )
    return {
        key: found[key]
        for key in ("value", "codes", "reason", "rule_id", "conditional", "led_by")
        if found.get(key) is not None
    }


def with_layers(
    plan: AnalysisPlan,
    verdicts: Sequence[Mapping[str, Any]],
    results: Mapping[str, Mapping[str, Any]],
    deviations: Sequence[Mapping[str, Any]],
    blind_end: Sequence[str],
    evalues: Mapping[str, Mapping[str, Any] | None] | None = None,
) -> list[dict[str, Any]]:
    """Copies of ``verdicts`` with layer 1 on each (main program, fork, validation) and layer 3 on
    each main verdict, read from its flags, its timing condition, its freshness label, the rivals
    the plan names and the E-value of its hypothesis (``evalues``, by hypothesis id). The
    workspace keeps no layer: the records and the bundle compute them from what it holds when
    they are built, so a run that a stop cut and a run that went straight give the same layers,
    and the layers agree with the deviation log they are published with."""
    mains = {h["program"]["experiment_id"]: h for h in plan.hypotheses}
    found: list[dict[str, Any]] = []
    for verdict in verdicts:
        experiment_id = verdict["experiment_id"]
        status = execution_status(experiment_id, results.get(experiment_id), deviations, blind_end)
        layered = {**verdict, "execution_status": status}
        if (hypothesis := mains.get(experiment_id)) is not None:
            evalue = (evalues or {}).get(verdict["hypothesis_id"])
            layered["assessment"] = assess(
                status,
                verdict["verdict"],
                flags=verdict.get("flags") or [],
                # the fork verdicts are found among ``verdicts`` by their program
                claim=claim_inputs(plan, verdict, verdicts, results),
                # a second look at the same rows, whatever the question (S2)
                not_fresh=unsealed_before(verdict),
                # the rivals the plan names, each with whether the design handles it
                rivals=hypothesis.get("rivals") or None,
                records=plan.decisions,
                hypothesis_id=verdict["hypothesis_id"],
                exposure_outcome=list(
                    product(
                        hypothesis["program"].get("exposure") or [],
                        hypothesis["program"].get("outcome") or [],
                    )
                ),
                evalue_computed=bool(evalue) and "gap" not in evalue,
                weak=weak_confirmation(hypothesis, unsealed_before(verdict)),
                identification=verdict.get("identification"),
                crossing=forks_crossing_zero(plan, verdict["hypothesis_id"], results),
                unproven=second_path_unproven(results.get(experiment_id)),
                differs=second_path_differs(results.get(experiment_id)),
                # the researcher chose every row with no confirmation part: the claim is exploratory
                all_rows=(hypothesis.get("split_choice") or {}).get("kind")
                == SplitKind.exploratory_all,
            )
            if verdict.get("not_judged"):
                # the judge could not read the plan: the claim stays inconclusive and says why
                layered["assessment"] = {
                    **layered["assessment"],
                    "value": "inconclusive",
                    "codes": ["inconclusive"],
                    "reason": verdict["reason"],
                }
        found.append(layered)
    return found


def locked_programs(plan: AnalysisPlan) -> list[tuple[str, str, str]]:
    """The programs of the locked plan that a verdict judges: (experiment id, hypothesis id, kind)
    of each main program, each fork and each external validation, in plan order."""
    found = [(s.entry_id, s.hypothesis_id, s.kind) for s in slots(plan) if s.kind in (MAIN, FORK)]
    found += [(f"{hid}-validation", hid, "validation") for hid in plan.external_validation or {}]
    return found


def unposted_rows(
    plan: AnalysisPlan,
    verdicts: Sequence[Mapping[str, Any]],
    deviations: Sequence[Mapping[str, Any]],
    blind_end: Sequence[str],
    reasons: Mapping[str, str] | None = None,
) -> list[dict[str, Any]]:
    """One verdict row, with its layer 1, for each locked program that has no verdict, so that no
    program leaves the reporting manifest unseen. The row is ``not_computed`` with the code
    ``not_posted`` and the reason the workspace holds (``reasons``: experiment id to reason). A run
    that ended before the unseal judges nothing and gets no row."""
    if blind_end or not verdicts:
        return []
    judged = {v["experiment_id"] for v in verdicts}
    found: list[dict[str, Any]] = []
    for experiment_id, hid, kind in locked_programs(plan):
        if experiment_id in judged:
            continue
        stub = {"experiment_id": experiment_id, "hypothesis_id": hid, "kind": kind}
        status = execution_status(experiment_id, None, deviations, blind_end)
        if why := (reasons or {}).get(experiment_id):
            status = {**status, "reason": why}
        row = fork_verdict(plan, stub)
        found.append({**row, "execution_status": status})
    return found

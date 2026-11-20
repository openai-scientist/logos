"""The eleven contract items: one check per item, each over the workspace only.

A check never reads a table or a setting. It compares what the tools stored with what the rest of
the workspace implies, so a value that went stale after another change reads as red. A reason names
the hypothesis and the field. An item that does not apply to the run passes on its own."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import replace
from typing import Any

from logos_engine.harness import Actor, CheckResult, ContractItem, ContractOutcome, Workspace

from logos_experiment_design import covariates, programs, releases
from logos_experiment_design.families import ADJUSTING
from logos_experiment_design.plan import assemble, current_diagnosis, lock_for
from logos_experiment_design.report.figures import figure_problems
from logos_experiment_design.report.interpretation import interpretation_problems
from logos_experiment_design.report.rehearsal import rehearsal, rehearsal_problems
from logos_experiment_design.report.render import render_hash, render_preregistration, render_sap
from logos_experiment_design.report.structure import structure_problems
from logos_experiment_design.tiered_lock import problems as tier_problems
from logos_experiment_design.timing import unplaced_problems
from logos_experiment_design.tools.aside import FAILED_PROGRAMS, record_aside
from logos_experiment_design.tools.comparison import comparison_pending
from logos_experiment_design.tools.dag import dag_issues
from logos_experiment_design.tools.decision import rule_problems
from logos_experiment_design.tools.diagnosis import DiagnosisArgs
from logos_experiment_design.tools.estimands import estimand_problems
from logos_experiment_design.tools.forecast import forecasts_problems
from logos_experiment_design.tools.own_question import OWN_QUESTIONS
from logos_experiment_design.tools.premortem import premortem_pending
from logos_experiment_design.tools.prior import prior_pending
from logos_experiment_design.tools.program import constant_covariate_problems, fixed_variables
from logos_experiment_design.tools.protocol import protocol_problems
from logos_experiment_design.tools.robustness import entry_problems
from logos_experiment_design.tools.tiers import tiers_pending
from logos_experiment_design.tools.timing import timing_pending
from logos_experiment_design.tools.validation import validation_problems
from logos_experiment_design.workbench import state as workbench
from logos_experiment_design.workbench.task import lock_task
from logos_experiment_design.workspace import (
    digest,
    hypotheses_of,
    hypothesis_of,
    limits_of,
    mapping,
    put,
    validation_sources_of,
)

_SHOWN = 3
#: Theta may miss the SESOI by this share before the planted effect is not the SESOI.
PLANTED_TOLERANCE = 0.05
#: The share of 95 % intervals that lie inside the SESOI band when the effect is at the SESOI.
EQUIVALENCE_RATE = 0.025


def _red(problems: list[str]) -> CheckResult:
    if not problems:
        return CheckResult(True)
    more = f"; and {len(problems) - _SHOWN} more" if len(problems) > _SHOWN else ""
    return CheckResult(False, "; ".join(problems[:_SHOWN]) + more)


def _each(ws: Workspace, name: str, problems: Callable[[str, Any], list[str]]) -> list[str]:
    stored = mapping(ws, name)
    return [p for h in hypotheses_of(ws) for p in problems(h["id"], stored.get(h["id"]))]


def check_estimands(ws: Workspace) -> CheckResult:
    found = _each(ws, "estimands", lambda hid, e: estimand_problems(ws, hid, e))
    if not found and ws.get("estimand_approval") != digest(mapping(ws, "estimands")):
        found.append(
            "the researcher has not approved the estimands; define_estimands needs approval"
        )
    return _red(found)


def check_protocols(ws: Workspace) -> CheckResult:
    return _red(_each(ws, "protocols", lambda hid, p: protocol_problems(ws, hid, p)))


def _causal(ws: Workspace) -> list[dict[str, Any]]:
    return [h for h in hypotheses_of(ws) if h["claim_type"] == "causal"]


def _adjusting_problem(
    hid: str, program: dict[str, Any], chosen: set[str], not_empty: str, source: str, fix: str = ""
) -> str | None:
    """The problem when the program's covariates differ from what the claim adjusts for."""
    if chosen and program["family"] not in {f.value for f in ADJUSTING}:
        return (
            f"{hid}: {not_empty} but family {program['family']} "
            "ignores covariates; use a family that adjusts "
            f"({', '.join(sorted(f.value for f in ADJUSTING))})"
        )
    if set(program["covariates"]) != chosen:
        return (
            f"{hid}: the program's covariates ({', '.join(program['covariates'])}) "
            f"must equal {source} ({', '.join(sorted(chosen))}){fix}"
        )
    return None


def check_adjustment(ws: Workspace) -> CheckResult:
    causal = _causal(ws)
    others = [h for h in hypotheses_of(ws) if h["claim_type"] != "causal"]
    if not causal and not any(
        h.get("covariates") or covariates.added_of(ws, h["id"]) for h in others
    ):
        if unplaced := unplaced_problems(ws):
            return _red(unplaced)
        return CheckResult(True, "no causal claim and no covariate", not_applicable=True)
    found: list[str] = []
    for h in causal:
        dag = mapping(ws, "dags").get(h["id"])
        problems = dag_issues(ws, h["id"], dag)
        program = mapping(ws, "programs").get(h["id"])
        if not problems and dag is not None and program is not None:
            # a variable the population filter holds at one value is conditioned on by the
            # restriction, so it is not a covariate of the program
            waived = programs.waived_of(ws, h["id"])
            problems += programs.waiver_problems(ws, h["id"], waived)
            chosen = set(dag["adjustment_set"]) - fixed_variables(program) - set(waived)
            problem = _adjusting_problem(
                h["id"], program, chosen, "the adjustment set is not empty", "the adjustment set"
            )
            if problem:
                problems.append(problem)
        found += problems
    for h in others:
        program = mapping(ws, "programs").get(h["id"])
        if program is None:
            continue
        waived = programs.waived_of(ws, h["id"])
        found += programs.waiver_problems(ws, h["id"], waived)
        added = covariates.added_of(ws, h["id"])
        found += covariates.addition_problems(ws, h["id"], added)
        chosen = covariates.chosen_for_claim(ws, h) - fixed_variables(program) - set(waived)
        source = (
            "the default covariates code chose and the columns the researcher added, less any a "
            "population filter holds fixed"
        )
        if covariates.unadjusted_many_level(ws, h["id"]):
            # no registry family adjusts an exposure with three or more levels; the plan states
            # that the estimate is an unadjusted association
            chosen = set()
            source = "nothing, as no family adjusts an exposure with three or more levels"
        problem = _adjusting_problem(
            h["id"],
            program,
            chosen,
            "the plan has default covariates",
            source,
            "; call set_program with those covariates",
        )
        if problem:
            found.append(problem)
    return _red(found + unplaced_problems(ws))


def check_programs(ws: Workspace) -> CheckResult:
    found: list[str] = []
    status = mapping(ws, "compile_status")
    for h in hypotheses_of(ws):
        hid = h["id"]
        program = mapping(ws, "programs").get(hid)
        if program is None:
            found.append(f"{hid}: it has no program")
            continue
        found += programs.problems(ws, hid, program) + programs.measure_problems(ws, hid, program)
        found += programs.unit_waiver_problems(ws, hid, programs.unit_waived_of(ws, hid))
        found += releases.exposure_level_problems(ws, hid, program)
        found += constant_covariate_problems(hid, program)
        current = programs.current(ws, hid)
        seen = status.get(hid)
        stale = not (current and seen and seen["program_sha256"] == programs.sha(current))
        if not stale and seen["main"] != "ok":
            found.append(f"{hid}: the program does not compute on the twin ({seen['main']})")
    return _red(found)


def check_unit_breaks(ws: Workspace) -> CheckResult:
    if not ws.get("unit_breaks"):
        return CheckResult(True, "the snapshot records no unit break", not_applicable=True)
    found: list[str] = []
    for h in hypotheses_of(ws):
        program = programs.current(ws, h["id"])
        if program is not None:
            found += programs.break_problems(ws, h["id"], program.model_dump(mode="json"))
    return _red(found)


def keep_unit_breaks(ws: Workspace) -> bool:
    """The repair ended and a unit break is still in a program: keep it, so the plan states it as
    a limitation and the lock does not wait. False when nothing is open."""
    kept = {hid: list(cols) for hid, cols in mapping(ws, "unit_breaks_kept").items()}
    changed = False
    for h in hypotheses_of(ws):
        program = programs.current(ws, h["id"])
        if program is None:
            continue
        for b in programs.break_limitations(ws, h["id"], program.model_dump(mode="json")):
            if b["how"] == "open":
                kept.setdefault(h["id"], []).append(b["column"])
                changed = True
    if changed:
        put(ws, "unit_breaks_kept", kept, Actor.code)
    return changed


def check_decision_rules(ws: Workspace) -> CheckResult:
    found = _each(ws, "decision_rules", lambda hid, r: rule_problems(ws, hid, r))
    plan = assemble(ws)
    found += structure_problems(plan.family_structure, plan.hypotheses)
    for item in plan.hypotheses:
        if item["interpretation"]:
            found += interpretation_problems(item["interpretation"], item["id"])
    return _red(found)


def check_robustness(ws: Workspace) -> CheckResult:
    found = _each(ws, "robustness", lambda hid, e: entry_problems(ws, hid, e))
    status = mapping(ws, "compile_status")
    for h in hypotheses_of(ws):
        hid, seen = h["id"], status.get(h["id"])
        main = programs.current(ws, hid)
        if main is None or not seen or seen["program_sha256"] != programs.sha(main):
            continue
        forks = dict(programs.fork_programs(ws, hid))
        results = [
            seen["forks"][name]["result"]
            for name, fork in forks.items()
            if name in seen["forks"] and seen["forks"][name]["sha"] == programs.sha(fork)
        ]
        if forks and len(results) == len(forks) and "ok" not in results:
            found.append(f"{hid}: no robustness fork computes on the twin ({results[0]})")
    return _red(found)


def null_count(entry: dict[str, Any]) -> int:
    """The replicates the false-positive rate of a diagnosis entry was counted over."""
    if entry["direction"] == "≈ 0":
        return int(entry["planted"]["reps"])
    null = entry["null"]
    # an entry stored before the rate came from the null replicates counted permutations
    return int(null["replicates"] if "replicates" in null else null.get("permutations", 0))


def tail_problems(ws: Workspace, hid: str, entry: dict[str, Any], program: Any) -> list[str]:
    """A heavy-tailed numeric exposure or outcome needs a recorded choice: a log transform of it
    in the program, or a tail choice saying why it stays on its raw scale. Code does not force
    the transform."""
    released = (entry.get("twin") or {}).get("releases") or []
    answer = mapping(ws, "release_answers").get(released[0]) if released else None
    columns = (answer or {}).get("columns") or {}
    logged = {v for t in program.transforms if t.kind == "log" for v in t.variables}
    recorded = (mapping(ws, "tail_choices").get(hid) or {}).keys()
    limit = limits_of(ws).tail_ratio_limit
    found: list[str] = []
    for name in dict.fromkeys([*program.exposure, *program.outcome]):
        ratio = releases.tail_ratio(columns.get(name) or {})
        if ratio is None or ratio <= limit or name in logged or name in recorded:
            continue
        found.append(
            f"{hid}: {name} has heavy tails (its 1st-to-99th percentile range is {ratio:.1f} "
            f"interquartile ranges; a normal variable has 3.5) and the plan records no choice. "
            f"Add a log transform of {name} to the program, or call set_program again with a "
            f"tail_choices entry for {name} that says why it stays on its raw scale"
        )
    return found


def _diagnosis_problems(ws: Workspace, hid: str) -> list[str]:
    limits = limits_of(ws)
    program, rule = programs.current(ws, hid), mapping(ws, "decision_rules").get(hid)
    if program is None or rule is None:
        return [f"{hid}: set the program and the decision rule, then run run_diagnosis"]
    entry = current_diagnosis(ws, hid)
    if entry is None:
        seen = mapping(ws, "compile_status").get(hid)
        if seen and seen["program_sha256"] == programs.sha(program) and seen["main"] != "ok":
            return [f"{hid}: the program does not compute on the twin ({seen['main']})"]
        stale = hid in mapping(ws, "diagnosis")
        why = (
            "was made for an earlier program or SESOI; run run_diagnosis again"
            if stale
            else ("is missing; run run_diagnosis")
        )
        return [f"{hid}: the design diagnosis {why}"]
    found: list[str] = []
    cap = (
        " (the diagnosis stopped at its time cap; make the program cheaper: fewer covariates or "
        "levels, or a cheaper family)"
        if entry.get("stopped_by_time_cap")
        else ""
    )
    known = {r["id"] for r in ws.get("releases") or []}
    twin = entry.get("twin") or {}
    if not twin.get("releases") or not set(twin["releases"]) <= known:
        found.append(f"{hid}: the twin names releases that are not in the release log")
    fidelity = twin.get("fidelity") or {}
    if fidelity.get("marginal_max_tv", 1) > limits.twin_tv_max:
        found.append(
            f"{hid}: twin marginals differ from the release by {fidelity.get('marginal_max_tv')}, "
            f"above {limits.twin_tv_max}"
        )
    if fidelity.get("correlation_max_abs_diff", 1) > limits.twin_corr_max:
        found.append(
            f"{hid}: twin correlations differ from the release by "
            f"{fidelity.get('correlation_max_abs_diff')}, above {limits.twin_corr_max}"
        )
    null = entry["null"]
    equivalence = rule["direction"] == "≈ 0"
    # the false-positive rate on the simulated tables with no effect is about alpha, so its window
    # moves with the level; the share of 95 % intervals inside the band with the effect at the
    # SESOI is about 0.025 whatever the level. Neither window is narrower than three Monte Carlo
    # standard errors of the rate on either side, or a correct test would fail by chance alone
    level = EQUIVALENCE_RATE if equivalence else entry["alpha"]
    scale = 1.0 if equivalence else level / limits.alpha
    counted = null_count(entry)
    spread = 3 * math.sqrt(level * (1 - level) / max(1, counted))
    fpr_low = max(0.0, min(limits.fpr_low * scale, level - spread))
    fpr_high = max(limits.fpr_high * scale, level + spread)
    if equivalence:  # the rate is the share of intervals inside the band at the SESOI
        if null["false_positive_rate"] > fpr_high:
            found.append(
                f"{hid}: the share of intervals inside the SESOI band when the effect is at the "
                f"SESOI is {null['false_positive_rate']:.3f}, above {fpr_high:.4g}"
            )
    elif counted < 1:
        found.append(
            f"{hid}: the program computed on no simulated table with no effect, so its "
            f"false-positive rate is not measured{cap}"
        )
    elif not fpr_low <= null["false_positive_rate"] <= fpr_high:
        found.append(
            f"{hid}: the false-positive rate {null['false_positive_rate']:.3f} over {counted} "
            f"simulated tables with no effect is outside [{fpr_low:.4g}, {fpr_high:.4g}]"
        )
    planted = entry["planted"]
    if planted["reps"] < 1 or entry["power"]["reps"] < limits.power_reps:
        found.append(
            f"{hid}: {entry['power']['reps']} repetitions ran ({planted['reps']} computed), "
            f"{limits.power_reps} are needed{cap}"
        )
    elif planted["interval"]:
        # the planted effect has the sign of the rule: negative for "< 0"
        wanted = -rule["sesoi"] if rule["direction"] == "< 0" else rule["sesoi"]
        if abs(planted["theta"] - wanted) > PLANTED_TOLERANCE * rule["sesoi"]:
            found.append(
                f"{hid}: the planted effect {planted['theta']:.4g} does not reach the SESOI "
                f"{wanted:.4g}"
            )
        if planted["coverage"] < limits.coverage_min:
            found.append(
                f"{hid}: interval coverage {planted['coverage']:.3f} is below {limits.coverage_min}"
            )
        # the bias is an estimate from the repetitions, so its own Monte Carlo error is read with
        # it: noise of the simulation alone does not decide whether a plan can lock
        margin = limits.power_mcse_factor * planted.get("mcse_bias", 0.0)
        if abs(planted["bias"]) - margin > limits.bias_tolerance * abs(planted["theta"]):
            found.append(
                f"{hid}: the bias {planted['bias']:.4g} exceeds {limits.bias_tolerance} of the "
                f"planted effect by more than {limits.power_mcse_factor} Monte Carlo errors "
                f"(each {planted.get('mcse_bias', 0.0):.4g})"
            )
    if entry["power"].get("value") is None:
        found.append(f"{hid}: power was not computed")
    if "agrees" not in (entry.get("split") or {}):
        found.append(f"{hid}: the split agreement is not recorded")
    return found + tail_problems(ws, hid, entry, program)


def check_design_diagnosis(ws: Workspace) -> CheckResult:
    return _red([p for h in hypotheses_of(ws) for p in _diagnosis_problems(ws, h["id"])])


def _cannot_be_diagnosed(ws: Workspace, hid: str) -> str | None:
    """Why the test of ``hid`` will not pass, in plain words, or None. Two different programs that
    do not compute count, as the set_aside tool requires, and so does a finished test of the current
    program that fails a check: the agent had its repair and the numbers stand. Anything else (a
    stale or missing test, a missing tail choice, a fault of the data host) has a repair, so code
    does not end the hypothesis for it."""
    program = programs.current(ws, hid)
    if program is None:
        return None
    seen = mapping(ws, "compile_status").get(hid) or {}
    if (
        seen.get("program_sha256") == programs.sha(program)
        and seen.get("main") != "ok"
        and len(seen.get("failed_shas") or []) >= FAILED_PROGRAMS
    ):
        return f"{FAILED_PROGRAMS} different programs of it did not compute"
    entry = current_diagnosis(ws, hid)
    if entry is None:
        return None
    tails = tail_problems(ws, hid, entry, program)
    measured = [p for p in _diagnosis_problems(ws, hid) if p not in tails]
    return f"its test failed a check, even after the repair: {measured[0]}" if measured else None


def set_aside_undiagnosed(ws: Workspace) -> bool:
    """The repair ended and the diagnosis is still unmet: leave out the hypotheses whose test cannot
    finish, so the plan locks with the others and states the gap. False when there is none, or when
    no hypothesis would stay: the researcher then has to say what to do. The primary leaves last,
    so the primary that takes its place is one that stays."""
    # the claim the student stated is never left out by code: it stays red for the researcher
    found = {
        h["id"]: None if h.get("origin") == "student" else _cannot_be_diagnosed(ws, h["id"])
        for h in hypotheses_of(ws)
    }
    leaving = {hid: reason for hid, reason in found.items() if reason}
    if not leaving or len(leaving) == len(found):
        return False
    primary_last = sorted(
        leaving, key=lambda hid: bool((hypothesis_of(ws, hid) or {}).get("primary"))
    )
    for hid in primary_last:
        record_aside(ws, hid, f"Code left it out: {leaving[hid]}.")
    return True


def diagnosis_call(ws: Workspace) -> tuple[str, DiagnosisArgs] | None:
    """The diagnosis of every hypothesis, when one has none for its program and decision rule:
    the call the tool makes with no hypothesis ids, which computes only those missing and returns
    the others as stored."""
    missing = [h["id"] for h in hypotheses_of(ws) if current_diagnosis(ws, h["id"]) is None]
    return ("run_diagnosis", DiagnosisArgs()) if missing else None


def unharmonised(ws: Workspace) -> list[str]:
    """The validation sources whose harmonisation has no pair and no recorded absence. That is no
    answer: every column would read as having no counterpart and the plan would name no validation
    without saying why. No tool of this stage can pair columns."""
    return [
        s["id"]
        for s in validation_sources_of(ws)
        if (h := s.get("harmonisation")) and not h.get("pairs") and not h.get("absent")
    ]


def check_external_validation(ws: Workspace) -> CheckResult:
    if not validation_sources_of(ws):
        return CheckResult(True, "no validation source", not_applicable=True)
    if unanswered := unharmonised(ws):
        return CheckResult(
            False,
            f"the snapshot pairs no column of {', '.join(unanswered)} with the primary table and "
            "records no absence, so no hypothesis can be validated there; the dataset stage must "
            "harmonise it first (a tool of this stage cannot)",
        )
    return _red(_each(ws, "external_validation", lambda hid, e: validation_problems(ws, hid, e)))


def check_forecasts(ws: Workspace) -> CheckResult:
    return _red(forecasts_problems(ws))


# -- the lock -----------------------------------------------------------------------------------


#: The items whose checks a workbench run keeps; every other item passes as not applicable and its
#: part of the plan is a named gap.
WORKBENCH_ITEMS = ("estimands", "protocols", "adjustment", "programs")


def workbench_problems(ws: Workspace) -> dict[str, list[str]]:
    """What is wrong with the design code built, by item: each hypothesis has an estimand, a
    protocol (a causal claim a diagram), a program the registry accepts for the columns, and a
    golden output on the twin. These checks block the lock; the parts the workbench does not make
    do not."""
    found: dict[str, list[str]] = {key: [] for key in WORKBENCH_ITEMS}
    for h in hypotheses_of(ws):
        hid = h["id"]
        estimand = mapping(ws, "estimands").get(hid)
        found["estimands"] += estimand_problems(ws, hid, estimand)
        found["protocols"] += protocol_problems(ws, hid, mapping(ws, "protocols").get(hid))
        if h["claim_type"] == "causal":
            found["adjustment"] += dag_issues(ws, hid, mapping(ws, "dags").get(hid))
        program = mapping(ws, "programs").get(hid)
        if program is None:
            found["programs"].append(f"{hid}: it has no program")
            continue
        # the workbench builds on the tools, which import this module: read it at call time
        from logos_experiment_design.workbench.build import program_problems

        invalid, _ = program_problems(ws, hid, program)
        found["programs"] += invalid
        diagnosis = current_diagnosis(ws, hid)
        if diagnosis is None or not (diagnosis.get("golden") or {}).get("sha256"):
            found["programs"].append(f"{hid}: the program has no golden output on the twin")
    return found


def build_problems(ws: Workspace) -> list[str]:
    """What code finds wrong with what it builds from the plan: figure slots, renders, rehearsal
    and the lock tiers. A workbench run checks only that the renders are the same twice."""
    plan = assemble(ws)
    if workbench.on(ws):
        return [
            f"the {name} does not render the same twice"
            for name, render in (
                ("statistical analysis plan", render_sap),
                ("preregistration", render_preregistration),
            )
            if render_hash(render(plan)) != render_hash(render(plan))
        ]
    # Code builds one flow diagram and one main slot per hypothesis, and no tool adds a slot, so the
    # floor asks for no more main slots than code can build for this plan.
    min_main_figures = min(limits_of(ws).min_main_figures, 1 + len(plan.hypotheses))
    found = figure_problems(plan.figure_slots, plan.hypotheses, min_main_figures)
    if render_hash(render_sap(plan)) != render_hash(render_sap(plan)):
        found.append("the statistical analysis plan does not render the same twice")
    if render_hash(render_preregistration(plan)) != render_hash(render_preregistration(plan)):
        found.append("the preregistration does not render the same twice")
    return found + rehearsal_problems(rehearsal(plan), min_main_figures) + tier_problems(ws)


def render_hashes(ws: Workspace) -> dict[str, str]:
    plan = assemble(ws)
    return {
        "sap_sha256": render_hash(render_sap(plan)),
        "preregistration_sha256": render_hash(render_preregistration(plan)),
    }


READY = "the plan is ready; lock_plan locks it with the researcher's approval"
LOCK_ACTION = "experiment_design.lock_plan"


def lock_give_up_refusal(ws: Workspace) -> str:
    """Why the agent may not give the lock up: the plan is ready and the researcher has not been
    asked to lock it in this stage. A gap that stays open is a limit the plan states, and the
    researcher decides on it at the lock; it is no reason to end without asking them. Empty once
    the researcher was asked: lock_plan was called, or they answered a question the agent put in
    its own words (they may have said the design should not be locked), or while the plan is not
    ready."""
    if check_lock(ws).reason != READY:
        return ""
    if any(entry.action == LOCK_ACTION for entry in ws.decision_entries()):
        return ""
    if any(e.get("status") == "answered" for e in ws.get(OWN_QUESTIONS) or []):
        return ""
    return (
        "the plan can be locked as it stands: call lock_plan, which asks the researcher. A gap "
        "that stays open does not stop the lock; the plan and the result state it as a limit, "
        "and the researcher decides whether that is acceptable"
    )


def check_lock(ws: Workspace) -> CheckResult:
    stored = ws.get("lock")
    if stored is None:
        if others := unmet(ws):
            return CheckResult(False, "it waits for " + "; ".join(others[:_SHOWN]))
        if found := build_problems(ws):
            return _red(found)
        if not workbench.on(ws) and (
            pending := (
                comparison_pending(ws)
                or timing_pending(ws)
                or prior_pending(ws)
                or premortem_pending(ws)
                or tiers_pending(ws)
            )
        ):
            return CheckResult(False, pending)
        return CheckResult(False, READY)
    plan = assemble(ws)
    expected = lock_for(ws, plan, stored["locked_by"], stored["locked_at"])
    for field in (
        "spec_hash",
        "program_hash",
        "golden_outputs_hash",
        "snapshot_version",
        "split_digest",
    ):
        if getattr(expected, field) != stored[field]:
            return CheckResult(False, _stale(f"{field} differs"))
    if [f.model_dump(mode="json") for f in expected.forecasts] != (stored.get("forecasts") or []):
        return CheckResult(False, _stale("forecasts differ"))
    if mapping(ws, "lock_renders") != render_hashes(ws):
        return CheckResult(False, _stale("a render differs"))
    return CheckResult(True)


def _stale(what: str) -> str:
    return (
        f"the lock does not match the plan: {what}. The plan changed after the researcher locked "
        "it, so the lock commits nothing: lock_plan asks them to lock the plan as it stands, or "
        "reopen_lock asks them to reopen it so the plan can change first"
    )


def locked(ws: Workspace) -> bool:
    """Whether the plan is locked and the lock still matches it."""
    return ws.get("lock") is not None and check_lock(ws).ok


ESTIMAND, ANALYSIS = "estimand", "analysis"
#: Items one repair task owns together, each group with its goal. The lock and the external
#: validation stay alone.
OUTCOMES = (
    ContractOutcome(
        ESTIMAND, "each hypothesis has an estimand, a target trial protocol and an adjustment set"
    ),
    ContractOutcome(
        ANALYSIS,
        "a plan whose programs, diagnosis, robustness checks and decision rules all pass",
    ),
)
CONTRACT = [
    ContractItem("estimands", "estimands", check_estimands, outcome=ESTIMAND),
    ContractItem("protocols", "protocols", check_protocols, ("estimands",), outcome=ESTIMAND),
    ContractItem("adjustment", "dags", check_adjustment, ("estimands",), outcome=ESTIMAND),
    ContractItem("programs", "programs", check_programs, ("estimands",), outcome=ANALYSIS),
    ContractItem(
        "unit_breaks",
        "programs",
        check_unit_breaks,
        ("programs",),
        label="the columns with a unit break",
        last_resort=keep_unit_breaks,
        outcome=ANALYSIS,
    ),
    ContractItem(
        "decision_rules", "decision_rules", check_decision_rules, ("programs",), outcome=ANALYSIS
    ),
    ContractItem("robustness", "robustness", check_robustness, ("programs",), outcome=ANALYSIS),
    ContractItem(
        "design_diagnosis",
        "diagnosis",
        check_design_diagnosis,
        ("programs", "decision_rules", "robustness"),
        diagnosis_call,
        label="the test of the plan on a stand-in table",
        if_stuck="The plan cannot be locked without this test, so the analysis cannot start. Send "
        "this stage back with fewer or simpler hypotheses; the log of the run holds the agent's "
        "full reason.",
        last_resort=set_aside_undiagnosed,
        outcome=ANALYSIS,
    ),
    ContractItem(
        "external_validation", "external_validation", check_external_validation, ("programs",)
    ),
    ContractItem(
        "forecasts", "forecasts", check_forecasts, ("design_diagnosis",), outcome=ANALYSIS
    ),
    ContractItem(
        "lock",
        "lock",
        check_lock,
        (
            "estimands",
            "protocols",
            "adjustment",
            "programs",
            "unit_breaks",
            "decision_rules",
            "robustness",
            "design_diagnosis",
            "forecasts",
        ),
        give_up_refusal=lock_give_up_refusal,
        task=lock_task,
    ),
]


#: The share of the stage budget and the turns of one task of the lock.
LOCK_BUDGET_SHARE = 0.6
LOCK_TURNS = 40


def workbench_contract(items: list[ContractItem]) -> list[ContractItem]:
    """The contract of a workbench run: the items of ``WORKBENCH_ITEMS`` read the checks of the
    design code built, the others pass as not applicable, and the lock keeps its own check. In any
    other run each item checks as it did."""

    def wrapped(item: ContractItem) -> ContractItem:
        if item.key == "lock":
            # In a workbench run the task of the lock is the whole design: reading it, the
            # researcher's questions, the rehearsal, the power and the lock, about twenty calls
            # that each send the conversation again. It gets the budget of that work.
            return replace(item, budget_share=LOCK_BUDGET_SHARE, turns=LOCK_TURNS)

        def check(ws: Workspace) -> CheckResult:
            if not workbench.on(ws):
                return item.check(ws)
            if item.key in WORKBENCH_ITEMS:
                return _red(workbench_problems(ws)[item.key])
            return CheckResult(True, "the workbench does not make this part", not_applicable=True)

        return replace(item, check=check)

    return [wrapped(i) for i in items]


def unmet(ws: Workspace) -> list[str]:
    """The reasons of every item but the lock that is not met. An external validation that no tool
    of this stage can set (the dataset stage left the harmonisation empty) is secondary to the
    plan: it stays a gap and does not hold the lock."""
    if workbench.on(ws):
        return [
            f"{key}: {first}"
            for key, found in workbench_problems(ws).items()
            for first in found[:1]
        ]
    reasons = []
    for item in CONTRACT:
        if item.key == "lock" or (item.key == "external_validation" and unharmonised(ws)):
            continue
        checked = item.check(ws)
        if not checked.ok and not checked.not_applicable:
            reasons.append(f"{item.key}: {checked.reason}")
    return reasons

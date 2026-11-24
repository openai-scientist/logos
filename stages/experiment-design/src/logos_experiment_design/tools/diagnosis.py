"""run_diagnosis: build the twin of each program from released aggregates and diagnose the program
on it by simulation.

The releases come from the data host through one table job. The twin holds no relation between the
outcome and any other variable; the diagnosis plants the effect. When the exposure is numeric and
the program has covariates, the data host also releases the R squared of the exposure on them, and
the power the twin measures is taken down by the variance the twin lacks. Every number is computed
here."""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import Any

from logos_analysis import twin
from logos_analysis.program import compile_program, prepare
from logos_analysis.registry.regression import constant_covariates
from logos_contract.actions import ActionGroup, ActionType
from logos_engine import StepError, Tool
from logos_engine.context import RunContext
from logos_engine.harness import Actor, HarnessTool, Workspace, current_workspace
from pydantic import BaseModel, Field

from logos_experiment_design import names, programs, releases
from logos_experiment_design.plan import current_diagnosis, planned_forks
from logos_experiment_design.plan import label_reason as plan_label_reason
from logos_experiment_design.report.interpretation import interpretation
from logos_experiment_design.science import diagnosis as science
from logos_experiment_design.science import label as science_label
from logos_experiment_design.science import noncentrality
from logos_experiment_design.tools.common import first, refuse, unknown_hypothesis
from logos_experiment_design.tools.decision import label_for
from logos_experiment_design.workspace import (
    diagnosis_alpha,
    hypotheses_of,
    limits_of,
    mapping,
    put,
    split_kind,
    split_of,
    variables_of,
)

#: Sent before a computation of minutes starts and as it goes, so the researcher is not left
#: with a silent run. It holds which hypothesis, which computation and how many of its rounds
#: ran, and no value of any result.
PROGRESS = f"{names.ENGINE_KEY}.progress"
#: What each part of a diagnosis does, in the words of a progress event.
_PART_WORDS = {
    science.TWIN: "drawing a simulated table and timing one fit",
    science.STRENGTH: "finding the planted effect that equals the stated effect",
    science.REPLICATES: "running the design on fresh simulated tables, with no effect and with it",
    science.GOLDEN: "fixing the reference output",
}
#: The share of the time cap after which the remaining robustness forks are not compiled.
FORK_SHARE = 0.2
#: The fewest rows of the twin whose R squared of the exposure is compared with the release's.
FIT_ROWS = 20_000
# The Local Node Platform contract caps each Design relations call at 24 columns.
NODE_RELATIONS_MAX_COLUMNS = 24
FORK_RELEASE_GAP = "fork_columns_not_released"
RUN_DIAGNOSIS = ActionType(name="experiment_design.run_diagnosis", group=ActionGroup.read_compute)
RELATIONS_TEXT = (
    "rank correlations among the variables other than the outcome; the outcome is independent of "
    "all of them"
)
ALL_ROWS_TEXT = (
    "; this run has no split, so they come from every row, and the program's filters apply to "
    "the stand-in rows"
)
EXPOSURE_FILTER_TEXT = (
    "; a filter on the exposure was not sent to the data host, because the outcome within the rows "
    "it keeps relates the two, so the released values come from the rows without it and the "
    "filter applies to the stand-in rows"
)
HINT = (
    "Change the program with set_program, then run the diagnosis again. 'levels' means one of: "
    "the program has no reference_level (a categorical exposure) or no event_level (logistic "
    "regression, Fisher exact); a population filter drops the reference or event level; a "
    "transform renames it; a scale_mean transform scores a column whose labels are words."
)


class DiagnosisArgs(BaseModel):
    hypothesis_ids: list[str] = Field(
        default_factory=list, description="Hypotheses to diagnose; none means all of them."
    )


def twin_size(ws: Workspace, complete: int) -> int:
    """The rows of the twin: the size of the confirmation part. With a split the release holds
    only the other parts, so the complete rows of the release are scaled by the confirmation
    fraction over the fractions of the released parts. Without a split the release holds every
    row."""
    scale = 1.0
    parts = releases.released_parts(ws)
    fractions = split_of(ws).get("fractions") or {}
    released = sum(fractions[p] for p in parts)
    if parts and released > 0:
        scale = fractions.get("confirmation", 1 - released) / released
    return max(1, round(complete * scale))


def split_entry(ws: Workspace, n: int, power: float) -> dict[str, Any]:
    """Whether the confirmation rows the split keeps give the power the plan needs (recorded,
    never a reason to stop): the twin has as many rows as the confirmation part, counted from the
    released rows of the other parts."""
    split = split_of(ws)
    kind = split.get("kind") or "none"
    min_power = limits_of(ws).min_power
    agrees = power >= min_power
    part = "every row" if kind == "none" else "the size of the confirmation part"
    return {
        "kind": kind,
        "n_confirmation": n,
        "required_n": split.get("required_n"),
        "agrees": agrees,
        "reason": (
            f"power {power:.3f} at the SESOI with {n} rows ({part}); the plan needs {min_power}"
        ),
    }


def _release_for(ws: Workspace, args: dict[str, Any]) -> dict[str, Any]:
    found = releases.find_release(ws, args)
    assert found is not None  # the caller released every call first
    return found


def repeated_units(
    ctx: RunContext, ws: Workspace, program: Any, n: int
) -> tuple[science.RepeatedUnits | None, str | None]:
    """How the ``n`` rows of the analysis repeat the unit the snapshot names: the units they hold
    and the share of the exposure and of the outcome that lies between units, from the data host.
    ``(None, None)`` when the snapshot names no analysis unit. When the data host cannot say, the
    units are ``None`` (the power stays unadjusted) and the second item states why."""
    column = split_of(ws).get("analysis_unit")
    if not column:
        return None, None
    names = [program.exposure[0], program.outcome[0]]
    known = variables_of(ws)
    if any(name not in known for name in names):
        return None, (
            f"the rows repeat the units of {column}, but the exposure or the outcome is a column "
            "the program creates, so the share of it between units was not measured and the "
            "power is not adjusted for the repeated units"
        )
    try:
        _, answers = releases.ask(
            ctx,
            ws,
            [releases.unit_icc_args(ws, name, column) for name in names],
            op="unit_icc",
        )
    except StepError as exc:
        return None, (
            f"the rows repeat the units of {column}, but the share of the exposure and of the "
            f"outcome between units could not be released ({exc}), so the power is not adjusted "
            "for the repeated units"
        )
    found = [a.get("unit_icc") or {} for a in answers]
    if any("icc" not in f for f in found):
        why = next(f.get("reason") or "an error" for f in found if "icc" not in f)
        return None, (
            f"the rows repeat the units of {column}, but the share of the exposure or of the "
            f"outcome between units is not defined ({why}), so the power is not adjusted for the "
            "repeated units"
        )
    exposure, outcome = found
    per_unit = exposure["n_rows"] / exposure["n_units"]
    return (
        science.RepeatedUnits(
            n_units=max(2, round(n / per_unit)),
            icc_exposure=float(exposure["icc"]),
            icc_outcome=float(outcome["icc"]),
        ),
        None,
    )


def _compile_error(hid: str, name: str, reason: str, constant: list[str] | None = None) -> str:
    named = (
        f" The covariates {', '.join(constant)} hold one value in the rows of the program, so "
        "they adjust for nothing: remove them from the program (for a causal claim, from the "
        "adjustment set with set_dag) or widen the population."
        if constant
        else ""
    )
    return f"{hid}: {name} does not compute on the twin ({reason}).{named} {HINT}"


def local_release(ctx: RunContext) -> bool:
    return (ctx.params.get("dataset") or {}).get("storage") == "local"


def local_rehearsal_args(
    ws: Workspace, hid: str
) -> tuple[dict[str, Any], dict[str, Any], list[str]]:
    """Extend the main release with eligible fork columns, on the main release's rows."""
    main = mapping(ws, "programs")[hid]
    base = releases.relations_args(ws, main)
    known = variables_of(ws)
    snapshot = ws.get("snapshot") or {}
    sensitive = snapshot.get("sensitive_columns") or {}
    profile = (snapshot.get("table_profile") or {}).get("columns") or {}
    columns = {c["name"]: c for c in base["columns"]}
    related = list(base["related"])
    requests = {
        fork["name"]: releases.relations_args(ws, fork["program"])
        for fork in planned_forks(ws, hid)
    }
    blocked: dict[str, str] = {}
    for args in requests.values():
        additions = {}
        for column in args["columns"]:
            name = column["name"]
            if name in columns:
                continue
            shown = profile.get(name) or {}
            levels = len(shown.get("levels") or []) + (shown.get("levels_not_listed") or 0)
            if name in sensitive or known[name].get("role") == "key":
                blocked[name] = f"{name} is marked sensitive or identifying"
            elif column["kind"] == "categorical" and levels > base["max_levels"]:
                blocked[name] = f"{name} has too many levels for the release"
            else:
                additions[name] = column
        if len(columns) + len(additions) <= NODE_RELATIONS_MAX_COLUMNS:
            columns.update(additions)
    notes = []
    for fork, args in requests.items():
        related.extend(name for name in args["related"] if name in columns and name not in related)
        missing = [c["name"] for c in args["columns"] if c["name"] not in columns]
        if missing:
            reasons = [
                blocked.get(name, f"{name} would exceed the Local Node's column limit")
                for name in missing
            ]
            notes.append(
                f"Fork {fork} will lack a column description because {' and '.join(reasons)}."
            )
    return base, {**base, "columns": list(columns.values()), "related": related}, notes


def local_rehearsal_release(
    ctx: RunContext, ws: Workspace, hid: str
) -> tuple[dict[str, Any], list[str], str | None]:
    """Use one widened Local release, or keep the main program's release if the gate refuses."""
    base, args, notes = local_rehearsal_args(ws, hid)
    reason = releases.release_missing(ctx, ws, [args])
    if args == base:
        return args, notes, reason
    held = {c["name"] for c in base["columns"]}
    added = {c["name"] for c in args["columns"]} - held
    if reason is None:
        answer = releases.answer_of(ws, _release_for(ws, args)["id"])
        # The existing Execution prelude gate also applies its floor to the replayed card.
        if answer["complete"] < max(100, 20 * args["min_cell"]):
            reason = "too few complete rows for the Local Node's rehearsal card"
        else:
            unlabelled = [
                name
                for name, column in answer["columns"].items()
                if name in added and column["kind"] == "categorical" and not column["levels"]
            ]
            if unlabelled:
                reason = (
                    f"the data host could not release any level labels for {', '.join(unlabelled)}"
                )
    if reason:
        known = variables_of(ws)
        for fork in planned_forks(ws, hid):
            missing = [
                name for name in programs.read_columns(fork["program"], known) if name in added
            ]
            if missing:
                notes.append(
                    f"Fork {fork['name']} needs {', '.join(missing)} outside the rehearsal card "
                    f"because the wider release could not be used ({reason})."
                )
        args = base
        reason = releases.release_missing(ctx, ws, [base])
    return args, notes, reason


def _needed(
    ws: Workspace, ids: list[str], shared: dict[str, dict[str, Any]] | None = None
) -> dict[str, list[tuple[str, dict[str, Any], dict[str, Any]]]]:
    """Per hypothesis the programs to compile with the call that releases the data of each: the
    main program first, then the forks (a fork whose variables the main release holds shares it).

    Every release of a hypothesis covers the main program's population (with no split: every
    row). A fork that needs other columns gets a release of its columns over that population; its
    own population filter is applied to the twin rows by the program, never sent to the data host.
    Every release keeps the ``rows`` argument of the main release."""
    found: dict[str, list[tuple[str, dict[str, Any], dict[str, Any]]]] = {}
    shared = shared or {}
    for hid in ids:
        main = mapping(ws, "programs")[hid]
        main_args = shared[hid] if hid in shared else releases.relations_args(ws, main)
        held = {c["name"] for c in main_args["columns"]}
        rows = [("main", main, main_args)]
        for fork in (mapping(ws, "robustness").get(hid) or {}).get("forks", []):
            if hid in shared:
                rows.append((fork["name"], fork["program"], main_args))
                continue
            fork_args = {
                **releases.relations_args(ws, fork["program"]),
                "population": main_args["population"],
            }
            own = {c["name"] for c in fork_args["columns"]} <= held
            rows.append((fork["name"], fork["program"], main_args if own else fork_args))
        found[hid] = rows
    return found


def _release_all(
    ctx: RunContext,
    ws: Workspace,
    plan: dict[str, list[tuple[str, dict[str, Any], dict[str, Any]]]],
) -> str | None:
    """Release what no earlier release holds, in one table job; the reason it failed, or None."""
    return releases.release_missing(ctx, ws, [a for rows in plan.values() for _, _, a in rows])


def _rows_to_draw(
    program: Any, card: Any, answer: dict[str, Any], n: int, kept: int, seed: int
) -> int:
    """The rows to draw so that about ``kept`` of them pass the filters of the program."""
    trial = prepare(program, card, twin.draw_twin(answer, card, n, seed), seed)
    if isinstance(trial, str) or trial.frame.empty:
        return n  # the compile that follows reports why this program does not run
    return max(1, round(kept * n / len(trial.frame)))


def _exposure_share(program: Any, sent: Any, card: Any, frame: Any, seed: int) -> float:
    """The share of the twin rows that the program's filters on an exposure keep, among the rows
    its other filters (``sent``) keep; 1 when either does not build."""
    full, rest = prepare(program, card, frame, seed), prepare(sent, card, frame, seed)
    if isinstance(full, str) or isinstance(rest, str) or rest.frame.empty:
        return 1.0  # the compile that follows reports why this program does not run
    return len(full.frame) / len(rest.frame)


def _say_progress(ctx: RunContext, hid: str) -> science.Progress:
    """The progress of the diagnosis of ``hid`` as activity events: the part that runs and the
    rounds of it done. A diagnosis reads stand-in rows drawn from released aggregates only, and
    the event holds counts of rounds, never an estimate or whether a round computed."""

    def say(part: str, done: int, total: int) -> None:
        where = f" ({done} of {total})" if part == science.REPLICATES else ""
        ctx.emit(
            PROGRESS,
            {"phase": "power", "hypothesis_id": hid, "part": part, "done": done, "total": total},
            f"{hid}: {_PART_WORDS[part]}{where}",
            check=False,
        )

    return say


def _diagnose_one(
    ctx: RunContext,
    ws: Workspace,
    hid: str,
    rows: list[tuple[str, dict[str, Any], dict[str, Any]]],
    notes: Sequence[str] = (),
) -> dict[str, Any]:
    started = time.monotonic()
    settings = ctx.settings
    limits = limits_of(ws)
    variables = ws.get("variables")
    program = programs.current(ws, hid)
    assert program is not None
    rule = mapping(ws, "decision_rules")[hid]
    seed = settings.golden_seed

    def twin_of(args: dict[str, Any]) -> tuple[dict[str, Any], Any, dict[str, Any], int]:
        release = _release_for(ws, args)
        answer = releases.answer_of(ws, release["id"])
        card = twin.twin_card(answer, variables, limits.min_cell)
        return release, card, answer, twin_size(ws, int(answer["complete"]))

    status: dict[str, Any] = {"program_sha256": programs.sha(program), "forks": {}}
    release, card, answer, n = twin_of(rows[0][2])
    exposures = releases.exposures_of_all(ws)
    sent = program.model_copy(
        update={"population": [f for f in program.population if f.variable not in exposures]}
    )
    # with no split the filters the release carried cut the twin, and the real analysis has the
    # rows they keep
    kept = answer.get("complete_within")
    if kept is not None:
        n = _rows_to_draw(sent, card, answer, n, int(kept), seed)
    analysed = n if kept is None else int(kept)
    frame = twin.draw_twin(answer, card, n, seed)
    if sent.population != program.population:
        # a filter on an exposure was not sent, so it cuts the twin as well: the real analysis
        # keeps the share of the rows it keeps there
        analysed = max(1, round(analysed * _exposure_share(program, sent, card, frame, seed)))
    result = compile_program(program, card, frame, seed)
    status["main"] = result if isinstance(result, str) else "ok"
    # every different program of this hypothesis that did not compute: set_aside needs two
    failed = (mapping(ws, "compile_status").get(hid) or {}).get("failed_shas") or []
    status["failed_shas"] = sorted(
        {*failed, programs.repair_sha(ws, hid, program)} if status["main"] != "ok" else failed
    )
    fork_programs = dict(programs.fork_programs(ws, hid))
    for name, row, args in rows[1:]:
        fork = fork_programs[name]
        if time.monotonic() - started > FORK_SHARE * settings.diagnosis_seconds:
            # the cap bounds all the work of one hypothesis, the forks included
            status["forks"][name] = {"sha": programs.sha(fork), "result": "time_cap"}
            continue
        _, fcard, fanswer, fn = twin_of(args)
        fframe = frame if args is rows[0][2] else twin.draw_twin(fanswer, fcard, fn, seed)
        missing = [
            c for c in programs.read_columns(row, variables_of(ws)) if fcard.variable(c) is None
        ]
        outcome = (
            f"the rehearsal release could not describe {', '.join(missing)}"
            if missing
            else compile_program(fork, fcard, fframe, seed)
        )
        status["forks"][name] = {
            "sha": programs.sha(fork),
            "result": outcome if isinstance(outcome, str) else "ok",
        }
    put(ws, "compile_status", {**mapping(ws, "compile_status"), hid: status}, Actor.code)
    if status["main"] != "ok":
        constant: list[str] = []
        if status["main"] == "design_invalid":
            analysis = prepare(program, card, frame, seed)
            constant = [] if isinstance(analysis, str) else constant_covariates(analysis)
        raise science.DiagnosisError(_compile_error(hid, "the program", status["main"], constant))
    diagnosis_settings = science.DiagnosisSettings(
        alpha=diagnosis_alpha(ws, hid),
        power_reps=settings.power_reps,
        big_factor=settings.big_factor,
        max_rows=settings.max_rows,
        seconds=max(0.0, settings.diagnosis_seconds - (time.monotonic() - started)),
        golden_seed=settings.golden_seed,
    )
    units, unit_note = repeated_units(ctx, ws, program, n)
    entry = science.diagnose(
        program,
        card,
        lambda size, draw_seed: twin.draw_twin(answer, card, size, draw_seed),
        n,
        rule["sesoi"],
        rule["direction"],
        diagnosis_settings,
        units,
        interpretation(hid, rule, rule.get("label", "")),
        _say_progress(ctx, hid),
    )
    if unit_note is not None:
        entry["notes"].append(unit_note)
    entry["notes"].extend(notes)
    entry["program_sha256"] = programs.sha(program)
    entry["power"]["n"] = analysed
    fit = rows[0][2].get("exposure_fit")
    if fit is not None and rule["direction"] != science.EQUIVALENCE:
        # the twin holds a categorical covariate only through the rank of its level codes, so the
        # real standard error of the exposure is larger than the twin's when the two are related
        wide = twin.draw_twin(answer, card, max(n, FIT_ROWS), seed)
        noncentrality.collinearity_entry(
            entry,
            diagnosis_settings.alpha,
            fit,
            answer.get("exposure_r2"),
            noncentrality.twin_r2(wide, answer, fit),
        )
    big = twin.draw_twin(answer, card, entry["big_n"], seed)
    # a log transform tames the tails, so a logged column is not held to the raw spread
    logged = {v for t in program.transforms if t.kind == "log" for v in t.variables}
    measured = [v for v in dict.fromkeys([*program.exposure, *program.outcome]) if v not in logged]
    entry["twin"] = {
        "releases": [release["id"]],
        # the rows the golden twin has: repeated units shrink it to the rows that carry as much
        # information as the clustered ones, and the rehearsal draws the twin again at this size
        "n": (entry.get("repeated_units") or {}).get("n_effective", n),
        "seed": seed,
        "fidelity": {
            **twin.fidelity(big, answer),
            **science_label.spread_gap(big, answer, measured),
        },
        "relations": RELATIONS_TEXT
        + (ALL_ROWS_TEXT if split_kind(ws) == "none" and program.population else "")
        + (EXPOSURE_FILTER_TEXT if sent.population != program.population else ""),
    }
    entry["label_limits"] = science_label.label_limits(
        power=entry["power"]["value"],
        mcse=entry["power"]["mcse"],
        reps=entry["power"]["reps"],
        min_power=settings.min_power,
        mcse_factor=settings.power_mcse_factor,
        fidelity=entry["twin"]["fidelity"],
        sd_max=settings.twin_sd_max,
        alpha=None if rule["direction"] == science.EQUIVALENCE else diagnosis_settings.alpha,
    )
    entry["split"] = split_entry(ws, analysed, entry["power"]["value"])
    return entry


def settle_label(ws: Workspace, hid: str, entry: dict[str, Any]) -> bool:
    """Give the decision rule of ``hid`` the label its diagnosis allows, with the reason code
    states for it: the label follows from the diagnosed power and the limits, whatever the agent
    wrote before the diagnosis existed. True when the label changed."""
    rules = mapping(ws, "decision_rules")
    rule = rules.get(hid)
    must = label_for(ws, hid, entry)
    if rule is None or rule.get("label") == must:
        return False
    settled = {**rule, "label": must}
    settled["label_reason"] = plan_label_reason(ws, hid, settled)
    put(ws, "decision_rules", {**rules, hid: settled}, Actor.code)
    return True


def _summary(entry: dict[str, Any], label: str) -> dict[str, Any]:
    return {
        "power": round(entry["power"]["value"], 3),
        "false_positive_rate": round(entry["null"]["false_positive_rate"], 3),
        "false_positive_mcse": round(entry["null"]["mcse"], 3),
        "false_positive_tables": entry["null"]["replicates"],
        "planted_effect": round(entry["planted"]["theta"], 4),
        "coverage": round(entry["planted"]["coverage"], 3),
        "bias": round(entry["planted"]["bias"], 4),
        "fidelity": entry["twin"]["fidelity"],
        "sesoi_sensitivity": entry.get("sesoi_sensitivity"),
        "label_limits": entry.get("label_limits") or [],
        "seconds": round(entry["seconds"], 1),
        "stopped_by_time_cap": entry["stopped_by_time_cap"],
        "notes": entry["notes"],
        "label_must_be": label,
    }


def _run(ctx: RunContext, args: DiagnosisArgs) -> dict[str, Any]:
    ws = current_workspace()
    ids = args.hypothesis_ids or [h["id"] for h in hypotheses_of(ws)]
    for hid in ids:
        if reason := unknown_hypothesis(ws, hid):
            return refuse(reason)
        if hid not in mapping(ws, "programs"):
            return refuse(f"{hid}: set the program first")
        if hid not in mapping(ws, "decision_rules"):
            return refuse(f"{hid}: set the decision rule first; the diagnosis needs the SESOI")
    done: dict[str, Any] = {}
    stored = [hid for hid in ids if current_diagnosis(ws, hid) is not None]
    for hid in stored:
        entry = current_diagnosis(ws, hid)
        assert entry is not None
        done[hid] = _summary(entry, label_for(ws, hid, entry))
    ids = [hid for hid in ids if hid not in stored]
    shared, notes = {}, {}
    if local_release(ctx):
        for hid in ids:
            shared[hid], notes[hid], reason = local_rehearsal_release(ctx, ws, hid)
            if reason:
                return refuse(reason)
    plan = _needed(ws, ids, shared)
    if reason := _release_all(ctx, ws, plan):
        return refuse(reason)
    failed: list[str] = []
    for hid in ids:
        try:
            entry = _diagnose_one(ctx, ws, hid, plan[hid], notes.get(hid, []))
        except science.DiagnosisError as exc:
            failed.append(str(exc) if str(exc).startswith(hid) else f"{hid}: {exc}")
            continue
        put(ws, "diagnosis", {**mapping(ws, "diagnosis"), hid: entry}, Actor.code)
        done[hid] = _summary(entry, label_for(ws, hid, entry))
        if settle_label(ws, hid, entry):
            done[hid]["label_set_by_code"] = label_for(ws, hid, entry)
    result: dict[str, Any] = {"diagnosed": done}
    if stored:
        result["stored"] = (
            f"{', '.join(stored)}: the diagnosis already matches the program, SESOI, direction and "
            "level of the plan, so it is returned as stored and nothing was computed; change the "
            "program or the decision rule to get a new one"
        )
    if failed:
        result["error"] = first(failed)
    return result


def diagnosis_tools() -> list[HarnessTool]:
    return [
        HarnessTool(
            Tool(
                "run_diagnosis",
                "Diagnose the program of each hypothesis (all when none is named) on a twin "
                "built only from aggregates the data host releases from the rows outside the "
                "confirmation part (every row when the run has no split): planted-effect recovery, "
                "the false-positive rate on simulated tables with no effect, power at the SESOI, "
                "bias, coverage and "
                "the golden output. It also compiles the robustness forks. It can take minutes. "
                "The result tells which label each hypothesis must have.",
                DiagnosisArgs,
                _run,
                memo=False,
                mutates=True,
            ),
            RUN_DIAGNOSIS.name,
        )
    ]

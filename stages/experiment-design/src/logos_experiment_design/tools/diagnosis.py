"""run_diagnosis: build the twin of each program from released aggregates and diagnose the program
on it by simulation.

The releases come from the data host through one table job. The twin holds no relation between the
outcome and any other variable; the diagnosis plants the effect. When the exposure is numeric and
the program has covariates, the data host also releases the R squared of the exposure on them, and
the power the twin measures is taken down by the variance the twin lacks. Every number is computed
here."""

from __future__ import annotations

import time
from typing import Any

from logos_analysis import twin
from logos_analysis.program import compile_program, outcome_sources, prepare
from logos_analysis.registry.regression import constant_covariates
from logos_contract.actions import ActionGroup, ActionType
from logos_engine import StepError, Tool
from logos_engine.context import RunContext
from logos_engine.harness import (
    Actor,
    HarnessTool,
    Workspace,
    calling_actor,
    current_workspace,
)
from logos_engine.narrate import add as add_sentences
from logos_engine.narrate import narrate
from pydantic import BaseModel, Field

from logos_experiment_design import names, programs, releases
from logos_experiment_design.plan import current_diagnosis, main_program
from logos_experiment_design.plan import label_reason as plan_label_reason
from logos_experiment_design.report.interpretation import interpretation
from logos_experiment_design.science import diagnosis as science
from logos_experiment_design.science import label as science_label
from logos_experiment_design.science import noncentrality
from logos_experiment_design.tools.common import first, refuse, unknown_hypothesis
from logos_experiment_design.tools.decision import label_for, power_label
from logos_experiment_design.workspace import (
    diagnosis_alpha,
    hypotheses_of,
    intent_ceiling,
    limits_of,
    mapping,
    no_split,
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
#: What the researcher reads for each part of a diagnosis, and for the start of the whole.
add_sentences(
    {
        "en": {
            PROGRESS: "Trying the design of {hid} on simulated tables to see what effect it can "
            "detect; this takes up to {minutes} minutes.",
            f"{PROGRESS}.{science.TWIN}": "{hid}: drawing a simulated table and timing one fit.",
            f"{PROGRESS}.{science.STRENGTH}": "{hid}: finding the effect size the design is "
            "planned to detect.",
            f"{PROGRESS}.{science.REPLICATES}": "{hid}: running the design on fresh simulated "
            "tables, {done} of {total}.",
            f"{PROGRESS}.{science.GOLDEN}": "{hid}: fixing the reference output.",
        },
        "vi": {
            PROGRESS: "Đang thử thiết kế của {hid} trên các bảng mô phỏng để xem nó phát hiện "
            "được hiệu ứng cỡ nào; việc này mất tối đa khoảng {minutes} phút.",
            f"{PROGRESS}.{science.TWIN}": "{hid}: đang dựng một bảng mô phỏng và đo thời gian một "
            "lần khớp mô hình.",
            f"{PROGRESS}.{science.STRENGTH}": "{hid}: đang tìm cỡ hiệu ứng mà thiết kế được lập "
            "kế hoạch để phát hiện.",
            f"{PROGRESS}.{science.REPLICATES}": "{hid}: đang chạy thiết kế trên các bảng mô phỏng "
            "mới, xong {done}/{total}.",
            f"{PROGRESS}.{science.GOLDEN}": "{hid}: đang chốt kết quả đối chiếu.",
        },
    }
)
#: The share of the time cap after which the remaining robustness forks are not compiled.
FORK_SHARE = 0.2
#: The fewest rows of the twin whose R squared of the exposure is compared with the release's.
FIT_ROWS = 20_000
RUN_DIAGNOSIS = ActionType(name="experiment_design.run_diagnosis", group=ActionGroup.read_compute)
RELATIONS_TEXT = (
    "rank correlations among the variables other than the outcome; the outcome is independent of "
    "all of them"
)
#: What the twin cannot check, as data, in either depth. The twin keeps the released marginals and
#: rank correlations of the other columns and draws the outcome independent of them, so it carries
#: no relation of the real data between the outcome and the other columns: the size and sign of its
#: estimate say nothing of the data's.
TWIN_CANNOT_CHECK = [
    "the bias of the estimate: the outcome is independent of the other columns on the twin",
    "an unmeasured or mistimed confounder",
    "a relation between the outcome and the other columns that the release did not state",
]


def twin_scope(light: bool) -> dict[str, Any]:
    """What this diagnosis checks on the twin and what it cannot: the light one only runs the
    program on rows shaped like the release; the full one also measures the error rates and the
    power of the test at a planted strength."""
    checks = ["the program compiles and runs on rows shaped like the release"]
    if light:
        return {
            "depth": "light",
            "checks": checks,
            "not_measured": ["the error rates and the power of the test"],
            "cannot_check": TWIN_CANNOT_CHECK,
        }
    return {
        "depth": "full",
        "checks": [*checks, "the error rates and the power of the test at a planted strength"],
        "not_measured": [],
        "cannot_check": TWIN_CANNOT_CHECK,
    }


def twin_fidelity(program: Any, frame: Any, answer: dict[str, Any]) -> dict[str, Any]:
    """How far ``frame`` is from the release it was drawn from, or why that was not computed."""
    # a log transform tames the tails, so a logged column is not held to the raw spread
    logged = {v for t in program.transforms if t.kind == "log" for v in t.variables}
    measured = [v for v in dict.fromkeys([*program.exposure, *program.outcome]) if v not in logged]
    try:
        return {**twin.fidelity(frame, answer), **science_label.spread_gap(frame, answer, measured)}
    except (KeyError, ValueError, TypeError) as error:
        return {"not_computed": f"{type(error).__name__}: {error}"}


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
    "Change the design (change_family, set_comparison, set_adjustment or set_population), then "
    "run the diagnosis again. 'levels' means one of: "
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
    only the other parts, so the complete rows of the release are scaled by the rows the split
    drew into the confirmation part over the rows it drew into the released parts (the planned
    fractions when it recorded no counts). Without a split the release holds every row."""
    scale = 1.0
    parts = releases.released_parts(ws)
    drawn = (split_of(ws).get("parts") or {}) if parts else {}
    if parts and drawn.get("confirmation") and all(drawn.get(p) for p in parts):
        return max(1, round(complete * drawn["confirmation"] / sum(drawn[p] for p in parts)))
    fractions = split_of(ws).get("fractions") or {}
    released = sum(fractions[p] for p in parts)
    if parts and released > 0:
        scale = fractions.get("confirmation", 1 - released) / released
    return max(1, round(complete * scale))


def split_entry(
    ws: Workspace, n: int, power: float, entry: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Whether the confirmation rows the split keeps give the power the plan needs (recorded,
    never a reason to stop): the twin has as many rows as the confirmation part, counted from the
    released rows of the other parts. ``required_n`` is the rows of both groups the SESOI of the
    diagnosis ``entry`` needs for the minimum power when the entry holds a closed form; otherwise
    it is the dataset's default (``required_n_source`` says which)."""
    split = split_of(ws)
    kind = split_kind(ws)
    min_power = limits_of(ws).min_power
    agrees = power >= min_power
    part = "every row" if no_split(ws) else "the size of the confirmation part"
    at_sesoi = None if entry is None else science.required_n_at_sesoi(entry, min_power)
    return {
        "kind": kind,
        "n_confirmation": n,
        "required_n": split.get("required_n") if at_sesoi is None else at_sesoi,
        "required_n_source": "dataset_default" if at_sesoi is None else "sesoi",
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
        "they adjust for nothing: remove them from the program (for a causal claim, the "
        "diagram follows) or widen the population."
        if constant
        else ""
    )
    return f"{hid}: {name} does not compute on the twin ({reason}).{named} {HINT}"


def _needed(
    ws: Workspace, ids: list[str]
) -> dict[str, list[tuple[str, dict[str, Any], dict[str, Any]]]]:
    """Per hypothesis the programs to compile with the call that releases the data of each: the
    main program first, then the forks (a fork whose variables the main release holds shares it).

    Every release of a hypothesis covers the main program's population (with no split: every
    row). A fork that needs other columns gets a release of its columns over that population; its
    own population filter is applied to the twin rows by the program, never sent to the data host.
    Every release keeps the ``rows`` argument of the main release."""
    found: dict[str, list[tuple[str, dict[str, Any], dict[str, Any]]]] = {}
    for hid in ids:
        program = main_program(ws, hid)
        assert program is not None
        main = program.model_dump(mode="json")
        main_args = releases.relations_args(ws, main)
        held = {c["name"] for c in main_args["columns"]}
        rows = [("main", main, main_args)]
        for fork in (mapping(ws, "robustness").get(hid) or {}).get("forks", []):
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
            narrate(
                ctx,
                f"{PROGRESS}.{part}",
                f"{hid}: {_PART_WORDS[part]}{where}",
                hid=hid,
                done=done,
                total=total,
            ),
            check=False,
        )

    return say


def _diagnose_one(
    ctx: RunContext,
    ws: Workspace,
    hid: str,
    rows: list[tuple[str, dict[str, Any], dict[str, Any]]],
) -> dict[str, Any]:
    started = time.monotonic()
    settings = ctx.settings
    limits = limits_of(ws)
    variables = ws.get("variables")
    current = programs.current(ws, hid)
    program = main_program(ws, hid)
    assert current is not None and program is not None
    rule = mapping(ws, "decision_rules")[hid]
    seed = settings.golden_seed

    def twin_of(args: dict[str, Any]) -> tuple[dict[str, Any], Any, dict[str, Any], int]:
        release = _release_for(ws, args)
        try:
            answer = releases.twin_answer(ws, release["id"], outcome_sources(program))
        except ValueError as error:  # an outcome with no range and no labels cannot be drawn
            raise science.DiagnosisError(f"the twin could not be built: {error}") from error
        card = twin.twin_card(answer, variables, limits.min_cell)
        return release, card, answer, twin_size(ws, int(answer["complete"]))

    status: dict[str, Any] = {"program_sha256": programs.sha(current), "forks": {}}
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
        {*failed, programs.repair_sha(current)} if status["main"] != "ok" else failed
    )
    fork_programs = dict(programs.fork_programs(ws, hid))
    for name, _, args in rows[1:]:
        fork = fork_programs[name]
        if time.monotonic() - started > FORK_SHARE * settings.diagnosis_seconds:
            # the cap bounds all the work of one hypothesis, the forks included
            status["forks"][name] = {"sha": programs.sha(fork), "result": "time_cap"}
            continue
        _, fcard, fanswer, fn = twin_of(args)
        fframe = frame if args is rows[0][2] else twin.draw_twin(fanswer, fcard, fn, seed)
        outcome = compile_program(fork, fcard, fframe, seed)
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
    entry["twin"] = {
        "releases": [release["id"]],
        # the rows the golden twin has: repeated units shrink it to the rows that carry as much
        # information as the clustered ones
        "n": (entry.get("repeated_units") or {}).get("n_effective", n),
        "seed": seed,
        "fidelity": twin_fidelity(program, big, answer),
        "scope": twin_scope(light=False),
        "relations": RELATIONS_TEXT
        + (ALL_ROWS_TEXT if no_split(ws) and program.population else "")
        + (EXPOSURE_FILTER_TEXT if sent.population != program.population else ""),
    }
    entry["label_limits"] = science_label.label_limits(
        fidelity=entry["twin"]["fidelity"],
        sd_max=settings.twin_sd_max,
    )
    entry["split"] = split_entry(ws, analysed, entry["power"]["value"], entry)
    entry["power"].update(science_label.power_band(entry["power"]["value"]))
    null = entry["null"]
    if null["replicates"]:
        null.update(
            science_label.calibration_band(
                null["false_positive_rate"], null["mcse"], entry["alpha"]
            )
        )
    return entry


def settle_label(ws: Workspace, hid: str, entry: dict[str, Any]) -> bool:
    """Give the decision rule of ``hid`` the label its diagnosis allows, with the reason code
    states for it: the label follows from the diagnosed power and the limits, whatever the agent
    wrote before the diagnosis existed. True when the label changed."""
    rules = mapping(ws, "decision_rules")
    rule = rules.get(hid)
    must = label_for(ws, hid, entry)
    if rule is not None and (intent := intent_ceiling(ws, hid)) is not None:
        ws.note_decided(
            f"{hid}: label {must}: you said this is {'an' if intent == 'exploratory' else 'a'} "
            f"{intent} analysis; the diagnosis alone gave {power_label(ws, hid, entry)}. A "
            "confirmatory intent would never raise a label a limit made exploratory."
        )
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
    rules = mapping(ws, "decision_rules")
    no_margin = [hid for hid in ids if (rules.get(hid) or {}).get("sesoi") is None]
    ids = [hid for hid in ids if hid not in no_margin]
    done: dict[str, Any] = {}
    # no smallest effect that matters: nothing is wrong, the power just has no effect to be
    # measured at, so the call says what the design already has and what a margin would add
    unpowered = {
        hid: (
            "no power computed: no smallest effect that matters is stated. The program "
            + (
                "was already checked on a twin table. "
                if current_diagnosis(ws, hid)
                else "has no check on a twin table yet; set it again to run it. "
            )
            + "The plan can go on without a margin; set_margin proposes one with its reason."
        )
        for hid in no_margin
    }
    # a light diagnosis (the twin and the golden output, no power) is diagnosed in full
    stored = [
        hid
        for hid in ids
        if (current_diagnosis(ws, hid) or {"light": True}).get("light") is not True
    ]
    for hid in stored:
        entry = current_diagnosis(ws, hid)
        assert entry is not None
        done[hid] = _summary(entry, label_for(ws, hid, entry))
    ids = [hid for hid in ids if hid not in stored]
    plan = _needed(ws, ids)
    if reason := _release_all(ctx, ws, plan):
        return refuse(reason)
    failed: list[str] = []
    for hid in ids:
        try:
            entry = _diagnose_one(ctx, ws, hid, plan[hid])
        except science.DiagnosisError as exc:
            failed.append(str(exc) if str(exc).startswith(hid) else f"{hid}: {exc}")
            continue
        put(ws, "diagnosis", {**mapping(ws, "diagnosis"), hid: entry}, Actor.code)
        done[hid] = _summary(entry, label_for(ws, hid, entry))
        if settle_label(ws, hid, entry):
            done[hid]["label_set_by_code"] = label_for(ws, hid, entry)
    result: dict[str, Any] = {"diagnosed": done}
    if unpowered:
        result["not_powered"] = unpowered
    if stored:
        result["stored"] = (
            f"{', '.join(stored)}: the diagnosis already matches the program, SESOI, direction and "
            "level of the plan, so it is returned as stored and nothing was computed; change the "
            "program or the decision rule to get a new one"
        )
    if failed:
        result["error"] = first(failed)
    return result


def _nothing_to_run(args: DiagnosisArgs) -> str | None:
    """When the diagnosis of every hypothesis the call names already matches its program, SESOI,
    direction and level, a run computes nothing: say so, with the stored results, before the
    researcher is asked to approve it. None when something would be computed."""
    if calling_actor() is not Actor.agent:
        return None  # a call code makes reads the stored results itself
    ws = current_workspace()
    ids = args.hypothesis_ids or [h["id"] for h in hypotheses_of(ws)]
    if any(unknown_hypothesis(ws, hid) for hid in ids):
        return None  # the call itself says what is wrong
    rules = mapping(ws, "decision_rules")
    powered = [hid for hid in ids if (rules.get(hid) or {}).get("sesoi") is not None]
    entries = {hid: current_diagnosis(ws, hid) for hid in powered}
    if not entries or any(e is None or e.get("light") for e in entries.values()):
        return None
    stored = {hid: _summary(e, label_for(ws, hid, e)) for hid, e in entries.items() if e}
    return (
        f"nothing to run: the diagnosis of {', '.join(stored)} already matches the program, "
        "SESOI, direction and level of the plan, so a run would compute nothing; change the "
        f"program or the decision rule to get a new one. The stored results: {stored}"
    )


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
            # a run that would compute nothing is answered from the stored diagnosis, so the
            # researcher is not asked to approve it again
            precheck=_nothing_to_run,
        )
    ]

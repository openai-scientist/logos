"""set_robustness: forks, negative control, sensitivity analysis and missing-data handling."""

from __future__ import annotations

from typing import Any, Literal

from logos_contract.actions import ActionGroup, ActionType
from logos_contract.artifacts.dataset import NUMERIC_MEASURES
from logos_engine import Tool
from logos_engine.context import RunContext
from logos_engine.harness import Actor, HarnessTool, Workspace, current_workspace
from pydantic import BaseModel, Field

from logos_experiment_design import adjustment, covariates, programs, releases
from logos_experiment_design.adjustment import (
    NO_ADJUSTMENT,
    TRIM_EXPOSURE,
    WIDE_ADJUSTMENT,
)
from logos_experiment_design.timing import TIMING_FORK
from logos_experiment_design.tools.common import first, refuse, unknown_hypothesis
from logos_experiment_design.tools.diagnosis import local_rehearsal_args, local_release
from logos_experiment_design.tools.program import Choice
from logos_experiment_design.workspace import (
    dated_before,
    findings_of,
    hypotheses_of,
    hypothesis_of,
    limits_of,
    mapping,
    put,
    timeline_of,
    variables_of,
)

SET_ROBUSTNESS = ActionType(
    name="experiment_design.set_robustness", group=ActionGroup.object_drafting
)


NO_QUALIFYING_CONTROL = (
    "No column qualifies as a negative control: each is a key, an outcome or a near copy of one, "
    "the exposure, in the adjustment set, a known cause of the exposure, or cannot be checked "
    "against the exposure."
)


class Fork(BaseModel):
    name: str = Field(description="A short name, distinct within the hypothesis.")
    change: str = Field(description="What the fork changes against the main program, in words.")
    program: Choice = Field(description="The fork's family, covariates, filters and transforms.")


class RobustnessArgs(BaseModel):
    hypothesis_id: str
    forks: list[Fork] = Field(min_length=1)
    negative_control_variable: str | None = Field(
        None,
        description=(
            "A dictionary column that should not depend on the exposure. Code refuses a key, an "
            "outcome, a near copy of an outcome, the exposure, a column of the adjustment set, a "
            "known cause of the exposure and a column the exposure screen could not test."
        ),
    )
    negative_control_reason: str = Field(
        "", description="The mechanism: why the control should show no relation to the exposure."
    )
    none_reason: str = Field(
        "",
        description=(
            "Why no negative control exists; given when there is no variable. Code writes it "
            "when no column qualifies."
        ),
    )
    sensitivity: Literal["confounding_evalue"] | None = Field(
        None, description="Required for a causal claim."
    )
    missing_note: str = Field(description="How the complete-case analysis may be biased.")
    anomaly_ids: list[str] = Field(
        default_factory=list,
        description=(
            "Ids of the snapshot's findings the note relies on. Code refuses a note "
            "that leaves out a completeness finding on a column the main program reads."
        ),
    )


def _fork_row(ws: Workspace, hid: str, index: int, name: str, change: Choice) -> dict[str, Any]:
    main = dict(mapping(ws, "programs")[hid])
    given = change.model_dump(mode="json", exclude_unset=True)
    row = {
        **main,
        **given,
        "experiment_id": f"{hid}-fork-{index}",
        "plan_section": f"Hypothesis {hid} robustness",
        "role": "exploratory",
    }
    # a fork that drops the transform making the main program's score analyses the estimand's
    # own outcome column
    made = {t.get("into") for t in row.get("transforms") or []}
    if not set(row["outcome"]) <= made | set(variables_of(ws)):
        row["outcome"] = [mapping(ws, "estimands")[hid]["outcome"]["variable"]]
    # a fork that changes the family records the method version of its own family
    return programs.versioned(row)


def _plain(program: dict[str, Any]) -> dict[str, Any]:
    """The program without the fields that name it."""
    return {k: v for k, v in program.items() if k not in ("experiment_id", "plan_section", "role")}


def _exposure_levels(program: dict[str, Any]) -> set[str] | None:
    """The exposure levels the population filters of ``program`` keep; None when no filter on the
    exposure names levels (every level is kept)."""
    exposure = (program.get("exposure") or [None])[0]
    kept = [f for f in program.get("population") or [] if f["variable"] == exposure and f["levels"]]
    if not kept:
        return None
    return set.intersection(*({str(x).strip() for x in f["levels"]} for f in kept))


def _widened(hid: str, name: str, main: dict[str, Any], fork: dict[str, Any]) -> list[str]:
    """Every fork is compiled on the main program's population (with a split the twin holds only
    those rows), so a fork may not keep an exposure level the main program's filter drops."""
    allowed, kept = _exposure_levels(main), _exposure_levels(fork)
    if allowed is None or (kept is not None and kept <= allowed):
        return []
    extra = "every level" if kept is None else ", ".join(sorted(kept - allowed))
    return [
        f"{hid}: fork {name} keeps {extra} of the exposure, which the main program's population "
        "filter drops; every fork is compiled on the main program's population, so a fork "
        "cannot widen it"
    ]


def control_problem(ws: Workspace, hid: str, variable: str) -> str | None:
    """Why ``variable`` may not be the negative control of ``hid``; None when it qualifies. The
    rules read code facts only: the dictionary, the near-copy findings of the snapshot, the
    adjustment set and the exposure screen of the default covariates (the exposure against each
    column, never an outcome)."""
    known = variables_of(ws)
    hypothesis = hypothesis_of(ws, hid)
    if variable not in known or hypothesis is None:
        return f"{variable} is not a dictionary column"
    row = known[variable]
    program = mapping(ws, "programs").get(hid) or {}
    outcomes = programs.outcome_names(ws, program)
    record = covariates.record_of(ws, hid)
    tested = {**(record.get("tested") or {}), **(record.get("not_before_tested") or {})}
    adjusted = {
        *(program.get("covariates") or []),
        *((mapping(ws, "dags").get(hid) or {}).get("adjustment_set") or []),
    }
    if row.get("role") == "key":
        return f"{variable} is a key"
    if variable in outcomes:
        return f"{variable} is an outcome of a hypothesis"
    if variable in adjustment.near_copies_of(ws, outcomes):
        return f"{variable} is a near copy of an outcome"
    if variable in hypothesis["exposure"] or variable in (program.get("exposure") or []):
        return f"{variable} is the exposure"
    if variable in adjusted:
        return f"{variable} is in the adjustment set"
    related = tested.get(variable, 1.0) < limits_of(ws).covariate_alpha
    if dated_before(timeline_of(ws), variable, hypothesis["exposure"]) and related:
        return f"{variable} is a known cause of the exposure: it is dated before and related to it"
    if variable not in tested:
        why = next(
            (i["why"] for i in record.get("left_out") or [] if i["column"] == variable),
            "the exposure screen has no result for it",
        )
        return f"{variable} cannot be checked against the exposure: {why}"
    return None


def qualifying_controls(ws: Workspace, hid: str) -> list[str]:
    """The dictionary columns that pass ``control_problem`` for ``hid``, in dictionary order."""
    return [name for name in variables_of(ws) if control_problem(ws, hid, name) is None]


def entry_problems(ws: Workspace, hid: str, entry: dict[str, Any] | None) -> list[str]:
    """What is wrong with the robustness entry of ``hid`` (structure only: whether a fork
    computes is known after the diagnosis)."""
    hypothesis = hypothesis_of(ws, hid)
    if hypothesis is None:
        return [f"{hid}: it is not a hypothesis of the set"]
    if entry is None:
        return [f"{hid}: it has no robustness entry"]
    found: list[str] = []
    forks = entry.get("forks") or []
    if not forks:
        found.append(f"{hid}: robustness.forks needs at least one fork")
    found += fork_problems(ws, hid, forks)
    found += control_problems(ws, hid, entry.get("negative_control") or {})
    if hypothesis["claim_type"] == "causal" and not entry.get("sensitivity"):
        found.append(f"{hid}: a causal claim needs a sensitivity analysis (confounding_evalue)")
    missing = entry.get("missing_data") or {}
    if (
        missing.get("strategy") != "complete_case"
        or not str(missing.get("mechanism_note") or "").strip()
    ):
        found.append(f"{hid}: robustness.missing_data needs a complete_case note")
    return found + _uncited_missing(ws, hid, missing)


def fork_problems(ws: Workspace, hid: str, forks: list[dict[str, Any]]) -> list[str]:
    """What is wrong with the forks of ``hid`` (each ``{name, program}``): their names, a fork
    that changes nothing, a program the registry refuses and a fork that widens the population."""
    found: list[str] = []
    names = [f["name"] for f in forks]
    if len(set(names)) != len(names):
        found.append(f"{hid}: robustness fork names must be distinct")
    if reserved := sorted(set(names) & {NO_ADJUSTMENT, WIDE_ADJUSTMENT, TRIM_EXPOSURE}):
        found.append(
            f"{hid}: code adds the forks named {reserved}; a fork of yours may not take such a "
            "name, because it would remove a comparison from the verdict. Use another name"
        )
    if prefixed := [n for n in names if n.startswith(TIMING_FORK)]:
        found.append(
            f"{hid}: a fork name may not start with {TIMING_FORK!r} ({', '.join(prefixed)}); code "
            "adds forks with that prefix. Use another name"
        )
    main = mapping(ws, "programs").get(hid)
    for fork in forks:
        if main is not None and _plain(fork["program"]) == _plain(main):
            found.append(f"{hid}: fork {fork['name']} changes nothing against the main program")
        found += [f"fork {fork['name']}: {p}" for p in programs.problems(ws, hid, fork["program"])]
        if main is not None:
            found += _widened(hid, fork["name"], main, fork["program"])
    return found


def control_problems(ws: Workspace, hid: str, control: dict[str, Any]) -> list[str]:
    """What is wrong with the negative control of ``hid``: a column that cannot be one, or no
    reason for it, or for having none."""
    found: list[str] = []
    outcomes = {o for h in hypotheses_of(ws) for o in h["outcome"]}
    if "variable" in control:
        variable = control["variable"]
        if variable in outcomes:
            found.append(f"{hid}: negative control {variable} is an outcome of a hypothesis")
        elif problem := control_problem(ws, hid, variable):
            found.append(f"{hid}: negative control {problem}")
        if not str(control.get("reason") or "").strip():
            found.append(f"{hid}: the negative control needs a reason")
    elif not str(control.get("none_reason") or "").strip():
        found.append(f"{hid}: name a negative control or give a none_reason")
    return found


def _uncited_missing(ws: Workspace, hid: str, missing: dict[str, Any]) -> list[str]:
    """Each completeness finding of the snapshot on a column the main program reads that the
    missing-data note does not cite: the complete-case analysis drops those rows, and how that may
    bias it is the note's job."""
    main = mapping(ws, "programs").get(hid)
    if main is None:
        return []
    read = set(programs.read_columns(main, variables_of(ws)))
    cited = set(missing.get("anomaly_ids") or [])
    return [
        f"{hid}: the main program reads {', '.join(c for c in f.columns if c in read)}, and the "
        f"snapshot's finding {f.id} ({f.check_id}) is about its missing cells; cite the finding "
        "in anomaly_ids and say in missing_note how dropping those rows may bias the analysis"
        for f in findings_of(ws)
        if f.category == "completeness" and read & set(f.columns) and f.id not in cited
    ]


def _release_exposure_spread(ctx: RunContext, ws: Workspace, hid: str) -> None:
    """Release the spread (and so the quantiles) of a numeric exposure, which the code fork that
    trims the top of the exposure needs. A release that fails leaves the fork out; nothing else
    depends on it."""
    exposure = mapping(ws, "programs")[hid].get("exposure") or []
    row = variables_of(ws).get(exposure[0]) if len(exposure) == 1 else None
    if row and row.get("type") == "numeric" and row.get("measure") in NUMERIC_MEASURES:
        releases.release_missing(ctx, ws, [releases.spread_args(ws, exposure[0])])


def _set(ctx: RunContext, args: RobustnessArgs) -> dict[str, Any]:
    ws = current_workspace()
    hid = args.hypothesis_id
    if reason := unknown_hypothesis(ws, hid):
        return refuse(reason)
    if hid not in mapping(ws, "programs"):
        return refuse("set the program first; a fork changes it")
    known = {f.id for f in findings_of(ws)}
    if unknown := [a for a in args.anomaly_ids if a not in known]:
        return refuse(f"these findings are not in the snapshot: {', '.join(unknown)}")
    forks = [
        {
            "name": f.name,
            "change": f.change,
            "program": _fork_row(ws, hid, i, f.name, f.program),
        }
        for i, f in enumerate(args.forks, start=1)
    ]
    control = (
        {"variable": args.negative_control_variable, "reason": args.negative_control_reason}
        if args.negative_control_variable
        else {"none_reason": args.none_reason}
    )
    unexplained = "none_reason" in control and not control["none_reason"].strip()
    if unexplained and not qualifying_controls(ws, hid):
        control["none_reason"] = NO_QUALIFYING_CONTROL
    entry = {
        "forks": forks,
        "negative_control": control,
        "sensitivity": {"method": args.sensitivity} if args.sensitivity else None,
        "missing_data": {
            "strategy": "complete_case",
            "mechanism_note": args.missing_note,
            "anomaly_ids": list(args.anomaly_ids),
        },
    }
    found = entry_problems(ws, hid, entry)
    for fork in forks:
        found += [
            f"fork {fork['name']}: {p}" for p in releases.level_problems(ws, hid, fork["program"])
        ]
    if found:
        return refuse(first(found))
    before = local_rehearsal_args(ws, hid) if local_release(ctx) else None
    put(ws, "robustness", {**mapping(ws, "robustness"), hid: entry})
    if before is not None and before != local_rehearsal_args(ws, hid):
        put(
            ws,
            "diagnosis",
            {key: value for key, value in mapping(ws, "diagnosis").items() if key != hid},
            Actor.code,
        )
    _release_exposure_spread(ctx, ws, hid)
    return {"ok": True, "hypothesis_id": hid, "forks": [f["name"] for f in forks]}


def robustness_tools() -> list[HarnessTool]:
    return [
        HarnessTool(
            Tool(
                "set_robustness",
                "Set the robustness plan of one hypothesis: at least one fork (a variant of the "
                "main program), a negative control column or the reason there is none, the "
                "confounding E-value for a causal claim, and the complete-case missing-data "
                "note. Code builds each fork's registry row from the main program and your "
                "changes.",
                RobustnessArgs,
                _set,
                mutates=True,
            ),
            SET_ROBUSTNESS.name,
        )
    ]

"""The agent's choices: the design of a hypothesis is code's default plus the parts the agent
set, each with its reason.

A choice is a record in the workspace (``state.ADJUSTMENT``, ``state.COMPARISON``,
``state.POPULATION``, ``state.CONTROL``, ``state.FORKS``; the family is ``state.KEY``). Code
applies each one again on every rebuild of the design, so an answer of the researcher that
rebuilds it never loses what the agent chose. A choice that does not hold on the design as it now
stands is not applied and not dropped: the record stays, a gap says why, and the next rebuild on
which it holds applies it again. The checks are ``fork_problems``, ``control_problems`` and
``programs.problems``; none blocks the lock."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from logos_contract.handoff_decisions import ADJUSTMENT_SET, in_force
from logos_engine.harness import Actor, Workspace

from logos_experiment_design import ledger, programs, releases, rival_tests
from logos_experiment_design.speaks_for import speaks_for
from logos_experiment_design.workbench import state
from logos_experiment_design.workbench.gap_words import say
from logos_experiment_design.workspace import (
    hypotheses_of,
    hypothesis_of,
    mapping,
    population_choice,
    population_rows,
    put,
)

#: The words of a program problem that a population filter answers: they are
#: gaps the agent can close with set_population, not a reason to refuse a design.
REQUIREMENT_SIGNS = ("the snapshot requires for", "the question map of the snapshot sets")


def requirement(problem: str) -> bool:
    return any(sign in problem for sign in REQUIREMENT_SIGNS)


#: The unit of work of a repair pass of an item: ``repair-<item>-<attempt>``.
REPAIR_UNIT = "repair-"


def repaired_by(ws: Workspace, hid: str) -> str | None:
    """The item whose repair pass chose the adjustment of ``hid`` (``lock`` for the repair of
    the lock), or None when no repair pass chose it."""
    unit = ((ws.get(state.ADJUSTMENT) or {}).get(hid) or {}).get("unit") or ""
    if not unit.startswith(REPAIR_UNIT):
        return None
    return unit.removeprefix(REPAIR_UNIT).rsplit("-", 1)[0]


def adjustment_lines(ws: Workspace, hid: str) -> list[str]:
    """The adjustment of ``hid`` when the agent or the researcher set it in this stage, from its
    record in force, with each column of the set that rests on an agent's reason for its order;
    empty when the set is code's. A set a repair pass chose says so."""
    found = ledger.records(ws)
    chosen = in_force(found, ADJUSTMENT_SET, hid)
    if chosen is None or chosen.by == "code" or chosen.stage != ledger.STAGE:
        return []
    columns = list(chosen.value or [])
    resting = {c: why for c, why in ledger.standing_orders(ws, hid).items() if c in columns}
    repair = repaired_by(ws, hid)
    who = f"changed by the {repair} repair, the {chosen.by}" if repair else f"the {chosen.by}"
    return [
        f"{hid}: {who} set the adjustment to {', '.join(columns) or 'no column'}: "
        f"{chosen.reason}"
        + "".join(
            f" {c} is in the set on the agent's own reason for its order, which the researcher "
            f"did not confirm: {why}"
            for c, why in resting.items()
        )
    ]


def control_choice(ws: Workspace, hid: str) -> dict[str, Any] | None:
    return (ws.get(state.CONTROL) or {}).get(hid)


def fork_choices(ws: Workspace, hid: str) -> dict[str, dict[str, Any]]:
    return dict((ws.get(state.FORKS) or {}).get(hid) or {})


def fork_row(ws: Workspace, hid: str, index: int, overrides: dict[str, Any]) -> dict[str, Any]:
    """The program of an agent's fork: the main program with the parts the fork changes. A fork's
    population filters are added to the filters the main program puts on the exposure, because
    every fork is computed on the main program's groups."""
    main = dict(mapping(ws, "programs")[hid])
    exposure = set(main.get("exposure") or [])
    row = {
        **main,
        **{k: v for k, v in overrides.items() if k != "population"},
        "experiment_id": f"{hid}-fork-{index}",
        "plan_section": f"Hypothesis {hid} robustness",
        "role": "exploratory",
    }
    if "population" in overrides:
        on_exposure = [f for f in main.get("population") or [] if f["variable"] in exposure]
        row["population"] = [*on_exposure, *overrides["population"]]
    if overrides.get("family", main["family"]) != main["family"]:
        # a fallback of the main family may name the fork's own family
        row["fallbacks"] = []
    return programs.versioned(row)


def fork_problem(ws: Workspace, hid: str, name: str, row: dict[str, Any]) -> str | None:
    """Why the fork ``name`` does not hold on the design as it stands, or None."""
    from logos_experiment_design.tools.robustness import fork_problems  # noqa: PLC0415

    # the names of the agent's forks are distinct: they are the keys of its record
    found = fork_problems(ws, hid, [{"name": name, "program": row}])
    found = [p for p in found if not requirement(p)] + releases.level_problems(ws, hid, row)
    return found[0] if found else None


def control_problem(ws: Workspace, hid: str, control: dict[str, Any]) -> str | None:
    """Why the negative control the agent chose does not hold on the design as it stands."""
    from logos_experiment_design.tools.robustness import control_problems  # noqa: PLC0415

    found = control_problems(ws, hid, control)
    return found[0] if found else None


def _control_entry(chosen: dict[str, Any]) -> dict[str, Any]:
    if "variable" in chosen:
        return {"variable": chosen["variable"], "reason": chosen["reason"]}
    return {"none_reason": chosen["none_reason"]}


def _drop_choice_gaps(ws: Workspace, hid: str, part: str) -> None:
    kept = [
        g
        for g in state.stored_gaps(ws)
        if not (g["kind"] == state.CHOICE_NOT_APPLIED and g["field"].startswith(f"{hid}.{part}"))
    ]
    if len(kept) != len(state.stored_gaps(ws)):
        ws.put(state.GAPS, kept, Actor.code)


def apply_robustness(ws: Workspace, hid: str) -> None:
    """Write the robustness entry of ``hid`` from the agent's forks and negative control that
    hold on its program; code adds its own comparison designs to the plan beside them. A choice
    that does not hold leaves a gap and stays recorded."""
    _drop_choice_gaps(ws, hid, "fork.")
    _drop_choice_gaps(ws, hid, "control")
    forks = []
    for index, (name, chosen) in enumerate(sorted(fork_choices(ws, hid).items()), start=1):
        row = fork_row(ws, hid, index, chosen["overrides"])
        if why := fork_problem(ws, hid, name, row):
            state.add_gap(
                ws,
                state.CHOICE_NOT_APPLIED,
                f"{hid}.fork.{name}",
                say("choice_fork", hid=hid, name=name, why=why),
            )
            continue
        forks.append(
            {
                "name": name,
                "change": chosen["change"],
                "program": row,
                **({"purpose": chosen["purpose"]} if chosen.get("purpose") else {}),
                **({"reason": chosen["reason"]} if chosen.get("reason") else {}),
                **({"predicts": chosen["predicts"]} if chosen.get("predicts") else {}),
                **({"rival": chosen["rival"]} if chosen.get("rival") else {}),
            }
        )
    entry: dict[str, Any] = {"forks": forks}
    if (chosen := control_choice(ws, hid)) is not None:
        made = _control_entry(chosen)
        if why := control_problem(ws, hid, made):
            state.add_gap(
                ws,
                state.CHOICE_NOT_APPLIED,
                f"{hid}.control",
                say("choice_control", hid=hid, why=why),
            )
        else:
            entry["negative_control"] = made
    put(ws, "robustness", {**mapping(ws, "robustness"), hid: entry}, Actor.code)


def population_problem(ws: Workspace, hid: str, row: dict[str, Any]) -> str | None:
    """Why a program with the agent's population filter is not valid, or None."""
    from logos_experiment_design.workbench.build import program_problems  # noqa: PLC0415

    invalid, _ = program_problems(ws, hid, row)
    return invalid[0] if invalid else None


def not_filtered(ws: Workspace, hid: str) -> list[dict[str, Any]]:
    """The population the question names that the program of ``hid`` does not filter: each
    requirement of the question map the researcher approved whose column no filter of the
    program names. The result then speaks for every row, and the plan says so."""
    program = mapping(ws, "programs").get(hid)
    if program is None:
        return []
    filtered = {f["variable"] for f in program.get("population") or []}
    return [
        {"column": r["column"], "requirement": r["requirement"], "why": "not_filtered"}
        for r in ws.get("population_requirements") or []
        if r["column"] not in filtered
    ]


def every_row_words(row: dict[str, Any]) -> str:
    return (
        f"the question names {row['requirement']} through {row['column']} and no level of it "
        "was chosen, so the result speaks for every row of the table"
    )


def _rows_words(rows: dict[str, Any]) -> str:
    if rows.get("levels"):
        return f"only {rows['variable']} in {', '.join(map(str, rows['levels']))}"
    low, high = rows.get("min"), rows.get("max")
    if low is not None and high is not None:
        return f"only {rows['variable']} from {low:g} to {high:g}"
    if low is not None:
        return f"only {rows['variable']} of at least {low:g}"
    return f"only {rows['variable']} of at most {high:g}"


def _counted(ws: Workspace, hid: str) -> str:
    counts = population_rows(ws, hid)
    if counts is None:
        return "the rows kept are counted when the design runs"
    read = counts["kept"] + counts["left_out"]
    return (
        f"{counts['kept']} of the {read} rows read before the lock kept, "
        f"{counts['left_out']} left out"
    )


def applied_population(ws: Workspace, hid: str) -> dict[str, Any] | None:
    """The agent's population filter of ``hid`` when the program holds it."""
    chosen = population_choice(ws, hid)
    program = mapping(ws, "programs").get(hid) or {}
    if chosen is None or not any(
        _same(chosen["filter"], f) for f in program.get("population") or []
    ):
        return None
    return chosen


def _same(one: dict[str, Any], other: dict[str, Any]) -> bool:
    return (one.get("levels") or []) == (other.get("levels") or []) and all(
        one.get(k) == other.get(k) for k in ("variable", "min", "max")
    )


def rows_line(ws: Workspace, hid: str) -> str | None:
    """The rows the result of ``hid`` speaks for, for the plan in the lock question, as code
    states them from the program (``speaks_for``): the agent's filter with the rows it keeps,
    each way the rows differ from the population the question names, and each concept a column
    only stands in for. None when there is nothing to state."""
    chosen = applied_population(ws, hid)
    program = mapping(ws, "programs").get(hid)
    said = speaks_for(ws, program, chosen["reason"] if chosen else None, hypothesis_of(ws, hid))
    if said is None:
        return None
    measured = f" {said['measures_words']}" if said["measures_words"] else ""
    if not (said["asked"] or said["rows"]):
        return f"  Measures:{measured}"
    differs = "; ".join(d["words"] for d in said["differs"])
    differs = f" It differs from the question: {differs}." if differs else ""
    if chosen is not None:
        return (
            f"  Rows: {_rows_words(chosen['filter'])} ({_counted(ws, hid)}); the agent chose "
            f"them, and its reason is below.{differs}{measured}"
        )
    if not said["rows"]:
        return f"  Rows: every row of the table.{differs}{measured}"
    if differs:
        return f"  Rows: {said['rows_words']}.{differs}{measured}"
    return f"  Rows: {said['rows_words']}, the people the question asks about.{measured}"


def choice_lines(ws: Workspace) -> list[str]:
    """Each choice of the agent that the design applies, with its reason and what it does to the
    rows or the claim, for the lock question. A researcher's answer and what code decided are
    not here; a choice that does not hold is a gap."""
    said = {
        h["id"] for h in hypotheses_of(ws) if ledger.comparison_reply(ws, h["id"]).get("contrast")
    }
    lines = []
    for h in hypotheses_of(ws):
        hid = h["id"]
        program = mapping(ws, "programs").get(hid)
        if program is None:
            continue
        if (chosen := applied_population(ws, hid)) is not None:
            lines.append(
                f"{hid} rows: {_rows_words(chosen['filter'])} ({_counted(ws, hid)}). The result "
                f"speaks for these rows only. Reason: {chosen['reason']}"
            )
        lines += adjustment_lines(ws, hid)
        compared = (ws.get(state.COMPARISON) or {}).get(hid)
        if compared is not None and hid not in said and isinstance(compared["contrast"], list):
            reference, group = compared["contrast"]
            lines.append(
                f"{hid} comparison: {group} against {reference}, so a positive estimate means "
                f"{group} is higher. Reason: {compared['reason']}"
            )
        elif compared is not None and hid not in said:
            lines.append(
                f"{hid} comparison: one step of {program['exposure'][0]} over every level, so a "
                f"positive estimate means the outcome is higher per step. Reason: "
                f"{compared['reason']}"
            )
        entry = mapping(ws, "robustness").get(hid) or {}
        control = entry.get("negative_control") or {}
        if "variable" in control:
            lines.append(
                f"{hid} negative control: {control['variable']}, which the exposure should not "
                "change; the same design is run on it, and a relation there warns of bias. "
                f"Reason: {control['reason']}"
            )
        elif control.get("none_reason") and control_choice(ws, hid) is not None:
            lines.append(f"{hid} no negative control. Reason: {control['none_reason']}")
        for fork in entry.get("forks") or []:
            chosen_fork = fork_choices(ws, hid).get(fork["name"]) or {}
            lines.append(
                f"{hid} comparison design '{fork['name']}': {fork['change']}. Reason: "
                f"{chosen_fork.get('reason', '')}"
            )
            if made := chosen_fork.get("rival"):
                lines.append(
                    f"{hid} it tells the rival '{made['statement']}' from the hypothesis. The "
                    f"hypothesis predicts: {made['predicts_hypothesis']} The rival predicts: "
                    f"{made['predicts_rival']}"
                )
                if contrast := made.get("contrast"):
                    lines.append(f"{hid} {contrast_line(contrast)}")
        lines += [
            f"{hid} the table cannot tell the rival '{said['statement']}' from the hypothesis. "
            f"Reason: {said['reason']}"
            for said in rival_tests.untested(ws, hid).values()
        ]
    return lines


def contrast_line(contrast: dict[str, Any]) -> str:
    """The sentence that says what each explanation's results are and how often the design tells
    them apart (``logos_analysis.rival_contrast``); a weak contrast is shown, never refused."""
    h, r = contrast["hypothesis"], contrast["rival"]

    def span(region: dict[str, Any]) -> str:
        low, high = region.get("low"), region.get("high")
        return f"{'-inf' if low is None else low} to {'inf' if high is None else high}"

    said = (
        f"the {contrast['quantity']} ({contrast['unit']}, {contrast['rows']} rows) favours the "
        f"hypothesis from {span(h)} and the rival from {span(r)}; between them it is unresolved."
    )
    found = contrast.get("discrimination") or {}
    if "power" not in found:
        return f"{said} How often it tells them apart is not computed: {found.get('not_computed')}."
    return (
        f"{said} It reads the right world in {found['power']:.0%} of results "
        f"(hypothesis world {found['hypothesis_world']['hypothesis']:.0%}, rival world "
        f"{found['rival_world']['rival']:.0%}). The expected effects are the agent's choice, "
        "so these shares hold only as far as those values do. The forecast assumes a normal "
        "estimate and, for confirmation, a similar usable fraction and information per row "
        "across the split."
    )


def _robustness_made(ws: Workspace) -> bool:
    """Every designed hypothesis has a negative control (or a stated reason for none) or a
    comparison design of the agent's own."""
    built = [h["id"] for h in hypotheses_of(ws) if h["id"] in mapping(ws, "programs")]
    entries = mapping(ws, "robustness")
    return bool(built) and all(
        (entries.get(hid) or {}).get("negative_control") or (entries.get(hid) or {}).get("forks")
        for hid in built
    )


#: The gaps of a part the agent can make, each with what makes it: the gap is not shown while
#: that holds, and shows again when a rebuild makes it stale.
DONE_WHEN: dict[str, Callable[[Workspace], bool]] = {
    "robustness_not_done": _robustness_made,
}

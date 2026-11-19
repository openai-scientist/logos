"""The exploration tools: scan for subgroups, propose or set aside what the scan found, and have
code confirm the candidates on rows the scan never saw. All of them wait for the unseal."""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from typing import Any

from logos_contract.actions import CATALOGUE
from logos_contract.artifacts import DataCard, IndexedExperiment
from logos_contract.artifacts.dataset import NUMERIC_MEASURES
from logos_contract.handoff_dataset import NO_TIMELINE, Timeline
from logos_engine import Tool
from logos_engine.context import RunContext
from logos_engine.harness import (
    HarnessTool,
    Workspace,
    current_workspace,
    load_views,
    no_unreferenced_digits,
)
from logos_tables.harmonise import normalise_text
from logos_tables.split import RESERVE as RESERVE_PART
from pydantic import BaseModel, Field

from logos_execution import exploration, handoff, names, programs, screening
from logos_execution.data.candidates import (
    RESERVE_TIER,
    confirm,
    replicate,
    reserve_only,
    untouched,
)
from logos_execution.data.screen import KIND as SCREEN_KIND
from logos_execution.data.subgroups import (
    LINEAR_FAMILIES,
    PROCEDURE,
    modifier_timing,
    prior_tests,
    subgroup_scan,
)
from logos_execution.data.tables import part_rows
from logos_execution.data.validation import validation_program
from logos_execution.report.iceman import rate
from logos_execution.sensitive import framing_fields
from logos_execution.tools.common import refuse, sealed_refusal
from logos_execution.validation import pairs, prepared, renames, validation_card
from logos_execution.workspace import (
    DataUnavailable,
    base_seed,
    card_for,
    held,
    hypothesis_of,
    limits_of,
    listing,
    lock_of,
    mapping,
    plan_of,
    put,
    snapshot_of,
    validation_frame,
)

EXPLORE = CATALOGUE["execution.explore"]
PROPOSE = CATALOGUE["execution.propose_candidate"]
CONFIRM = CATALOGUE["execution.confirm_candidate"]
LEDGER_OFFSET = 1000
_MINUS = "-" + chr(0x2212)  # a hyphen or a minus sign


class ExploreArgs(BaseModel):
    hypothesis_id: str
    modifiers: list[str] = Field(
        default_factory=list,
        description="Categorical columns whose levels may change the effect of the exposure. "
        "Leave it empty to scan up to explore_max_modifiers categorical covariates of the "
        "main program.",
    )


def _explore(ctx: RunContext, args: ExploreArgs) -> dict[str, Any]:
    ws = current_workspace()
    if reason := sealed_refusal(ws) or exploration.stop_reason(ws):
        return refuse(reason)
    screening.screen_exposures(ctx, ws)
    plan, limits = plan_of(ws), limits_of(ws)
    if not any(h["id"] == args.hypothesis_id for h in plan.hypotheses):
        known = ", ".join(h["id"] for h in plan.hypotheses)
        return refuse(f"{args.hypothesis_id} is not a hypothesis of the plan; they are {known}")
    modifiers = list(dict.fromkeys(args.modifiers))
    if len(modifiers) > limits.explore_max_modifiers:
        return refuse(f"a procedure takes at most {limits.explore_max_modifiers} modifiers")
    main = programs.main_program(plan, args.hypothesis_id)
    if main.family not in LINEAR_FAMILIES:
        family = main.family.value if main.family else "none"
        others = exploration.scannable(ws)
        return refuse(
            f"the scan fits a linear model and {main.experiment_id} uses the family {family}; "
            + (
                f"scan {', '.join(others)} instead, with other modifiers if the first scan is done"
                if others
                else "no hypothesis of the plan has a main program the scan accepts"
            )
            + (
                f". Code tested the rivals of {args.hypothesis_id}: read rival_tests"
                if (hypothesis_of(plan, args.hypothesis_id) or {}).get("rivals")
                else ""
            )
        )
    timeline = snapshot_of(ws).timeline or NO_TIMELINE
    # the researcher's own order of each column and the exposure, given at the design stage
    answers = (plan.robustness.get(args.hypothesis_id) or {}).get("timing_answers") or {}
    ledger = listing(ws, "ledger")
    index = len(ledger)
    try:
        found = held(ctx, ws)
        if not modifiers:
            modifiers = _categorical_covariates(
                main,
                card_for(ctx, ws, args.hypothesis_id, []),
                limits.explore_max_modifiers,
                timeline,
                answers,
            )
            if not modifiers:
                return refuse(
                    f"the main program of {args.hypothesis_id} has no categorical covariate; "
                    "name the modifiers (one measured after the exposure is not scanned)"
                )
        card = card_for(ctx, ws, args.hypothesis_id, modifiers)
    except DataUnavailable as error:
        return refuse(str(error))
    if (earlier := _same_scan(ledger, args.hypothesis_id, modifiers)) is not None:
        return refuse(
            f"ledger entry {earlier} already scanned {args.hypothesis_id} on {modifiers}; a "
            "second scan would draw a new noise bar for the same question. Read that entry"
        )
    part = names.EXPLORATION if (found.labels == 0).any() else names.CONFIRMATION
    entry = subgroup_scan(
        main,
        card,
        found.primary,
        part_rows(found.labels, part),
        modifiers,
        limits.min_cell,
        limits.explore_permutations,
        base_seed(lock_of(ws)) + LEDGER_OFFSET + index,
        max_failed_share=limits.explore_max_failed_share,
        timeline=timeline,
        prior_scans=prior_tests(load_views(ctx), PROCEDURE, lock_of(ws).split_digest),
        timing_answers=answers,
    )
    if "refused" in entry:
        return refuse(entry["refused"])
    entry |= {"index": index, "part": part}
    if gap := exploration.crossing_gap(found.primary, found.labels):
        entry["gaps"] = [*entry.get("gaps", []), gap]
    put(ws, "ledger", [*ledger, entry])
    return entry


def _same_scan(
    ledger: list[dict[str, Any]], hypothesis_id: str, modifiers: list[str]
) -> int | None:
    """The index of the ledger entry that scanned this hypothesis on these modifiers."""
    for entry in ledger:
        asked = entry["arguments"]
        if asked["hypothesis_id"] == hypothesis_id and set(asked["modifiers"]) == set(modifiers):
            return entry["index"]
    return None


def _categorical_covariates(
    main: IndexedExperiment,
    card: DataCard,
    most: int,
    timeline: Timeline = NO_TIMELINE,
    answers: Mapping[str, str] | None = None,
) -> list[str]:
    """The covariates of the main program that the card describes with levels and that are not its
    exposure, outcome, a population filter or a column measured after the exposure, the first
    ``most`` in the program's order."""
    used = {*main.exposure, *main.outcome, *(f.variable for f in main.population)}
    found = [
        name
        for name in main.covariates
        if name not in used
        and (described := card.variable(name)) is not None
        and described.measure not in NUMERIC_MEASURES
        and modifier_timing(main, timeline, name, answers)[0] != "after"
    ]
    return found[:most]


class ProposeArgs(BaseModel):
    ledger_index: int
    statement: str = Field(
        description="One plain sentence. It may hold no number that is not in the ledger entry."
    )


class SetAsideArgs(BaseModel):
    ledger_index: int
    reason: str = Field(
        description="Why the entry is not a candidate, in plain words. It may hold no number "
        "that is not in the ledger entry."
    )


def _entry(ws: Workspace, index: int) -> tuple[dict[str, Any] | None, str | None]:
    """The surprising, undecided ledger entry, or the reason there is none."""
    entry = next((e for e in listing(ws, "ledger") if e["index"] == index), None)
    if entry is None:
        return None, f"the ledger has no entry {index}; read the object ledger"
    if not entry.get("surprise"):
        return None, f"entry {index} stayed under its noise bar; it is not a candidate"
    if index in exploration.decided(ws):
        return None, f"entry {index} has a candidate or a reason already"
    return entry, None


def _numbers(value: Any) -> list[float]:
    if isinstance(value, bool):
        return []
    if isinstance(value, int | float):
        return [float(value)]
    if isinstance(value, dict):
        return [n for v in value.values() for n in _numbers(v)]
    if isinstance(value, list):
        return [n for v in value for n in _numbers(v)]
    return []


def _from_entry(entry: dict[str, Any], texts: list[str], statement: str) -> Callable[[str], bool]:
    """Whether a number of ``statement`` is a whole numeric token of a name the entry holds
    ("18-24" holds 18 and 24, "H1" holds 1, the level "3.0" holds 3.0), or a number of the entry
    rounded as written, with its sign."""
    values = _numbers(entry)
    tokens = {t for text in texts for t in re.split(r"\D+", text) if t}
    # a level written as a decimal is one name, not two numbers
    tokens |= {t for text in texts for t in re.findall(r"\d+(?:\.\d+)+", text)}

    def allowed(number: str) -> bool:
        clean = number.replace(",", "")
        if clean in tokens:
            return True
        places = len(clean.split(".")[1]) if "." in clean else 0
        signs = {
            -1.0 if found.start() and statement[found.start() - 1] in _MINUS else 1.0
            for found in re.finditer(re.escape(number), statement)
        }
        return all(any(round(v, places) == sign * float(clean) for v in values) for sign in signs)

    return allowed


def _note(ws: Workspace, index: int, fields: dict[str, Any]) -> None:
    put(
        ws,
        "ledger",
        [{**e, **fields} if e["index"] == index else e for e in listing(ws, "ledger")],
    )


def _propose(ctx: RunContext, args: ProposeArgs) -> dict[str, Any]:
    ws = current_workspace()
    if reason := sealed_refusal(ws):
        return refuse(reason)
    entry, reason = _entry(ws, args.ledger_index)
    if entry is None:
        return refuse(reason or "")
    found = mapping(ws, "candidates")
    cards = list(found.get("cards", []))
    most = limits_of(ws).explore_max_candidates
    if len(cards) >= most:
        return refuse(f"the settings allow at most {most} candidates")
    cell = entry["best_cell"]
    hid = entry["arguments"]["hypothesis_id"]
    checked = no_unreferenced_digits(
        args.statement,
        _from_entry(entry, [cell["modifier"], cell["level"], hid], args.statement),
    )
    if not checked.ok:
        return refuse(f"{checked.reason}; use only numbers of ledger entry {args.ledger_index}")
    card = {
        "id": f"C{len(cards) + 1}",
        "ledger_index": entry["index"],
        "hypothesis_id": hid,
        "modifier": cell["modifier"],
        "level": cell["level"],
        "direction": "positive" if cell["interaction"] > 0 else "negative",
        "timing": (entry.get("timing") or {}).get(cell["modifier"], "unknown"),
        "statement": args.statement,
        "tier": None,
        "confirmation": None,
        **framing_fields(ws, cell["modifier"]),
    }
    put(ws, "candidates", {**found, "cards": [*cards, card]})
    _note(ws, entry["index"], {"candidate": card["id"]})
    return {"ok": True, "candidate": card["id"], "next": "call confirm_candidates when ready"}


def _set_aside(ctx: RunContext, args: SetAsideArgs) -> dict[str, Any]:
    ws = current_workspace()
    if reason := sealed_refusal(ws):
        return refuse(reason)
    if not args.reason.strip():
        return refuse("give the reason in words")
    entry, reason = _entry(ws, args.ledger_index)
    if entry is None:
        return refuse(reason or "")
    found = mapping(ws, "candidates")
    most = limits_of(ws).explore_max_candidates
    if len(found.get("cards", [])) < most:
        return refuse(
            "propose it instead: the run has room for candidates, and the reserve rows decide. "
            f"Every candidate is adjusted for {most} candidates whether or not this one is "
            "proposed, so proposing it costs the others nothing; put any caution in its statement"
        )
    cell = entry["best_cell"]
    hid = entry["arguments"]["hypothesis_id"]
    checked = no_unreferenced_digits(
        args.reason,
        _from_entry(entry, [cell["modifier"], cell["level"], hid], args.reason),
    )
    if not checked.ok:
        return refuse(f"{checked.reason}; use only numbers of ledger entry {args.ledger_index}")
    aside = {"ledger_index": entry["index"], "reason": args.reason.strip()}
    put(ws, "candidates", {**found, "set_aside": [*found.get("set_aside", []), aside]})
    _note(ws, entry["index"], {"set_aside": aside["reason"]})
    return {"ok": True}


class ConfirmArgs(BaseModel):
    pass


def _replicate(
    ctx: RunContext, ws: Workspace, candidate: dict[str, Any], alpha: float
) -> dict[str, Any]:
    """The candidate on the validation source, or the reason it cannot be tried there."""
    plan, snapshot = plan_of(ws), snapshot_of(ws)
    hid, modifier = candidate["hypothesis_id"], candidate["modifier"]
    entry = (plan.external_validation or {}).get(hid)
    if entry is None:
        return {"tier": None, "reason": f"the plan names no external validation for {hid}"}
    source_id = entry["source_id"]
    pair = pairs(snapshot, source_id).get(modifier)
    column = (entry.get("column_map") or {}).get(modifier) or (pair or {}).get("validation_column")
    if column is None:
        return {"tier": None, "reason": f"{modifier} has no column in the validation source"}
    main = candidate["program"]
    covariates = list(dict.fromkeys([*main.covariates, modifier]))
    widened = main.model_copy(update={"covariates": covariates})
    unadjusted = [c for c in entry.get("unadjusted_for") or [] if c != modifier]
    columns = {**(entry.get("column_map") or {}), modifier: column}
    mapped, notes = validation_program(
        widened, {**entry, "column_map": columns, "unadjusted_for": unadjusted}, snapshot
    )
    if mapped is None:
        return {"tier": None, "reason": notes[-1]}
    try:
        frame = prepared(validation_frame(ctx, ws, source_id))
        vcard = validation_card(
            candidate["card"], renames(widened, mapped, unadjusted), snapshot, source_id
        )
        value_map = {
            normalise_text(k): normalise_text(v)
            for k, v in ((pair or {}).get("value_map") or {}).items()
        }
        level = normalise_text(candidate["level"])
        replicated = replicate(
            candidate,
            frame,
            mapped,
            card=vcard,
            modifier=column,
            level=value_map.get(level, level),
            alpha=alpha,
            seed=base_seed(lock_of(ws)) + handoff.VALIDATION_OFFSET,
        )
        return reserve_only(replicated, [c for c in widened.covariates if c in unadjusted])
    except Exception as error:  # noqa: BLE001 - a replication that fails is a recorded reason
        return {"tier": None, "reason": f"the replication raised {type(error).__name__}"}


def _confirm(ctx: RunContext, args: ConfirmArgs) -> dict[str, Any]:
    ws = current_workspace()
    if reason := sealed_refusal(ws):
        return refuse(reason)
    found = mapping(ws, "candidates")
    every = [c for c in found.get("cards", []) if c.get("confirmation") is None]
    if not every:
        return refuse("no candidate waits for a tier; propose one first")
    screened = [c for c in every if c.get("kind") == SCREEN_KIND]
    waiting = [c for c in every if c.get("kind") != SCREEN_KIND]
    plan, ledger = plan_of(ws), listing(ws, "ledger")
    alpha = float(plan.family_structure.get("alpha", 0.05))
    try:
        data = held(ctx, ws)
        built = [
            {
                "id": c["id"],
                "hypothesis_id": c["hypothesis_id"],
                "program": programs.main_program(plan, c["hypothesis_id"]),
                "card": card_for(ctx, ws, c["hypothesis_id"], [c["modifier"]]),
                "modifier": c["modifier"],
                "level": c["level"],
                "timing": c.get("timing", "unknown"),
                "entry": entry,
                "estimate": entry["best_cell"]["interaction"],
            }
            for c in waiting
            for entry in [next(e for e in ledger if e["index"] == c["ledger_index"])]
        ]
    except DataUnavailable as error:
        return refuse(str(error))
    seed = base_seed(lock_of(ws)) + handoff.RESERVE_OFFSET
    has_reserve = bool((data.labels == RESERVE_PART).any())
    part = names.RESERVE if has_reserve else names.CONFIRMATION
    prior_reserve = prior_tests(load_views(ctx), "reserve", lock_of(ws).split_digest)
    testable = screening.rows_left_to_test(data.labels)
    tests = (
        confirm(
            built,
            data.primary,
            part_rows(data.labels, part),
            alpha,
            seed,
            limits_of(ws).explore_max_candidates,
            prior_reserve_tests=prior_reserve,
        )
        if testable
        else [
            {
                "candidate_id": c["id"],
                "computed": False,
                "reason": screening.NO_ROWS_LEFT,
                "p_adjusted": None,
                "tier": None,
            }
            for c in built
        ]
    )
    releases = [
        *plan.design_diagnosis.get("releases", []),
        *[e for e in listing(ws, "envelope_log") if e.get("kind") == "release"],
    ]
    done: dict[str, Any] = screening.confirm_cards(
        ctx,
        ws,
        screened,
        rows=part_rows(data.labels, part),
        part=part,
        has_reserve=has_reserve,
        testable=testable,
        alpha=alpha,
        prior_reserve_tests=prior_reserve,
        releases=releases,
    )
    gaps = [g] if (g := exploration.crossing_gap(data.primary, data.labels)) else []
    for result in done.values():
        if gaps:
            result["confirmation"]["gaps"] = gaps
    for candidate, test in zip(built, tests, strict=True):
        tier, replication = test.pop("tier"), None
        rated = rate(timing=candidate["timing"], test=test, entry=candidate["entry"])
        if not has_reserve:
            if tier is not None:
                touched = not untouched(candidate, releases)
                tier = "unsealed_touched" if touched else "unsealed_untouched"
        elif tier is not None:
            replication = _replicate(ctx, ws, candidate, alpha)
            tier = replication.get("tier") or tier
            if tier == RESERVE_TIER and not untouched(candidate, releases):
                tier = "unsealed_touched"  # a release already related the modifier on these rows
        done[candidate["id"]] = {
            "tier": tier,
            "iceman": rated,
            "confirmation": {
                "part": part,
                "seed": seed,
                "test": test,
                "replication": replication,
                **({"gaps": gaps} if gaps else {}),
                "outcome": f"tier {tier}"
                if tier
                else (
                    screening.NO_ROWS_LEFT if not testable else f"not confirmed on the {part} rows"
                ),
            },
        }
    cards = [{**c, **done[c["id"]]} if c["id"] in done else c for c in found.get("cards", [])]
    put(ws, "candidates", {**found, "cards": cards})
    for c in waiting:
        _note(
            ws, c["ledger_index"], {"candidate_outcome": done[c["id"]]["confirmation"]["outcome"]}
        )
    return {"candidates": {k: v["tier"] for k, v in done.items()}}


def exploration_tools() -> list[HarnessTool]:
    return [
        HarnessTool(
            Tool(
                "explore",
                "Scan one hypothesis's effect for subgroups: for each level of the modifiers, "
                "fit the exposure-by-level interaction. The entry in the ledger holds the "
                "signal, its noise bar and whether it is a surprise. Without modifiers it scans "
                "up to explore_max_modifiers categorical covariates of the main program. Linear "
                "families only. Only after request_unseal.",
                ExploreArgs,
                _explore,
                memo=False,
                mutates=True,
            ),
            EXPLORE.name,
        ),
        HarnessTool(
            Tool(
                "propose_candidate",
                "Propose the best cell of a surprising ledger entry as a candidate. Code takes "
                "its modifier, level and direction from the entry; you write one sentence, with "
                "no number that is not in the entry.",
                ProposeArgs,
                _propose,
                mutates=True,
            ),
            PROPOSE.name,
        ),
        HarnessTool(
            Tool(
                "set_aside",
                "Record why a surprising ledger entry is not a candidate, once the run has as many "
                "candidates as the settings allow; until then every surprise is proposed. The "
                "reason goes into the tried ledger of the bundle; it may hold no number that is "
                "not in the entry.",
                SetAsideArgs,
                _set_aside,
                mutates=True,
            ),
            PROPOSE.name,
        ),
        HarnessTool(
            Tool(
                "confirm_candidates",
                "Have code test every candidate that has no tier: on the reserve rows, then on "
                "the validation source; without reserve rows, the rule for rows already "
                "unsealed; with neither exploration nor reserve rows there is nothing to test "
                "it on, so it gets no tier. Each one-sided p is multiplied by "
                "explore_max_candidates (Bonferroni over the most candidates a run may have), "
                "whatever the round, so confirming one candidate "
                "at a time costs nothing. Code sets the tier.",
                ConfirmArgs,
                _confirm,
                mutates=True,
            ),
            CONFIRM.name,
        ),
    ]

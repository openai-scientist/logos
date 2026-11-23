"""The exposure screen in a run: code runs it once, right after the unseal and before the agent
explores, makes a candidate card of each finding (the agent cannot drop one), and later tests the
cards on the reserve rows and on the validation source. The computations are in ``data.screen``."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from logos_analysis.program import significant
from logos_engine import RunContext
from logos_engine.harness import Workspace, load_views
from logos_tables.harmonise import normalise_text
from logos_tables.split import EXPLORATION, RESERVE

from logos_execution import names, programs
from logos_execution.data.candidates import reserve_only, untouched
from logos_execution.data.screen import (
    KIND,
    REPLICATED_TIER,
    RESERVE_TIER,
    SCREEN,
    categorical_columns,
    event_levels,
    fit_pair,
    one_sided,
    order_words,
    screen,
)
from logos_execution.data.subgroups import PROCEDURE, prior_procedures, unit_column
from logos_execution.data.tables import part_rows
from logos_execution.data.validation import pairs
from logos_execution.validation import prepared
from logos_execution.workspace import (
    DataUnavailable,
    held,
    limits_of,
    lock_of,
    mapping,
    plan_of,
    put,
    snapshot_of,
    validation_frame,
)

NO_ROWS_LEFT = (
    "no rows left to test it: the scan chose this candidate on the same rows a test would use"
)


def rows_left_to_test(labels: np.ndarray) -> bool:
    """Whether some rows differ from the rows the scan chose on. A scan reads the exploration rows,
    or the confirmation rows when there are none; a split with neither exploration nor reserve rows
    leaves the test only the rows that chose the candidate."""
    return bool(((labels == EXPLORATION) | (labels == RESERVE)).any())


def _statement(candidate: dict[str, Any], adjusted_for: list[str], reserve_rows: int) -> str:
    where = (
        f"{candidate['exposure']} = {candidate['one']}"
        if candidate["one"] is not None
        else f"{candidate['exposure']} (per one unit of it)"
    )
    kept = f", adjusted for {', '.join(adjusted_for)}" if adjusted_for else ""
    caution = order_words(candidate["exposure"], candidate["outcome"], candidate.get("order"))
    return (
        (f"{caution} " if caution else "")
        + f"The screen found {where} associated with {candidate['outcome']} "
        f"({'higher' if candidate['estimate'] > 0 else 'lower'} {candidate['outcome']}){kept}. "
        "It was not planned; "
        + ("the reserve rows decide." if reserve_rows > 0 else "deciding it needs new data.")
    )


def card_adjustment(record: dict[str, Any], candidate: dict[str, Any]) -> list[str]:
    """What the reserve rows and the validation source adjust for: the screen's fixed set, and the
    columns tied to both sides when they weakened the candidate."""
    tied = (candidate.get("attenuated") or {}).get("columns") or []
    fixed = record["adjusted_for"][candidate["outcome"]]
    return [c for c in dict.fromkeys([*fixed, *tied]) if c != candidate["exposure"]]


def screen_exposures(ctx: RunContext, ws: Workspace) -> None:
    """Run the screen once, after the unseal, and keep its record as the object ``screen``. Every
    candidate becomes a candidate card while the settings leave room, the strongest first. A table
    that cannot be read, or a screen that cannot run, is recorded with its reason."""
    if ws.get("screen") is not None:
        return
    limits, plan = limits_of(ws), plan_of(ws)
    try:
        data = held(ctx, ws)
        part = names.EXPLORATION if (data.labels == 0).any() else names.CONFIRMATION
        views, rows = load_views(ctx), lock_of(ws).split_digest
        record = screen(
            data.primary,
            part_rows(data.labels, part),
            plan,
            snapshot_of(ws),
            fdr=limits.scan_fdr,
            margin=limits.scan_margin,
            min_rows=limits.scan_min_rows,
            min_cell=limits.min_cell,
            prior_scans=prior_procedures(views, PROCEDURE, rows)
            + prior_procedures(views, SCREEN, rows),
        )
    except DataUnavailable as error:
        put(ws, "screen", {"ran": False, "gaps": [str(error)]})
        return
    except (ValueError, KeyError, TypeError, np.linalg.LinAlgError) as error:
        put(ws, "screen", {"ran": False, "gaps": [f"the screen failed: {type(error).__name__}"]})
        return
    found = mapping(ws, "candidates")
    cards = list(found.get("cards", []))
    room = max(limits.explore_max_candidates - len(cards), 0)
    proposed = record["candidates"][:room]
    mains = {h["program"]["outcome"][0]: h["id"] for h in reversed(plan.hypotheses)}
    first = len(cards) + 1
    reserve_rows = int((data.labels == RESERVE).sum())
    for index, candidate in enumerate(proposed, start=first):
        adjusted_for = card_adjustment(record, candidate)
        cards.append(
            {
                "id": f"C{index}",
                "kind": KIND,
                "ledger_index": None,
                "hypothesis_id": mains[candidate["outcome"]],
                "exposure": candidate["exposure"],
                "outcome": candidate["outcome"],
                "one": candidate["one"],
                "adjusted_for": adjusted_for,
                "modifier": None,
                "level": None if candidate["one"] is None else str(candidate["one"]),
                "direction": "positive" if candidate["estimate"] > 0 else "negative",
                "timing": "unknown",
                "order": candidate.get("order", "unknown"),
                "statement": _statement(candidate, adjusted_for, reserve_rows),
                "seen": {
                    k: candidate[k] for k in ("estimate", "se", "p_value", "q_value", "n", "effect")
                },
                "tier": None,
                "confirmation": None,
            }
        )
    record["candidates"] = [
        {
            **{k: v for k, v in c.items() if k != "one"},
            "card": f"C{first + i}" if i < room else None,
        }
        for i, c in enumerate(record["candidates"])
    ]
    record["room"] = room
    put(ws, "screen", record)
    put(ws, "candidates", {**found, "cards": cards})


def validation_cluster(frame: pd.DataFrame, used: set[str | None]) -> str | None:
    """The column that repeats a unit in the validation table, so that its test clusters the
    standard error as the test on the primary table does; None when no column repeats a unit or
    the column is one the test uses."""
    column = unit_column(frame)
    return None if column in used else column


def _replicate(
    ctx: RunContext, ws: Workspace, card: dict[str, Any], alpha: float
) -> dict[str, Any]:
    """The card on the validation source, or the reason it cannot be tried there."""
    plan = plan_of(ws)
    entry = (plan.external_validation or {}).get(card["hypothesis_id"])
    if entry is None:
        return {"tier": None, "reason": "the plan names no external validation for the outcome"}
    source_id = entry["source_id"]
    by_pair, column_map = pairs(snapshot_of(ws), source_id), entry.get("column_map") or {}

    def column(name: str) -> str | None:
        return column_map.get(name) or (by_pair.get(name) or {}).get("validation_column")

    exposure, outcome = column(card["exposure"]), column(card["outcome"])
    if exposure is None or outcome is None:
        missing = card["exposure"] if exposure is None else card["outcome"]
        return {"tier": None, "reason": f"{missing} has no column in the validation source"}
    dropped = set(entry.get("unadjusted_for") or [])
    adjust = [column(c) for c in card["adjusted_for"] if c not in dropped]
    nominal = categorical_columns(snapshot_of(ws))
    categorical = {column(c) for c in [card["exposure"], *card["adjusted_for"]] if c in nominal}

    def spelled(name: str, value: Any) -> Any:
        """``value`` of the primary column ``name`` as the validation source spells it."""
        if not isinstance(value, str):
            return value
        value_map = {
            normalise_text(k): normalise_text(v)
            for k, v in (by_pair.get(name, {}).get("value_map") or {}).items()
        }
        return value_map.get(normalise_text(value), normalise_text(value))

    one = spelled(card["exposure"], card["one"])
    event = spelled(card["outcome"], event_levels(plan).get(card["outcome"]))
    try:
        frame = prepared(validation_frame(ctx, ws, source_id))
        test = fit_pair(
            frame,
            exposure=exposure,
            outcome=outcome,
            one=one,
            adjust=[c for c in adjust if c is not None],
            categorical={c for c in categorical if c is not None},
            cluster=validation_cluster(frame, {exposure, outcome, *adjust}),
            min_rows=limits_of(ws).scan_min_rows,
            min_cell=limits_of(ws).min_cell,
            event=event,
        )
    except DataUnavailable as error:
        return {"tier": None, "reason": str(error)}
    except (ValueError, KeyError, TypeError, np.linalg.LinAlgError) as error:
        return {"tier": None, "reason": f"the replication raised {type(error).__name__}"}
    if test is None:
        return {"tier": None, "reason": "the validation source has too few complete rows"}
    result = {"candidate_id": card["id"], **one_sided(test, card["direction"])}
    agrees = result["sign_agrees"] and result["p_one_sided"] < alpha
    left_out = [c for c in card["adjusted_for"] if c in dropped or column(c) is None]
    return reserve_only({**result, "tier": REPLICATED_TIER if agrees else None}, left_out)


def confirm_cards(
    ctx: RunContext,
    ws: Workspace,
    waiting: list[dict[str, Any]],
    *,
    rows: np.ndarray,
    part: str,
    has_reserve: bool,
    testable: bool,
    alpha: float,
    prior_reserve_tests: int,
    releases: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """The tier of each screen card in ``waiting``: the test on the rows ``rows`` (the reserve rows,
    or the confirmation rows when the split has no reserve), in the direction the screen saw, with
    its one-sided p multiplied by the most candidates a run may have plus the candidates that
    earlier runs tested on the same rows; then, with reserve rows, the validation source. Each
    value is the card's ``tier`` and its ``confirmation``."""
    limits, plan, data = limits_of(ws), plan_of(ws), held(ctx, ws)
    cluster = mapping(ws, "screen").get("cluster")
    nominal = categorical_columns(snapshot_of(ws))
    family = max(limits.explore_max_candidates, 1) + max(prior_reserve_tests, 0)
    done: dict[str, dict[str, Any]] = {}
    for card in waiting:
        try:
            if not testable:
                raise ValueError(NO_ROWS_LEFT)
            found = fit_pair(
                data.primary.loc[rows],
                exposure=card["exposure"],
                outcome=card["outcome"],
                one=card["one"],
                adjust=card["adjusted_for"],
                categorical=nominal,
                cluster=cluster,
                min_rows=limits.scan_min_rows,
                min_cell=limits.min_cell,
                event=event_levels(plan).get(card["outcome"]),
            )
            blocked = None
        except ValueError as error:  # the output firewall withheld the answer of the test
            found, blocked = None, str(error)
        tier: str | None = None
        replication = None
        if found is None:
            test: dict[str, Any] = {
                "candidate_id": card["id"],
                "computed": False,
                "reason": blocked
                or f"{card['exposure']} and {card['outcome']} do not have enough complete "
                f"rows on the {part} rows",
                "p_adjusted": None,
            }
        else:
            test = {"candidate_id": card["id"], **one_sided(found, card["direction"])}
            adjusted = min(1.0, test["p_one_sided"] * family)
            test["p_adjusted"] = significant(adjusted)
            if adjusted < alpha and test["sign_agrees"]:
                tier = RESERVE_TIER
        if tier is not None:
            main = programs.main_program(plan, card["hypothesis_id"])
            candidate = {"program": main, "modifier": card["exposure"]}
        if tier is not None and not has_reserve:
            tier = "unsealed_untouched" if untouched(candidate, releases) else "unsealed_touched"
        elif tier is not None:
            replication = _replicate(ctx, ws, card, alpha)
            tier = replication.get("tier") or tier
            if tier == RESERVE_TIER and not untouched(candidate, releases):
                tier = "unsealed_touched"  # a release already related the modifier on these rows
        done[card["id"]] = {
            "tier": tier,
            "iceman": None,
            "confirmation": {
                "part": part,
                "seed": None,
                "test": test,
                "replication": replication,
                "outcome": f"tier {tier}"
                if tier
                else (NO_ROWS_LEFT if not testable else f"not confirmed on the {part} rows"),
            },
        }
    return done


def summary(ws: Workspace) -> dict[str, Any] | None:
    """The record of the screen for the bundle, each candidate with the tier and the outcome of
    its card; None before the screen has run."""
    record = ws.get("screen")
    if record is None:
        return None
    cards = {c["id"]: c for c in mapping(ws, "candidates").get("cards", [])}
    listed = []
    for candidate in record.get("candidates", []):
        card = cards.get(candidate.get("card"))
        if card is None:
            listed.append(candidate)
            continue
        tested = card.get("confirmation") or {}
        listed.append(
            {
                **candidate,
                "tier": card.get("tier"),
                "result": tested.get("outcome") or "not tested yet",
            }
        )
    return {**record, "candidates": listed}

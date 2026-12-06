"""What the review could test and what the selection leaves out.

Code computes the testable universe from saved objects: every exposure x outcome cell of the
protocol whose concepts list a column, and every dictionary column that could be an exposure and
belongs to no protocol concept. A selection must account for each target: a hypothesis exists on
it, or ``not_studied`` names it with a reason. The reason is free text; code never adds a
hypothesis and never judges a reason."""

from __future__ import annotations

import re
from collections.abc import Collection
from dataclasses import dataclass
from typing import Any, Literal

from logos_engine.harness import Workspace, short_text

from logos_hypothesis import gaps
from logos_hypothesis.evidence.models import Protocol
from logos_hypothesis.evidence.protocol import cells_to_search
from logos_hypothesis.snapshot_view import leaking

#: Dictionary roles of a column that could be an exposure. A key, an outcome and any other role
#: (a filter, free text) never is.
EXPOSURE_ROLES = ("exposure", "covariate")
#: The reason of a cell that the researcher left out when they chose gaps.
NOT_CHOSEN = "the researcher did not choose this gap"
#: The reason of such a cell when the run chose the gaps and nobody confirmed the choice.
NOBODY_CHOSE = (
    "the run chose other gaps while nobody answered the question of which gaps to work on; "
    "type a request to add this one"
)
#: Most targets one refusal names, so the agent reads a short list.
SHOWN = 12
#: Most characters of the targets that share one reason in the question.
_TARGETS_LIMIT = 300


@dataclass(frozen=True)
class Target:
    name: str
    kind: Literal["cell", "column"]
    #: Other spellings code accepts for the target (the keys of a cell).
    aliases: tuple[str, ...]
    #: A hypothesis exists on it (selected or dropped with a reason).
    proposed: bool
    #: A selected hypothesis studies it.
    selected: bool
    #: The exposure and outcome keys of a cell.
    pair: tuple[str, str] | None = None


def _norm(text: str) -> str:
    return " ".join(text.lower().replace("×", " x ").split())


def universe(ws: Workspace, selected_ids: Collection[str]) -> list[Target]:
    """Every target of the review, cells first, then columns in dictionary order. Empty without a
    dataset snapshot or a protocol."""
    snapshot, raw = ws.get("snapshot"), ws.get("protocol")
    if snapshot is None or raw is None:
        return []
    protocol = Protocol.model_validate(raw)
    hypotheses = ws.get("hypotheses") or []
    chosen = [h for h in hypotheses if h["id"] in selected_ids]
    found: list[Target] = []
    for exposure, outcome in cells_to_search(protocol.exposures, protocol.outcomes, True):
        pair = (exposure.key, outcome.key)
        found.append(
            Target(
                name=f"{exposure.label} x {outcome.label}",
                kind="cell",
                aliases=(f"{exposure.key} x {outcome.key}",),
                proposed=any((h["exposure"], h["outcome"]) == pair for h in hypotheses),
                selected=any((h["exposure"], h["outcome"]) == pair for h in chosen),
                pair=pair,
            )
        )
    in_concepts = {c for k in (*protocol.exposures, *protocol.outcomes) for c in k.columns}
    skipped = in_concepts | leaking(snapshot)

    def studies(found_in: list[dict[str, Any]], column: str) -> bool:
        return any(
            column in (*h["variables"]["exposure"], *h["variables"]["outcome"]) for h in found_in
        )

    for row in snapshot.get("dictionary") or []:
        column = str(row.get("column"))
        if row.get("role") in EXPOSURE_ROLES and column not in skipped:
            found.append(
                Target(
                    name=column,
                    kind="column",
                    aliases=(),
                    proposed=studies(hypotheses, column),
                    selected=studies(chosen, column),
                )
            )
    return found


def _parts(raw: str | list[str], known: dict[str, Target]) -> list[str]:
    """The targets one entry names: a list as it is, a string whole when it is one target, else cut
    at commas and semicolons."""
    if isinstance(raw, list):
        return [p.strip() for p in raw if p.strip()]
    if _norm(raw) in known:
        return [raw.strip()]
    return [p.strip() for p in re.split(r"[;,]", raw) if p.strip()]


def resolve(
    ws: Workspace, entries: list[dict[str, Any]], selected_ids: Collection[str]
) -> tuple[list[dict[str, str]], list[str]]:
    """Resolve map labels and explicitly named dataset columns to their stored names."""
    targets = universe(ws, selected_ids)
    snapshot = ws.get("snapshot")
    if snapshot is None and not targets:
        return [], []
    known = {_norm(n): t for t in targets for n in (t.name, *t.aliases)}
    for row in (snapshot or {}).get("dictionary") or []:
        name = row["column"]
        known.setdefault(_norm(name), Target(name, "column", (), False, False))
    resolved: dict[str, dict[str, str]] = {}
    unknown: list[str] = []
    for entry in entries:
        for part in _parts(entry.get("target") or "", known):
            target = known.get(_norm(part))
            if target is None:
                unknown.append(part)
            else:
                resolved.setdefault(
                    target.name, {"target": target.name, "reason": str(entry.get("reason") or "")}
                )
    kept = gaps.chosen_cells(ws)
    # the choice of gaps accounts for each cell it leaves out, in the words of who made it
    reason = NOT_CHOSEN if (ws.get(gaps.SELECTED) or {}).get("confirmed") else NOBODY_CHOSE
    for target in targets:
        unchosen = target.pair is not None and not target.proposed
        if kept is not None and unchosen and target.pair not in kept:
            resolved.setdefault(target.name, {"target": target.name, "reason": reason})
    return list(resolved.values()), unknown


def _listed(names: list[str]) -> str:
    more = len(names) - SHOWN
    return "; ".join(names[:SHOWN]) + (f"; and {more} more" if more > 0 else "")


def problems(
    ws: Workspace, entries: list[dict[str, Any]], selected_ids: Collection[str]
) -> list[str]:
    """Why ``not_studied`` does not account for the universe: a target with no hypothesis and no
    entry, an entry that is no target or that a selected hypothesis studies, or an empty reason."""
    targets = universe(ws, selected_ids)
    if not targets and ws.get("snapshot") is None:
        return []
    resolved, unknown = resolve(ws, entries, selected_ids)
    named = {r["target"] for r in resolved}
    found: list[str] = []
    if unknown:
        valid = [t.name for t in targets if not t.selected]
        found.append(
            f"not_studied names things that are not targets: {_listed(unknown)}. Use the exact "
            "name of a dataset column or an existing map cell."
            + (f" Unselected targets include {_listed(valid)}." if valid else "")
        )
    if empty := [r["target"] for r in resolved if not r["reason"].strip()]:
        found.append(f"not_studied gives no reason for: {_listed(empty)}")
    studied_columns = {
        column
        for h in ws.get("hypotheses") or []
        if h["id"] in selected_ids
        for side in ("exposure", "outcome")
        for column in h["variables"][side]
    }
    studied = sorted(named & (studied_columns | {t.name for t in targets if t.selected}))
    if studied:
        found.append(f"not_studied lists targets a selected hypothesis studies: {_listed(studied)}")
    if missing := [t.name for t in targets if not t.proposed and t.name not in named]:
        found.append(
            f"{len(missing)} testable targets are neither studied nor in not_studied: "
            f"{_listed(missing)}; list each in not_studied with a short reason (one entry may "
            "list many columns with one reason)"
        )
    return found


def clip(text: str, limit: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 3].rstrip() + "..."


def question_rows(
    ws: Workspace, entries: list[dict[str, Any]], selected_ids: Collection[str], reason_limit: int
) -> tuple[list[str], str]:
    """The not-studied entries for the question the researcher answers: one row for each reason,
    listing the cells or the columns that share it, with a header that counts them."""
    resolved, _ = resolve(ws, entries, selected_ids)
    if not resolved:
        return [], ""
    kinds = {t.name: t.kind for t in universe(ws, selected_ids)}
    cells = [r for r in resolved if kinds.get(r["target"]) == "cell"]
    columns = [r for r in resolved if kinds.get(r["target"], "column") == "column"]
    rows = []
    for group, joiner in ((cells, "; "), (columns, ", ")):
        by_reason: dict[str, list[str]] = {}
        for r in group:
            by_reason.setdefault(" ".join(r["reason"].split()), []).append(r["target"])
        rows += [
            f"- {clip(joiner.join(names), _TARGETS_LIMIT)}: {short_text(reason, reason_limit)}"
            for reason, names in by_reason.items()
        ]
    header = (
        f"Not studied ({len(resolved)}: {len(cells)} cells, {len(columns)} columns). "
        "Type a request to add one:"
    )
    return rows, header

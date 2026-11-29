"""The test that tells a rival explanation from its hypothesis, and what the plan says when there is
none.

A rival is named by its words. The agent designs, for a rival, one comparison design (a fork of the
hypothesis: another set of columns, other rows, another family) and says what the hypothesis and
the rival each predict it will show; that design is a program of the plan and is locked with it.
When the agent judges the table cannot tell the rival from the hypothesis, it says why. A rival
with neither stays as it is: the plan carries no test for it and says so by leaving the entry out.
Nothing here says which explanation a result favours."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from logos_contract.handoff_decisions import Decision, held_rivals
from logos_engine.harness import Workspace

from logos_experiment_design import ledger
from logos_experiment_design.workspace import hypothesis_of

#: The workspace object of the rivals the agent judged the table cannot tell from the hypothesis:
#: ``{hypothesis: {rival key: {"statement": ..., "reason": ...}}}``.
UNTESTED = "rival_untested"


def key_of(statement: str) -> str:
    """What names a rival: its words without the spacing and the case."""
    return " ".join(str(statement).split()).casefold()


def listed(
    h: dict[str, Any], records: Sequence[Decision]
) -> list[tuple[dict[str, Any], str | None]]:
    """The rivals of ``h`` with who wrote each: the ones the hypothesis stage named (no writer),
    then the ones a person or code added as records."""
    named = [(r, None) for r in (h.get("inquiry") or {}).get("rivals") or []]
    added = [
        (r.value, r.by) for r in held_rivals(records, str(h.get("id"))) if isinstance(r.value, dict)
    ]
    return [*named, *added]


def statements(ws: Workspace, hid: str) -> list[str]:
    """The words of each rival of ``hid``."""
    h = hypothesis_of(ws, hid)
    if h is None:
        return []
    return [str(r.get("statement")) for r, _ in listed(h, ledger.records(ws))]


def find(ws: Workspace, hid: str, words: str) -> str | None:
    """The words of the rival of ``hid`` that says ``words``, or None."""
    return next((s for s in statements(ws, hid) if key_of(s) == key_of(words)), None)


def untested(ws: Workspace, hid: str) -> dict[str, dict[str, str]]:
    return dict((ws.get(UNTESTED) or {}).get(hid) or {})


def test_of(
    rival: dict[str, Any],
    forks: Sequence[dict[str, Any]],
    said_untested: dict[str, dict[str, str]],
) -> dict[str, Any] | None:
    """What the plan holds to tell ``rival`` from its hypothesis: the fork the agent designed for
    it, with what each explanation predicts, or the agent's reason that the table cannot tell
    them apart; None when the plan holds neither."""
    key = key_of(rival.get("statement", ""))
    for fork in forks:
        made = fork.get("rival") or {}
        if made and key_of(made.get("statement", "")) == key:
            return {
                "fork": fork["name"],
                "experiment_id": fork["program"].experiment_id,
                "predicts": {
                    "hypothesis": made["predicts_hypothesis"],
                    "rival": made["predicts_rival"],
                },
            }
    if (said := said_untested.get(key)) is not None:
        return {"none": said["reason"]}
    return None

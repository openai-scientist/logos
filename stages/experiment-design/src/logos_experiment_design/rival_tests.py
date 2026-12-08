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
from logos_experiment_design.workbench import state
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


#: Who judged, in a test that holds the reason the table cannot tell a rival from its hypothesis,
#: when it was the hypothesis stage and not this stage's agent.
BY_HYPOTHESIS = "hypothesis"


def hypothesis_judgement(rival: dict[str, Any]) -> dict[str, Any] | None:
    """The reason the hypothesis stage gave that the table cannot tell ``rival`` (one it named)
    from the hypothesis, as a test marked as that stage's; None when it judged the rival
    distinguishable or gave no reason."""
    note = str(rival.get("distinguishing_note") or "").strip()
    if rival.get("distinguishable") is False and note:
        return {"none": note, "by": BY_HYPOTHESIS}
    return None


def test_of(
    rival: dict[str, Any],
    forks: Sequence[dict[str, Any]],
    said_untested: dict[str, dict[str, str]],
    named: bool = False,
) -> dict[str, Any] | None:
    """What the plan holds to tell ``rival`` from its hypothesis: the fork the agent designed for
    it, with what each explanation predicts, or the agent's reason that the table cannot tell
    them apart; with neither, the hypothesis stage's own reason when ``named`` (the hypothesis
    stage named the rival) and it judged the table cannot tell. None when the plan holds none."""
    key = key_of(rival.get("statement", ""))
    for fork in forks:
        for made in fork.get("rivals") or [fork.get("rival") or {}]:
            if not made or key_of(made.get("statement", "")) != key:
                continue
            return {
                "fork": fork["name"],
                "experiment_id": fork["program"].experiment_id,
                "predicts": {
                    "hypothesis": made["predicts_hypothesis"],
                    "rival": made["predicts_rival"],
                },
                # absent when the agent gave no regions, so such a plan keeps its hash
                **({"contrast": made["contrast"]} if made.get("contrast") else {}),
            }
    if (said := said_untested.get(key)) is not None:
        return {"none": said["reason"]}
    return hypothesis_judgement(rival) if named else None


def has_test(ws: Workspace, hid: str, statement: str) -> bool:
    """Whether the agent made a design for the rival or said why none can tell it."""
    key = key_of(statement)
    if key in untested(ws, hid):
        return True
    return any(
        key_of((chosen.get("rival") or {}).get("statement", "")) == key
        for chosen in ((ws.get(state.FORKS) or {}).get(hid) or {}).values()
    )


def gap_closed(ws: Workspace, gap: dict[str, Any]) -> bool:
    """Whether a gap of a rival (field ``<hid>.rival<n>``, the n-th rival the hypothesis stage
    named) is closed because that rival has a test or a reason, the hypothesis stage's included."""
    hid, _, number = str(gap["field"]).partition(".rival")
    h = hypothesis_of(ws, hid)
    rivals = ((h or {}).get("inquiry") or {}).get("rivals") or []
    if not number.isdigit() or not 0 < int(number) <= len(rivals):
        return False
    rival = rivals[int(number) - 1]
    return hypothesis_judgement(rival) is not None or has_test(
        ws, hid, str(rival.get("statement", ""))
    )

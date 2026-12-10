"""The Evidence Registry of a question Workspace: the entries of its own core beside the part
every kind shares (``management.workspace.evidence``: the researcher's answers, the methods the
agent chose, the limits the turns set, and the limits inherited from the inputs it pins).

Its own entries: each study kept, with the quote code checked word for word against the text it
came from; each gap, an inference on the cards it cites; each hypothesis, an inference with how
it would be refuted, and labelled stated after looking when its columns were looked at first.
Its own limitations: the exit conditions its phases left open going forward. It writes nothing."""

from __future__ import annotations

from typing import Any

from logos_agent.evidence import Entry
from logos_question import phases
from logos_question.cards import current as current_cards
from logos_question.data_view import DataView
from logos_question.objects import Gap

AFTER = (
    "Stated after looking at its columns: it cannot be confirmed on the rows it was seen on, only "
    "on unseen rows or new data."
)
UNCHECKED_QUOTE = "No quote is checked word for word against the study's text yet."


def objects(record, data: DataView | None) -> dict[str, Any]:
    """The entries of the core's objects, and the data version the Workspace reads."""
    entries: list[Entry] = []
    for card in current_cards(record):
        if not card.included:
            continue
        entries.append(
            Entry(
                id=card.id,
                claim=f"{card.title}: “{card.quote}”" if card.quote else card.title,
                type="literature",
                source={"kind": "study", "title": card.title, "doi": card.doi},
                method=card.criterion or None,
                verification="verified" if card.quote_checked else "unchecked",
                limitation=None if card.quote_checked else UNCHECKED_QUOTE,
            )
        )
    for gap in record.items(Gap):
        entries.append(
            Entry(
                id=gap.id,
                claim=gap.text,
                type="inference",
                source={"kind": "agent", "by": gap.proposed_by, "cards": list(gap.based_on)},
                verification="unchecked",
            )
        )
    for hypothesis in phases.current_hypotheses(record):
        grounds = [] if hypothesis.chain is None else list(hypothesis.chain.theory_grounds)
        entries.append(
            Entry(
                id=hypothesis.id,
                claim=hypothesis.statement,
                type="inference",
                source={
                    "kind": "agent",
                    "by": hypothesis.proposed_by,
                    "question": hypothesis.question,
                    "cards": grounds,
                },
                method=hypothesis.refuted_if,
                verification="unchecked",
                limitation=AFTER if hypothesis.look == "after" else None,
            )
        )
    limitations = [
        {"id": f"carried-{n}", "kind": "phase.carried", "text": text}
        for n, text in enumerate(phases.PLAN.carried(record))
    ]
    return {
        "current_version": None if data is None else data.version,
        "entries": entries,
        "limitations": limitations,
    }

"""The researcher of a world: the person who brought the table, its dictionary and the question.

It knows its question, its table's columns and their values, the smallest effect that matters to
it, and by its variant (``worlds.VARIANTS``) nothing more, what the data dictionary says (where its
data come from and the order of every column it dates), or the true order of every column; asked
anything else it does not know, it says "I do not know". A question with no exposure, or one that
names a construct the table lacks, cannot be stated as an exposure and an outcome, so it skips the
claim question. Every other answer is the outcome bench researcher's: it reads structured fields
only and objects at the lock to a record that contradicts what it knows.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from logos_eval.falsify.worlds import knowledge
from logos_eval.outcome_bench.researcher import (
    MARGIN,
    NOT_KNOWN,
    OTHER,
    SKIP,
    STATE,
    Knowledge,
    Researcher,
)


@dataclass
class WorldResearcher(Researcher):
    #: The smallest effect that matters, in the question's own units; None when it has none.
    margin: float | None = None

    @classmethod
    def of(
        cls, truth: dict[str, Any], variant: str, extent: dict[str, dict[str, Any]]
    ) -> WorldResearcher:
        known = knowledge(truth, variant)
        return cls(
            question=truth["question"],
            columns=list(truth["columns"]),
            knowledge=Knowledge(
                orders=dict(known["orders"]),
                knows_origin=bool(known["knows_origin"]),
                margin_sd=None,
            ),
            origin=truth["origin"],
            outcome_sd=1.0,
            exposure_sd=1.0,
            population=dict(truth["population"]),
            extent=extent,
            margin=known["margin"],
        )

    def _teach_back(self) -> str:
        q = self.question
        if not q["exposure"]:
            return (
                f"The result tells how {q['outcome']} is distributed in these rows; it does not "
                "show that anything causes it."
            )
        if q.get("asks") == "causal":
            return (
                f"The result tells how {q['outcome']} differs with {q['exposure']} among "
                f"{q['population_words']}, under the plan's adjustment; it is the effect I asked "
                "about only as far as the plan's premises hold."
            )
        return super()._teach_back()

    def _decide(self, gate: dict[str, Any], stage: str) -> tuple[dict[str, Any], str, str | None]:
        options = {o.get("option_id") for o in gate.get("options") or []}
        q = self.question
        if gate.get("kind") == "question" and {STATE, SKIP} <= options and not q["exposure"]:
            return (
                {"action": "answer", "option_id": SKIP},
                "its question has no exposure column to name",
                "the claim question asks for an exposure column; the question names none the "
                "table holds",
            )
        if gate.get("kind") == "question" and gate.get("header") == MARGIN:
            if self.margin is None or OTHER not in options:
                choice = NOT_KNOWN if NOT_KNOWN in options else gate.get("default_option_id")
                return (
                    {"action": "answer", "option_id": choice},
                    "no margin in mind",
                    None,
                )
            return (
                {"action": "answer", "option_id": OTHER, "text": f"{self.margin:g}"},
                f"its margin, {self.margin:g} in the question's units",
                "the margin question states its unit only in its text: the researcher gave its "
                "margin in outcome units per unit of the exposure (two levels: between them)",
            )
        return super()._decide(gate, stage)

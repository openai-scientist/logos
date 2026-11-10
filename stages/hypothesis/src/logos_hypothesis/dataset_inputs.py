"""The dataset inputs of a run: the data card, and the brief when the dataset stage wrote one.

Both are optional: a run without them is a literature-only run. A brief without its card is
refused, and so is a brief written for another card. A run with a snapshot reads it in
``engine.py``; the card and brief here only set the domains and the dataset rule of the question.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

from logos_contract.artifacts import DATASET_BRIEF, DATASET_DATA_CARD, DataCard, DatasetBrief
from logos_engine import RunContext, StepError

INVALID_PARAMS = "INVALID_PARAMS"


@dataclass(frozen=True)
class DatasetContext:
    card: DataCard
    #: None when the dataset stage wrote no brief.
    brief: DatasetBrief | None


def read_dataset(ctx: RunContext) -> DatasetContext | None:
    """The card of this run, and its brief when there is one, checked; ``None`` when the run has
    neither. A brief without a card is refused."""
    brief_file, card_file = ctx.input(DATASET_BRIEF), ctx.input(DATASET_DATA_CARD)
    if brief_file is None and card_file is None:
        return None
    if card_file is None:
        raise StepError(INVALID_PARAMS, "a dataset run needs the data card as an input")
    card_bytes = card_file.path.read_bytes()
    try:
        brief = (
            DatasetBrief.model_validate(json.loads(brief_file.path.read_bytes()))
            if brief_file is not None
            else None
        )
        card = DataCard.model_validate(json.loads(card_bytes))
    except ValueError as exc:  # JSON errors and pydantic's ValidationError
        raise StepError(INVALID_PARAMS, f"the dataset inputs are not valid: {exc}") from exc
    if (
        brief is not None
        and brief.data_card_sha256.lower() != hashlib.sha256(card_bytes).hexdigest()
    ):
        raise StepError(
            INVALID_PARAMS, "the brief was written for another data card (checksums differ)"
        )
    return DatasetContext(card, brief)

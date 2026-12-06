"""The independent review of the dataset snapshot: the Data Auditor reads what the later stages
read about the data (dictionary, split, fitness) and code confirms each finding by its quote and
by the decision record it names, on which it becomes a challenge the agent answers."""

from __future__ import annotations

from typing import Any

from logos_engine.harness import Workspace, object_guard

from logos_dataset.handoff import build_snapshot
from logos_dataset.ledger import held
from logos_dataset.workspace import dictionary_of, shown_to_a_model

OBJECT = "snapshot"
#: The most characters of the snapshot the reviewer is shown; the parts it judges come first.
#: A survey of 172 columns needs about 85,000 for its dictionary.
MAX_CHARS = 100_000
DUTY = (
    "Check that every meaning, unit and role in the dictionary is supported by its source mark "
    "(a codebook, a file attribute or the researcher), not guessed; that the split is free of "
    "leakage (a column that stands for the outcome, a duplicate across parts); and that "
    "pair_fitness states the limits of each pair (the reason of each side that is not ok) so "
    "that a later stage does not read a claim ceiling as 'fit for any question'. The field "
    "split.inputs.columns lists the columns whose completeness decides which rows count in the "
    "split, so the outcome named there is not a model input and is not leakage. Read the "
    "findings that code made (a code many rows share, columns that move almost together, a "
    "column in another unit in some rows) and check that each is answered or stated. Read the "
    "numbers the stage computed: pair_fitness.mde where available, the leakage row of "
    "ida_summary.checks and the leads. In an open case exploratory_lead_id links the pair to "
    "exploration evidence. Its confirmation sample strength and MDE await a design. Check "
    "timeline.measurement_timing against its own reference and treat unresolved orders as limits. "
    "A documented no_bound is a validity limit. A lead that relates to both "
    "ends of the question (p value and other_p_value beyond their noise bars) or is unevenly "
    "spread across the exposure (exposure_smd) can confound the comparison: check that the "
    "snapshot states it, and that each number that would surprise a later stage (a large "
    "standardised difference, a detectable effect larger than a plausible one, a flagged "
    "leakage column) is explained or stated as a limit."
)
# the parts the reviewer judges come first, so a cut at MAX_CHARS drops the profile, not them;
# the short parts come before the dictionary, which grows with the width of the table; the
# dictionary a model wrote, which no code checks against its source, comes before the findings
# code made, which can be longer than the limit on a wide survey
_ORDER = (
    "split",
    "pair_fitness",
    "leads",
    "timeline",
    "data_checks",
    "ida_summary",
    "source_roles",
    "sources",
    "dictionary",
    "findings",
    "cleaning_recipe",
    "question_map",
    "table_model",
    "profile",
)


def reviewed(ws: Workspace) -> dict[str, Any] | None:
    """The snapshot the run hands off; ``None`` while no dataset is imported."""
    if ws.get("data_card") is None:
        return None
    built = build_snapshot(ws).model_dump(mode="json")
    # The source marks that the duty names stay in the workspace, with the tables and the profile.
    built |= {
        "dictionary": dictionary_of(ws),
        "split": shown_to_a_model(ws, "split") or {},
        **_working(ws),
    }
    # The contract leaves an empty pair_fitness or findings out of the dump.
    return {key: built.get(key, []) for key in _ORDER}


def _working(ws: Workspace) -> dict[str, Any]:
    return {
        "table_model": shown_to_a_model(ws, "table_model") or {},
        "profile": shown_to_a_model(ws, "profile") or {},
    }


def readable(ws: Workspace) -> dict[str, Any]:
    """The stored records the reviewer may read: the profile, whose aggregates the output shows
    last and may cut. A profile holds no data row."""
    return {"profile": _working(ws)["profile"]}


AUDITOR = object_guard(
    "the Data Auditor",
    {"provenance", "measurement", "leakage", "fitness"},
    DUTY,
    reviewed,
    object_name=OBJECT,
    max_chars=MAX_CHARS,
    records=readable,
    addresses=held,
    # The auditor returns quoted findings or a read request. Give a transient failure one retry,
    # and share a wall-clock limit across all reads and answers in this review.
    call_options={
        "max_output_tokens": 8192,
        "reasoning_effort": "low",
        "max_attempts": 2,
        "deadline_sec": 60,
    },
    outage_as_gap=True,
    review_deadline_sec=110,
)

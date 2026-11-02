"""The note validator: a note the PI writes to the lab notebook."""

from typing import Any

from logos_contract import NOTE_MAX_CHARS, note_refusal

from logos_oversight.facts import PiFacts

#: Notes one consultation may add to the lab notebook, written by `write_note` or in `decide`.
MAX_NOTES = 4
MAX_NOTE_CHARS = NOTE_MAX_CHARS
NOTE_KINDS = ["lesson", "risk", "observation", "question"]


def note_problem(kind: Any, text: str, facts: PiFacts | None = None) -> str | None:
    """Why a note cannot be stored, as a message that tells the agent what to fix. A digit is
    allowed only inside a `{{record:<id>}}` or `{{claim:<claim key>}}` token, and each token must
    name a record or claim key the PI can read (``facts``)."""
    if kind not in NOTE_KINDS:
        return f"a note's kind must be one of {NOTE_KINDS}"
    if not text.strip():
        return "a note's text must not be empty"
    if len(text) > MAX_NOTE_CHARS:
        return f"a note is at most {MAX_NOTE_CHARS} characters; shorten it ({len(text)} given)"
    records = facts.record_ids if facts else ()
    claims = facts.claim_keys if facts else ()
    return note_refusal(text, records, claims)


def note_limit_message() -> str:
    return f"at most {MAX_NOTES} notes per consultation; keep only what helps later"

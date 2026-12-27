"""Which sentences of a study's record say that rows of its source file are not among its data.

A paper on several studies leaves what was known of each data set to its supplement, and with it
went the one thing a reader needs beside the row counts: that German Credit holds 997 rows, not
the 1,000 of the file it names, because three rows seen on screen were left out before the upload.
The record says so in the researcher's own words, in no field of its own. A reader picks the
sentences by number and code prints them as the record holds them, so nothing is said here that
the record does not say. A study whose record says nothing of it has no sentence."""

from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel, Field

#: Where the reading is kept, in the step that reads it.
LEFT_OUT_ROWS = "LeftOutRows.json"

ROWS_READ = """\
You read what the record of each study says was known of its data before its plan was locked, as
an editor who checks that a paper says which rows of a data file the study did not use. Each
sentence has a number.

"sentences": the numbers of the sentences that say rows of the source file are not among the rows
of the study: left out, removed or never brought in. A sentence that says which rows were kept
apart for the final test, which rows were not looked at, or how many rows the file holds says
nothing of rows left out, and is not listed. Most records have one such sentence or none: an empty
list is a full answer."""


class LeftOut(BaseModel):
    sentences: list[int] = Field(default_factory=list, max_length=6)


def sentences_of(pkg: Any) -> list[tuple[str, str]]:
    """Each sentence of what the studies knew before their locks, with its study."""
    return [
        (s.study_id, said.strip())
        for s in getattr(pkg, "studies", None) or []
        for text in s.prior_knowledge
        for said in re.split(r"(?<=[.!?])\s+(?=[A-Z])", text)
        if said.strip()
    ]


def read_left_out(ask, ctx, pkg: Any) -> dict[str, list[str]]:
    """By study, the sentences of its record that say rows of its file were left out."""
    held = sentences_of(pkg)
    if not held:
        return {}
    names = {s.study_id: s.name for s in pkg.studies}

    def problems(out: LeftOut, final: bool) -> list[str]:
        wrong = [n for n in out.sentences if not 1 <= n <= len(held)]
        return [f"no sentence has the number {', '.join(map(str, wrong))}"] if wrong else []

    out, _ = ask(
        ctx,
        "left-out-rows",
        role="stage",
        system=ROWS_READ,
        task={
            "kind": "left_out_rows",
            "sentences": [
                {"n": n, "study": names[letter], "text": text}
                for n, (letter, text) in enumerate(held, 1)
            ],
        },
        schema=LeftOut,
        check=problems,
    )
    found: dict[str, list[str]] = {}
    for n in sorted(set(out.sentences)):
        if 1 <= n <= len(held):
            found.setdefault(held[n - 1][0], []).append(held[n - 1][1])
    return found

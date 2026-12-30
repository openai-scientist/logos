"""What an agent reads of a stored object: whole when a model can take it, otherwise its parts.

A tool's answer goes into the model's context as it is. One object larger than the context ends
the turn, whatever the agent does next, so the size is settled here and not left to the reader.
"""

from __future__ import annotations

import json
from typing import Any

#: How many levels of a column an agent reads with their row counts.
LEVELS = 30
#: How much of one object goes into the context at once (characters of JSON, about 20k tokens).
OBJECT_CHARS = 80_000
#: How much of a whole study a reviewer reads at once (about 75k tokens): its work is one object,
#: and a review that sees only a part of it is not a review of the study.
REVIEW_CHARS = 300_000


def short_levels(value: Any) -> Any:
    """``value`` with every long table of row counts cut to its most frequent levels, and how many
    were left out. A column of dates or amounts has almost one level per row: the profile of such
    an outcome alone was 2.5 MB, more than a model reads."""
    if isinstance(value, dict):
        if len(value) > LEVELS and all(type(v) in (int, float) for v in value.values()):
            top = sorted(value.items(), key=lambda item: -item[1])[:LEVELS]
            return {**dict(top), "(levels left out)": len(value) - LEVELS}
        return {k: short_levels(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [short_levels(v) for v in value]
    return value


#: How an agent with ``read_input`` reads what an object leaves out.
BY_TOPIC = (
    "This object is too large to read at once. Read a part of the pinned data publication by "
    "topic (dictionary, profile, findings, analyses, patterns, transformations, candidates, "
    "constraints, exposure), with query and cursor."
)


def chars(value: Any) -> int:
    return len(json.dumps(value, ensure_ascii=False, default=str))


#: How a reader without ``read_input`` gets the rest of the items it asked for by id.
BY_ID = "These items are too large to read at once: ask for fewer ids at a time."


def fit_object(data: Any, limit: int = OBJECT_CHARS, rest: str = BY_TOPIC) -> Any:
    """``data`` within ``limit``: long level tables cut first, then the largest parts left out by
    name and size, so the reader knows what it did not see and asks for it by topic."""
    data = short_levels(data)
    if chars(data) <= limit:
        return data
    if isinstance(data, dict):
        kept: dict[str, Any] = {}
        left_out: dict[str, int] = {}
        room = limit - 2_000
        for key, value in sorted(data.items(), key=lambda item: chars(item[1])):
            size = chars(value) + len(str(key)) + 6
            if size <= room:
                kept[key] = value
                room -= size
            elif not left_out and room > limit // 4 and isinstance(value, (dict, list)):
                kept[key] = fit_object(value, room, rest)
                room = 0
            else:
                left_out[str(key)] = size
        return {
            "whole": False,
            **kept,
            **({"left_out_characters": left_out} if left_out else {}),
            "how_to_read_the_rest": rest,
        }
    if isinstance(data, list):
        first: list[Any] = []
        room = limit - 200
        for item in data:
            room -= chars(item) + 2
            if room < 0:
                break
            first.append(item)
        return [*first, {"items_left_out": len(data) - len(first)}]
    text = str(data)
    return f"{text[: limit - 100]}… ({len(text)} characters in all)"

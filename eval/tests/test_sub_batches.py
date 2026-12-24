"""The development tables left after the small batch are split into sub-batches by a rule with a
fixed seed: the same every time, every table once, and no outcome type or domain piled up."""

from __future__ import annotations

from collections import Counter

from logos_eval import sub_batches


def test_the_split_is_fixed_complete_and_even():
    parts = sub_batches.split()
    assert parts == sub_batches.split()
    flat = [t for p in parts for t in p]
    assert len(flat) == len(set(flat)) and not set(flat) & set(sub_batches.SMALL)
    assert max(map(len, parts)) - min(map(len, parts)) <= 1
    for key in ("outcome_types", "domains"):
        counts = [Counter(d[key]) for d in sub_batches.describe(parts)]
        for value in set().union(*counts):
            spread = [c.get(value, 0) for c in counts]
            assert max(spread) - min(spread) <= 1, (key, value, spread)

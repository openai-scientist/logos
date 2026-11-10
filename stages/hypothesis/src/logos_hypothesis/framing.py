"""Quotes of a paper's abstract reach a prompt framed as text from outside the review. The
framing itself (markers, code, rule) lives in ``logos_engine.framing``; checks that compare a
quote with an abstract always use the original text, never the framed one."""

from __future__ import annotations

from typing import Any

from logos_engine.framing import RULE, frame, nonce_for

__all__ = ["RULE", "frame", "frame_quotes", "nonce_for"]


def frame_quotes(card: dict[str, Any], nonce: str) -> dict[str, Any]:
    """A card dump with each quote framed: a quote is a passage of an abstract, so it is text from
    outside too."""
    framed = dict(card)
    for name in ("population", "setting", "design", "sample_size"):
        quoted = card.get(name)
        if quoted and quoted.get("quote"):
            framed[name] = {**quoted, "quote": frame(quoted["quote"], nonce)}
    framed["effects"] = [{**e, "quote": frame(e["quote"], nonce)} for e in card.get("effects", [])]
    return framed

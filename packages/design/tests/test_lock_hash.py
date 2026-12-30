"""A locked plan keeps its hash: the hash is over the whole stored Protocol, so a field added to
the model later must stay out of a plan that was locked without it."""

from __future__ import annotations

import json
from pathlib import Path

from logos_design.lifecycle import lock_hash
from logos_design.model import Protocol

LOCKED = Path(__file__).parent / "data" / "locked_protocols.json"


def test_a_plan_locked_before_still_gives_the_hash_it_was_locked_with():
    # one comparison of groups and one prediction, as the model wrote them on 2026-12-26. Never
    # write this file again: a hash that differs here differs for every plan locked by then
    for stored in json.loads(LOCKED.read_text(encoding="utf-8")):
        assert lock_hash(Protocol.model_validate(stored["protocol"])) == stored["lock_hash"]

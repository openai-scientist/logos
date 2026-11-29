"""The tools that read a confirmatory result answer only after the researcher opened the results
(S2): sealed, each refuses and shows no number; opened, the same call answers."""

from __future__ import annotations

import pytest

from tests.support import world

TOOLS = ("recompute", "diagnostics", "power", "evidence_state")


@pytest.mark.parametrize("name", TOOLS)
def test_a_result_tool_refuses_while_the_results_are_sealed_and_answers_after_the_unseal(
    tmp_path, name
):
    ctx, ws = world.prepared(world.build(tmp_path))
    sealed = world.call(ctx, ws, name, hypothesis_id="H1")
    assert sealed.get("error") and set(sealed) == {"error"}
    # the positive control: after the unseal the same call answers
    world.call(ctx, ws, "request_unseal")
    opened = world.call(ctx, ws, name, hypothesis_id="H1")
    assert not opened.get("error"), opened

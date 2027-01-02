"""The answer to a question the researcher types at a gate reads what the stage knows beyond the
question: the gate that asks about one hypothesis is asked about the others."""

from __future__ import annotations

from types import SimpleNamespace

from logos_engine import ask_more
from logos_engine.context import AskOption


async def test_the_answer_reads_the_stage_context_the_stage_bound(monkeypatch):
    seen: dict = {}

    async def call(ctx, spec, *, task, **_):
        seen.update(task)
        return None

    monkeypatch.setattr(ask_more, "call", call)
    hypotheses = [{"id": "H3", "statement": "tenure"}, {"id": "H4", "statement": "flag"}]
    options = [AskOption(id="a", label="Convention")]

    for bound, expected in ((lambda: {"hypotheses": hypotheses}, hypotheses), (None, None)):
        seen.clear()
        ctx = SimpleNamespace(language="en", ask_context=bound)
        await ask_more.answer(
            ctx, "For H3: what is the smallest effect?", "", options, "H4 and H5?"
        )
        got = seen.get("stage", {}).get("hypotheses")
        assert got == expected  # positive control: a stage that binds nothing adds nothing

"""A stage may rewrite the question about an action; the pipeline keeps the words of code too."""

from __future__ import annotations

from logos_contract.actions import ActionGroup, ActionType, Level, PermissionPolicy, Presence

from logos_engine.context import Answer, AskOption
from logos_engine.harness import ActionPipeline, Actor, Checkpoint

ACTION = ActionType(name="toy.change", group=ActionGroup.content_judgment, floor=Level.must_ask)
CHECK = Checkpoint(
    decides="Change it.", why="It matters.", if_approved="Saved.", risk="Wrong.", header="Change"
)


class _Host:
    engine_key = "toy"

    def __init__(self):
        self.shown: list[tuple[str, list[AskOption], str]] = []

    async def ask_async(self, question, options, recommended, why, **more):
        self.shown.append((question, options, more.get("header", "")))
        return Answer(option_id=recommended, label=recommended, text="", by="researcher")

    def emit(self, *a, **k): ...


async def _noop():
    return None


async def test_the_pipeline_shows_the_rewrite_and_logs_the_words_of_code(ws):
    host = _Host()

    async def reword(question, options, header):
        return "Plain?", [o.model_copy(update={"description": "d"}) for o in options]

    policy = PermissionPolicy(presets={"toy": "co_work"}, presence=Presence.present)
    pipeline = ActionPipeline(
        host, ws, policy, "toy", [], lambda: None, checkpoints={ACTION.name: CHECK}, reword=reword
    )
    await pipeline.submit(ACTION, {"object_ref": "x"}, Actor.agent, _noop)
    [(question, options, header)] = host.shown
    assert question == "Plain?" and header == "Change" and options[0].description == "d"
    [entry] = pipeline.entries()
    assert entry.question_original.startswith("Decision: Change it.")


async def test_without_a_rewrite_or_a_header_the_words_of_code_stand(ws):
    host = _Host()
    policy = PermissionPolicy(presets={"toy": "co_work"}, presence=Presence.present)
    plain = ActionPipeline(
        host, ws, policy, "toy", [], lambda: None, checkpoints={ACTION.name: CHECK}
    )
    await plain.submit(ACTION, {"object_ref": "x"}, Actor.agent, _noop)
    assert plain.entries()[0].question_original == ""

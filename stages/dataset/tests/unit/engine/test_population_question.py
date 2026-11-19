"""Who the question is about is asked of the researcher by code: the columns whose labels share a
word with the question are the options, the answer sets the population row of the map, and an
away researcher takes the first option without confirming it."""

from typing import Any

from logos_contract.runs import InteractionMode
from logos_engine.context import Answer
from logos_engine.harness import bound_workspace

from logos_dataset import derived
from logos_dataset.tools import dataset_tools
from logos_dataset.workspace import put, question_rows
from tests.fixtures import pair
from tests.support import asks, call, meanings, prepared

EXPOSURE = {"label": "e", "kind": "exposure", "columns": ["RemoteWork"], "coverage": "exact"}
OUTCOME = {"label": "o", "kind": "outcome", "columns": ["JobSat"], "coverage": "exact"}
PEOPLE = "How does the work setting relate to job satisfaction among employed people?"
GUESS = {
    "label": "who",
    "kind": "population",
    "columns": ["Employment"],
    "coverage": "proxy",
}


class _Researcher:
    """Answers each question with the option ``pick`` (an id) or, with none, the first one."""

    def __init__(self, ctx: Any, pick: str | None = None):
        self.asked: list[tuple[str, list[Any], str]] = []
        self.pick = pick
        ctx.ask_async = self.ask_async

    async def ask_async(self, question, options, recommended, why, **_: Any) -> Answer:
        self.asked.append((question, options, recommended))
        chosen = self.pick or recommended
        return Answer(option_id=chosen, label=chosen, text="", by="researcher")


def _frame(extra: bool = False):
    frame = pair.primary_frame()
    return frame.assign(Status=lambda f: f["Employment"]) if extra else frame


def _state(tmp_path, extra: bool = False):
    ctx, ws = prepared(
        tmp_path, validation=False, primary=_frame(extra).to_csv(index=False).encode()
    )
    meanings(ws)
    return ctx, ws


def _map(ctx, ws, question=PEOPLE, *requirements):
    asks(ws, question)
    return call(
        ctx, ws, "map_question", question=question, requirements=[EXPOSURE, OUTCOME, *requirements]
    )


async def _ask(ctx, ws) -> Any:
    held = next(t for t in dataset_tools() if t.tool.name == "ask_population")
    with bound_workspace(ws):
        return await held.tool.run(ctx, held.tool.args())


def _who(ws) -> list[dict[str, Any]]:
    return [r for r in question_rows(ws) if r["kind"] == "population"]


async def test_an_away_researcher_takes_the_first_option_and_the_limit_stays(tmp_path):
    ctx, ws = _state(tmp_path)
    ctx.request.interaction_mode = InteractionMode.auto
    researcher = _Researcher(ctx)
    _map(ctx, ws, PEOPLE, GUESS)
    await _ask(ctx, ws)
    assert researcher.asked == []  # the run never waits
    assert any("Who is your question about?" in q for q in ctx.assumed)
    [row] = _who(ws)
    assert (row["column"], row["coverage"]) == ("Employment", "exact")
    assert row["coverage_by"] != "researcher"
    put(ws, "source_attributes", {"sampling": "census", "represents": "yes", "confirmed": True})
    assert "population_unconfirmed" in derived.verdict(ws)[2]

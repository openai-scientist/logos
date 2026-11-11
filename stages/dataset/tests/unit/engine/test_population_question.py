"""Who the question is about is asked of the researcher by code: the columns whose labels share a
word with the question are the options, the answer sets the population row of the map, and an
away researcher takes the first option without confirming it."""

from typing import Any

from logos_contract.runs import InteractionMode
from logos_engine.context import Answer
from logos_engine.harness import bound_workspace

from logos_dataset import derived, population
from logos_dataset.tools import dataset_tools
from logos_dataset.workspace import put, question_rows
from tests.fixtures import pair
from tests.support import asks, call, meanings, prepared

EXPOSURE = {"label": "e", "kind": "exposure", "columns": ["RemoteWork"], "coverage": "exact"}
OUTCOME = {"label": "o", "kind": "outcome", "columns": ["JobSat"], "coverage": "exact"}
PEOPLE = "How does the work setting relate to job satisfaction among employed people?"
DEGREE = "How does the work setting relate to job satisfaction among people with a degree?"
NOBODY = "How does the work setting relate to job satisfaction?"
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


async def test_the_researcher_is_asked_who_the_question_is_about_and_the_answer_sets_the_row(
    tmp_path,
):
    ctx, ws = _state(tmp_path)
    _map(ctx, ws, PEOPLE, GUESS)  # a model's guess: a proxy with no level
    researcher = _Researcher(ctx)
    await _ask(ctx, ws)
    [(question, options, recommended)] = researcher.asked
    employed = int((_frame()["Employment"] == "Employed").sum())
    other = len(_frame()) - employed
    assert "Who is your question about?" in question
    # "employed" sits in "Not employed" too: each label is its own option, never merged with it
    assert [o.label for o in options] == [
        f"Employment = Employed ({employed} rows) (recommended)",
        f"Employment = Not employed ({other} rows)",
        "Everyone in the table",
    ]
    assert employed > other and recommended == options[0].id
    # a choice among options: the suggestion names the option, it does not ask for an approval
    assert (
        f"Suggested: {options[0].label.removesuffix(' (recommended)')}: " in question
        and "Approve" not in question
    )
    [row] = _who(ws)
    assert (row["column"], row["levels"], row["coverage"], row["coverage_by"]) == (
        "Employment",
        ["Employed"],
        "exact",
        "researcher",
    )


async def test_a_column_of_several_answers_per_row_is_never_offered(tmp_path):
    tasks = ["Mentoring employed staff;Coding", "Mentoring employed staff;Testing"]
    frame = _frame().assign(Tasks=lambda f: [tasks[i % 2] for i in range(len(f))])
    ctx, ws = prepared(tmp_path, validation=False, primary=frame.to_csv(index=False).encode())
    meanings(ws)
    held = next(v for v in ws.get("data_card")["variables"] if v["name"] == "Tasks")
    # control: the column holds a label with a word of the question, in more rows than any other
    assert held["kind"] == "multi_response"
    assert any(x["value"] == "Mentoring employed staff" for x in held["values"])
    researcher = _Researcher(ctx)
    _map(ctx, ws, PEOPLE, GUESS)
    await _ask(ctx, ws)
    [(_, options, _)] = researcher.asked
    assert [o.label.split(" = ")[0] for o in options[:-1]] == ["Employment", "Employment"]


async def test_everyone_in_the_table_leaves_no_population_row_and_no_gap(tmp_path):
    from logos_dataset.tools.public import gap_labels

    ctx, ws = _state(tmp_path)
    _map(ctx, ws, PEOPLE, {**GUESS, "coverage": "exact", "levels": ["Employed"]})
    assert _who(ws)[0]["levels"] == ["Employed"]  # control: the model's row narrows
    _Researcher(ctx, pick=population.EVERYONE)
    await _ask(ctx, ws)
    assert _who(ws) == []
    assert gap_labels(ws) == []  # no public data search for a requirement nobody left open
    put(ws, "source_attributes", {"sampling": "census", "represents": "yes", "confirmed": True})
    limits = derived.verdict(ws)[2]
    assert not {"population_gap", "population_unconfirmed", "population_not_narrowed"} & set(limits)
    _map(ctx, ws, PEOPLE, GUESS)  # a later map with the same candidates keeps the answer
    assert _who(ws) == []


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


async def test_the_question_is_asked_once_and_again_only_when_the_candidates_change(tmp_path):
    ctx, ws = _state(tmp_path)
    researcher = _Researcher(ctx)
    _map(ctx, ws, PEOPLE, GUESS)
    await _ask(ctx, ws)
    _map(ctx, ws, PEOPLE, GUESS)  # a new map with the same candidates keeps the answer
    assert _who(ws)[0]["coverage_by"] == "researcher" and _who(ws)[0]["column"] == "Employment"
    with bound_workspace(ws):
        assert population.pending(ws) is None
    await _ask(ctx, ws)
    assert len(researcher.asked) == 1
    _map(ctx, ws, DEGREE, GUESS)  # control: other candidates are asked again
    with bound_workspace(ws):
        assert population.pending(ws) is not None
    await _ask(ctx, ws)
    assert len(researcher.asked) == 2
    assert _who(ws)[0]["column"] == "Education"


async def test_a_map_with_no_matching_label_asks_nothing(tmp_path):
    ctx, ws = _state(tmp_path)
    researcher = _Researcher(ctx)
    _map(ctx, ws, NOBODY, GUESS)
    with bound_workspace(ws):
        assert population.pending(ws) is None
    await _ask(ctx, ws)
    assert researcher.asked == []
    assert _who(ws)[0]["coverage"] == "proxy"  # the model's row stands, with its limits
    _map(ctx, ws, PEOPLE, GUESS)
    with bound_workspace(ws):
        assert population.pending(ws) is not None  # control: the same map with a label asks


async def test_the_options_and_their_order_do_not_depend_on_the_file(tmp_path):
    seen = []
    for name, frame in (
        ("a", _frame(True)),
        ("rows", _frame(True).sample(frac=1, random_state=3).reset_index(drop=True)),
        ("columns", _frame(True)[_frame(True).columns[::-1]]),
    ):
        (tmp_path / name).mkdir()
        ctx, ws = prepared(
            tmp_path / name, validation=False, primary=frame.to_csv(index=False).encode()
        )
        meanings(ws)
        researcher = _Researcher(ctx)
        _map(ctx, ws, PEOPLE, GUESS)
        await _ask(ctx, ws)
        seen.append([o.label for o in researcher.asked[0][1]])
    assert all(s == seen[0] for s in seen)
    # Status ties Employment row for row: the name decides, and only its labels are offered
    assert [label.split(" = ")[0] for label in seen[0][:-1]] == ["Employment", "Employment"]


async def test_the_final_question_lists_the_columns_only_when_nobody_was_asked(tmp_path):
    ctx, ws = _state(tmp_path)
    _map(ctx, ws, PEOPLE, GUESS)
    with bound_workspace(ws):
        assert any(f.startswith("Columns with a label") for f in population.population_facts(ws))
    _Researcher(ctx)
    await _ask(ctx, ws)
    with bound_workspace(ws):
        shown = population.population_facts(ws)
    assert not any(f.startswith("Columns with a label") for f in shown)
    assert any(f.startswith("Accepting confirms") for f in shown)


def test_the_system_prompt_says_code_asks_who_the_question_is_about():
    from logos_dataset.engine import SYSTEM_PROMPT

    assert "code asks the researcher who the question is about" in SYSTEM_PROMPT.replace(
        "\n  ", " "
    )


async def test_an_answer_that_is_no_option_takes_the_first_one_as_an_assumption(tmp_path):
    ctx, ws = _state(tmp_path)
    _Researcher(ctx, pick="other")
    _map(ctx, ws, PEOPLE, GUESS)
    await _ask(ctx, ws)
    [row] = _who(ws)
    assert row["column"] == "Employment" and row["coverage_by"] != "researcher"
    assert ctx.assumed

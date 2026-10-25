"""explore: what the analyst may see, what is kept, and the paths where it does not run."""

import json
import sys
from types import SimpleNamespace

import pytest
from logos_contract.artifacts import DataCard, ValueLabel
from logos_engine import (
    BudgetExhausted,
    ProviderUnavailable,
    Reply,
    StageCapReached,
    TokenBudget,
    ToolCall,
    Usage,
)
from logos_tables.masks import settled_mask, valid_mask
from logos_tables.split import exploration_mask

from logos_dataset.card import build_card
from logos_dataset.df_client import BudgetedClient, ExploreBudgetExceeded, StageChatClient
from logos_dataset.profiling import merged_value, profile
from logos_dataset.reading import read_dataset
from logos_dataset.settings import DatasetSettings
from logos_dataset.steps import explore
from tests.fakes import case_params
from tests.fakes_df import FakeWorkspace, fake_df, table_events


@pytest.fixture
def settings() -> DatasetSettings:
    return DatasetSettings(explore=True)  # explore is off by default


@pytest.fixture
def built(so_csv, settings):
    loaded = read_dataset(so_csv, "so.csv")
    variables = profile(loaded.frame, loaded, settings)
    card = build_card(loaded, variables, settings, {}, [])
    return loaded, DataCard.model_validate(json.loads(card.model_dump_json()))


class Stage:
    """A stage client that answers with the scripted replies, in order."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.seen = []
        self.cfg = SimpleNamespace(model="gpt-test")

    def complete(self, messages, tools, **options):
        self.seen.append((messages, tools, options))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


class Context:
    def __init__(self, settings, stage=None, **params):
        self.settings = settings
        self.params = {**case_params(), **params}
        self.stage = stage or Stage()
        self.budget = TokenBudget(1_000_000, name="stage")
        self.checkpoints = 0

    def llm(self, role):
        return self.stage

    def checkpoint(self):
        self.checkpoints += 1


# -- the adapter ---------------------------------------------------------------------------


def test_adapter_turns_a_tool_call_reply_into_chunks_the_agent_can_read():
    call = ToolCall("c1", "execute_python_script", {"code": "print(1)"})
    stage = Stage(Reply(content="thinking", tool_calls=(call,), usage=Usage(3, 2)))
    client = StageChatClient(stage, "gpt-test")
    chunks = list(
        client.get_completion_with_tools(
            [{"role": "user", "content": "hi"}], tools=[{"type": "function"}], stream=True
        )
    )
    assert client.model == "gpt-test"
    # a text turn must be allowed; DF sees sample rows, so its calls are never recorded
    assert stage.seen[0][2] == {"tool_choice": "auto", "record": False}
    first, last = (c.choices[0] for c in chunks)
    assert first.delta.content == "thinking" and last.finish_reason == "tool_calls"
    tc = first.delta.tool_calls[0]
    assert (tc.index, tc.id, tc.function.name) == (0, "c1", "execute_python_script")
    assert json.loads(tc.function.arguments) == {"code": "print(1)"}


def test_df_calls_are_not_recorded():
    stage = Stage(Reply(content="a"), Reply(content="b"))
    client = StageChatClient(stage, "m")
    list(client.get_completion_with_tools([], tools=[{"type": "function"}]))
    list(client.get_completion_with_tools([], tools=[]))
    assert [o["record"] for _, _, o in stage.seen] == [False, False]
    assert [o["tool_choice"] for _, _, o in stage.seen] == ["auto", None]


def test_adapter_text_reply_ends_with_stop():
    chunks = list(
        StageChatClient(Stage(Reply(content="done")), "m").get_completion_with_tools([], tools=[])
    )
    assert chunks[0].choices[0].delta.tool_calls is None
    assert chunks[-1].choices[0].finish_reason == "stop"


def test_adapter_lets_a_provider_failure_reach_the_agent():
    client = StageChatClient(Stage(ProviderUnavailable("down")), "m")
    with pytest.raises(ProviderUnavailable):
        client.get_completion_with_tools([], tools=[])


# -- the explore budget and a provider outage ---------------------------------------------


def test_explore_budget_ends_df_calls():
    stage = Stage(Reply(content="a", usage=Usage(60, 50)), Reply(content="b"))
    budgeted = BudgetedClient(stage, TokenBudget(100, name="explore"))
    budgeted.complete([], [])  # 110 tokens used: over the budget
    with pytest.raises(ExploreBudgetExceeded):
        budgeted.complete([], [])
    assert len(stage.seen) == 1  # the second call never reached the provider


def test_explore_budget_lets_calls_through_while_under_it():
    stage = Stage(Reply(usage=Usage(10, 10)), Reply(usage=Usage(10, 10)))
    budgeted = BudgetedClient(stage, TokenBudget(100, name="explore"))
    budgeted.complete([], [])
    budgeted.complete([], [])
    assert len(stage.seen) == 2


def test_explore_budget_is_a_child(built, settings, monkeypatch):
    loaded, card = built
    load, _ = fake_df(table_events([]))
    monkeypatch.setattr(explore, "load_df", load)
    seen = []
    real = TokenBudget.child

    def spy(self, name, cap, **kw):
        child = real(self, name, cap, **kw)
        seen.append((self, name, cap, child))
        return child

    monkeypatch.setattr(TokenBudget, "child", spy)
    ctx = Context(settings)
    ctx.budget = TokenBudget(50_000, name="stage")  # less than explore_max_tokens
    explore.explore(ctx, card, loaded.frame, loaded)
    parent, name, cap, child = seen[0]
    assert (parent, name, cap) == (ctx.budget, "explore", settings.explore_max_tokens)
    assert child.limit == 50_000  # the smaller of the cap and what the stage has left


def test_a_run_budget_stop_is_not_swallowed_by_explore(built, settings, monkeypatch):
    loaded, card = built

    class Stops:
        def run(self, tables, question):
            raise BudgetExhausted("used up")
            yield

    monkeypatch.setattr(explore, "load_df", lambda: (lambda **_: Stops(), FakeWorkspace))
    with pytest.raises(BudgetExhausted):
        explore.explore(Context(settings), card, loaded.frame, loaded)


def test_explore_budget_setting_defaults_to_200k():
    assert DatasetSettings().explore_max_tokens == 200_000
    with pytest.raises(ValueError):
        DatasetSettings(explore_max_tokens=0)


def test_explore_provider_unavailable_pauses_the_run(built, settings, monkeypatch):
    loaded, card = built

    class Agent:
        def __init__(self, client, **_):
            self.client = client

        def run(self, tables, question):
            try:
                self.client.get_completion_with_tools([], [])
            except Exception as exc:  # DF turns a failed call into an error event
                yield {"type": "error", "message": str(exc)}

    monkeypatch.setattr(explore, "load_df", lambda: (Agent, FakeWorkspace))
    stage = Stage(ProviderUnavailable("503"), Reply(content="never asked"))
    ctx = Context(settings, stage)
    with pytest.raises(ProviderUnavailable):
        explore.explore(ctx, card, loaded.frame, loaded)
    assert len(stage.seen) == 1  # the other questions are not asked


# -- what the analyst sees -----------------------------------------------------------------


def test_the_table_has_only_allowed_columns_and_only_exploration_rows(built, settings):
    loaded, card = built
    table = explore.exploration_table(loaded.frame, card, loaded, settings)
    assert list(table.columns) == [v.name for v in explore.allowed_variables(card)]
    for hidden in ("ResponseId", "Comment", "Email"):
        assert hidden not in table.columns
    assert len(table) == card.split.n_exploration
    rows = exploration_mask(card.n_rows, card.split)
    assert 0 < rows.sum() < card.n_rows  # there are confirmation rows to leak
    expected = [None if x == "NA" else x for x in loaded.frame["RemoteWork"][rows]]
    assert [None if x != x else x for x in table["RemoteWork"].tolist()] == expected
    assert "NA" not in set(table["JobSat"].dropna())  # a missing token is null
    assert table["JobSat"].isna().any()


def test_multi_response_columns_stay_delimited_text(built, settings):
    loaded, card = built
    table = explore.exploration_table(loaded.frame, card, loaded, settings)
    assert table["LanguageHaveWorkedWith"].str.contains(";").any()


def test_explore_writes_that_table_to_the_workspace(built, settings, monkeypatch):
    loaded, card = built
    load, agent = fake_df(table_events([{"g": "a", "n": 9}]))
    monkeypatch.setattr(explore, "load_df", load)
    report = explore.explore(Context(settings), card, loaded.frame, loaded)
    written = FakeWorkspace.tables[explore.TABLE_NAME]
    assert len(written) == card.split.n_exploration
    assert report["access"] == [
        {
            "actor": "data_formulator",
            "what": f"exploratory analysis of {len(explore.allowed_variables(card))} variables",
            "rows": "exploration",
            "detail": f"{card.split.n_exploration} rows",
        }
    ]
    assert len(agent.runs) == 3 and report["status"] == "ran" and report["n_errors"] == 0


def test_questions_are_fixed_text_built_from_the_objective_and_the_card(built):
    _, card = built
    with_objective = explore.fixed_questions(card, "Does remote work change satisfaction?")
    plain = explore.fixed_questions(card, None)
    assert "Does remote work change satisfaction?" in with_objective[0]
    assert plain[0] == "Which variables in this dataset vary together most strongly?"
    assert with_objective[1] == plain[1] and "RemoteWork" in plain[1]  # a nominal group
    assert "unusual distributions" in plain[2]


def test_explore_questions_setting_limits_the_runs(built, settings, monkeypatch):
    loaded, card = built
    load, agent = fake_df(table_events([]))
    monkeypatch.setattr(explore, "load_df", load)
    limited = settings.model_copy(update={"explore_questions": 1})
    explore.explore(Context(limited), card, loaded.frame, loaded)
    assert len(agent.runs) == 1


# -- what is kept --------------------------------------------------------------------------


def test_explore_is_off_by_default():
    assert DatasetSettings().explore is False


def test_collect_keeps_code_summary_table_shapes_and_errors_but_no_output_or_rows():
    events = table_events([{"g": str(i), "n": i} for i in range(80)])
    events[1]["stdout"] = "secret-output " * 100
    events.append({"type": "error", "message": "tool failed"})
    record = explore.collect(events)
    assert record["code_blocks"][0]["code"] == "print(1)"
    assert "stdout" not in record["code_blocks"][0]
    assert record["tables"] == [{"title": "Group sizes", "n_rows": 80, "n_columns": 2}]
    assert record["summary"] == "Groups differ." and record["errors"] == ["tool failed"]
    assert "secret-output" not in json.dumps(record)


def test_markdown_separates_model_text_from_executed_code_and_has_no_rows(
    built, settings, monkeypatch
):
    loaded, card = built
    events = table_events([{"g": "a", "n": 2}])
    events[1]["stdout"] = "output-text"
    load, _ = fake_df(events)
    monkeypatch.setattr(explore, "load_df", load)
    report = explore.explore(Context(settings), card, loaded.frame, loaded)
    text = explore.render_markdown(report)
    assert text.index("Analyst notes (model text)") < text.index("Executed code")
    assert "Table: Group sizes (1 rows x 2 columns)" in text and "print(1)" in text
    assert "| g | n |" not in text and "| a | 2 |" not in text
    assert "output-text" not in text and "output-text" not in json.dumps(report)


def test_propose_gets_only_the_summaries(built, settings, monkeypatch):
    loaded, card = built
    load, _ = fake_df(table_events([{"g": "row-value", "n": 9}]))
    monkeypatch.setattr(explore, "load_df", load)
    report = explore.explore(Context(settings), card, loaded.frame, loaded)
    text = explore.propose_text(report)
    assert "Groups differ." in text and "row-value" not in text and "Group sizes" not in text


def test_text_for_propose_is_capped():
    report = {
        "status": "ran",
        "questions": [{"question": "q", "summary": "s" * 20000, "tables": []}],
    }
    assert len(explore.propose_text(report)) < 8100
    assert explore.propose_text({"status": "skipped"}) == "none"


# -- paths where the analyst does not run --------------------------------------------------


def test_a_missing_data_formulator_is_a_gap_not_a_failure(built, settings, monkeypatch):
    loaded, card = built

    def missing():
        raise ImportError("No module named 'data_formulator'")

    monkeypatch.setattr(explore, "load_df", missing)
    report = explore.explore(Context(settings), card, loaded.frame, loaded)
    assert report["status"] == "skipped" and report["access"] == [] and report["questions"] == []
    assert report["gaps"][0].startswith("explore: skipped (data formulator is not available")
    assert "skipped" in explore.render_markdown(report)


@pytest.mark.parametrize("broken", ["table", "workspace", "write", "agent"])
def test_a_failing_set_up_is_a_gap_not_a_failure(built, settings, monkeypatch, broken):
    loaded, card = built

    class Workspace(FakeWorkspace):
        def __init__(self, *args, **kwargs):
            if broken == "workspace":
                raise OSError("disk full")
            super().__init__(*args, **kwargs)

        def write_parquet(self, frame, name):
            if broken == "write":
                raise OSError("disk full")

    class Agent:
        def __init__(self, **_):
            if broken == "agent":
                raise RuntimeError("disk full")

    def table(*_):
        raise KeyError("disk full")

    if broken == "table":
        monkeypatch.setattr(explore, "exploration_table", table)
    monkeypatch.setattr(explore, "load_df", lambda: (Agent, Workspace))
    report = explore.explore(Context(settings), card, loaded.frame, loaded)
    assert report["status"] == "skipped" and report["questions"] == [] and report["access"] == []
    assert "disk full" in report["gaps"][0] and report["gaps"][0].startswith("explore: skipped (")
    assert "Error" in report["gaps"][0]  # the class name is there


def test_explore_off_and_no_split_are_skipped(built, settings, monkeypatch):
    loaded, card = built
    monkeypatch.setattr(explore, "load_df", lambda: pytest.fail("must not load"))
    off = settings.model_copy(update={"explore": False})
    report = explore.explore(Context(off), card, loaded.frame, loaded)
    assert report["gaps"] == ["explore: skipped (explore is off)"]
    unsplit = card.model_copy(update={"split": None})
    report = explore.explore(Context(settings), unsplit, loaded.frame, loaded)
    assert report["gaps"] == ["explore: skipped (the data card has no split)"]


def test_an_analyst_that_crashes_is_recorded_and_the_step_goes_on(built, settings, monkeypatch):
    loaded, card = built

    class Crashing:
        def __init__(self, **_):
            pass

        def run(self, tables, question):
            yield {"type": "completion", "content": {"summary": "partial"}}
            raise RuntimeError("boom")

    monkeypatch.setattr(explore, "load_df", lambda: (Crashing, FakeWorkspace))
    report = explore.explore(Context(settings), card, loaded.frame, loaded)
    assert report["status"] == "ran" and report["n_errors"] == 3
    assert report["questions"][0]["summary"] == "partial"


def test_the_run_checks_for_pause_between_events_and_lets_it_stop_the_step(
    built, settings, monkeypatch
):
    loaded, card = built
    load, _ = fake_df(table_events([]))
    monkeypatch.setattr(explore, "load_df", load)
    ctx = Context(settings)
    explore.explore(ctx, card, loaded.frame, loaded)
    assert ctx.checkpoints == 3 * 4  # three questions, four events each

    class Paused(Exception):
        pass

    def stop():
        raise Paused

    ctx.checkpoint = stop
    with pytest.raises(Paused):
        explore.explore(ctx, card, loaded.frame, loaded)


def test_the_table_applies_the_card_decisions_like_propose(built, settings):
    loaded, card = built
    jobsat = card.variable("JobSat")
    jobsat.blank_means = "0"
    jobsat.missing_values = ["7"]
    table = explore.exploration_table(loaded.frame, card, loaded, settings)
    rows = exploration_mask(card.n_rows, card.split)
    column = loaded.frame["JobSat"]
    valid = valid_mask(column, "JobSat", loaded, settings)
    counted = settled_mask(column, jobsat, valid)[rows].reset_index(drop=True)
    assert table["JobSat"].notna().tolist() == counted.tolist()  # the rows propose counts
    text = column[rows].reset_index(drop=True)
    assert (text == "NA").any() and (text == "7").any()  # the fixture has both cases
    assert (table["JobSat"][text == "NA"] == 0).all()  # a blank is the value the card gives it
    assert table["JobSat"][text == "7"].isna().all()  # the researcher's missing code is null


# -- run control, the allowance, the leaks --------------------------------------------


class _CallsTheModel:
    """An analyst like DF's: it asks the model once, and turns any failure into an error event."""

    def __init__(self, client, **_):
        self.client = client

    def run(self, tables, question):
        try:
            self.client.get_completion_with_tools([], [])
        except Exception as exc:
            yield {"type": "error", "message": f"{type(exc).__name__}: {exc}"}
            return
        yield {"type": "completion", "content": {"summary": "ok"}}


@pytest.mark.parametrize("stop", [BudgetExhausted("run used up"), StageCapReached("stage cap")])
def test_a_budget_error_in_the_second_question_stops_the_step(built, settings, monkeypatch, stop):
    loaded, card = built
    monkeypatch.setattr(explore, "load_df", lambda: (_CallsTheModel, FakeWorkspace))
    stage = Stage(Reply(content="a", usage=Usage(1, 1)), stop, Reply(content="never"))
    with pytest.raises(type(stop)):
        explore.explore(Context(settings, stage), card, loaded.frame, loaded)
    assert len(stage.seen) == 2  # the third question is never asked


def test_a_plain_model_error_is_counted_and_named(built, settings, monkeypatch):
    loaded, card = built
    monkeypatch.setattr(explore, "load_df", lambda: (_CallsTheModel, FakeWorkspace))
    stage = Stage(
        Reply(content="a", usage=Usage(1, 1)), ValueError("bad reply"), Reply(content="c")
    )
    report = explore.explore(Context(settings, stage), card, loaded.frame, loaded)
    assert report["n_errors"] == 1
    assert report["questions"][1]["errors"] == ["ValueError: bad reply"]
    assert "ValueError: bad reply" in explore.render_markdown(report)
    assert [q["summary"] for q in report["questions"]] == ["ok", "", "ok"]


def test_the_allowance_running_out_stops_the_loop_and_leaves_a_gap(built, settings, monkeypatch):
    loaded, card = built
    monkeypatch.setattr(explore, "load_df", lambda: (_CallsTheModel, FakeWorkspace))
    settings = settings.model_copy(update={"explore_max_tokens": 100})
    stage = Stage(Reply(content="a", usage=Usage(60, 50)), Reply(content="never"))
    report = explore.explore(Context(settings, stage), card, loaded.frame, loaded)
    assert len(report["questions"]) == 1 and report["n_errors"] == 0
    assert report["gaps"] == ["explore: token allowance used up; 2 of 3 questions not explored"]
    assert len(stage.seen) == 1


def test_a_question_that_ends_within_the_allowance_leaves_no_gap(built, settings, monkeypatch):
    loaded, card = built
    monkeypatch.setattr(explore, "load_df", lambda: (_CallsTheModel, FakeWorkspace))
    settings = settings.model_copy(update={"explore_max_tokens": 100, "explore_questions": 1})
    stage = Stage(Reply(content="a", usage=Usage(60, 50)))
    report = explore.explore(Context(settings, stage), card, loaded.frame, loaded)
    assert report["gaps"] == []


def test_a_merged_rare_levels_entry_is_not_a_level_of_a_group(built):
    _, card = built
    for v in card.variables:
        if v.measure == "nominal" and v.kind == "single":
            v.values = [ValueLabel(value="a", count=30), ValueLabel(value=merged_value(3))]
    assert "Groups:" not in explore.fixed_questions(card, None)[1]


def test_load_df_makes_no_folder_when_the_home_is_set(monkeypatch, tmp_path):
    # Stand-ins for Data Formulator: importing it takes seconds and needs the optional extra.
    for name in ("data_formulator.analyst.agent", "data_formulator.datalake.workspace"):
        monkeypatch.setitem(sys.modules, name, SimpleNamespace(AnalystAgent=1, Workspace=2))
    made = []
    monkeypatch.setattr(explore.tempfile, "mkdtemp", lambda **kw: made.append(kw) or str(tmp_path))
    monkeypatch.setenv("DATA_FORMULATOR_HOME", str(tmp_path))
    monkeypatch.setenv("DF_CODE_SIGNING_SECRET", "x")
    explore.load_df()
    assert made == []

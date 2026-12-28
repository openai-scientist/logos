"""The columns of personal data in the tables a model's code, the later stages and the explorer
get, on an in-memory record: none of them, nor a column a step made from their values."""

import io
import json

import numpy as np
import pandas as pd
import pytest
from logos_dataset.steps import code_runner

from management.datasets.personal_columns import Personal
from management.workspace.data import formulator, results, service
from management.workspace.data.sandbox import EXPLORATION, FEATURES, features, without_personal
from management.workspace.data.store import WorkspaceRecord

NAMED = frozenset({"full_name", "patient_code"})
STEP = """def step(df):
    df['family'] = df['full_name'].str.split().str[1]
    df['older'] = df['age'] + 1
    return df
"""


def _record(personal: Personal, **more) -> WorkspaceRecord:
    rng, n = np.random.default_rng(3), range(300)
    frame = pd.DataFrame(
        {
            "full_name": [f"Zqann Zqlee{i}" for i in n],
            "patient_code": [f"ZQ-{i}" for i in n],
            "city": rng.choice(["hanoi", "hue"], 300),
            "age": rng.integers(20, 80, 300),
            "income": rng.normal(2000, 100, 300).round(1),
            "y": rng.choice(["yes", "no"], 300),
            **more,
        }
    )
    frame.loc[3, "income"] = 9_000_000.0
    record = WorkspaceRecord([], {}, opened_from="v1")
    record.personal, record.steps = personal, []
    service.run_checks(
        record, frame.to_csv(index=False).encode(), "t.csv", "v1", outcome="y", positive="yes",
        allow_unsealed=True,
    )  # fmt: skip
    service.seal(record, "random", 0.2, [])
    return record


def _here(frame, code, parts):
    space: dict = {"pd": pd}
    exec(code, space)  # noqa: S102 - the step this test wrote
    step = space["step"]
    return [step(frame.copy()), *(step(frame.loc[part].copy()) for part in parts)]


def test_no_table_holds_a_personal_column_nor_one_made_from_it():
    record = _record(Personal(hidden=NAMED))
    with code_runner(_here):
        made = service.propose_code(record, "agent:t", code=STEP, reason="split the name")
        service.approve(record, made["id"], "researcher", None)
        assert service.concealed(record) == NAMED | {"family"}

        box = features(record)
        frames = {k: pd.read_parquet(io.BytesIO(v)) for k, v in box["files"].items()}
        work = service.cleaning(record)
        frames[EXPLORATION] = without_personal(record, work.exploration(work.frame), [])
        view = formulator.table(record, allow_unsealed=False, without=record.personal)
        frames["explorer"] = pd.read_parquet(io.BytesIO(view.parquet))
        rows = service.exploration_rows(record, ["age", "older"], 1)
        frames["downstream"] = pd.read_parquet(io.BytesIO(rows["table"]))
        with pytest.raises(service.CleaningError, match="personal data"):
            service.exploration_rows(record, ["family"], 1)
        with pytest.raises(service.CleaningError, match="personal data"):
            service.mine(record, "rules", ["full_name", "city"])
    assert "older" in frames["clean.parquet"] and "age" in frames[FEATURES]  # the rest is there
    assert not (NAMED | {"family"}) & {c for f in frames.values() for c in f.columns}
    words = " ".join([*box["columns"], *rows["words"], *(f.to_csv() for f in frames.values())])
    assert "zq" not in words.lower()


def _code(line: str) -> str:
    return f"def step(df):\n    {line}\n    return df\n"


@pytest.mark.parametrize("line", [
    "df['first'] = sorted(df['full_name'])[0]",
    "df['clinic'] = df['clinic'].str.lower()",
    "df['born_in'] = 2026 - df['born']",
    "df['ward'] = df['clinic'] + ' ward'",
    "df = df[df['full_name'] == 'Zqann Zqlee3'].assign(kept='Zqann Zqlee3')",
])  # fmt: skip
def test_what_changes_little_with_the_names_still_holds_them(line):
    """One value in the whole column, the first of them all, no row left in common."""
    named = NAMED | {"clinic", "born"}
    record = _record(Personal(hidden=named), clinic="Zqclinic", born=1950)
    with code_runner(_here):
        made = service.propose_code(record, "agent:t", code=_code(line), reason="a test entry")
        found = service.concealed(record, [made])
    assert found == named | (set(made["columns"]) - {"clinic"})


@pytest.mark.parametrize(("cell", "line"), [
    ("1950-03-15", "import pandas as pd; df['first'] = pd.to_datetime(df['clinic']).min()"),
    ("\u674e\u4f1f", "df['first'] = df['clinic']"),
])  # fmt: skip
def test_a_value_that_cannot_be_exchanged_hides_what_the_steps_made(cell, line):
    """A step that refuses the exchanged value, a text with nothing to exchange."""
    named = NAMED | {"clinic"}
    record = _record(Personal(hidden=named), clinic=cell)
    with code_runner(_here):
        made = service.propose_code(record, "agent:t", code=_code(line), reason="a test entry")
        assert "first" in service.concealed(record, [made])


def test_an_assistant_writes_no_step_from_cells_it_may_not_see():
    record = _record(Personal(hidden=NAMED | {"grade"}), grade="Zqlow")

    def asked(kind, columns, propose):
        return service.by_an_assistant(record, kind, columns, propose)

    def structure():
        return service.propose_text_structure(
            record, "agent:t", column="grade", kind="ordinal", evidence="its name",
            spec={"order": ["low", "high"]}, reason="a test entry",
        )  # fmt: skip

    def step(kind, column, **params):
        return lambda: service.propose(
            record, "agent:t", kind=kind, columns=[column], params=params, reason="a test entry"
        )

    def code(line):
        return lambda: service.propose_code(record, "agent:t", code=_code(line), reason="a test")

    with code_runner(_here):
        for kind, columns, propose in (
            ("structure", ["grade"], structure),
            ("map_values", ["grade"], step("map_values", "grade", mapping={"Zqlow": "low"})),
            ("code", [], code("df = df.join(pd.get_dummies(df['full_name'].str[:5]))")),
        ):
            with pytest.raises(service.CleaningError, match="researcher's to add") as refused:
                asked(kind, columns, propose)
            assert "zq" not in str(refused.value).lower()
        # what needs no cell of it goes on, and so does all of the rest
        record.steps = []
        blank = step("to_missing", "grade", values=["Zqlow"], reason="not_applicable")
        assert asked("to_missing", ["grade"], blank)["effect"]["cells_to_missing"]
        assert asked("code", [], code("df = df.drop(columns=['patient_code'])"))["columns"]
        city = step("map_values", "city", mapping={"hue": "Hue"})
        assert asked("map_values", ["city"], city)["effect"]["cells_changed"]


def test_what_nobody_has_spoken_of_is_left_out_and_said_and_how_far_it_lies_is_shown():
    every = frozenset({*NAMED, "city", "age", "income", "y"})
    unread = _record(Personal(unread=every))
    view = service.columns_view(unread, 12, 5)
    told = json.dumps(view, default=str)
    assert "hanoi" not in told and "Zq" not in told and "9000000" not in told
    far = {c["name"]: service.furthest(c) for c in view["columns"]}
    assert far["income"] > 1000 and far["y"] is None and far["full_name"] is None
    assert not pd.read_parquet(io.BytesIO(features(unread)["files"][FEATURES])).shape[1]

    part = _record(Personal(unread=frozenset({"city"}), hidden=NAMED))
    asked = formulator.table(part, allow_unsealed=False, without=part.personal)
    assert asked.unread == ["city"] and not (NAMED | {"city"}) & set(asked.columns)
    assert "city" in formulator.left_out(asked.unread)
    empty = formulator.Table(b"", 3, [], "all", False)
    assert formulator.said_of([empty]) == (formulator.NOTHING_TO_READ, True)

    read = service.columns_view(_record(Personal(hidden=NAMED)), 12, 5)
    told = json.dumps(read, default=str)
    assert "hanoi" in told and "zq" not in told.lower()
    columns = {c["name"]: c for c in read["columns"]}
    assert {n for n, c in columns.items() if c.get("personal")} == NAMED
    ends = columns["income"]["middle_halves_from_median"]
    assert far["income"] == service.furthest(columns["income"]) == ends["max"]


@pytest.mark.parametrize("personal", [
    Personal(hidden=NAMED), Personal(unread=frozenset({*NAMED, "city", "age", "income", "y"})),
])  # fmt: skip
def test_what_the_study_found_tells_no_value_of_a_withheld_column(personal):
    """``data_overview`` and the report's look-ups read this."""
    record = _record(personal)
    # a step whose parameters name a value of a personal column
    step = service.propose(
        record, "agent:t", kind="to_missing", columns=["full_name"], findings=[], evidence=[],
        params={"values": ["Zqann Zqlee3"], "reason": "not_applicable"}, reason="a test entry",
    )  # fmt: skip
    service.approve(record, step["id"], "researcher", None)
    kept = results.of_rows([], None)
    held = results.take(record, withhold=True, **kept)
    overview = results.finish(held)["overview"]
    told = json.dumps(overview, default=str)
    assert "zq" not in told.lower() and "comparisons" in overview
    assert ("hanoi" in told) == (not personal.unread)
    if personal.unread:
        assert held.tables is None and not overview["analyses"]
    # what a later Workspace is handed of it
    assert "zq" not in json.dumps(service.research_contract(record), default=str).lower()
    # the person reads every column
    whole = results.finish(results.take(record, **kept))
    assert "zqann zqlee3" in json.dumps(whole["overview"], default=str).lower()
    assert {c["column"] for a in whole["overview"]["analyses"] if a["key"] == "contents"
            for c in a["rows"]} >= NAMED  # fmt: skip


def test_a_hidden_outcome_limits_the_output_and_refuses_nothing():
    record = _record(Personal(hidden=NAMED | {"y"}))
    rows = service.exploration_rows(record, ["age", "city"], 1)
    assert rows["limited"] and "yes" not in rows["words"] and "hanoi" in rows["words"]


def test_a_column_a_person_cleared_is_shown_though_a_step_made_it_from_a_name():
    record = _record(Personal(hidden=NAMED, cleared=frozenset({"family"})))
    with code_runner(_here):
        made = service.propose_code(record, "agent:t", code=STEP, reason="split the name")
        service.approve(record, made["id"], "researcher", None)
        assert service.concealed(record) == NAMED

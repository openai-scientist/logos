"""The rules between columns that the table suggests are searched beside the question, not inside
the tool that maps it: while the stage computes in the background the screening derives them, and
what it writes is what the tool wrote before."""

from __future__ import annotations

import pytest
from logos_engine.harness import bound_workspace
from logos_engine.harness.derive import Derivations, bound_derivations

from logos_dataset import mapping, tables
from tests.fixtures import pair
from tests.support import call, meanings, prepared

SKIP_ID = "cross:not_asked:Employment+RemoteWork"
QUESTION = "How does the work setting relate to job satisfaction?"
REQUIREMENTS = [
    {"label": "exposure", "kind": "exposure", "columns": ["RemoteWork"], "coverage": "exact"},
    {"label": "outcome", "kind": "outcome", "columns": ["JobSat"], "coverage": "exact"},
]


def _planted() -> bytes:
    """The unemployed (every fifth row) skip RemoteWork; two of them answered it anyway."""
    frame = pair.primary_frame()
    unemployed = frame.index[frame["Employment"] == "Not employed"][:2]
    frame.loc[unemployed, "RemoteWork"] = "Remote"
    return frame.to_csv(index=False).encode("utf-8")


def _searches(monkeypatch) -> list:
    asked: list = []
    real = tables.answered

    def spy(run, held, source, calls, recipe=None):
        asked.extend(c for c in calls if c.op == "cross_rules")
        return real(run, held, source, calls, recipe)

    monkeypatch.setattr(tables, "answered", spy)
    return asked


def _mapped(ctx, ws, background: bool) -> None:
    """The map of the question, called as the loop calls the tool: beside derived objects that
    compute in the background, or not."""
    meanings(ws)
    derivations = Derivations(ctx, ws, [mapping.SCREENING], "1", background=background, known={})
    with bound_derivations(derivations):
        call(ctx, ws, "map_question", question=QUESTION, requirements=REQUIREMENTS)


@pytest.fixture
def stage(tmp_path):
    return prepared(tmp_path, primary=_planted(), fresh=True)


def test_the_tool_that_maps_the_question_searches_no_rule_while_the_stage_computes_beside_it(
    stage, monkeypatch
):
    ctx, ws = stage
    asked = _searches(monkeypatch)
    _mapped(ctx, ws, background=True)
    assert asked == [] and ws.get("cross_rules") is None
    assert ws.get("question_map")  # control: the tool did its work


def test_without_a_background_the_tool_searches_as_it_did(stage, monkeypatch):
    ctx, ws = stage
    asked = _searches(monkeypatch)
    _mapped(ctx, ws, background=False)
    assert len(asked) == 1
    assert SKIP_ID in {r["id"] for r in ws.get("cross_rules")["rules"]}


def test_the_screening_derives_the_rules_and_the_checks_the_tool_wrote_before(
    tmp_path, monkeypatch
):
    (tmp_path / "before").mkdir()
    (tmp_path / "after").mkdir()
    before_ctx, before = prepared(tmp_path / "before", primary=_planted(), fresh=True)
    _mapped(before_ctx, before, background=False)

    ctx, ws = prepared(tmp_path / "after", primary=_planted(), fresh=True)
    _mapped(ctx, ws, background=True)
    asked = _searches(monkeypatch)
    with bound_workspace(ws):
        mapping.SCREENING.compute(ctx, ws)
        mapping.SCREENING.compute(ctx, ws)  # a second time searches nothing: the inputs stand

    assert len(asked) == 1
    assert ws.get("cross_rules") == before.get("cross_rules")
    assert ws.get("data_checks") == before.get("data_checks")
    assert SKIP_ID in ws.get("data_checks")["runs"]  # control: a rule was found and run
    assert [a for a in ws.get("anomalies") if a["id"].startswith("check:cross:")]

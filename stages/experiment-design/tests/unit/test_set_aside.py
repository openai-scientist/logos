"""The claim the student stated is never set aside, by the agent or by code."""

import pytest

from logos_experiment_design.tools import diagnosis
from logos_experiment_design.workspace import aside_of, hypotheses_of, put
from tests.support import world
from tests.support.world import call


@pytest.fixture
def diagnosed(tmp_path):
    """A plan written up to the diagnosis; no hypothesis was diagnosed yet."""
    ctx, ws = world.world(tmp_path)
    world.fill(ctx, ws, until="design_diagnosis")
    return ctx, ws


def failing(monkeypatch, *ids: str) -> None:
    """The programs of ``ids`` do not compute on the twin; the others compute as they do."""
    real = diagnosis.compile_program

    def compile_program(program, card, frame, seed):
        if program.hypothesis_ids[0] in ids:
            return "too_few_rows"
        return real(program, card, frame, seed)

    monkeypatch.setattr(diagnosis, "compile_program", compile_program)


def repair(ctx, ws, hid):
    """A different program of ``hid`` (another family of its menu), as the agent would choose."""
    result = call(ctx, ws, "change_family", hypothesis_id=hid, family="kruskal")
    assert "error" not in result, result


def _student_h3(ws):
    put(
        ws,
        "hypotheses",
        [{**h, "origin": "student"} if h["id"] == "H3" else h for h in ws.get("hypotheses")],
    )


def test_neither_the_agent_nor_code_sets_aside_the_claim_the_student_stated(diagnosed, monkeypatch):
    ctx, ws = diagnosed
    _student_h3(ws)
    failing(monkeypatch, "H3")
    call(ctx, ws, "run_diagnosis")
    repair(ctx, ws, "H3")
    call(ctx, ws, "run_diagnosis")
    assert len(ws.get("compile_status")["H3"]["failed_shas"]) == 2  # a plain H3 is set aside now
    refused = call(ctx, ws, "set_aside", hypothesis_id="H3", reason="too few rows")
    assert "claim the student stated" in refused["error"]
    assert [h["id"] for h in hypotheses_of(ws)] == ["H1", "H2", "H3"]
    assert aside_of(ws) == {}

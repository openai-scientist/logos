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


def _mark_h3(ws, marks):
    put(
        ws,
        "hypotheses",
        [{**h, **marks} if h["id"] == "H3" else h for h in ws.get("hypotheses")],
    )


@pytest.mark.parametrize(
    ("marks", "kept"),
    [
        ({"origin": "student"}, True),
        ({"origin": "model", "approved_by": "researcher"}, True),
        ({"origin": "model"}, False),  # control: a claim nobody chose to test is set aside
    ],
)
def test_neither_the_agent_nor_code_sets_aside_a_claim_the_researcher_chose(
    diagnosed, monkeypatch, marks, kept
):
    ctx, ws = diagnosed
    _mark_h3(ws, marks)
    failing(monkeypatch, "H3")
    call(ctx, ws, "run_diagnosis")
    repair(ctx, ws, "H3")
    call(ctx, ws, "run_diagnosis")
    assert len(ws.get("compile_status")["H3"]["failed_shas"]) == 2
    refused = call(ctx, ws, "set_aside", hypothesis_id="H3", reason="too few rows")
    assert ("error" in refused) is kept
    if not kept:
        assert "H3" in aside_of(ws)
        return
    assert [h["id"] for h in hypotheses_of(ws)] == ["H1", "H2", "H3"]
    assert aside_of(ws) == {}

"""S3 at the publish boundary of a stage that reads the research table: only the cell or bin the
rule refuses is left out and marked, the rest of the package goes up, and bytes the rule cannot
read go up marked unchecked."""

import json

import pytest
from logos_contract import Phase
from pydantic import BaseModel

from logos_engine import EngineSpec, Step, StepResult
from logos_engine.testing import EngineHarness

PAPER = "paper.md"
FLOOR = 5


class Floor(BaseModel):
    min_cell: int = FLOOR


def _spec(name: str, content: str | bytes) -> EngineSpec:
    def draft(ctx):
        ctx.write(PAPER, "no table here")
        ctx.write(name, content)
        return StepResult()

    return EngineSpec(
        engine_key="demo",
        version="1",
        steps=[Step("draft", "Draft", Phase.drafting, draft)],
        primary_artifact=PAPER,
        output_schemas={PAPER: "demo.paper/v1", name: "demo.table/v1"},
        settings_model=Floor,
    )


SMALL = json.dumps({"level_counts": {"a": 3, "b": 120}})
CLEAN = json.dumps({"level_counts": {"a": 30, "b": 120}})
ROWS = [
    # name, content, what went up, bins marked as not published, unchecked
    ("t.json", SMALL, {"level_counts": {"a": None, "b": 120}}, 1, False),
    ("t.json", CLEAN, {"level_counts": {"a": 30, "b": 120}}, 0, False),  # positive control
    ("t.csv", "level,count\na,3\nb,120\n", "level,count\nb,120\n", 1, False),
    ("t.png", b"\x89PNG", b"\x89PNG", 0, True),
]


@pytest.mark.parametrize(("name", "content", "shown", "withheld", "unchecked"), ROWS)
async def test_only_the_part_the_rule_refuses_is_left_out_and_the_rest_goes_up(
    tmp_path, name, content, shown, withheld, unchecked
):
    async with EngineHarness(_spec(name, content), tmp_path / "runs") as h:
        run_id = await h.create("auto")
        await h.wait_phase(run_id, "published")
        sent = {meta.filename: (meta, body) for meta, body in h.platform.artifacts.values()}
    assert set(sent) == {PAPER, name}  # nothing blocks the package
    meta, body = sent[name]
    assert (
        json.loads(body)
        if name.endswith(".json")
        else body.decode()
        if name.endswith(".csv")
        else body
    ) == shown
    note = meta.metadata.get("disclosure", {})
    assert note.get("n_withheld", 0) == withheld
    assert (note.get("unchecked") is not None) is unchecked
    assert "disclosure" not in sent[PAPER][0].metadata or not withheld

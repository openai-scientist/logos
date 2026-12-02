"""A section's paragraphs planned by code from its skeleton: where that plan breaks no rule of the
plan, the model says only what each paragraph is for; any other section is planned by the model as
before."""

import json

import pytest
from logos_contract import PLATFORM_EXPERIMENT_RESULT
from logos_engine.testing import EngineHarness

from logos_writing.engine import build_spec

from .support.author import AuthorFactory, Script
from .support.data import FakeSources, case_dict, erp_bytes
from .test_engine import _published


async def _run(tmp_path, script: Script, **settings) -> tuple[dict, dict, Script]:
    spec = build_spec(tmp_path / "runs", fetch_factory=lambda ctx: FakeSources())
    h = EngineHarness(
        spec,
        tmp_path / "runs",
        client_factory=AuthorFactory(script),
        settings={"stop_after": "contracts", **settings},
    )
    await h.start()
    try:
        ref = h.platform.add_input(PLATFORM_EXPERIMENT_RESULT, erp_bytes(), "erp-1")
        run_id = await h.create(
            "auto", inputs={"artifacts": [ref], "params": {"case": case_dict()}}
        )
        files = await _published(h, run_id)
    finally:
        await h.stop()
    trees = [json.loads(p.read_text()) for p in (tmp_path / "runs").rglob("ManuscriptTree.json")]
    return files, trees[-1], script


def _planned_by(script: Script) -> dict[str, str]:
    """Which kind of task planned each section."""
    return {
        t["section"]["section_id"]: t["kind"]
        for t in script.tasks
        if t["kind"] in ("contracts", "plan_words")
    }


@pytest.mark.slow
async def test_with_the_setting_off_every_section_is_planned_by_the_model(tmp_path):
    _, _, script = await _run(tmp_path, Script())
    assert set(_planned_by(script).values()) == {"contracts"}


def _paragraphs(tree: dict, section_id: str) -> list[dict]:
    return [
        p
        for section in tree["sections"]
        if section["template"] == section_id
        for p in section["paragraphs"]
    ]


@pytest.mark.slow
async def test_code_plans_the_sections_it_can_and_the_model_says_what_each_paragraph_is_for(
    tmp_path,
):
    files, tree, script = await _run(tmp_path, Script(), plan_from_record=True)
    by = _planned_by(script)
    # The record's limits are code's to place, and the Conclusion follows from the verdicts and
    # the story; a Discussion that leaves what prior studies report to the authors is the model's.
    assert by["limitations"] == "plan_words" and by["discussion"] == "contracts"
    assert by["conclusion"] == "plan_words"
    words = {t["section"]["section_id"]: t for t in script.tasks if t["kind"] == "plan_words"}
    asked = words["limitations"]
    # The planner is given the plan and the statements it carries, not the record again.
    assert {"paragraphs", "statements", "story", "section"} <= set(asked)
    assert not {"ledger", "sources", "study", "source_sentences"} & set(asked)
    planned = _paragraphs(tree, "limitations")
    assert [p["paragraph_id"] for p in planned] == [p["paragraph_id"] for p in asked["paragraphs"]]
    assert all(p["job"].startswith("Does what the part limit") for p in planned)
    # One call for each section code planned, answered once: nothing of a plan was sent back.
    assert len([t for t in script.tasks if t["kind"] == "plan_words"]) == len(words) == 2
    # The Conclusion: the tested hypotheses by verdict, each verdict once, then the main point.
    (ending,) = _paragraphs(tree, "conclusion")
    assert [x["function"] for x in ending["sentences"]][-1] == "summary"
    assert [x["keys"] for x in ending["sentences"]][:2] == [
        ["H1.verdict"],
        ["H2.verdict", "H4.verdict"],
    ]
    assert "tab:" not in json.dumps(ending["sentences"])
    card = json.loads(files["Scorecard_P4.json"][1])
    failing = [r for r in card["rows"] if r["kind"] == "H" and not r["passed"]]
    assert not [r for r in failing if "limitations" in json.dumps(r)]
    assert not [r for r in failing if "conclusion" in json.dumps(r)]


@pytest.mark.slow
async def test_what_the_planner_says_of_a_code_built_plan_names_every_paragraph(tmp_path):
    _, tree, script = await _run(tmp_path, Script(words_short=True), plan_from_record=True)
    words = [
        t
        for t in script.tasks
        if t["kind"] == "plan_words" and t["section"]["section_id"] == "limitations"
    ]
    # Sent back once for the paragraph it left out, then whole.
    assert len(words) == 2
    planned = _paragraphs(tree, "limitations")
    assert planned and all(p["job"] and p["adds"] for p in planned)


@pytest.mark.slow
async def test_a_code_built_plan_that_breaks_a_rule_is_not_used(tmp_path, monkeypatch):
    from logos_writing import scaffold

    def idle(self):
        # One paragraph that carries nothing: it does nothing for the argument.
        return [
            {
                "paragraph_id": f"{self.section.section_id}-1",
                "moves": self.section.moves[:1],
                "sentences": [{"role": "topic"}, {"role": "qualification"}],
                "obligations": [],
                "needs": [],
            }
        ]

    monkeypatch.setattr(scaffold.Scaffold, "paragraphs", idle)
    _, _, script = await _run(tmp_path, Script(), plan_from_record=True)
    assert set(_planned_by(script).values()) == {"contracts"}


@pytest.mark.slow
async def test_the_paper_is_written_from_a_plan_code_built(tmp_path):
    files, _, script = await _run(tmp_path, Script(), plan_from_record=True, stop_after="draft")
    assert _planned_by(script)["limitations"] == "plan_words"
    draft = files["Draft_1.md"][1].decode()
    assert "## Limitations" in draft
    limits = draft.split("## Limitations\n", 1)[1].split("\n## ", 1)[0]
    assert len([p for p in limits.split("\n\n") if p.strip()]) >= 2

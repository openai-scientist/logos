"""How far a study widened the person's ideas, counted from a kept run (``ideas``)."""

import json

from logos_eval import ideas


def _made(seq, kind, **data):
    return {"workspace_id": "q", "seq": seq, "kind": "object.committed",
            "object_kind": f"question.{kind}", "payload": {"data": data}}  # fmt: skip


def _question(seq, id, column, **more):
    targets = {"x": [column], "y": ["mark"], "covariates": ["entry"]}
    return _made(seq, "question", id=id, text=f"{column}?", targets=targets, **more)


def _card(seq, tool, **brief):
    return {"workspace_id": "q", "seq": seq, "kind": "approval.requested",
            "payload": {"tool": tool, "preview": {"brief": brief}}}  # fmt: skip


def _run(folder, records, answers=()):
    folder.mkdir()
    space = [{"id": "q", "kind": "question"}]
    (folder / "run.json").write_text(json.dumps({"desk": "none", "workspaces": space}))
    for name, lines in (("records", records), ("answers", answers)):
        (folder / f"{name}.jsonl").write_text("\n".join(map(json.dumps, lines)))
    return folder


def test_a_direction_the_person_named_and_lost_is_told_from_one_the_assistant_brought(tmp_path):
    draft = {
        "id": "d",
        "statement": "Rest matters",
        "based_on": ["run-1"],
        "columns": {"x": ["sleep"], "y": ["mark"]},
    }
    run = _run(tmp_path / "run", [
        _question(1, "a", "group"), _question(2, "b", "attendance"),
        _made(3, "hypothesiscandidate", **draft),
        _card(4, ideas.CHOOSE, question="group?", weighed=[{"question": "attendance?"}],
              ideas_so_far={"count": 1, "first": ["Rest matters"]}, closest_studies="None found."),
        _question(5, "late", "work"),  # opened when the person could no longer choose it there
        _card(6, ideas.HAND, left_out=["attendance"]),
    ], [
        {"question": {"workspace": "data", "about": "question", "shown": {}},
         "answer": {"do": "answer"}},
        {"question": {"workspace": "data", "about": "question", "shown": {"options": [1]}},
         "answer": {"do": "answer"}},
    ])  # fmt: skip
    counted = ideas.of_run(
        run, {"named": ["group", "attendance", "work"], "planted": ["group", "sleep"]}
    )
    assert counted["named_on_the_card"] == "2 of 3" and counted["named_lost"] == ["work"]
    assert counted["own_directions"] == ["sleep"] and counted["own_on_the_card"] == 0
    assert (counted["drafts"], counted["drafts_on_the_card"]) == (1, 1)
    assert counted["drafts_from_a_run_or_a_paper"] == 1 and not counted["planted_reached"]
    assert ideas.of_run(run, {"planted": ["group", "entry"]})["planted_reached"]
    assert counted["directions_opened"] == 3 and counted["studies_on_the_card"] == 0
    assert counted["asked_openly"] == 1 and counted["left_out_said"] == ["attendance"]


def test_without_what_the_person_knows_whose_idea_it_is_stays_unsaid(tmp_path):
    run = _run(tmp_path / "run", [_question(1, "a", "group")])
    counted = ideas.of_run(run)
    assert counted["directions_opened"] == 1 and "own_directions" not in counted
    assert "not said" in ideas.text_of(
        [("r", counted), ("s", ideas.of_run(run, {"named": ["group"]}))]
    )

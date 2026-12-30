"""The studies of a project are joined by what each Run was started from, never by the newest."""

from __future__ import annotations

from types import SimpleNamespace

from management.workspace import research, studies

ORDER = {"data": 1, "question": 2, "design": 3, "execution": 4}
LETTER = {"data": "a", "question": "q", "design": "d", "execution": "e"}


def _run(kind: str, number: int, *made_from, status: str = "completed", day: int | None = None):
    """``made_from``: (object kind, object id, source Run id) of each input it was started with."""
    return {
        "id": f"{LETTER[kind]}{number}", "number": number, "title": f"{kind} {number}",
        "status": status, "started_at": f"2026-01-{day or ORDER[kind]:02d}T00:00:00",
        "started_by": "u", "finished_at": None,
        "workspace": {"id": f"w-{kind}", "kind": kind, "name": kind, "primary": True},
        "inputs": [
            {"object_kind": k, "object_id": o, "version": 1,
             "source_run": None if s is None else {"id": s, "number": 1}}
            for k, o, s in made_from
        ],
    }  # fmt: skip


def _record(object_kind: str, object_id: str, run_id: str, data: dict):
    return SimpleNamespace(object_kind=object_kind, object_id=object_id, run_id=run_id, version=1,
                           payload={"data": data})  # fmt: skip


def _handed(run_id: str, text: str):
    return _record("question.handed", f"h-{run_id}", run_id, {"document": {"question": {
        "text": text}}})  # fmt: skip


def _design(run_id: str, question_run: str | None, name: str = "d"):
    given = None if question_run is None else f"h-{question_run}"
    return _record("design.protocol", f"{name}-{run_id}", run_id, {"question": {
        "object_id": given}})  # fmt: skip


def _family(object_id: str, run_id: str, question_run: str):
    question = {"question": {"object_id": f"h-{question_run}"}}
    return _record("design.handed", object_id, run_id, {"members": [{"protocol": question}]})


def _join(runs, records=()):
    newest_first = sorted(runs, key=lambda r: r["started_at"], reverse=True)
    found = studies.join(newest_first, list(records))
    return {s["id"]: s for s in found["studies"]}, found


def _numbers(study):
    return [
        (line["design"]["number"], line["execution"] and line["execution"]["number"])
        for line in study["lines"]
    ]


def test_newer_runs_of_another_question_do_not_mix_into_a_study():
    by_id, found = _join(
        [
            _run("data", 1),
            _run("data", 2, day=9),
            _run("data", 3, day=10, status="running"),
            _run("question", 1, ("data.handoff", "p1", "a1")),
            _run("question", 2, ("data.handoff", "p2", "a2"), day=11, status="running"),
            _run("design", 1, ("question.handed", "h-q1", "q1")),
            _run("execution", 1, ("design.handed", "f1", "d1")),
        ],
        [_handed("q1", "Does sleep help?")],
    )
    first, second = by_id["q1"], by_id["q2"]
    assert (first["data"]["number"], first["question"]) == (1, "Does sleep help?")
    assert _numbers(first) == [(1, 1)]
    assert (second["data"]["number"], second["question"], second["lines"]) == (2, None, [])
    assert [r["number"] for r in found["unused_data"]] == [3]
    assert [s["id"] for s in found["studies"]] == ["q2", "q1"]


def test_a_design_run_started_with_two_questions_belongs_to_the_one_it_designs():
    both = [("question.handed", "h-q1", "q1"), ("question.handed", "h-q2", "q2")]
    runs = [
        _run("question", 1),
        _run("question", 2),
        _run("design", 1, *both),
        _run("design", 2, *both, day=5),
        _run("execution", 1, ("design.handed", "f1", "d1"), day=6),
    ]
    records = [
        _handed("q1", "One?"), _handed("q2", "Two?"),
        _design("d1", "q1"), _design("d2", "q2"), _family("f1", "d1", "q1"),
    ]  # fmt: skip
    by_id, _ = _join(runs, records)
    assert _numbers(by_id["q1"]) == [(1, 1)]
    assert _numbers(by_id["q2"]) == [(2, None)]
    # one Run that designs both hands each on by itself
    records[3] = _design("d1", "q2", "other")
    by_id, _ = _join(runs[:3] + runs[4:], records)
    assert _numbers(by_id["q1"]) == [(1, 1)]
    assert _numbers(by_id["q2"]) == [(1, None)]


def test_the_line_that_went_furthest_stands_first_and_an_abandoned_design_is_left_out():
    given = ("question.handed", "h-q1", "q1")
    by_id, _ = _join(
        [
            _run("question", 1),
            _run("design", 1, given),
            _run("design", 2, given, status="stopped", day=7),
            _run("design", 3, given, status="running", day=8),
            _run("design", 4, given, day=5),
            _run("execution", 1, ("design.handed", "f1", "d1"), day=9, status="stopped"),
            _run("execution", 2, ("design.handed", "f4", "d4"), day=6),
        ]
    )
    study = by_id["q1"]
    assert _numbers(study) == [(4, 2), (3, None), (1, 1)]
    first = studies.runs_in(study, None)
    assert (first["design"]["number"], first["execution"]["number"]) == (4, 2)
    assert studies.runs_in(study, "e1")["design"]["number"] == 1
    assert studies.runs_in(study, "nope") is None


def test_a_design_from_a_file_is_a_study_of_its_own():
    by_id, _ = _join([_run("design", 1)], [_design("d1", None)])
    assert by_id["d1"]["hypothesis"] is None and _numbers(by_id["d1"]) == [(1, None)]


def test_the_links_of_a_study_are_the_ones_its_runs_were_started_from():
    line = {"data": _run("data", 1), "question": _run("question", 1), "design": None,
            "execution": None}  # fmt: skip
    spaces = [SimpleNamespace(id=f"w-{k}", kind=k) for k in ("data", "question")]

    def link(lid, run_id, version, status="accepted"):
        return {"id": lid, "status": status, "items": [{"object_id": "p", "version": version}],
                "source": {"workspace_id": "w-data", "kind": "data", "run_id": run_id},
                "target": {"workspace_id": "w-question", "kind": "question"}}  # fmt: skip

    items = [link("mine", "a1", 1), link("newer", "a1", 2), link("other", "a2", 1),
             link("refused", "a1", 1, "rejected")]  # fmt: skip
    chosen, joined, others = research.line_in(spaces, items, line, {"q1": {("p", 1)}})
    assert [x["id"] for x in joined[("data", "question")]] == ["mine"]
    assert [x["link"] for x in others] == ["newer", "other", "refused"]
    assert chosen["question"].id == "w-question" and chosen["execution"] is None

"""The Research Package joins the four Workspaces' results: it picks one line of Workspaces,
builds each handover from both sides, opens with stages missing and names them, says loudly what
does not carry, and one broken stage leaves the rest."""

from __future__ import annotations

import zipfile
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest

from management.workspace import research


def _ws(kind: str, day: int = 1, name: str | None = None):
    return SimpleNamespace(id=f"w-{name or kind}-{day}", kind=kind, name=name or kind,
                           created_at=datetime(2026, 1, day, tzinfo=UTC), last_seq=day)  # fmt: skip


def _link(a, b, status="accepted", lid="l"):
    return {"id": lid, "status": status, "items": [],
            "source": {"workspace_id": str(a.id), "kind": a.kind},
            "target": {"workspace_id": str(b.id), "kind": b.kind}}  # fmt: skip


def _made(takeaways=(), comparisons=None, analyses=(), use=None, headline=None):
    return {"first_screen": {"what_it_is": "x", "most_important": list(takeaways)},
            "overview": {"headline": headline or {"work": {"runs": 1}},
                         "takeaways": list(takeaways), "analyses": list(analyses),
                         "comparisons": comparisons or {}, "use": use or {}},
            "phases": []}  # fmt: skip


def test_a_rejected_link_does_not_join_and_is_listed_with_its_status():
    d, q = _ws("data"), _ws("question", 2)
    chosen, joined, others = research.line_of([d, q], [_link(d, q, "rejected", "r")])
    assert joined[("data", "question")] == []
    assert [(o["link"], o["status"]) for o in others] == [("r", "rejected")]
    page = research.build(chosen, joined | {"others": others}, {"data": _made(),
                                                                "question": _made()})  # fmt: skip
    dq = page["handovers"][0]
    assert dq["joined"] is False and "no accepted link" in dq["note"]
    assert page["links_not_in_the_line"][0]["status"] == "rejected"


def test_a_newer_version_of_what_a_link_pinned_is_a_loud_break():
    d, q = _ws("data"), _ws("question", 2)
    link = _link(d, q)
    link["items"] = [{"object_id": "h", "kind": "data.handoff", "version": 3,
                      "current_version": 5}]  # fmt: skip
    chosen = {"data": d, "question": q, "design": None, "execution": None}
    made = {"data": _made(), "question": _made()}
    page = research.build(chosen, {("data", "question"): [link]}, made)
    row = next(r for r in page["handovers"][0]["rows"] if r["kind"] == "version")
    assert row["state"] == "changed" and "version 3" in row["why"]
    assert any(b["importance"] == 5 and "data.handoff" in b["text"] for b in page["breaks"])


async def test_collect_survives_a_stage_that_raises(monkeypatch):
    d, q = _ws("data"), _ws("question", 2)

    class Db:
        async def scalars(self, _):
            return [d, q]

        async def scalar(self, _):
            return None

        async def execute(self, _):  # the Run each stage started last
            return [(d.id, "run-d"), (q.id, "run-q")]

    async def links_of(_db, _project):
        return [_link(d, q)]

    async def gather(_state, w, _actor, _wait):
        if w.kind == "data":
            raise RuntimeError("boom")
        return _made()

    monkeypatch.setattr(research.links, "links_of", links_of)
    monkeypatch.setattr(research.results, "gather", gather)
    research._CACHE.clear()
    chosen, joined, made = await research.collect(None, Db(), "p", None)
    assert made["data"] == {"failed": "RuntimeError: boom"}
    assert research.build(chosen, joined, made)["stages_made"] == ["question"]


def test_a_dropped_handover_row_is_loud_and_the_first_screen_has_no_duplicates():
    q_to_d = [{"field": "rows the answer is read on", "question": "unseen rows",
               "design_holds": "development rows", "state": "changed"},
              {"field": "outcome", "state": "kept"}]  # fmt: skip
    five = {"importance": 5, "text": "the plan's power was read from shuffled folds"}
    made = {"question": _made([five]), "design": _made([five], {"question_and_design": q_to_d})}
    chosen = {"data": None, "question": _ws("question"), "design": _ws("design", 2),
              "execution": None}  # fmt: skip
    page = research.build(chosen, {}, made)
    handover = next(h for h in page["handovers"] if h["to"] == "design")
    assert handover["counted"] == {"changed": 1, "kept": 1}
    assert any(b["importance"] == 5 and "rows the answer is read on" in b["text"]
               for b in page["breaks"])  # fmt: skip
    texts = [t["text"] for t in page["first_screen"]["most_important"]]
    assert len(texts) == len(set(texts)) and five["text"] in texts


def test_a_data_version_is_a_link_only_when_dataset_holds_the_one_the_run_read():
    data = _made(comparisons={"clean_versions": [{"id": "cleanversion-1"}]}, headline={"rows": 9})
    for used, proven in (("cleanversion-1", True), ("cleanversion-2", False), (None, False)):
        run = {"data_version": used, "version_rows": 9}
        ok, said = research._version_link({"data": data}, run)
        assert ok is proven and (proven or said["why"])


def test_a_forbidden_column_used_as_a_feature_is_a_level_five_break():
    data = _made(use={"rules": [{"kind": "forbidden_column", "columns": ["duration"],
                                 "rule": "known only after the outcome"}]})  # fmt: skip
    data["overview"]["columns"] = [{"name": "duration", "known_before_outcome": False,
                                    "strength": 0.48}]  # fmt: skip
    design = _made(analyses=[{"key": "variables", "rows": [{"column": "duration",
                                                             "use": "feature"}]}])  # fmt: skip
    chosen = {"data": _ws("data"), "question": None, "design": _ws("design", 2),
              "execution": None}  # fmt: skip
    page = research.build(chosen, {}, {"data": data, "design": design})
    col = page["columns"]["rows"][0]
    assert col["forbidden"] and col["in_plan_as"] == "feature"
    assert any(b["kind"] == "forbidden_column" and b["importance"] == 5 for b in page["breaks"])


@pytest.mark.parametrize("holds", [True, None])
async def test_a_stage_file_that_holds_rows_or_does_not_say_never_goes_in_the_zip(holds):
    made = {"data": _made()}
    made["data"]["overview"]["take_away"] = [{"name": "notebook.ipynb", "holds_rows": holds}]
    chosen = {"data": _ws("data"), "question": None, "design": None, "execution": None}
    files = await research.stage_files(None, chosen, made, None)
    assert "rows of the data" in files["workspaces/data/notebook.ipynb"]
    offered = research.build(chosen, {}, made)["take_away"]
    assert all(f["available"] is False for f in offered if f.get("inside"))


def test_a_point_on_a_hypothesis_named_by_its_id_and_by_its_number_is_one():
    ending = "not resolved: the split is unverified"
    papers = "2 kept papers rest on their abstract only (p-4d32a767f871, p-a2ca8994c499): as said"
    made = {"question": _made(use={"limits": [
                f"Challenge point 2 on hypothesis-dc1eb83aa4b28fc5, {ending}", papers]}),
            "execution": _made(use={"limits": [
                {"source": "question", "text": f"Challenge point 2 on hypothesis 1, {ending}"},
                {"source": "question",
                 "text": "2 kept papers rest on their abstract only: as said"}]})}  # fmt: skip
    chosen = {"data": None, "question": _ws("question"), "design": None,
              "execution": _ws("execution", 2)}  # fmt: skip
    lim = research.build(chosen, {}, made)["limitations"]
    assert [r["held_by"] for r in lim["rows"]] == [["question", "execution"]] * 2


def test_the_report_to_read_names_no_id_of_the_record():
    said = research._readable
    assert said("point on hypothesis-dc1eb83aa4b28fc5, open") == "point on the hypothesis, open"
    assert said("sesoi (question-e4567d3ededf5f16): 1") == "sesoi: 1"
    assert said("abstract only (p-4d32a767f871, p-a2ca8994c499): as") == "abstract only: as"
    assert said("sleep-related cross-validated 5-fold") == "sleep-related cross-validated 5-fold"


def test_the_cache_keeps_a_bounded_number_of_projects(monkeypatch):
    monkeypatch.setattr(research, "_CACHE", {})
    for n in range(research.KEPT + 5):
        research._keep(str(n), (), ())
    assert len(research._CACHE) == research.KEPT and "0" not in research._CACHE


def test_the_zip_holds_each_stage_and_the_rerunnable_packages_or_why_not():
    made = {"question": _made()}
    chosen = {"data": None, "question": _ws("question"), "design": None, "execution": None}
    page = research.build(chosen, {}, made)
    extra = {"workspaces/execution/research-package.zip": b"PK..",
             "workspaces/data/notebook.ipynb": "no Dataset results yet"}  # fmt: skip
    z = zipfile.ZipFile(research.file(page, made, "research.zip", extra))
    names = set(z.namelist())
    assert {"research.json", "report.md", "columns.csv", "SHA256SUMS",
            "workspaces/question/results.json",
            "workspaces/execution/research-package.zip", "NOT_INCLUDED.txt"} <= names  # fmt: skip
    assert b"notebook.ipynb" in z.read("NOT_INCLUDED.txt")
    # a text a spreadsheet would run as a formula is marked as text
    page["limitations"] = {"rows": [{"text": "=1+1", "columns": ["a"]}]}
    made_csv = research.file(page, made, "limitations.csv", {}).decode("utf-8-sig")
    assert made_csv.splitlines() == ["text,columns", '\'=1+1,"[""a""]"']


def _study():
    """A study whose stages compare every kind of thing one hands the next: rules, limits,
    suggestions, checks, columns, fields, rivals, promises, runs, the seal, forks, readings."""

    def table(key, *rows):
        return {"key": key, "rows": list(rows)}

    data = _made(
        use={"rules": [{"kind": "forbidden_column", "columns": ["duration"], "rule": "leaks"},
                       {"kind": "sealed_part", "columns": [], "rule": "read once"},
                       {"kind": "keep_row_order", "columns": [], "rule": "in time"},
                       {"kind": "outcome", "columns": ["y"], "rule": "the outcome"}],
             "limits": [{"kind": "unit", "text": "one row may repeat a client"}, "one country"]},
        headline={"rows": 100, "rows_kept_aside": 20, "source": "bank.csv"},
        comparisons={"clean_versions": [{"id": "clean-1"}],
                     "cleaning": {"what": {"added": [{"step": "s1", "kind": "map"}]}}},
    )  # fmt: skip
    data["overview"] |= {
        "columns": [{"name": "duration", "known_before_outcome": False},
                    {"name": "age", "known_before_outcome": True}, {"name": "y"}],
        "next": {"questions": [{"text": "Does age go with y?", "label": "a lead"},
                               {"text": "Is there a season?", "label": "a lead"}]},
    }  # fmt: skip
    question = _made(
        use={"limits": ["one row may repeat a client"]},
        headline={"decides": {}, "question": "Does age go with y?"},
        analyses=[
            table("hypotheses", {"id": "H1", "main": True, "statement": "Older say yes.",
                                 "question": "Does age go with y?", "confirm_on": "sealed rows",
                                 "rival_prediction": ["season"]}),
            table("looks", {"id": "look-1", "columns": "y, age"}),
            table("considered", {"id": "c1", "text": "Does age go with y?"}),
            table("feasibility",
                  {"key": "columns", "met": True, "text": "every column is there"},
                  {"key": "unseen", "met": True, "text": "rows are kept aside"},
                  {"key": "order", "met": True, "text": "the order is kept"},
                  {"key": "time:age", "met": True, "text": "age is known before"},
                  {"key": "time:gone", "met": False, "text": "gone is known before"}),
        ],
    )  # fmt: skip
    design = _made(
        headline={"design_id": "d", "lock_hash": "h", "question": "Older say yes.",
                  "level": "exploration"},
        comparisons={"question_and_design": [
            {"design": "d", "hypothesis": "H1", "field": "outcome", "question": "y",
             "design_holds": "y", "state": "kept"}]},
        analyses=[
            table("rivals", {"design": "d", "rival": "season", "named_in": "hypothesis",
                             "tested": False}),
            table("question_and_design", {"design": "d", "hypothesis": "H1", "field": "outcome",
                                          "question": "y", "design_holds": "y"}),
            table("forks", {"id": "seeds", "name": "other seeds", "change": "seeds"},
                  {"id": "never", "name": "no run", "change": "a cut"}),
            table("planned_outputs", {"id": "fig1", "title": "the effect"}),
            table("plan_facts", {"part": "metrics", "field": "primary_metric", "value": "auc"}),
            table("split_map", {"part": "development", "rows": 80}, {"part": "sealed", "rows": 20}),
            table("readings", {"id": "above"}, {"id": "below"}),
            table("variables", {"column": "age", "use": "feature"},
                  {"column": "y", "use": "outcome"}),
        ],
    )  # fmt: skip
    promises = [{"kind": k, "id": i, "name": i, "state": "delivered"}
                for k, i in (("fork", "seeds"), ("figure", "fig1"), ("metric", "auc"))]  # fmt: skip
    effect = [{"design": "d", "member": "H1", "part": part, "result": f"d/{part}",
               "conclusion": said, "estimate": n}
              for part, said, n in (("development", "above", 0.4),
                                    ("sealed", "odd", 0.2))]  # fmt: skip
    run = _made(
        [{"importance": 4, "text": f"It is {r['estimate']}", "basis": [
            {"analysis": "effect", "where": {"result": r["result"]}, "field": "estimate"}]}
         for r in effect],
        use={"level": "exploration"}, headline={"data_version": "clean-1"},
        comparisons={"plan_and_done": promises,
                     "main_and_forks": [{"analysis": "seeds", "status": "ran"}]},
        analyses=[
            table("promises", *promises), table("effect", *effect),
            table("coverage", *({"design": "d", "member": "H1", "part": part, "status": "finished",
                                 "record_seq": n, "version_rows": 100}
                                for n, part in enumerate(("development", "sealed")))),
            table("sealed", {"design": "d", "opened": True, "read_here": True,
                             "development_rows": 80}),
            table("forks", {"analysis": "seeds", "status": "ran"}),
            table("deviations", {"design": "d", "what": "another seed", "why": "a restart"}),
        ],
    )  # fmt: skip
    made = {"data": data, "question": question, "design": design, "execution": run}
    return made, {kind: _ws(kind, day) for day, kind in enumerate(made, 1)}


def _holds(made, cell) -> bool:
    """Whether the cell is there: one row and its field, or the path in the overview."""
    if cell.get("analysis"):
        where = cell.get("where") or {}
        rows = [r for r in research._rows(made, cell["stage"], cell["analysis"])
                if all(k in r and r[k] == v for k, v in where.items())]  # fmt: skip
        return bool(rows) and cell["field"] in rows[0] and (len(rows) == 1 or not where)
    at = research._ov(made, cell["stage"])
    for p in cell["field"].replace("]", "").replace("[", ".").split("."):
        if isinstance(at, list):
            at = at[int(p)]
        elif p in at:
            at = at[p]
        else:
            return False
    return True


def test_every_handover_cell_resolves_or_says_it_is_not_recorded():
    made, chosen = _study()
    handovers = research.build(chosen, {}, made)["handovers"]
    kinds = {r["kind"] for h in handovers for r in h["rows"]}
    assert kinds == {"rule", "sample", "limitation", "suggestion", "check", "column_time", "field",
                     "item", "rival", "promise", "plan"}  # fmt: skip
    cells = [(h["name"], r["what"], r[side]) for h in handovers for r in h["rows"]
             for side in ("given_by", "received_by")]  # fmt: skip
    assert [c for c in cells if not c[2]] == []
    assert [c for c in cells if not c[2].get("not_recorded") and not _holds(made, c[2])] == []


def test_each_number_is_the_value_of_its_exact_row_and_reaches_the_data():
    made, chosen = _study()
    numbers = research.build(chosen, {}, made)["lineage"]["numbers"]
    assert [n["chain"][0]["value"] for n in numbers] == [0.4, 0.2]
    for n in numbers:
        got = n["chain"][0]
        rows = [r for r in research._rows(made, "execution", got["analysis"])
                if all(r[k] == v for k, v in got["where"].items())]  # fmt: skip
        assert len(rows) == 1 and rows[0][got["field"]] == got["value"], got
        assert n["missing"] == [], n["why_missing"]
        assert [s["step"] for s in n["chain"]][1:6] == [
            "the run", "the plan", "the question", "the columns", "the data version"]  # fmt: skip


def test_a_confirmed_study_is_not_told_its_level_fell_because_it_was_rehearsed():
    design = _made(headline={"level": "confirmation"})
    answer = {"answer": "yes", "level": "confirmation"}

    def level(*answers):
        run = _made(analyses=[{"key": "answers", "rows": [{"member": "H1", **a} for a in answers]}])
        rows = research._design_to_execution({"design": design, "execution": run})
        return next(r for r in rows if r["what"] == "level of evidence")

    assert level(answer)["state"] == "kept"
    assert level({"answer": "no", "level": "exploration"})["state"] == "changed"

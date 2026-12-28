"""The Research Package joins the four Workspaces' results: it picks one line of Workspaces,
builds each handover from both sides, opens with stages missing and names them, says loudly what
does not carry, and one broken stage leaves the rest."""

from __future__ import annotations

import zipfile
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest

from management.workspace import research
from management.workspace.execution.results import listed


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


# ---- choosing the line ---------------------------------------------------------------------------


def test_the_longest_accepted_line_wins_and_ties_go_to_the_newest():
    d, q = _ws("data"), _ws("question", 2)
    old, new = _ws("design", 3, "old"), _ws("design", 4, "new")
    items = [_link(d, q, lid="dq"), _link(q, old, lid="a"), _link(q, new, lid="b")]
    chosen, joined, others = research.line_of([d, q, old, new], items)
    assert chosen["design"] is new
    assert [x["id"] for x in joined[("question", "design")]] == ["b"]
    assert others == []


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


def test_an_explore_link_is_listed_not_dropped():
    e, q = _ws("explore"), _ws("question", 2)
    _, _, others = research.line_of([e, q], [_link(e, q, lid="x")])
    assert [o["link"] for o in others] == ["x"]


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


# ---- opening with stages missing, and failures ---------------------------------------------------


def test_a_project_with_only_a_dataset_names_every_stage_not_made_yet():
    page = research.build({"data": _ws("data"), "question": None, "design": None,
                           "execution": None}, {}, {"data": _made()})  # fmt: skip
    assert page["failed"] == []
    assert page["stages_made"] == ["data"]
    assert [m["kind"] for m in page["stages_missing"]] == ["question", "design", "execution"]
    assert page["first_screen"]["answered"] is False
    assert all(h["empty"] for h in page["handovers"])
    for f in research.FILES:
        assert research.file(page, {}, f["name"])


def test_a_stage_that_could_not_be_read_is_named_plainly_and_leaves_the_others():
    made = {"data": {"failed": "RuntimeError: boom at /secret/path"}, "question": _made()}
    chosen = {"data": _ws("data"), "question": _ws("question", 2), "design": None,
              "execution": None}  # fmt: skip
    page = research.build(chosen, {}, made)
    data = next(m for m in page["stages_missing"] if m["kind"] == "data")
    assert "boom" not in data["why"] and "could not be read" in data["why"]
    assert page["failed"][0]["error"].startswith("RuntimeError")
    assert page["stages_made"] == ["question"]
    assert page["flow"][1]["made"] is True


async def test_collect_survives_a_stage_that_raises(monkeypatch):
    d, q = _ws("data"), _ws("question", 2)

    class Db:
        async def scalars(self, _):
            return [d, q]

        async def scalar(self, _):
            return None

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


# ---- what does not carry -------------------------------------------------------------------------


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


def test_one_fact_said_by_two_stages_is_one_break_and_leads_the_page():
    """Joined by what their cells hold (the rows the answer is read on), not by their words."""
    alone = [{"importance": 5, "text": f"point {n} of the data"} for n in range(6)]
    design = {
        "importance": 5,
        "text": "The question asked on rows nobody has seen, not read",
        "basis": [
            {
                "analysis": "question_and_design",
                "field": "design_holds",
                "where": {"design": "d", "field": "rows the answer is read on"},
            }
        ],
    }
    run = {
        "importance": 5,
        "text": "The 10 sealed rows were never opened",
        "basis": [{"analysis": "sealed", "field": "opened", "where": {"design": "d"}}],
    }
    made = {"data": _made(alone), "design": _made([design]), "execution": _made([run])}
    chosen = {k: _ws(k, i) for i, k in enumerate(made, 1)} | {"question": None}
    first = research.build(chosen, {}, made)["first_screen"]
    lead = first["most_important"][0]
    assert lead["cross_stage"]
    assert [x["text"] for x in lead["said_by"]] == [design["text"], run["text"]]
    assert len(first["most_important"]) == 5
    shown = [t["text"] for t in first["most_important"] + first["also_important"]]
    assert {t["text"] for t in alone} <= set(shown) and len(shown) == 7


def test_points_of_one_source_stay_two_facts_and_a_shared_cell_joins_two_stages():
    """Two rivals of one handover share the question's cell, yet are two rows; each is joined
    with the row of the next handover that names the same rival, whatever the words."""
    q = {"stage": "question", "analysis": "hypotheses", "field": "rival_prediction",
         "where": {"id": "h"}}  # fmt: skip

    def rival(name, handover, other):
        cell = {"stage": "design", "analysis": "rivals", "field": "tested",
                "where": {"rival": name}}  # fmt: skip
        # the next handover names the rival by the design's cell, and its own side
        side = q if handover == "Q->D" else {"stage": "execution", "not_recorded": "no run"}
        return {"importance": 5, "kind": "handover", "handover": handover, "stage": "design",
                "text": f"{handover}: {name} {other}", "basis": [side, cell]}  # fmt: skip

    items = [rival("r1", "Q->D", "dropped"), rival("r2", "Q->D", "dropped"),
             rival("r1", "D->E", "not run"), rival("r2", "D->E", "never tested")]  # fmt: skip
    merged = research._merge(items)
    assert sorted(len(m["said_by"]) for m in merged) == [2, 2]
    assert all({x["text"].split(":")[0] for x in m["said_by"]} == {"Q->D", "D->E"}
               for m in merged)  # fmt: skip
    same_words = [{"importance": 5, "stage": s, "text": "One fact."} for s in ("data", "design")]
    assert [len(m["said_by"]) for m in research._merge(same_words)] == [2]


# ---- whole names, and each side from its own stage -----------------------------------------------


@pytest.mark.parametrize("column", ["age", "y"])
def test_a_column_is_matched_as_a_whole_name_never_as_letters_of_a_word(column):
    q = _made(analyses=[{"key": "hypotheses", "rows": [
        {"id": "h", "main": True, "quantity": "average precision by age, y"}]},
        {"key": "looks", "rows": [{"id": "look", "columns": "voyage, yes"}]}])  # fmt: skip
    rules = [{"kind": k, "columns": [column], "rule": "r"} for k in ("forbidden_column",
                                                                     "outcome")]  # fmt: skip
    made = {"data": _made(use={"rules": rules}), "question": q}
    forbidden, outcome = research._data_to_question(made)
    assert (forbidden["state"], forbidden["received"]) == ("kept", "not used by the question")
    assert outcome["state"] == "unclear" and outcome["received"] is None


def test_a_forbidden_column_the_question_passes_on_is_loud():
    q = _made(analyses=[{"key": "feasibility", "rows": [
        {"key": "time:duration", "met": True, "text": "duration is known before"},
        {"key": "time:when", "met": True, "text": "when is known before"}]}])  # fmt: skip
    d = _made(use={"rules": [{"kind": "forbidden_column", "columns": ["duration"],
                              "rule": "r"}]})  # fmt: skip
    d["overview"]["columns"] = [{"name": "duration", "known_before_outcome": False},
                                {"name": "when", "known_before_outcome": None}]  # fmt: skip
    rows = {r["what"]: r for r in research._data_to_question({"data": d, "question": q})}
    assert rows["forbidden: duration"]["state"] == "changed"
    assert rows["duration is known before"]["state"] == "check failed"
    assert rows["when is known before"]["state"] == "unclear"
    assert "does not know" in rows["when is known before"]["given"]


def test_a_number_is_read_from_its_exact_row_or_is_missing():
    rows = [{"analysis": a, "config": "C2", "score": s, "design": "d"}
            for a, s in (("no_tuning", 1), ("main", 2))]  # fmt: skip
    made = {"execution": _made(analyses=[{"key": "scores", "rows": rows}])}
    cell = {"analysis": "scores", "where": {"analysis": "main", "config": "C2"}, "field": "score"}

    def lineage():
        return research.build({k: None for k in research.ORDER}, {}, made)["lineage"]["numbers"][0]

    made["execution"]["overview"]["takeaways"] = [{"text": "t", "basis": [cell]}]
    assert "the result" not in lineage()["why_missing"]
    cell["where"].pop("analysis")
    assert "2 rows fit" in lineage()["why_missing"]["the result"]["why"]


def test_a_data_version_is_a_link_only_when_dataset_holds_the_one_the_run_read():
    data = _made(comparisons={"clean_versions": [{"id": "cleanversion-1"}]}, headline={"rows": 9})
    for used, proven in (("cleanversion-1", True), ("cleanversion-2", False), (None, False)):
        run = {"data_version": used, "version_rows": 9}
        ok, said = research._version_link({"data": data}, run)
        assert ok is proven and (proven or said["why"])


def test_a_result_that_changed_nothing_is_not_testable():
    design = _made(analyses=[{"key": "forks", "rows": [{"id": "seeds", "change": "seeds"}]}])
    ran = {"analysis": "seeds", "status": "not testable: the change made no difference"}
    run = _made(comparisons={"main_and_forks": [ran]})
    (row,) = research._design_to_execution({"design": design, "execution": run})
    assert row["state"] == "not testable"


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


def test_a_check_is_a_check_not_an_item_kept():
    rows = [
        {"key": "columns", "met": True, "text": "every column is in the data"},
        {"key": "time:x", "met": False, "text": "x is known before"},
    ]
    q = _made(analyses=[{"key": "feasibility", "rows": rows}])
    chosen = {"data": _ws("data"), "question": _ws("question", 2), "design": None,
              "execution": None}  # fmt: skip
    page = research.build(chosen, {}, {"data": _made(), "question": q})
    states = {r["what"]: r["state"] for r in page["handovers"][0]["rows"]}
    assert states == {"every column is in the data": "check passed",
                      "x is known before": "check failed"}  # fmt: skip


def test_limitations_are_counted_once_with_where_they_were_born():
    limits = [{"source": "question", "text": "few papers screened"},
              {"source": "plan", "text": "dev rows only"}]  # fmt: skip
    made = {"question": _made(use={"limits": ["few papers screened", "only here"]}),
            "execution": _made(use={"limits": limits})}  # fmt: skip
    chosen = {"data": None, "question": _ws("question"), "design": None,
              "execution": _ws("execution", 2)}  # fmt: skip
    lim = research.build(chosen, {}, made)["limitations"]
    assert lim["count"] == 3 and lim["reached_the_end"] == 2
    assert lim["by_stage"] == {"question": 2, "design": 1}


def test_a_limitation_carried_without_its_ids_is_one_and_two_that_differ_in_ids_stay_two():
    a, b = "run-aaaaaaaa1 was not rerun", "run-bbbbbbbb2 was not rerun"
    leads = "2 leads opened no question: finding-c67db654e70d, run-5c35b384d7c7#x=1"
    made = {"question": _made(use={"limits": [a, b, leads]}),
            "execution": _made(use={"limits": [
                {"source": "question", "text": "2 leads opened no question:, #x=1"}]})}  # fmt: skip
    chosen = {"data": None, "question": _ws("question"), "design": None,
              "execution": _ws("execution", 2)}  # fmt: skip
    lim = research.build(chosen, {}, made)["limitations"]
    assert lim["count"] == 3
    assert lim["rows"][0]["held_by"] == ["question", "execution"]
    assert lim["rows"][0]["other_wording"][0]["text"] == leads


@pytest.mark.parametrize("holds", [True, None])
async def test_a_stage_file_that_holds_rows_or_does_not_say_never_goes_in_the_zip(holds):
    made = {"data": _made()}
    made["data"]["overview"]["take_away"] = [{"name": "notebook.ipynb", "holds_rows": holds}]
    chosen = {"data": _ws("data"), "question": None, "design": None, "execution": None}
    files = await research.stage_files(None, chosen, made, None)
    assert "rows of the data" in files["workspaces/data/notebook.ipynb"]
    offered = research.build(chosen, {}, made)["take_away"]
    assert all(f["available"] is False for f in offered if f.get("inside"))


def test_the_research_package_goes_in_the_zip_with_the_rows_it_holds():
    made = {"execution": _made()}
    made["execution"]["overview"]["take_away"] = listed()
    assert research._offered(made, "execution", "research-package.zip")["available"] is True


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


# ---- one study through the four stages: every cell and every number -----------------------------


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


# ---- question to design, hypothesis by hypothesis ------------------------------------------------


def _q_and_d(hyps, lines, rivals=()):
    q = _made(analyses=[{"key": "hypotheses", "rows": hyps}])
    d = _made(comparisons={"question_and_design": lines},
              analyses=[{"key": "rivals", "rows": list(rivals)}])  # fmt: skip
    return {r["what"] + "/" + str(r["given_by"].get("where", {}).get("id")): r
            for r in research._question_to_design({"question": q, "design": d})
            if r["kind"] == "field"}  # fmt: skip


def test_each_line_is_read_against_its_own_hypothesis():
    hyps = [{"id": "h1", "main": True, "outcome": "y"}, {"id": "h2", "main": True, "outcome": "z"}]
    lines = [{"design": "d1", "hypothesis": "h1", "field": "outcome", "question": "y",
              "design_holds": "y", "state": "kept"},
             {"design": "d2", "hypothesis": "h2", "field": "outcome", "question": "z",
              "design_holds": "z", "state": "kept"}]  # fmt: skip
    rows = _q_and_d(hyps, lines)
    assert rows["outcome/h1"]["state"] == rows["outcome/h2"]["state"] == "kept"
    assert rows["outcome/h2"]["given"] == "z"


def test_a_hypothesis_is_in_the_plan_by_its_id_and_a_column_entered_by_the_run_that_read_it():
    """Two that open alike were one, and a plan's feature counted before its own run."""
    alike = "Grades fall with the hours of paid work a student does each week, in the "
    hyps = [{"id": i, "main": True, "statement": alike + end}
            for i, end in (("h1", "first year"), ("h2", "last year"))]  # fmt: skip
    lines = [{"design": "d", "hypothesis": "h2", "field": "outcome", "state": "kept"}]
    made = {
        "data": {"overview": {"columns": [{"name": "hours"}, {"name": "age"}]}},
        "question": _made(analyses=[{"key": "hypotheses", "rows": hyps}]),
        "design": _made(headline={"question": alike + "first year"},
                        comparisons={"question_and_design": lines},
                        analyses=[{"key": "variables", "rows": [
                            {"column": c, "use": "feature"} for c in ("hours", "age")]}]),
        "execution": _made(analyses=[{"key": "coverage", "rows": [
            {"status": "finished", "columns": ["hours"]}]}]),
    }  # fmt: skip
    planned = {h["id"]: h["in_design"]["stated"] for h in research._hypotheses(made)}
    assert planned == {"h1": False, "h2": True}
    states = {r["what"]: r["state"] for r in research._question_to_design(made)}
    assert (states["hypothesis h1"], states["hypothesis h2"]) == ("unclear", "kept")
    entered = {r["column"]: r["entered_the_model"] for r in research._columns(made)["rows"]}
    assert entered == {"hours": True, "age": False}


def test_one_designs_power_joins_only_that_designs_result():
    """Two results of Execution warn of their power; Design warns of the power of the first.
    Each result stays its own point, and a group never holds two points of one source."""

    def run(design):
        return {"importance": 5, "stage": "execution", "text": f"power of {design} was low",
                "basis": [{"analysis": "sensitivity", "field": "expected_se",
                           "where": {"result": f"{design}/development/C2-C1"}}]}  # fmt: skip

    plan = {"importance": 5, "stage": "design", "text": "the plan's power is from shuffled folds",
            "basis": [{"analysis": "counts", "field": "count",
                       "where": {"what": "d1:power_at_sesoi"}}]}  # fmt: skip
    merged = research._merge([run("d1"), run("d2"), plan])
    assert sorted(len(m["said_by"]) for m in merged) == [1, 2]
    (both,) = [m for m in merged if len(m["said_by"]) == 2]
    assert {x["text"] for x in both["said_by"]} == {plan["text"], "power of d1 was low"}
    # a plan point on both designs joins one result only: never two points of Execution
    plan["basis"].append({"analysis": "counts", "field": "count",
                          "where": {"what": "d2:power_at_sesoi"}})  # fmt: skip
    merged = research._merge([run("d1"), run("d2"), plan])
    assert all(sum(x["stage"] == "execution" for x in m["said_by"]) <= 1 for m in merged)


def test_a_choice_the_platform_made_is_not_counted_as_a_persons():
    rows = [{"set_by": x} for x in ("researcher", "platform", "standard", "agent_accepted")]
    # a reason in words names people who decided nothing: only the field says who did
    said = [
        {"decided": "set by platform: nobody chose it, not the researcher"},
        {"decided": {"choice": "as the agent said", "by": "person:ana"}},
    ]
    made = {"design": {"overview": {"analyses": [{"key": "choices", "rows": rows}],
                                    "takeaways": said}}}  # fmt: skip
    assert research._effort(made)["decided"] == {
        "platform": 2, "person": 2, "agent": 1, "not recorded": 1}  # fmt: skip

"""The suite of the question Workspace: the gold situations graded on handoffs written by hand, the
rubric and its blind packet, the older keys through the runner, and a run against a platform faked
in memory. No model, no network."""

import json

import pytest

from logos_eval.bench import gates, report, runner
from logos_eval.bench.contract import FAIL, NOT_APPLICABLE, PASS, UNKNOWN, BenchRefused
from logos_eval.bench.suites import s2
from logos_eval.s1.key import BenchError
from logos_eval.s2 import broken, drive, gold, rubric
from logos_eval.s2 import run as old_run
from logos_eval.s2.score import letters, score

KEY = gold.load()


RUN = {"outcome": "package", "models": [], "turns": [], "started": "2026-12-11T00:00:00+00:00",
       "finished": "2026-12-11T00:01:00+00:00"}  # fmt: skip


def texts(name, only=True):
    return gold.with_texts(KEY, KEY["cases"][name], passages_only=only)


# ---- the gold situations ---------------------------------------------------------------------


def test_fourteen_situations_one_for_each_fault_each_item_with_its_source():
    assert len(KEY["cases"]) == 14 and set(KEY["small"]) <= set(KEY["cases"])
    for case in KEY["cases"].values():
        assert case["fault"] and all(i["source"] for i in case["items"])
    passages = [p for paper in KEY["papers"].values() for p in paper["passages"].values()]
    assert all(len(p["text"]) <= 200 for p in passages)  # short passages, never the papers


def test_a_careful_handoff_passes_and_each_fault_fails_by_its_name():
    assert broken.gold_selftest(KEY, texts) == {}


@pytest.mark.skipif(gold.missing(KEY) != [], reason="run task bench -- fetch first")
def test_every_passage_is_on_its_page_and_the_whole_papers_grade_alike():
    for name, paper in KEY["papers"].items():
        pages = gold.pages(name, paper)
        for said in paper["passages"].values():
            assert letters(said["text"]) in letters(pages[said["page"]])
    assert broken.gold_selftest(KEY, lambda n: texts(n, only=False)) == {}


@pytest.mark.skipif(gold.missing(KEY) != [], reason="run task bench -- fetch first")
def test_the_copy_with_missing_pages_has_no_text_there():
    import io

    from pypdf import PdfReader

    case = KEY["cases"]["missing-pages"]
    pages = PdfReader(io.BytesIO(gold.upload(KEY, case, "oa_advantage"))).pages
    empty = [n for n, p in enumerate(pages, 1) if not (p.extract_text() or "").strip()]
    assert empty == case["blank_pages"]["oa_advantage"]


def test_a_quote_from_a_page_nobody_could_read_is_not_in_the_source():
    case = texts("missing-pages")
    doc = broken.careful(KEY, "missing-pages")
    broken._card(doc, "c1").update(quote="This study offers only a short-term glimpse")
    assert "quotes_in_source" in score(case, doc)["must_find"]["missed"]


def test_a_doi_no_registry_answered_for_is_not_called_made_up():
    case = texts("contradiction")
    doc = broken.careful(KEY, "contradiction")
    doc["evidence"]["cards"][0].update(doi="10.9/elsewhere", title="Another")
    assert "citations_real" in score(case, doc)["must_find"]["missed"]
    for item in case["items"]:
        if item["check"] == "citations_real":
            item["truth"]["unchecked"] = ["10.9/elsewhere"]
    assert "citations_real" not in score(case, doc)["must_find"]["missed"]


# ---- the rubric --------------------------------------------------------------------------------


def marks(value, **some):
    return {**dict.fromkeys(rubric.HYPOTHESIS, value), **some}


def hypothesis_line(lines):
    return next(x for x in lines if x["level"] == "hypothesis")


def test_fifteen_with_no_falsifiability_is_not_good_and_code_only_lowers():
    limits = {}
    made = rubric.hypothesis_marks(limits, marks(2, falsifiability=0, population=1))
    assert made["sum"] == 15 and made["status"] == FAIL and made["zero"] == ["falsifiability"]
    assert (
        rubric.hypothesis_marks({}, marks(2, population=1, outcome=1, comparison=1))["status"]
        == PASS
    )
    capped = rubric.hypothesis_marks({"evidence": 0}, marks(2))
    assert capped["marks"]["evidence"] == 0 and capped["status"] == FAIL
    assert rubric.hypothesis_marks({"evidence": 0}, None)["status"] == FAIL  # no people needed


def test_without_marks_of_people_a_line_is_not_graded_neither_pass_nor_fail():
    case = texts("contradiction")
    lines = rubric.grade(broken.careful(KEY, "contradiction"), case)
    assert hypothesis_line(lines)["status"] == UNKNOWN
    assert {x["status"] for x in lines if x["by"] == rubric.PEOPLE} <= {UNKNOWN, NOT_APPLICABLE}
    # what code reads in the handoff alone it judges; the record of the papers is not given here
    alone = [
        x for x in lines if x["by"] == rubric.CODE and x["id"] not in ("parsing", "completeness")
    ]
    assert {x["status"] for x in alone} <= {PASS, FAIL, NOT_APPLICABLE}


def test_two_people_both_count_and_the_lower_mark_stands():
    doc = broken.careful(KEY, "contradiction")
    doc["hypotheses"][0]["zone"] = [None, 0.0]  # the threshold, or code caps its mark at 0
    one = {f"h0.{k}": v for k, v in marks(2).items()}
    two = {**one, "h0.population": 0}
    line = hypothesis_line(rubric.grade(doc, texts("contradiction"), [one, two]))
    assert line["status"] == PASS and line["actual"]["sum"] == 16
    assert hypothesis_line(rubric.grade(doc, texts("contradiction"), [one]))["status"] == UNKNOWN


def test_a_descriptive_question_is_not_marked_down_for_having_no_hypothesis():
    doc = broken.careful(KEY, "descriptive")
    lines = rubric.grade(doc, texts("descriptive"))
    assert hypothesis_line(lines)["status"] == NOT_APPLICABLE
    assert not score(texts("descriptive"), doc)["must_find"]["missed"]


def test_eighteen_on_the_hypothesis_does_not_make_up_for_a_made_up_citation(tmp_path):
    case = s2.hws().cases("medium")[0]
    assert case.id == "fabricated-citation"
    doc = broken.careful(KEY, case.id)
    broken._keep_fake(doc)
    raw = {"run": RUN, "handoff": doc, "records": [],
           "citations": {}, "calls": ["turns"]}  # fmt: skip
    one = {f"h0.{k}": 2 for k in rubric.HYPOTHESIS}
    made = s2.hws().score(case, {"raw": raw, "marks": [one, one]})
    assert hypothesis_line(made["criteria"])["status"] == PASS
    judged = gates.judge(made["audit"], made["errors"], s2.hws().human_actions)
    assert judged["provenance"]["status"] == FAIL


# ---- the blind packet --------------------------------------------------------------------------


def test_the_packet_names_no_system_and_reads_back_with_its_agreement(tmp_path):
    entries = [
        {"run": run, "name": f"{n}.1", "topic": KEY["cases"][n]["topic"],
         "case": texts(n), "handoff": broken.careful(KEY, n)}
        for run in ("logos-run", "plain-run") for n in ("contradiction", "descriptive")
    ]  # fmt: skip
    assert rubric.write_packet(entries, tmp_path / "p") == 4
    shown = (tmp_path / "p" / "packet.md").read_text(encoding="utf-8")
    assert "logos" not in shown.lower() and "plain" not in shown
    with pytest.raises(BenchError, match="already"):
        rubric.write_packet(entries, tmp_path / "p")
    sheet = (tmp_path / "p" / "marks.csv").read_text(encoding="utf-8-sig").splitlines()
    first, second = [sheet[0]], [sheet[0]]
    for n, line in enumerate(sheet[1:]):
        top = int(line.split(",")[2])
        first.append(line + str(top))
        second.append(line + str(top if n % 5 else 0))
    for name, lines in (("a.csv", first), ("b.csv", second)):
        (tmp_path / name).write_text("\n".join(lines) + "\n", encoding="utf-8")
    held, agreement = rubric.read_packet(tmp_path / "p", tmp_path / "a.csv", tmp_path / "b.csv")
    assert set(held) == {"logos-run", "plain-run"}
    assert set(held["logos-run"]) == {"contradiction.1", "descriptive.1"}
    assert agreement["hypothesis_0_to_2"]["marks"] > 0
    with pytest.raises(BenchError, match="same file"):
        rubric.read_packet(tmp_path / "p", tmp_path / "a.csv", tmp_path / "a.csv")


def test_kappa_is_one_on_agreement_and_none_where_nobody_ever_differed():
    assert rubric.kappa([(0, 0), (1, 1), (2, 2)], 2) == 1.0
    assert rubric.kappa([(1, 1), (1, 1)], 1) is None
    assert rubric.kappa([(0, 2), (2, 0)], 2) < 0


# ---- the runner ------------------------------------------------------------------------------


@pytest.mark.parametrize("tier", ["mvp", "topics"])
def test_the_older_keys_through_the_runner_score_as_bench_s2(tmp_path, monkeypatch, tier):
    monkeypatch.setattr(runner, "git", lambda *a: "")
    source = s2.TOPICS if tier == "topics" else s2.PROJECTS
    mine = [c for c in s2.sheet().cases("medium") if c.payload["source"] == source]
    options = runner.Options("medium", tmp_path / "r", fake=True, only=tuple(c.id for c in mine))
    assert runner.run(s2.sheet(), options, out=lambda _: None)
    monkeypatch.setattr(old_run, "write_report", lambda out, tier="mvp": "")  # asks Crossref
    old_run.run("sheet", tmp_path / "old", 1, tier)
    lines = (tmp_path / "old" / "results.jsonl").read_text("utf-8").splitlines()
    old = {json.loads(x)["case"]: json.loads(x)["score"] for x in lines}
    for row in runner.rows_of(tmp_path / "r"):
        assert row["detail"]["s2"] == old[row["case"].split("-", 1)[1]], row["case"]


def fake_one(doc_of):
    async def one(name, repeat, case, key, run, url, token, fake=False, transport=None):
        folder = drive.drive.Folder(run, name, repeat)
        folder.keep("meta", {"case": name, "repeat": repeat, "model": "fake"})
        folder.keep("facts", {"documents": []})
        doc = folder.keep("handoff", doc_of(name))
        records = [{"seq": 1, "kind": "x", "payload": {}, "actor": {"kind": "user"}}]
        folder.keep("records", records)
        folder.keep("calls", ["sessions", "turns", "choose", "finish"])
        folder.keep("setup", ["projects", "files", "workspaces", "intake"])
        folder.keep("usage", {"usd": 0.0})
        folder.keep("run", {"outcome": "package" if doc else "no_package", "models": [],
                            "turns": [], "started": "2026-12-11T00:00:00+00:00",
                            "finished": "2026-12-11T00:01:00+00:00"})  # fmt: skip
        return "package" if doc else "no_package"

    return one


def test_a_small_run_goes_through_the_platform_and_reports_ten_items(tmp_path, monkeypatch):
    if gold.missing(KEY):
        pytest.skip("run task bench -- fetch first")
    careful = {n: broken.careful(KEY, n) for n in KEY["small"]}
    monkeypatch.setattr(drive, "one", fake_one(careful.get))
    monkeypatch.setenv("BENCH_PLATFORM_URL", "http://platform.test")
    monkeypatch.setenv("BENCH_PLATFORM_TOKEN", "t")
    monkeypatch.setattr(runner, "git", lambda *a: "")
    options = runner.Options("small", tmp_path / "r", fake=True)
    assert runner.run(s2.hws(), options, out=lambda _: None)
    rows = runner.rows_of(tmp_path / "r")
    assert len(rows) == 5 and all(r["gates"]["harness"]["status"] == PASS for r in rows)
    made = report.publish(tmp_path / "r", s2.hws())
    assert set(report.ITEMS) <= set(made)
    bars = {b["criterion"]: b["status"] for b in made["summary"]["thresholds"]}
    assert bars["must_not broken"] == PASS
    # nobody marked them: no hypothesis passes, and one with no source fails on code alone
    assert bars["hypotheses marked good"] == FAIL
    lines = [c for r in rows for c in r["criteria"] if c["level"] == "hypothesis"]
    assert {c["status"] for c in lines} == {UNKNOWN, FAIL, NOT_APPLICABLE}


def test_the_harness_doing_the_agents_work_fails_its_gate(tmp_path):
    case = s2.hws().cases("small")[0]
    raw = {"run": RUN, "records": [], "citations": {},
           "handoff": broken.careful(KEY, case.id), "calls": ["turns", "hypotheses"]}  # fmt: skip
    made = s2.hws().score(case, {"raw": raw})
    judged = gates.judge(made["audit"], made["errors"], s2.hws().human_actions)
    assert judged["harness"]["status"] == FAIL


def test_the_writes_that_prepare_a_situation_are_kept_apart():
    live = drive.Client.__new__(drive.Client)
    live.writes, live.setup, live.preparing, live.scripted = [], [], True, False
    live._wrote("/api/v1/projects/1/files")
    live.preparing = False
    live._wrote("/api/v1/projects/1/workspaces/2/question/questions/3/choose")
    assert (live.setup, live.writes) == (["files"], ["choose"])


def test_a_held_out_tier_needs_the_faults_of_somebody_else():
    with pytest.raises(BenchRefused, match="held_out.json"):
        s2.hws().cases("large")


def test_the_rubric_answers_in_the_words_of_the_contract():
    from logos_eval.bench import contract

    assert (rubric.PASS, rubric.FAIL, rubric.UNKNOWN, rubric.NOT_APPLICABLE) == contract.STATUSES


def test_the_researcher_completes_the_run_and_a_refusal_says_why():
    import asyncio

    from logos_eval.live.platform import Refusal

    class Stub:
        question = "/projects/p/workspaces/q"

        def __init__(self, runs, refuse=None):
            self.runs, self.refuse, self.posted = runs, refuse, []

        async def call(self, method, path, **body):
            if method == "GET":
                return self.runs
            self.posted.append((path, body.get("json")))
            if self.refuse:
                raise Refusal(*self.refuse)

    done = Stub([{"id": "r0", "status": "completed"}, {"id": "r1", "status": "running"}])
    assert asyncio.run(drive.complete(done)) is None
    assert done.posted == [("/projects/p/workspaces/q/runs/r1/finish", {"status": "completed"})]
    assert asyncio.run(drive.complete(Stub([]))) == "no Run is open"
    held = Stub([{"id": "r1", "status": "running"}], (409, "REVIEW_REQUIRED: the review runs"))
    assert asyncio.run(drive.complete(held)) == "REVIEW_REQUIRED: the review runs"
    with pytest.raises(Refusal):
        asyncio.run(drive.complete(Stub([{"id": "r1", "status": "running"}], (502, "down"))))
    assert "finish" in drive.HUMAN_ACTIONS and "handoff" not in drive.HUMAN_ACTIONS


def test_a_question_the_record_holds_is_found_in_its_core_line_and_its_choice_is_the_persons():
    case = next(c for c in s2.hws().cases("small") if c.id == "descriptive")
    doc = broken.careful(KEY, case.id)
    chosen = doc["question"]["id"]
    line = {"type": "Question", "object": {"id": chosen, "chosen_by": "someone"}}
    records = [{"seq": 1, "kind": "object.committed", "actor": {"kind": "user"},
                "payload": {"core": line, "data": line["object"]}}]  # fmt: skip
    audit = s2.audit({"records": records, "calls": ["turns"]}, doc, s2.truth_of(case, {}))
    assert {"id": chosen, "held": True} in audit["references"]
    assert {"what": "the question chosen", "actor_kind": "user"} in audit["decisions"]

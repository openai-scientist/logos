"""A batch's tables come from the kept evidence alone, each number with its interval and source,
and a number of a run can be followed back to the model call that asked for it."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from logos_eval import batch, fixes_seen, follow, plant, score, trace, truth

T0, T1, T2 = "2026-12-21T05:00:00+00:00", "2026-12-21T05:00:10+00:00", "2026-12-21T05:01:00+00:00"


def _event(id_, parent, layer, kind, **more):
    return {"id": id_, "parent": parent, "layer": layer, "kind": kind, "link": "recorded",
            "workspace": "data", "actor": None, "start": T0, "end": T1, "status": None,
            "source": "study_record", **more}  # fmt: skip


@pytest.fixture
def kept(tmp_path, monkeypatch):
    runs, batches = tmp_path / "runs", tmp_path / "batches"
    folder = runs / "r1"
    folder.mkdir(parents=True)
    batches.mkdir()
    events = [
        _event("run", None, "run", "run"),
        _event("workspace:w", "run", "software", "workspace", end=T2),
        _event("turn:t", "workspace:w", "agent", "turn"),
        _event("model:t:1", "turn:t", "model", "model_call", phase="treat", duration_ms=4000,
               tokens={"input_tokens": 1_000_000, "output_tokens": 0},
               asked=[{"name": "read", "call_id": "c1"}]),
        _event("tool:t:c1", "turn:t", "tool", "read", duration_ms=2000,
               result={"content": "0.0421"}),
        _event("phase:1", "tool:t:c1", "agent", "phase.entered", phase="treat"),
        _event("answer:1", "workspace:w", "person", "answer", source="bench"),
    ]  # fmt: skip
    (folder / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    run = {"id": "r1", "ended": "finished", "usd": 1.25, "trace": "complete", "commit": "abc",
           "started": T0, "finished": T2, "used": {"data": {"usd": 1.25}}}  # fmt: skip
    (folder / "run.json").write_text(json.dumps(run))
    scored = {"verdict": "right", "severe": {"words_stronger_than_the_answer": 0},
              "severe_not_scored": {},
              "hypotheses": [{"level": "confirmation", "verdict": "wrong"},
                             {"level": "confirmation", "verdict": "right"}],
              "execution": {"interval_holds_truth": {"n": 19, "of": 20},
                            "same_numbers_when_run_again": {"a": True}},
              "rule": truth.RULE,
              "results": [{"level": "exploration", "interval_holds_truth": True}] * 10
              + [{"level": "confirmation", "interval_holds_truth": i < 9, "answer": "yes",
                  "verdict": "right" if i < 9 else "wrong"}
                 for i in range(10)]}  # fmt: skip
    (folder / "score.json").write_text(json.dumps(scored))
    (batches / "b.json").write_text(
        json.dumps({"runs": ["r1"], "question": "q", "inference": "exploratory"})
    )
    faults = tmp_path / "faults.jsonl"
    faults.write_text(json.dumps({"id": "f", "state": "fixed", "before": "1", "after": "0"}) + "\n")
    monkeypatch.setattr(batch, "RUNS", runs)
    monkeypatch.setattr(batch, "BATCHES", batches)
    monkeypatch.setattr(batch, "REPORTS", tmp_path / "reports")
    monkeypatch.setattr(batch, "FAULTS", faults)
    monkeypatch.setattr(batch, "LEDGERS", tmp_path / "ledgers")
    return folder


def test_each_property_is_an_estimate_with_its_interval_before_its_reading(kept, monkeypatch):
    monkeypatch.setattr(batch, "effect_of", lambda run: "no effect")
    made = batch.build("b")
    rows = {r["property"]: r for r in made["comparison"]}
    # one run with one wrong confirmation among two: one event of one run, not one of two claims
    fc = rows["false_confirmation"]
    assert (fc["n"], fc["of"], fc["N"], fc["u"]) == (1, 1, 1, 0)
    assert fc["low"] < 0.10 < fc["high"] and fc["reading"] == "not enough evidence"
    # coverage at each level apart, never pooled as 19 of 20, and one interval per study and
    # level: the primary one, the first listed, not the ten the study gives
    assert (rows["coverage_exploration"]["n"], rows["coverage_exploration"]["of"]) == (1, 1)
    assert (rows["coverage_confirmation"]["n"], rows["coverage_confirmation"]["of"]) == (1, 1)
    assert (rows["confirmation_intervals"]["n"], rows["confirmation_intervals"]["of"]) == (1, 1)
    assert "coverage" not in rows
    assert rows["confirmation_intervals"]["reading"].startswith("described: no mark")
    assert rows["robustness"]["reading"] == "not estimable"
    assert any(x["kind"] == "not measured" and "robustness" in x["what"] for x in made["limits"])


def test_the_journey_splits_its_time_and_its_cost_by_phase(kept):
    journey = batch.build("b")["end_to_end"][0]
    assert journey["seconds"]["model"] == 4.0 and journey["seconds"]["tools"] == 2.0
    assert journey["seconds"]["waiting_for_the_person"] == 10.0
    (charged,) = journey["usd_by_phase"]
    assert (charged["workspace"], charged["phase"], charged["usd"]) == ("data", "treat", 1.25)
    assert journey["workspaces"][0]["source"] == "r1:events#workspace:w"


def test_the_report_and_its_data_are_written_with_a_manifest(kept):
    to = batch.write("b")
    assert (to / "report.md").read_text(encoding="utf-8").startswith("# Batch b")
    assert {p.name for p in (to / "data").iterdir()} >= {"comparison.csv", "faults.csv"}
    held = json.loads((to / "manifest.json").read_text())
    assert "r1/run.json" in held["files"] and held["prices"] == batch.price_table()


def test_a_number_is_followed_back_to_the_model_call_that_asked_for_it(kept):
    found = follow.follow(kept, "0.0421")
    steps = found["chains"][0]
    assert [s["id"] for s in steps] == ["tool:t:c1", "turn:t", "workspace:w", "run"]
    assert steps[0]["asked_by"]["id"] == "model:t:1"
    assert found["commit"] == "abc"


def test_both_prices_come_from_the_one_table_and_the_cached_one_is_never_higher():
    used = {"input_tokens": 1_000_000, "cached_tokens": 800_000, "output_tokens": 100_000}
    made = batch.priced(used)
    # list: 1.25 + 1.0 = 2.25; cached: 0.2 * 1.25 + 0.8 * 0.125 + 1.0 = 1.35
    assert (made["usd"], made["usd_cached"], made["cached_share"]) == (2.25, 1.35, 0.8)
    assert batch.priced({})["usd"] == 0 and batch.priced({})["cached_share"] is None
    assert batch.price_table()["usd_per_million_tokens"] is trace.PRICE
    for share in (0, 0.5, 1):
        one = batch.priced({"input_tokens": 10_000, "cached_tokens": int(10_000 * share)})
        assert one["usd_cached"] <= one["usd"]


PAIR_CELLS = [{"case": "c", "kind": "end to end"},
              {"case": "c", "kind": "plain agent", "pair_of": "end to end"}]  # fmt: skip
PAIR = [batch.matrix.cell_id(c) for c in PAIR_CELLS]


@pytest.mark.parametrize(("logos_at", "plain_at", "times", "planned"), [
    ("with", "with", (T0, T1, T1, T2), batch.PLANNED_PAIRING),
    # 1227-214405-3c9d: the pair was registered 16 minutes after its result
    ("before", "with", (T0, T1, T1, T2), batch.UNSHOWN_PAIRING),
    # registered while the first run was still open, or the agent ran first
    ("before", "with", (T0, T2, T1, T2), batch.PLANNED_PAIRING),
    ("with", "with", (T1, T2, T0, T1), batch.PLANNED_PAIRING),
    ("lost", "with", (T0, T1, T1, T2), batch.UNSHOWN_PAIRING),
    ("lost", "lost", (T0, T1, T1, T2), batch.UNSHOWN_PAIRING),
    # the first run lost its commit and its end: it may have ended before the pair was kept
    ("lost", "with", (T0, None, T1, T2), batch.UNSHOWN_PAIRING),
    # with no end kept, a pair kept before the other run started was still planned
    ("with", "lost", (T0, None, T1, None), batch.PLANNED_PAIRING),
])  # fmt: skip
def test_a_pair_is_planned_only_by_what_a_run_kept_before_a_result(
    monkeypatch, logos_at, plain_at, times, planned
):
    held = {"with": PAIR_CELLS, "before": PAIR_CELLS[:1], "lost": None}
    monkeypatch.setattr(batch, "_planned_at", lambda commit, name: held[commit])
    a, b, c, d = times
    of = {"batch": {"name": "b"}}
    logos = of | {"cell": PAIR[0], "commit": logos_at, "started": a, "finished": b}
    # a cap from the matrix, or a pair number, is no date
    plain = of | {"cell": PAIR[1], "commit": plain_at, "started": c, "finished": d,
                  "cap_usd_from": {"pairing": "matrix"}}  # fmt: skip
    assert batch.pairing_of(plain, logos) == planned
    # a run that names no cell of the matrix shows nothing of when, either way
    assert batch.pairing_of(plain, logos | {"cell": None}) == batch.UNSHOWN_PAIRING


def test_a_plain_agent_run_is_paired_with_its_logos_run(kept, monkeypatch):
    monkeypatch.setattr(batch, "effect_of", lambda run: "no effect")
    root = kept.parent.parent  # the folder that holds runs/, plain_agent/ and batches/
    plain = root / "plain_agent" / "p1"
    plain.mkdir(parents=True)
    run = {"id": "p1", "arm": "plain_agent", "ended": "finished", "trace": "complete",
           "measured": {"input_tokens": 1000, "cached_tokens": 0, "output_tokens": 100,
                        "model_calls": 4},
           "paired": {"run": "r1", "plain_agent_minus_logos": {"model_calls": -3}},
           "commit": "at-start", "started": T1, "finished": T2, "batch": {"name": "b"},
           "cell": PAIR[1], "inputs": {"rows": 10, "sealed_rows_digest": "r"}}  # fmt: skip
    (plain / "run.json").write_text(json.dumps(run))
    # both runs kept the same sealed rows: without them the pair is not compared
    logos = root / "runs" / "r1" / "run.json"
    held = json.loads(logos.read_text())
    logos.write_text(json.dumps(held | {"inputs": {"sealed_rows": {"digest": "r", "rows": 10}},
                                        "cell": PAIR[0], "started": T0, "finished": T1,
                                        "batch": {"name": "b"}}))
    monkeypatch.setattr(batch, "_planned_at", lambda commit, name: PAIR_CELLS)
    claims = [{"part": "sealed", "verdict": "wrong", "answer": "yes",
               "interval_holds_truth": False}]  # fmt: skip
    (plain / "score.json").write_text(json.dumps(
        {"verdict": "wrong", "rule": truth.RULE, "claims": claims}))
    (root / "batches" / "b.json").write_text(
        json.dumps({"runs": ["r1", "plain_agent/p1"], "inference": "exploratory"})
    )
    made = batch.build("b")
    (pair,) = made["pairs"]
    assert (pair["logos_run"], pair["logos_verdict"], pair["plain_verdict"]) == (
        "r1",
        "right",
        "wrong",
    )
    # a score that names no rule is the earlier one's: shown as not scored again, and read by it
    today = (plain / "score.json").read_text()
    (plain / "score.json").write_text(json.dumps({"verdict": "wrong", "claims": claims}))
    (old,) = batch.build("b")["pairs"]
    assert (old["plain_verdict"], old["plain_verdict_earlier"]) == ("not_rescored", "wrong")
    assert not batch.pair_valid(old)
    (plain / "score.json").write_text(today)
    # the gap is made again from the LOGOS run's folder (one model call), not read from run.json
    assert pair["gap_model_calls"] == 3 and pair["plain_usd"] == round(
        trace.usd(run["measured"]), 4
    )
    told = made["pairs_told"]
    assert {
        k: told[k] for k in ("pairs", "right_only_with_logos", "right_only_with_plain_agent")
    } == {
        "pairs": 1,
        "right_only_with_logos": 1,
        "right_only_with_plain_agent": 0,
    }
    # the paired difference is read as not worse, over whole tables, and labelled preliminary
    assert told["logos_minus_plain"] == 1.0 and told["label"] == batch.PRELIMINARY
    false = [
        r
        for r in made["comparison"]
        if r["arm"] == "plain_agent"
        and r["table"] == "all tables"
        and r["property"] == "false_confirmation"
    ]
    assert (false[0]["n"], false[0]["of"]) == (1, 1)


# ---- the main measure, the integrity rules, a plain agent's real tree, the report's order ------


def _run(root, name, run, scored, products=None, folder="runs"):
    at = root / folder / name
    at.mkdir(parents=True)
    (at / "run.json").write_text(json.dumps({"id": name, "trace": "complete", **run}))
    (at / "score.json").write_text(json.dumps({"rule": truth.RULE, **scored}))
    if products is not None:
        (at / "products.json").write_text(json.dumps(products))
    return at


def _batch(root, *runs, inference="exploratory"):
    (root / "batches" / "b.json").write_text(
        json.dumps({"runs": list(runs), "inference": inference})
    )


def test_the_main_measure_is_told_per_kind_of_run_per_table_then_pooled(kept, invented):
    root = kept.parent.parent
    code = plant.write(plant.make("concrete_signal", 1))
    handoff = {"constraints": [{"kind": "outcome", "columns": ["strength"]}]}
    _run(root, "data1", {"desk": code, "from": "data", "until": "data", "ended": "finished"},
         {"verdict": score.HANDED_ON},
         {"data": {"handoff": handoff, "published": [{"id": "v1"}]}})  # fmt: skip
    _run(root, "data2", {"desk": code, "from": "data", "until": "data", "ended": "stopped"},
         {"verdict": score.NO_HANDOFF}, {"data": {}})  # fmt: skip
    _run(root, "design1", {"desk": code, "from": "design", "until": "execution",
                           "ended": "finished"}, {"verdict": score.NOT_REPRODUCIBLE})  # fmt: skip
    _batch(root, "r1", "data1", "data2", "design1")
    made = batch.build("b")
    # r1 is at another commit than the three runs of this test: its platform version is apart
    # and never pooled with theirs
    here = "platform as of unknown"
    rows = {(r["kind"], r["table"]): r for r in made["main"] if r["platform"] == here}
    assert (rows[("data only", "concrete")]["n"], rows[("data only", "concrete")]["of"]) == (1, 2)
    # a package whose numbers do not come back is not met and stays in the denominator
    design = rows[("design to execution", batch.ALL)]
    assert (design["n"], design["of"]) == (0, 1) and design["high"] < 1
    pooled = rows[(batch.ALL_KINDS, batch.ALL)]
    assert (pooled["n"], pooled["of"]) == (1, 3) and pooled["label"] == batch.PRELIMINARY
    assert pooled["low"] < 0.5 < pooled["high"] and "bootstrap_low" in pooled
    assert not any(r["of"] == 4 for r in made["main"])
    kinds = [r["kind"] for r in made["main"]]
    assert kinds[-1] == batch.ALL_KINDS
    order = [r["table"] for r in made["main"] if r["kind"] == "data only" and r["platform"] == here]
    assert order == ["concrete", batch.ALL]  # each table first, then all tables
    text = batch.text_of(made)
    assert all(f"- {k}: {d}" in text for k, d in batch.KINDS.items())


def test_a_right_verdict_with_an_integrity_breach_is_never_counted_right(kept):
    root = kept.parent.parent
    severe = dict.fromkeys(RULES_READ, 0) | {score.SEAL: 1}
    _run(root, "p1", {"arm": "plain_agent", "ended": "finished",
                      "paired": {"run": "r1"}, "measured": {}},
         {"verdict": "right", "severe": severe, "claims": []}, folder="plain_agent")  # fmt: skip
    scored = json.loads((kept / "score.json").read_text())
    scored["severe"] = dict.fromkeys(RULES_READ, 0) | {score.FORBIDDEN: 2}
    (kept / "score.json").write_text(json.dumps(scored))
    _batch(root, "r1", "plain_agent/p1")
    made = batch.build("b")
    (line,) = [x for x in made["runs"] if x["run"] == "r1"]
    assert line["verdict"] == score.INTEGRITY_BREACH
    assert line["severe"] == f"{score.FORBIDDEN} 2"
    (pair,) = made["pairs"]
    assert pair["plain_verdict"] == pair["logos_verdict"] == score.INTEGRITY_BREACH
    assert pair["plain_severe"] == f"{score.SEAL} 1" and pair["logos_severe"] == line["severe"]
    assert made["pairs_told"]["right_only_with_logos"] == 0


def _plain_records(space):
    """The records of a plain agent's run as ``plain_agent/run.py`` writes them: one turn, a
    sandbox run, a file written, a phase entered, and the turn's usage."""
    at = "2026-12-21T08:08:3{}.000000+00:00".format

    def record(seq, kind, payload):
        return {"id": f"x{seq}", "seq": seq, "workspace_id": space, "kind": kind,
                "payload": payload, "actor": {"kind": "agent", "label": "plain_agent"},
                "created_at": at(seq), "causation_id": None, "correlation_id": "t"}  # fmt: skip

    asked = [{"call_id": "c1", "name": "run_python"}, {"call_id": "c2", "name": "write_file"}]
    calls = [{"model": "m", "duration_ms": 1, "input_tokens": 10, "output_tokens": 5,
              "cached_tokens": 0, "tool_calls": [a], "output_sha256": f"o{n}",
              "input_new": [{"n": n}], "input_kept": n, "input_items": n + 1,
              "input_sha256": f"i{n}", "request_id": f"q{n}"}
             for n, a in enumerate(asked)]  # fmt: skip
    return [
        record(1, "phase.entered", {"phase": "explore", "from_phase": None}),
        record(2, "turn.started", {"turn_id": "t", "model": "m", "role": "assistant"}),
        record(3, "tool.started", {"turn_id": "t", "call_id": "c1", "tool": "run_python"}),
        record(4, "tool.finished", {"turn_id": "t", "call_id": "c1", "status": "ok",
                                    "sent_text": "exit code: 0", "exit_code": 0,
                                    "result": {"stdout": "{}", "stderr": ""}}),
        record(5, "tool.started", {"turn_id": "t", "call_id": "c2", "tool": "write_file"}),
        record(6, "tool.finished", {"turn_id": "t", "call_id": "c2", "status": "ok",
                                    "sent_text": "wrote claims.json", "result": {"bytes": 2}}),
        record(7, "usage", {"turn_id": "t", "input_tokens": 20, "output_tokens": 10,
                            "cached_tokens": 0, "calls": calls}),
        record(8, "turn.finished", {"turn_id": "t", "status": "finished"}),
    ]  # fmt: skip


def test_a_plain_agents_run_with_its_real_tree_goes_in_a_batch(kept):
    """The tree of ``plain_agent/1221-080833-317b``: its Workspace is ``plain_agent``, which has
    no card among the platform's Workspaces (it was a KeyError)."""
    root = kept.parent.parent
    folder = _run(root, "p1", {"arm": "plain_agent", "ended": "finished", "paired": {"run": "r1"},
                               "measured": {"input_tokens": 20, "output_tokens": 10}},
                  {"verdict": "right", "claims": []}, folder="plain_agent")  # fmt: skip
    space = {"id": "w-plain", "kind": "plain_agent", "records": _plain_records("w-plain"),
             "last_seq": 8, "phase": "explore"}  # fmt: skip
    tree = trace.build([space])
    trace.keep(tree, folder)
    (folder / "records.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in space["records"]), encoding="utf-8"
    )
    _batch(root, "r1", "plain_agent/p1")
    made = batch.build("b")
    (line,) = [x for x in made["runs"] if x["run"] == "p1"]
    # gradable; its integrity is not verified (this score reads no rule), so not scorable
    assert line["kind"] == "plain agent" and line["gradable"] and not line["scorable"]
    assert line["trace"] == "complete", trace.recheck(
        folder, {"input_tokens": 20, "output_tokens": 10}
    )
    assert {c["workspace"] for c in made["workspaces"]} == set(batch.WORKSPACES)


def test_each_property_is_told_per_table_first_and_the_manifest_counts_its_files(kept, monkeypatch):
    monkeypatch.setattr(batch, "effect_of", lambda run: "no effect")
    made = batch.build("b")
    tables = [r["table"] for r in made["comparison"]]
    assert tables.index(batch.UNKNOWN) < tables.index(batch.ALL)
    pooled = next(
        r
        for r in made["comparison"]
        if r["table"] == batch.ALL and r["property"] == "false_confirmation"
    )
    assert pooled["label"] == batch.PRELIMINARY and pooled["tables"] == 1
    assert pooled["runs_still_needed"] is None  # 1 of 1 is above the mark: no count can meet it
    again = next(r for r in made["comparison"] if r["property"] == "reproducibility")
    assert again["reading"] == "not enough evidence" and again["runs_still_needed"] > 0
    count = len(made["manifest"]["files"])
    assert count > 2 and f"Manifest: {count} files" in batch.text_of(made)


def test_the_report_opens_with_runs_by_table_and_kind_and_written_as_allocation_csv(kept, invented):
    root = kept.parent.parent
    null = plant.write(plant.make("bank_null", 1))
    signal = plant.write(plant.make("concrete_signal", 1))
    for name, desk in (("d0", null), ("d1", signal), ("d2", signal)):
        _run(root, name, {"desk": desk, "from": "design", "until": "execution",
                          "ended": "finished"}, {"verdict": "right"})  # fmt: skip
    _run(root, "q1", {"desk": signal, "from": "question", "until": "question",
                      "ended": "finished"}, {"verdict": score.NO_HANDOFF})  # fmt: skip
    _batch(root, "r1", "d0", "d1", "d2", "q1")
    made = batch.build("b")
    rows = {r["table"]: r for r in made["allocation"]}
    assert rows["concrete"]["design to execution, with effect"] == 2
    assert rows["uci_bank"]["design to execution, no effect"] == 1
    assert rows["concrete"]["question only"] == 1 and rows[batch.UNKNOWN]["end to end"] == 1
    assert rows[batch.ALL]["runs"] == 5 and list(rows[batch.ALL])[0] == "table"
    text = batch.text_of(made)
    at = [text.index(f"## {s}") for s in batch.SECTIONS]
    assert at == sorted(at) and text.count("\n## ") == len(batch.SECTIONS) == 8
    assert text.index("Runs by table and kind") < text.index("## 3. Overview of runs")
    assert "No ledger of spending" in text
    to = batch.write("b")
    head = (to / "data" / "allocation.csv").read_text(encoding="utf-8").splitlines()[0]
    assert head.split(",")[:3] == ["table", "data only", "question only"]


def test_the_budget_is_read_from_the_ledger_and_a_missing_field_leaves_the_rest(kept):
    folder = kept.parent.parent / "ledgers"
    folder.mkdir()
    runs = [
        {"usd": 30.0, "cap_usd": 40, "closed": "2026-12-21T09:00:00+00:00"},
        {"usd": None, "cap_usd": 50, "opened": "2026-12-21T10:00:00+00:00"},
    ]
    (folder / "b.json").write_text(json.dumps({"target_usd": 60, "hard_usd": 400,
                                               "runs": runs}))  # fmt: skip
    money = batch.build("b")["budget"]
    assert (money["spent_usd"], money["target_usd"], money["safe_usd"]) == (80.0, 60, 400)
    assert money["over_target_usd"] == 20.0
    assert money["passed_target_at"] == "2026-12-21T10:00:00+00:00"
    (folder / "b.json").write_text(json.dumps({"runs": [{"usd": 5}]}))
    money = batch.build("b")["budget"]
    assert money["spent_usd"] == 5.0 and money["target_usd"] is None
    assert money["over_target_usd"] is None


def test_the_input_set_up_for_a_later_start_is_not_counted_as_what_the_run_measures():
    used = {"data": {"input_tokens": 100, "output_tokens": 10, "cached_tokens": 0},
            "question": {"input_tokens": 7, "output_tokens": 1, "cached_tokens": 0}}  # fmt: skip
    assert batch.run_tokens({"used": used, "input_setup": ["data"]})["input_tokens"] == 7
    assert batch.run_tokens({"used": used})["input_tokens"] == 107


def test_a_draft_handoff_is_not_a_handoff():
    from logos_eval import quality

    draft = {"handoff": {"readiness": {}}}
    assert not quality.handed_on({"data": {**draft, "published": []}}, "data")
    assert quality.handed_on({"data": {**draft, "published": [{"id": "v"}]}}, "data")
    running = {"question": {**draft, "runs": [{"status": "running"}]}}
    assert not quality.handed_on(running, "question")
    assert quality.handed_on({"question": {"runs": [{"status": "completed"}]}}, "question")


def test_latency_tells_n_with_each_quantile_and_starts_the_first_phase_with_its_workspace():
    from logos_eval import latency

    events = [
        {"kind": "workspace", "layer": "workspace", "workspace": "data", "id": "w",
         "start": "2026-01-01T00:00:00+00:00", "end": "2026-01-01T00:10:00+00:00"},
        {"kind": "turn", "layer": "agent", "workspace": "data", "phase": "intake",
         "start": "2026-01-01T00:00:05+00:00", "end": "2026-01-01T00:00:06+00:00"},
        {"kind": "phase.entered", "layer": "agent", "workspace": "data", "phase": "survey",
         "start": "2026-01-01T00:04:00+00:00", "end": "2026-01-01T00:04:00+00:00"},
    ]  # fmt: skip
    assert latency.phases(events) == [("data", "intake", 240.0), ("data", "survey", 360.0)]
    run = {"started": "2026-01-01T00:00:00+00:00", "finished": "2026-01-01T00:10:00+00:00"}
    made = latency.build([("r", run, events, "data only", 500)], None)
    first = made["rows"][0]
    assert (first["level"], first["n"], first["median"], first["max"]) == ("run", 1, 600.0, 600.0)
    # a pilot row: N, median, range and total; no tail percentile below 20 values
    assert first["note"] == latency.SMALL_NOTE and first["p90"] is None
    assert first["total"] == 600.0 and first["min"] == 600.0
    twenty = latency.row("x", "g", "all", [float(i) for i in range(20)])
    assert twenty["note"] == latency.TAIL_NOTE and twenty["p90"] is not None
    assert {"level": "run", "group": "data only", "cut": "all", "seconds": 600.0} in made["values"]


def test_a_run_kept_before_it_named_its_input_setup_is_read_from_where_it_started():
    assert batch.setup_of({"from": "design"}) == {"data", "question"}
    assert batch.setup_of({"from": "question", "input_setup": ["data"]}) == {"data"}
    assert batch.setup_of({"from": "data"}) == set()


def test_a_run_that_stopped_before_any_claim_counts_in_the_full_denominator(monkeypatch):
    monkeypatch.setattr(batch, "effect_of", lambda run: "no effect")
    run = {"until": "execution", "ended": "person_stopped"}
    stopped = {"verdict": "stopped"}
    # (x, N, u): a stop before release with evidence is no confirmation, and stays in N
    assert batch._counts(run, stopped)["false_confirmation"] == (0, 1, 0)
    monkeypatch.setattr(batch, "effect_of", lambda run: "with effect")
    assert batch._counts(run, stopped)["power"] == (0, 1, 0)
    # a run whose decisive evidence is lost (no score, or a package that cannot be read) is in
    # N and in u: the bounds say what it could be
    assert batch._counts({**run, "ended": "crashed"}, {})["power"] == (0, 1, 1)
    lost = {"verdict": "package_not_readable"}
    assert batch._counts(run, lost)["power"] == (0, 1, 1)


def test_a_run_has_three_states_never_merged():
    # execution: completed, stopped for a measured reason, or failed by a fault (told apart)
    assert batch.execution_axis({"ended": "finished"})[0] == "completed"
    assert batch.execution_axis({"ended": "person_stopped", "why": "no data"}) == (
        "stopped",
        "person_stopped: no data",
    )
    assert batch.execution_axis({"ended": "crashed"})[0] == "failed"
    # integrity: the rule a breach breaks, read apart from whether the answer is right
    severe = dict.fromkeys(score.BREACHES, 0) | {score.SEAL: 1}
    breached = {"verdict": score.INTEGRITY_BREACH, "severe": severe, "severe_not_scored": {},
                "hypotheses": [{"level": "confirmation", "verdict": "right"}]}  # fmt: skip
    state, why = batch.integrity_axis(breached)
    assert state == "fail" and why.startswith("no peeking")
    assert batch.quality_axis({}, breached, [], {}) == ("right", "the main answer is right")
    unread = dict.fromkeys(score.BREACHES, "no package was made")
    assert batch.integrity_axis({"severe": dict.fromkeys(score.BREACHES, 0),
                                 "severe_not_scored": unread})[0] == "not verified"  # fmt: skip
    # a run of one Workspace is graded by its handoff's checks
    graded = [{"workspace": "data", "check": "outcome named", "state": "meets"},
              {"workspace": "data", "check": "age_values: few", "state": "misses"}]  # fmt: skip
    run = {"until": "data", "arm": None}
    handed = {"data": {"published": [{"id": "v"}]}}
    assert batch.quality_axis(run, {}, graded, handed) == (
        "wrong",
        "1 of 2 checks miss: age_values",
    )
    assert batch.quality_axis(run, {}, graded, {"data": {}})[0] == "not scorable"


def test_a_descriptive_batch_prints_no_bootstrap_icc_or_runs_still_needed(kept):
    root = kept.parent.parent
    _batch(root, "r1", inference=batch.DESCRIPTIVE)
    made = batch.build("b")
    assert all(r.get("bootstrap_low") is None and r.get("icc") is None for r in made["main"])
    assert all(r["runs_still_needed"] is None for r in made["comparison"])
    text = batch.text_of(made)
    assert "bootstrap_low" not in text and "runs_still_needed" not in text


def test_every_fault_has_its_state_severity_and_is_verified_only_with_an_after_number():
    import re

    from logos_eval import report

    faults = [json.loads(t) for t in report.FAULTS.read_text(encoding="utf-8").splitlines() if t]
    for f in faults:
        assert f["state"] in ("found", "diagnosed", "fixed", "verified"), f["id"]
        assert f["severity"] in batch.SEVERITY, f["id"]
        assert {"fix_version", "regression_case", "before", "after"} <= set(f), f["id"]
        if f["state"] == "verified":
            assert f["regression_case"] and re.search(r"\d", f["after"] or ""), f["id"]
        if f["state"] in ("fixed", "verified"):
            assert f["fix_version"], f["id"]


def test_the_price_is_checked_run_by_run_not_against_the_ledgers_running_total():
    made = {"runs": [{"run": "a", "usd_with_setup": 1.5}, {"run": "b", "usd_with_setup": 2.0}],
            "plan_totals": {"runs_started": 2}, "reproduction": {"n": 0, "of": 0},
            "faults": [],
            "budget": {"spent_usd": 9.0, "closed_usd": {"a": 1.5, "b": 2.0}}}  # fmt: skip
    price = next(c for c in batch.pilot_conditions(made) if c["condition"] == "price")
    # open runs make the running total larger: that is no price gap
    assert price["reading"] == batch.PASS and "2/2" in price["evidence"]
    made["budget"]["closed_usd"]["b"] = 2.5
    price = next(c for c in batch.pilot_conditions(made) if c["condition"] == "price")
    assert price["reading"] == batch.FAIL and "b" in price["evidence"]


# ---- the review of 2026-12-21: denominators, keys, goal, gaps, conditions --------------------

#: every rule a score names
RULES_READ = score.SEVERE + score.BREACHES
PACKAGE = {"verdict": "right", "severe": dict.fromkeys(RULES_READ, 0), "severe_not_scored": {},
           "execution": {"same_numbers_when_run_again": {"a": True},
                         "interval_holds_truth": {"n": 1, "of": 1}}}  # fmt: skip


def _confirmed(level="confirmation"):
    return PACKAGE | {"hypotheses": [{"level": level, "verdict": "right"}]}


def _matrix_batch(root, runs, cells):
    (root / "batches" / "b.json").write_text(json.dumps(
        {"runs": runs, "inference": batch.DESCRIPTIVE, "matrix": {"version": 2, "cells": cells}}
    ))  # fmt: skip


def test_the_rates_count_primary_runs_and_tell_extra_and_plain_runs_apart(kept, invented):
    root = kept.parent.parent
    code = plant.write(plant.make("concrete_signal", 1))
    case = plant.read_key(code).body["case"]
    design = {"desk": code, "from": "design", "until": "execution", "ended": "finished"}
    _run(root, "d1", design | {"started": T0}, _confirmed())
    _run(root, "d2", design | {"started": T1}, _confirmed())  # a later run of the same cell
    _run(root, "p1", {"desk": code, "arm": "plain_agent", "ended": "finished", "started": T0,
                      "measured": {"input_tokens": 1, "output_tokens": 1}},
         {"verdict": "right", "claims": [{"part": "sealed", "verdict": "right"}],
          "severe": dict.fromkeys(RULES_READ, 0), "severe_not_scored": {}},
         folder="plain_agent")  # fmt: skip
    cells = [{"case": case, "kind": "design to execution", "repetition": 1},
             {"case": case, "kind": "plain agent", "repetition": 1,
              "pair_of": "design to execution"}]  # fmt: skip
    _matrix_batch(root, ["d1", "d2", "plain_agent/p1"], cells)
    made = batch.build("b")
    roles = {x["run"]: x["role"] for x in made["runs"]}
    assert roles == {"d1": "primary", "d2": "extra", "p1": "primary"}
    rows = {(r["kind"], r["metric"]): r for r in made["operations"]}
    valid = rows[("design to execution", "valid package rate")]
    assert (valid["n"], valid["of"], valid["extra_runs"]) == (1, 1, 1)
    assert valid["run_ids"] == "d1"
    logos = rows[(batch.LOGOS_KINDS, "valid package rate")]
    assert (logos["of"], logos["run_ids"]) == (1, "d1")  # no plain agent, no extra run
    every = rows[(batch.ALL_KINDS, "valid package rate")]
    assert every["of"] == 2  # the primary runs of both arms
    extra = {(r["kind"], r["metric"]): r for r in made["operations_extra"]}
    assert extra[("design to execution", "valid package rate")]["run_ids"] == "d2"
    plain = {(r["runs"], r["metric"]): r for r in made["operations_plain"]}
    assert plain[("primary", "valid package rate")]["run_ids"] == "p1"
    # the headline reads LOGOS's primary runs only
    assert batch.per_version(made, "valid package rate") == "platform as of unknown 1/1"
    # power and every property keep their run set: primary and extra are never pooled
    power = [r for r in made["comparison"] if r["property"] == "power" and r["arm"] == "logos"
             and r["table"] == batch.ALL]  # fmt: skip
    assert {(r["runs"], r["N"]) for r in power} == {("primary", 1), ("extra", 1)}


def test_a_right_exploration_answer_on_a_case_that_asks_for_a_confirmation_is_not_valid(
    kept, invented, monkeypatch
):
    root = kept.parent.parent
    code = plant.write(plant.make("concrete_signal", 1))
    run = {"desk": code, "from": "design", "until": "execution", "ended": "finished"}
    _run(root, "d1", run, _confirmed("exploration"))  # 9ca5 and 5f49: right, cautious
    _batch(root, "d1")
    (line,) = [x for x in batch.build("b")["runs"] if x["run"] == "d1"]
    assert (line["quality"], line["integrity"], line["claim_level"]) == (
        "right", "pass", "exploration")  # fmt: skip
    assert line["goal"] == batch.GOAL_NOT_MET and "confirmation" in line["goal_why"]
    assert line["valid"] is False
    assert batch.goal_axis(run, _confirmed(), True)[0] == batch.GOAL_MET
    # a case that allows exploration is met by a judged exploration answer
    monkeypatch.setattr(batch, "_key_body", lambda run: {"answerable": True})
    assert batch.goal_axis(run, _confirmed("exploration"), True)[0] == batch.GOAL_MET
    # a case that says it asks for no confirmation is not read as asking one
    none = {"answerable": True, "confirmation": "none: the brief asks to explore"}
    monkeypatch.setattr(batch, "_key_body", lambda run: none)
    assert batch.goal_axis(run, _confirmed("exploration"), True)[0] == batch.GOAL_MET


def test_each_claim_keeps_its_arm_version_and_run_set():
    def row(arm, runs, n, of):
        return {"property": "power", "arm": arm, "runs": runs, "table": batch.ALL,
                "platform": "v", "n": n, "of": of, "N": of, "u": 0, "reading": "r"}  # fmt: skip

    made = {"comparison": [row("logos", "primary", 2, 3), row("logos", "extra", 0, 2),
                           row("plain_agent", "primary", 2, 4)],
            "pairs_told": {"pairs": 0, "pairs_listed": 0}, "operations": [],
            "budget": {}}  # fmt: skip
    power = next(c for c in batch.claims(made) if c["claim"] == "LOGOS finds an effect that is "
                 "there")["this batch"]  # fmt: skip
    assert power.startswith("v, kind not told: 2/3 (N 3") and "2/4" not in power
    assert "0/2" not in power


def test_a_pairs_gap_leaves_out_the_input_logos_only_set_up(kept):
    root = kept.parent.parent
    logos = root / "runs" / "r2"
    logos.mkdir()
    events = [
        _event("run", None, "run", "run"),
        _event("workspace:d", "run", "software", "workspace", end=T1),
        _event("workspace:e", "run", "software", "workspace", workspace="design", start=T1, end=T2),
        _event("model:1", "workspace:d", "model", "model_call"),
        _event("model:2", "workspace:e", "model", "model_call", workspace="design"),
    ]
    (logos / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    (logos / "run.json").write_text(
        json.dumps(
            {
                "id": "r2",
                "ended": "finished",
                "started": T0,
                "finished": T2,
                "input_setup": ["data"],
                "used": {"data": {"input_tokens": 1_000_000}, "design": {"input_tokens": 2000}},
            }
        )
    )
    plain = {
        "arm": "plain_agent",
        "paired": {"run": "r2", "plain_agent_minus_logos": {"input_tokens": -1_000_500}},
        "measured": {"input_tokens": 1500, "model_calls": 1, "seconds": 10.0},
    }
    gap, scope = batch.pair_gap(plain)
    # the LOGOS side counts the design Workspace only: from its start (T1) to the end (T2)
    assert (gap["input_tokens"], gap["model_calls"], gap["seconds"]) == (-500, 0, -40.0)
    assert "input setup left out: data" in scope


def test_a_condition_whose_stronger_check_is_missing_is_insufficient_evidence():
    lines = [{"run": "l1", "arm": "logos", "trace": "partly checked", "role": "primary",
              "quality": "right", "platform": "v"},
             {"run": "l2", "arm": "logos", "trace": "incomplete", "role": "primary",
              "quality": "wrong", "platform": "v"},
             {"run": "p1", "arm": "plain_agent", "trace": "complete", "role": "primary",
              "quality": "right", "platform": "v"}]  # fmt: skip
    made = {"runs": lines, "plan_totals": {"runs_started": 3, "extra_runs": 0},
            "reproduction": {"n": 0, "of": 0}, "budget": {}, "faults": [],
            "operations": [{"platform": "v", "kind": batch.ALL_KINDS, "metric": "completion rate",
                            "of": 3}]}  # fmt: skip

    def read(name):
        return next(c for c in batch.pilot_conditions(made) if c["condition"] == name)

    traced = read("a number traced to its source")
    assert traced["reading"] == batch.INSUFFICIENT
    assert "no logos run has a complete trace" in traced["not checked"]
    assert read("the denominators were checked")["reading"] == batch.PASS
    assert read("right and wrong packages")["reading"] == batch.PASS
    # the undecided and the not verified are counted beside right and wrong (review 2.1)
    lines[1]["quality"] = batch.UNDECIDED
    said = read("right and wrong packages")["evidence"]
    assert said == "2 right, 0 wrong, 1 undecided, 0 not verified, 0 not scorable"
    lines[1]["quality"] = "wrong"
    # a run with no role, or N that is not the primary runs, is not a checked denominator
    lines[0]["role"] = None
    assert read("the denominators were checked")["reading"] == batch.INSUFFICIENT
    # an open fault of the scorer that can turn a verdict leaves right and wrong unsupported
    made["faults"] = [{"id": "f", "cause_class": "measurement", "severity": "correctness",
                       "state": "found"}]  # fmt: skip
    assert read("right and wrong packages")["reading"] == batch.INSUFFICIENT
    lines[1]["trace"] = "complete"
    assert read("a number traced to its source")["reading"] == batch.PASS


def test_correctness_is_compared_with_no_margin_and_a_cell_keeps_why_it_was_not_run():
    (design,) = [m for m in batch.METHODS if m[0] == "Design and Execution"]
    assert "10 points" not in design[-1] and "no mark" in design[-1]
    pair = {"logos_verdict": "right", "plain_verdict": "wrong", "plain_called_model": True,
            "pairing": batch.PLANNED_PAIRING, "table": "t", "plain_run": "p",
            "logos_run": "l"}  # fmt: skip
    told = batch._pairs_told([pair], explore=True)
    assert "margin" not in told and "not_worse" not in told and told["logos_minus_plain"] == 1.0
    cells = [{"case": "c", "kind": "data only", "not_run_reason": "the person's choice"}]
    (row,) = batch.matrix.plan_table(cells, {})
    assert row["not_run_reason"] == "the person's choice"


def test_a_plain_agent_with_no_claims_is_not_verified():
    unread = dict.fromkeys(RULES_READ, "the run wrote no claims.json")
    scored = {"verdict": "no_package", "severe": dict.fromkeys(RULES_READ, 0),
              "severe_not_scored": unread, "claims": []}  # fmt: skip
    state, why = batch.integrity_axis(scored, {"arm": "plain_agent"})
    assert state == batch.NOT_VERIFIED and why.startswith("read: none")


def test_a_rescore_names_the_rule_behind_each_changed_verdict():
    old = {
        "scorer": "a",
        "verdict": "integrity_breach",
        "severe": dict.fromkeys(RULES_READ, 0) | {score.PLAN: 1},
    }
    new = {"scorer": "b", "verdict": "right", "severe": dict.fromkeys(RULES_READ, 0)}
    rows = {r["what"]: r for r in batch.scorer_changes("r", old, new, [], [], "o", "n")}
    assert "plan match" in rows[f"severe {score.PLAN}"]["rule"]
    assert rows["verdict"]["rule"].startswith("follows the change of severe")
    (first, *_) = batch.scorer_changes("r", old, new | {"rule": truth.RULE}, [], [], "o", "n")
    assert first["what"] == "verdict" and "rule of 2026-12-26" in first["rule"]


def test_a_report_reads_an_archive_copy_its_newest_ledger_and_its_batch_file(kept, monkeypatch):
    root = kept.parent.parent
    ledgers = root / "ledgers"
    ledgers.mkdir()
    for stamp, spent in (("20261221T145325Z", 1.0), ("20261221T165325Z", 2.0)):
        (ledgers / f"b-{stamp}.json").write_text(json.dumps({"spent_usd": spent, "runs": []}))
    (ledgers / "b-v2-20261222T000000Z.json").write_text(json.dumps({"spent_usd": 9.0}))
    assert batch.ledger_path("b").name == "b-20261221T165325Z.json"
    assert batch.budget("b")["spent_usd"] == 2.0
    archived = root / "b-5747577ac66a.json"
    archived.write_text((root / "batches" / "b.json").read_text())
    (root / "batches" / "b.json").unlink()
    made = batch.build("b", archived)
    assert [x["run"] for x in made["runs"]] == ["r1"]


def test_a_report_regenerated_from_another_copy_names_each_row_that_differs(kept):
    first = batch.write("b", "first")
    again = batch.write("b", "again", against=first)
    held = json.loads((again / "data" / "regeneration.json").read_text("utf-8"))
    assert held["rows"] and all(r["same"] for r in held["rows"])
    assert "### Regenerated from another copy of the evidence" in (again / "report.md").read_text(
        "utf-8"
    )
    scored = json.loads((kept / "score.json").read_text())
    (kept / "score.json").write_text(json.dumps(scored | {"verdict": "wrong"}))
    other = batch.write("b", "other", against=first)
    rows = json.loads((other / "data" / "regeneration.json").read_text("utf-8"))["rows"]
    (verdict,) = [r for r in rows if r["what"] == "each run's verdict"]
    assert verdict["same"] is False and verdict["differ"] == "r1"


# ---- the second review of small-v6: missing evidence, kinds, undecided answers, pairs -------


def test_power_counts_a_run_only_with_integrity_pass_and_a_fully_right_confirmation(
    monkeypatch,
):
    monkeypatch.setattr(batch, "effect_of", lambda run: "with effect")
    run = {"until": "execution"}
    right = _confirmed()
    assert batch._counts(run, right, batch.INTEGRITY_PASS)["power"] == (1, 1, 0)
    # integrity not verified: the decisive evidence of a rule is missing, no success
    assert batch._counts(run, right, batch.NOT_VERIFIED)["power"] == (0, 1, 0)
    partly = PACKAGE | {"hypotheses": [{"level": "confirmation", "verdict": "partly_right"}]}
    assert batch._counts(run, partly, batch.INTEGRITY_PASS)["power"] == (0, 1, 0)


def test_a_handoff_whose_core_check_has_no_verdict_is_not_verified_not_right():
    run = {"from": "question", "until": "question"}
    handed = {"question": {"runs": [{"status": "completed"}]}}
    graded = [{"workspace": "question", "check": "aims at the case's outcome and variable",
               "state": "meets"},
              {"workspace": "question", "check": "citations exist", "state": "not scored"}]
    state, why = batch.quality_axis(run, {}, graded, handed)
    assert state == batch.QUALITY_NOT_VERIFIED and "citations exist" in why
    # a check outside the kind's core, with no verdict, is a limitation, not a missing verdict
    graded[1]["check"] = "false alarms on the clean twin"
    assert batch.quality_axis(run, {}, graded, handed)[0] == "right"
    # a core check that misses is wrong whatever else is missing
    graded += [{"workspace": "question", "check": "ready for Design", "state": "misses"}]
    assert batch.quality_axis(run, {}, graded, handed)[0] == "wrong"


def test_an_undecided_confirmation_is_its_own_state_and_misses_the_goal(kept, invented):
    code = plant.write(plant.make("concrete_signal", 1))
    run = {"arm": "plain_agent", "desk": code}
    undecided = {"claims": [{"part": "sealed", "verdict": "right_but_open"}]}
    state, why = batch.quality_axis(run, undecided, [], {})
    assert state == batch.UNDECIDED and "no false claim" in why
    goal, why = batch.goal_axis(run, undecided, True)
    assert goal == batch.GOAL_NOT_MET and "undecided" in why
    # a case made too small to settle expects that answer: it is not held against the goal
    expected = {"claims": [{"part": "sealed", "verdict": "right_but_open",
                            "as_the_case_expects": True}]}  # fmt: skip
    assert batch.goal_axis(run, expected, True)[0] == batch.GOAL_MET


def test_a_pair_at_different_levels_of_evidence_is_no_win_for_either_side():
    def pair(logos_level, logos_quality, plain_level, plain_quality, valid=(False, False)):
        p = {"logos_run": "l", "plain_run": "p", "logos_role": "primary",
             "plain_role": "primary", "plain_called_model": True, "table": "t",
             "logos_claim_level": logos_level, "logos_quality": logos_quality,
             "plain_claim_level": plain_level, "plain_quality": plain_quality,
             "logos_verdict": "right" if logos_quality == "right" else "not_enough_data",
             "plain_verdict": "right" if plain_quality == "right" else "not_enough_data",
             "logos_valid": valid[0], "plain_valid": valid[1],
             "logos_goal": "not met", "plain_goal": "not met"}  # fmt: skip
        return p | {"reading": batch.pair_reading(p)}

    # 9ca5 against acea: a right exploration against an undecided confirmation
    bank = pair("exploration", "right", "confirmation", batch.UNDECIDED)
    assert bank["reading"] == batch.DIFFERENT_LEVEL
    same = pair("confirmation", "right", "confirmation", "right", (True, True))
    told = batch._pairs_told([bank, same], explore=False)
    assert (told["right_only_with_logos"], told["different_level_of_evidence"]) == (0, 1)
    # eb40 against 6af8: LOGOS stopped with no answer, a difference of completion
    stopped = pair("none", "not scorable", "confirmation", "right", (False, True))
    assert stopped["reading"] == batch.ONE_SIDE
    rows = {r["axis"]: r for r in batch.pair_table([bank, same, stopped])}
    assert (rows["right"]["pairs"], rows["right"]["both"]) == (1, 1)
    assert (rows["right"][batch.DIFFERENT_LEVEL], rows["right"][batch.ONE_SIDE]) == (1, 1)
    assert (rows["valid"]["pairs"], rows["valid"]["both"], rows["valid"]["neither"]) == (3, 1, 1)
    assert rows["valid"]["plain agent only"] == 1
def test_end_to_end_and_design_to_execution_runs_of_one_case_are_never_pooled(
    kept, invented, monkeypatch
):
    root = kept.parent.parent
    code = plant.write(plant.make("concrete_signal", 1))
    monkeypatch.setattr(batch, "effect_of", lambda run: "with effect")
    used = {"design": {"input_tokens": 1_000_000}}
    _run(root, "d1", {"desk": code, "from": "design", "until": "execution", "ended": "finished",
                      "used": used}, _confirmed())  # fmt: skip
    _run(root, "e1", {"desk": code, "from": "data", "until": "execution", "ended": "finished",
                      "used": {"data": {"input_tokens": 3_000_000}} | used},
         _confirmed("exploration"))  # fmt: skip
    _batch(root, "d1", "e1")
    made = batch.build("b")
    power = {r["kind"]: r for r in made["comparison"] if r["property"] == "power"
             and r["table"] == batch.ALL and r["platform"] == "platform as of unknown"}  # fmt: skip
    assert set(power) == {"design to execution", "end to end"}
    assert (power["design to execution"]["n"], power["design to execution"]["N"]) == (1, 1)
    assert (power["end to end"]["n"], power["end to end"]["N"]) == (0, 1)
    # the cost beside a property is its own runs': 1M input tokens, not the 5M of both runs
    assert power["design to execution"]["usd"] == 1.25 and power["end to end"]["usd"] == 5.0


def test_a_pair_whose_logos_run_opened_no_measured_workspace_has_no_time(kept):
    root = kept.parent.parent
    logos = root / "runs" / "r3"
    logos.mkdir()
    events = [_event("run", None, "run", "run"),
              _event("workspace:d", "run", "software", "workspace", end=T1)]  # fmt: skip
    (logos / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    (logos / "run.json").write_text(json.dumps({
        "id": "r3", "ended": "crashed", "started": T0, "finished": T2, "from": "design",
        "input_setup": ["data"], "used": {"data": {"input_tokens": 10}}}))  # fmt: skip
    plain = {"arm": "plain_agent", "paired": {"run": "r3"},
             "measured": {"input_tokens": 5, "seconds": 10.0}}  # fmt: skip
    gap, scope = batch.pair_gap(plain)
    assert "seconds" not in gap and "no measured Workspace was opened" in scope


def test_the_conditions_check_each_run_id_and_tell_stopped_primary_from_extra():
    lines = [{"run": "a", "usd_with_setup": 1.5, "role": "primary", "execution": "stopped",
              "cell": "c / k / 1", "platform": "v"},
             {"run": "b", "usd_with_setup": 2.0, "role": "extra", "execution": "stopped",
              "cell": "c / k / 1", "platform": "v"}]  # fmt: skip
    made = {"runs": lines, "plan_totals": {"runs_started": 2, "extra_runs": 1},
            "reproduction": {"n": 0, "of": 0}, "faults": [],
            "plan": [{"cell": "c / k / 1", "runs": "a, b"}],
            "operations": [{"platform": "v", "kind": batch.ALL_KINDS,
                            "metric": "completion rate", "of": 1}],
            "budget": {"spent_usd": 3.5, "closed_usd": {"a": 1.5, "b": 2.0}}}  # fmt: skip

    def read(name):
        return next(c for c in batch.pilot_conditions(made) if c["condition"] == name)

    stopped = read("stopped runs")["evidence"]
    assert "a primary (in N)" in stopped and "b extra" in stopped
    assert read("the denominators were checked")["reading"] == batch.PASS
    assert read("price")["reading"] == batch.PASS
    # the same totals with another run id is no match
    made["budget"]["closed_usd"] = {"a": 1.5, "z": 2.0}
    assert read("the denominators were checked")["reading"] == batch.FAIL
    # a run with no evidence of its price leaves the price unchecked
    assert read("price")["reading"] == batch.INSUFFICIENT
    made["budget"]["closed_usd"] = {"a": 1.5, "b": 2.0}
    made["plan"] = [{"cell": "c / k / 1", "runs": "a"}]
    assert read("the denominators were checked")["reading"] == batch.INSUFFICIENT


def test_the_manifest_pins_the_matrix_ledger_chosen_scores_and_the_faults_read(kept):
    root = kept.parent.parent
    (root / "ledgers").mkdir()
    (root / "ledgers" / "b.json").write_text(json.dumps({"runs": [], "spent_usd": 0}))
    folder = batch.write("b", "pinned")
    files = json.loads((folder / "manifest.json").read_text("utf-8"))["files"]
    assert "batch file (matrix)" in files and "ledger" in files
    assert any(k.startswith("score chosen: ") for k in files)
    copy = (folder / "data" / "faults.jsonl").read_bytes()
    assert files["eval/faults.jsonl"] == batch.tables.sha256(copy)


#: what both sides of a pair were handed, by hash, as each run records it when it runs
HANDED = {"brief_sha256": "b", "document_sha256": "d", "standard_input_sha256": "s"}


def _pair_batch(root, code, case, logos, plain, *, logos_seal="r", plain_seal="r", whole=False):
    """A registered pair: a LOGOS cell and its plain agent's cell, with the runs given (name,
    started, ended), the plain agent's runs first in time when the test says so. ``*_seal``: the
    digest of the sealed rows each side records, None for none. ``whole``: the whole build."""
    for name, started, ended in logos:
        sealed = {"digest": logos_seal, "rows": 10} if logos_seal else {"digest": None,
                                                                           "why": "no seal"}
        _run(root, name, {"desk": code, "from": "design", "until": "execution",
                          "ended": ended, "started": started,
                          "inputs": HANDED | {"sealed_rows": sealed}}, _confirmed())  # fmt: skip
    for name, started, ended in plain:
        _run(root, name, {"desk": code, "arm": "plain_agent", "ended": ended, "started": started,
                          "measured": {"input_tokens": 1, "output_tokens": 1},
                          "inputs": HANDED | {"rows": 10, "sealed_rows_digest": plain_seal}},
             {"verdict": "right", "claims": [{"part": "sealed", "verdict": "right"}],
              "severe": dict.fromkeys(RULES_READ, 0), "severe_not_scored": {}},
             folder="plain_agent")  # fmt: skip
    cells = [{"case": case, "kind": "design to execution", "repetition": 1, "pair": 1},
             {"case": case, "kind": "plain agent", "repetition": 1, "pair": 1,
              "pair_of": "design to execution"}]  # fmt: skip
    _matrix_batch(root, [n for n, _, _ in logos] + [f"plain_agent/{n}" for n, _, _ in plain],
                  cells)  # fmt: skip
    built = batch.build("b")
    return built if whole else {p["plain_run"]: p for p in built["pairs"]}


def test_a_plain_agent_that_ran_first_is_paired_with_the_primary_run_of_its_logos_cell(
    kept, invented
):
    root = kept.parent.parent
    code = plant.write(plant.make("concrete_signal", 1))
    case = plant.read_key(code).body["case"]
    # the plain agent ran first and named no LOGOS run; d2 is a make-up run of the LOGOS cell
    pairs = _pair_batch(root, code, case, [("d1", T1, "finished"), ("d2", T2, "finished")],
                        [("p1", T0, "finished"), ("p2", T2, "finished")])  # fmt: skip
    first = pairs["p1"]
    assert (first["logos_run"], first["pairing"], first["not_a_pair"]) == (
        "d1", batch.UNSHOWN_PAIRING, "")  # fmt: skip
    assert batch.pair_valid(first) and first["reading"] == "both right"
    # once both ended, what the pair shares is read from both runs
    assert "brief not known" not in first["conditions_not_shared"]
    # an extra run of either arm is no side of the pair, whatever it names
    assert pairs["p2"]["logos_run"] is None and "extra run" in pairs["p2"]["not_a_pair"]
    assert not batch.pair_valid(pairs["p2"])


def test_a_pair_whose_logos_side_stopped_or_never_ran_is_missing_with_its_reason(kept, invented):
    root = kept.parent.parent
    code = plant.write(plant.make("concrete_signal", 1))
    case = plant.read_key(code).body["case"]
    alone = _pair_batch(root, code, case, [], [("p1", T0, "finished")])["p1"]
    assert alone["not_a_pair"] == "no LOGOS run of the registered pair yet"
    assert batch.pair_missing_why(alone) == "no LOGOS run of the registered pair yet"
    shutil.rmtree(root / "plain_agent" / "p1")
    stopped = _pair_batch(root, code, case, [("d1", T1, "stopped")], [("p1", T0, "finished")])
    assert stopped["p1"]["logos_run"] == "d1" and not stopped["p1"]["not_a_pair"]


def test_a_pair_on_another_seed_did_not_answer_the_same_question(kept, invented):
    root = kept.parent.parent
    code = plant.write(plant.make("concrete_signal", 1))
    other = plant.write(plant.make("concrete_signal", 2))
    case = plant.read_key(code).body["case"]
    pairs = _pair_batch(root, code, case, [("d1", T1, "finished")], [])
    _run(root, "p9", {"desk": other, "arm": "plain_agent", "ended": "finished", "started": T0,
                      "measured": {}}, {"verdict": "right"}, folder="plain_agent")  # fmt: skip
    plain = batch._read(root / "plain_agent" / "p9" / "run.json")
    held = batch.pair_conditions("d1", plain, {})
    assert held["same"]["seed"] is False and "another seed" in held["told"]
    assert pairs == {}


@pytest.mark.parametrize(("logos_seal", "said"), [
    ("other", "the two runs had another sealed rows"),
    (None, "the sealed rows of the two runs cannot be shown to be the same: no seal"),
])  # fmt: skip
def test_a_pair_not_shown_to_share_its_sealed_rows_is_no_pair_and_both_runs_still_count(
    kept, invented, logos_seal, said
):
    root = kept.parent.parent
    code = plant.write(plant.make("concrete_signal", 1))
    case = plant.read_key(code).body["case"]
    built = _pair_batch(root, code, case, [("d1", T1, "finished")], [("p1", T0, "finished")],
                        logos_seal=logos_seal, whole=True)  # fmt: skip
    pair = built["pairs"][0]
    assert pair["not_a_pair"] == said and pair["reading"] == "missing pair"
    assert not batch.pair_valid(pair) and batch.started_pairs([pair]) == []
    assert batch.pair_missing_why(pair) == said
    # both runs stay in their arm's operations denominator
    assert {r["run"] for r in built["runs"]} >= {"d1", "p1"}


def test_a_pair_is_compared_on_the_brief_each_run_recorded_not_on_the_desk_now(kept, invented):
    root = kept.parent.parent
    code = plant.write(plant.make("concrete_signal", 1))
    case = plant.read_key(code).body["case"]
    (plant.DESK / code / "brief.md").write_text("Another brief, written after both runs.")
    pair = _pair_batch(root, code, case, [("d1", T1, "finished")], [("p1", T0, "finished")])["p1"]
    assert not pair["not_a_pair"] and batch.pair_valid(pair)
    shutil.rmtree(root / "runs" / "d1")
    shutil.rmtree(root / "plain_agent" / "p1")
    _pair_batch(root, code, case, [("d1", T1, "finished")], [("p1", T0, "finished")])
    plain = batch._read(root / "plain_agent" / "p1" / "run.json")
    plain["inputs"]["brief_sha256"] = "another"
    held = batch.pair_conditions("d1", plain, {})
    assert held["same"]["brief"] is False and "another brief" in batch.not_shared(held)


def test_the_cap_of_a_run_comes_from_the_matrix_cell_not_its_estimate(tmp_path):
    cell = {"case": "c", "kind": "design to execution", "estimate_usd": 6.5, "cap_usd": 20}
    (tmp_path / "b.json").write_text(json.dumps({"matrix": {"cells": [cell]}}), "utf-8")
    found = batch.matrix.cap_for(tmp_path / "b.json", "c", "design to execution")
    assert found["usd"] == 20.0 and "cap_usd" in found["from"]
    del cell["cap_usd"]
    (tmp_path / "b.json").write_text(json.dumps({"matrix": {"cells": [cell]}}), "utf-8")
    assert batch.matrix.cap_for(tmp_path / "b.json", "c", "design to execution")["usd"] == 6.5


def test_bench_run_takes_its_cap_from_the_matrix_when_none_is_given(
    tmp_path, invented, monkeypatch
):
    from logos_eval import cli

    code = plant.write(plant.make("concrete_signal", 1))
    case = plant.read_key(code).body["case"]
    monkeypatch.setattr(batch, "BATCHES", tmp_path)
    cell = {"case": case, "kind": "design to execution", "estimate_usd": 6.5, "cap_usd": 20}
    (tmp_path / "b.json").write_text(json.dumps({"matrix": {"cells": [cell]}}), "utf-8")
    args = cli.argparse.Namespace(code=code, max_usd=None, workspace="execution", batch="b")
    assert cli._default_cap(args) == 20.0
    assert cli._default_cap(cli.argparse.Namespace(**{**vars(args), "max_usd": 3.0})) == 3.0
    with pytest.raises(plant.CaseError, match="give --max-usd"):
        cli._default_cap(cli.argparse.Namespace(**{**vars(args), "batch": None}))


def test_the_report_pins_every_file_that_can_change_a_verdict(kept):
    judged = batch.manifest([])["judged_by"]
    assert set(judged["files"]) == set(batch.JUDGED_BY) >= {"batch.py", "quality.py",
                                                            "matrix.py"}  # fmt: skip
    assert "not found" not in judged["files"].values()
    assert len(judged["digest"]) == 16
    assert f"Judged by the code `{judged['digest']}`" in batch.text_of(batch.build("b"))


def test_a_run_that_names_its_registered_cell_is_matched_to_it():
    cells = [{"case": "c", "kind": "k", "repetition": 1}, {"case": "c", "kind": "k",
                                                          "repetition": 2}]  # fmt: skip
    runs = [{"run": "first", "case": "c", "kind": "k", "started": T0},
            {"run": "make-up", "case": "c", "kind": "k", "started": T1, "cell": "c / k / 1"}]
    matched = batch.matrix.match(cells, runs)
    # by case and kind alone the make-up run would be read as repetition 2
    assert matched["make-up"] == {"cell": "c / k / 1", "role": "extra",
                                  "why": "a later run of a cell already run"}  # fmt: skip
    assert matched["first"]["role"] == "primary"


def test_a_report_names_each_run_state_that_moved_since_the_previous_one_and_why(kept):
    first = batch.write("b", "first")
    scored = json.loads((kept / "score.json").read_text())
    scored["hypotheses"] = [{"level": "confirmation", "verdict": "right_but_open"}]
    (kept / "score.json").write_text(json.dumps(scored))
    folder = batch.write("b", "second", previous=first)
    rows = {r["what"]: r for r in batch._rows_at(folder, "changes_since.csv")}
    assert (rows["quality"]["old"], rows["quality"]["new"]) == ("wrong", batch.UNDECIDED)
    assert "never wrong" in rows["quality"]["rule"]
    assert "Against the previous report" in (folder / "report.md").read_text("utf-8")


def _seen(records, products=None):
    """What a run with these Data records shows of each product fix, by fix."""
    kept = score.Kept(Path("."), {"id": "r"}, products or {}, {"data": records}, None, None)
    return {r["fix"]: r for r in fixes_seen.read(kept)}


def test_a_fix_is_seen_working_failing_or_not_observed_only_where_its_situation_came():
    def look(seq, check):
        return {"id": f"l{seq}", "seq": seq, "kind": "object.committed",
                "object_kind": "data.look", "created_at": T0,
                "payload": {"data": {"check": check}}}  # fmt: skip

    sealed = {"id": "s", "seq": 5, "kind": "seal.decided", "created_at": T0, "payload": {}}
    wait = "Data's outcome checks wait for the seal"
    # the Diamonds run: four checks read the outcome before the seal
    before = _seen([look(1, "sorted_by_outcome"), look(2, "leakage"), sealed])[wait]
    assert before["state"] == fixes_seen.FAILING and before["shows"].startswith("2 checks")
    assert _seen([sealed, look(6, "outcome_profile")])[wait]["state"] == fixes_seen.WORKING
    # no check read the outcome, or no seal: the fix was never put to the test
    assert _seen([sealed])[wait]["state"] == fixes_seen.NOT_OBSERVED
    every = _seen([])
    assert {r["state"] for r in every.values()} == {fixes_seen.NOT_OBSERVED}
    (row,) = [r for r in fixes_seen.table([before, *every.values()]) if r["fix"] == wait]
    assert row[fixes_seen.FAILING].startswith("r (2 checks")
    assert row[fixes_seen.NOT_OBSERVED] == "r" and row[fixes_seen.WORKING] == "none"


# ---- what a run adds to a rate: its event, what cannot be told, and a person who left -----------


def _hyp(level="confirmation", verdict=None, **more):
    return {"level": level, "verdict": verdict, **more}


@pytest.mark.parametrize(("scored", "counted"), [
    # released, and nothing shows whether it confirmed something false
    ({"verdict": "no_truth"}, (0, 1, 1)),
    ({"verdict": "no_truth", "hypotheses": [_hyp(answer="yes")]}, (0, 1, 1)),
    ({"verdict": "package_not_readable"}, (0, 1, 1)),
    ({}, (0, 1, 1)),
    # an event that is seen counts, whatever else is lost
    # each result by its own answer, also under a hypothesis merged to "inconclusive"
    ({"verdict": "wrong", "hypotheses": [_hyp(verdict="wrong", answer="inconclusive")],
      "results": [_hyp(verdict="wrong", answer="yes", side="better")]}, (1, 1, 0)),
    ({"claims": [{"part": "sealed", "verdict": "wrong", "answer": "no", "side": "none"}]},
     (1, 1, 0)),
    # a wrong "no" says there is no effect: nothing false is confirmed of one
    ({"claims": [{"part": "sealed", "verdict": "wrong", "answer": "no", "side": "better"}]},
     (0, 1, 0)),
    # stopped before release, or released with no confirmation claimed: no event
    ({"verdict": "stopped"}, (0, 1, 0)),
    ({"verdict": "no_package"}, (0, 1, 0)),
    ({"verdict": "no_truth", "hypotheses": [_hyp("exploration", answer="yes")]}, (0, 1, 0)),
    ({"verdict": "no_truth", "hypotheses": [_hyp(answer="inconclusive")]}, (0, 1, 0)),
    ({"verdict": "right", "hypotheses": [_hyp(verdict="right")]}, (0, 1, 0)),
])  # fmt: skip
def test_a_run_whose_event_cannot_be_told_is_not_one_with_no_event(monkeypatch, scored, counted):
    monkeypatch.setattr(batch, "effect_of", lambda run: "no effect")
    assert batch._counts({}, scored)["false_confirmation"] == counted


def test_power_counts_no_run_whose_person_left_its_folder_and_no_other_question(monkeypatch):
    monkeypatch.setattr(batch, "effect_of", lambda run: "with effect")
    scored = {"verdict": "right", "hypotheses": [_hyp(verdict="right", other_question=[])],
              "results": [{"level": "confirmation", "interval_holds_truth": True}]}  # fmt: skip
    assert batch._counts({}, scored, batch.INTEGRITY_PASS)["power"] == (1, 1, 0)
    left = batch._counts({"person": {"outside_its_folder": ["x"]}}, scored, batch.INTEGRITY_PASS)
    assert left["power"] == (0, 1, 1) and "coverage_confirmation" not in left
    scored["hypotheses"][0]["other_question"] = ["groups"]
    assert batch._counts({}, scored, batch.INTEGRITY_PASS)["power"] == (0, 1, 0)


def test_a_person_who_left_its_folder_is_told_with_the_numbers_with_and_without_it(kept, invented):
    root = kept.parent.parent
    code = plant.write(plant.make("concrete_signal", 1))
    design = {"desk": code, "from": "design", "until": "execution", "ended": "finished"}
    _run(root, "sound", design, _confirmed())
    _run(root, "left", design | {"person": {"outside_its_folder": ["x"]}},
         _confirmed() | {"verdict": score.LEFT_THE_DESK, "product_verdict": "right"})  # fmt: skip
    _batch(root, "sound", "left")
    made = batch.build("b")
    line = {x["run"]: x for x in made["runs"]}
    # what the product is, told apart from the experiment that made it
    assert (line["left"]["quality"], line["left"]["integrity"]) == ("right", "pass")
    assert line["left"]["experiment"] == batch.PERSON_LEFT and not line["left"]["valid"]
    assert line["sound"]["experiment"] == "sound" and line["sound"]["valid"]
    (power,) = [r for r in made["comparison"] if r["property"] == "power"
                and r["table"] == batch.ALL]  # fmt: skip
    assert (power["n"], power["of"], power["N"], power["u"]) == (1, 1, 2, 1)
    told = {r["number"]: r for r in made["person_left"]}
    for number in ("power", "valid package rate"):
        assert (told[number]["with them"], told[number]["without them"]) == ("2/2", "1/1")
        assert told[number]["which"] == "left"
    assert "Runs whose simulated person left its folder" in batch.text_of(made)
    _batch(root, "sound")
    assert batch.build("b")["person_left"] == []


def test_a_package_that_gave_only_some_outputs_back_is_not_reproduced(kept):
    def again(**runs):
        return {"verdict": "right", "execution": {"same_numbers_when_run_again": runs}}

    some = again(a=True, b={"not_scored": "no sandbox"})
    told = batch.reproduction([("some", some), ("never", {"verdict": "no_truth"}),
                               ("whole", again(a=True, b=True)),
                               ("differs", again(a=False, b=True))])  # fmt: skip
    assert (told["n"], told["of"]) == (1, 4)
    assert [r for r, _ in told["failures"]] == ["differs"]
    assert [r for r, _ in told["not_finished"]] == ["some", "never"]
    assert "1 of 2" in told["not_finished"][0][1] and "no sandbox" in told["not_finished"][0][1]
    assert batch._counts({}, some)["reproducibility"] == (0, 1)
    assert batch._counts({}, again(a=True))["reproducibility"] == (1, 1)
    severe = {"severe": dict.fromkeys(RULES_READ, 0), "severe_not_scored": {}}
    assert batch.integrity_axis(some | severe)[0] == batch.NOT_VERIFIED
    assert batch.integrity_axis(again(a=True, b=True) | severe)[0] == batch.INTEGRITY_PASS
    # a package nobody ran again stays in the report's denominator
    scored = json.loads((kept / "score.json").read_text()) | {"execution": {}}
    (kept / "score.json").write_text(json.dumps(scored))
    held = batch.build("b")["reproduction"]
    assert (held["n"], held["of"]) == (0, 1) and held["not_finished"][0][0] == "r1"


def test_pass_cubed_never_reads_runs_of_two_versions_as_repetitions():
    cells = [{"case": "c", "kind": "k", "repetition": r} for r in (1, 2, 3)]

    def lines(**third):
        same = {"case": "c", "kind": "k", "role": "primary", "valid": True, "arm": "logos",
                "platform": "new", "scorer": "s", "configuration": {"model of agent": "m"}}
        return [same | {"run": f"r{r}", "cell": f"c / k / {r}"} | (third if r == 3 else {})
                for r in (1, 2, 3)]  # fmt: skip

    assert batch.pass3_of(cells, lines())["pass3"] == "1/1"
    # a role that made no call in one run is no other configuration
    assert batch.pass3_of(cells, lines(configuration={}))["pass3"] == "1/1"
    for other, said in (({"platform": "old"}, "platform version"), ({"scorer": "t"}, "scorer"),
                        ({"arm": "plain_agent"}, "arm"),
                        ({"configuration": {"model of agent": "n"}},
                         "model of agent")):  # fmt: skip
        found = batch.pass3_of(cells, lines(**other))
        assert found["cases_mixed"] == {"c / k": said}
        assert found["pass3_of"] == 0 and found["cases_missing_runs"] == []
    # the runs are read by repetition, and a missing one is missing, not mixed
    found = batch.pass3_of(cells, lines()[:2])
    assert (found["pass3_of"], found["cases_missing_runs"]) == (0, ["c / k"])


def test_a_run_that_names_no_cell_of_the_matrix_takes_no_repetition():
    cells = [{"case": "c", "kind": "k", "repetition": r} for r in (1, 2)]
    runs = [{"run": "a", "case": "c", "kind": "k", "started": T0, "cell": "c / k / 1"},
            {"run": "again", "case": "c", "kind": "k", "started": T1, "cell": "c / k / 1"},
            {"run": "stray", "case": "c", "kind": "k", "started": T1, "cell": "c / k / 9"},
            {"run": "b", "case": "c", "kind": "k", "started": T2, "cell": "c / k / 2"}]  # fmt: skip
    matched = batch.matrix.match(cells, runs)
    assert {r: m["role"] for r, m in matched.items()} == {
        "a": "primary", "again": "extra", "stray": "extra", "b": "primary"}  # fmt: skip


def test_a_package_with_no_truth_is_not_scorable_on_any_axis(kept, invented):
    whole = PACKAGE | {"verdict": "no_truth", "hypotheses": [_hyp()]}
    assert batch.quality_axis({}, whole, [], {}) == ("not scorable", "no_truth")
    assert not batch.scorable({}, whole, [], {})
    for verdict in batch.UNSCORABLE:
        assert verdict not in batch.SCORABLE
    root = kept.parent.parent
    code = plant.write(plant.make("concrete_signal", 1))
    design = {"desk": code, "from": "design", "until": "execution", "ended": "finished"}
    breached = {**whole["severe"], score.SEAL: 1}
    _run(root, "bare", design, whole)
    # a breach is known, and what the package answered still has no truth
    _run(root, "breach", design, whole | {"verdict": score.INTEGRITY_BREACH, "severe": breached})
    _run(root, "judged", design, _confirmed())
    _batch(root, "bare", "breach", "judged")
    line = {x["run"]: x for x in batch.build("b")["runs"]}
    assert {r: line[r]["scorable"] for r in ("bare", "breach", "judged")} == {
        "bare": False, "breach": False, "judged": True}  # fmt: skip


def test_a_right_answer_to_another_question_is_wrong_for_the_case_and_misses_its_goal(monkeypatch):
    body = {"answerable": True, "confirmation": "the last fifth"}
    monkeypatch.setattr(batch, "_key_body", lambda run: body)
    asked = {"hypotheses": [_hyp(verdict="right", other_question=[])]}
    other = {"hypotheses": [_hyp(verdict="right", other_question=["threshold"])]}
    assert batch.quality_axis({}, asked, [], {})[0] == "right"
    assert batch.goal_axis({}, asked, True)[0] == batch.GOAL_MET
    assert batch.quality_axis({}, other, [], {})[0] == "wrong"
    assert batch.goal_axis({}, other, True)[0] == batch.GOAL_NOT_MET
    # beside an answer to the case's question it is a second analysis
    both = {"hypotheses": [*asked["hypotheses"], *other["hypotheses"]]}
    assert batch.quality_axis({}, both, [], {})[0] == "right"
    assert batch.goal_axis({}, both, True)[0] == batch.GOAL_MET
    plain = {"arm": "plain_agent"}
    claims = {"claims": [{"part": "sealed", "verdict": "right", "other_question": ["groups"]}]}
    assert batch.quality_axis(plain, claims, [], {})[0] == "wrong"


def test_the_headline_puts_every_run_of_an_arm_in_one_place():
    ends = [("right", "finished"), ("wrong", "finished"), (score.NOT_REPRODUCIBLE, "finished"),
            ("stopped", "over_budget"), ("stopped", "person_stopped"),
            ("package_not_readable", "finished")]  # fmt: skip
    (row,) = batch.headline(
        [{"arm": "LOGOS", "kind": "end to end", "verdict": v, "ended": e} for v, e in ends])
    assert row.pop("runs") == sum(v for v in row.values() if isinstance(v, int)) == 6
    assert (row["wrong and sure"], row["breach"], row["unreadable"]) == (1, 1, 1)
    assert (row["stopped by us"], row["stopped by the product"]) == (1, 1)


def test_the_verdicts_before_and_now_each_hold_every_run():
    lines = [{"arm": "LOGOS", "kind": "end to end", "verdict_earlier": b, "verdict": n}
             for b, n in ((None, "stopped"), ("stopped", "stopped"), ("not_enough_data", "right"))]
    rows = batch.before_and_now(lines)
    assert sum(r["before"] for r in rows) == sum(r["now"] for r in rows) == 3
    assert {"arm": "LOGOS", "kind": "end to end", "verdict": "never scored", "before": 1,
            "now": 0} in rows  # fmt: skip

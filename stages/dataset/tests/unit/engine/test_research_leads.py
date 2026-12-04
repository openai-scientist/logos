"""A lead the agent records reaches the snapshot with the numbers the lead scan computed on the
exploration rows; with no lead the snapshot holds none; with the flag off nothing is recorded."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from logos_engine.harness import bound_workspace

from logos_dataset import handoff, items, screen
from logos_dataset.tools import dataset_tools
from logos_dataset.workspace import put
from tests.support import as_researcher, call, mapped, prepared

NOTE = {"why": "it may select who is in the group", "uncertainty": "exploration rows only"}


def test_an_open_case_can_scan_on_its_split_and_hands_over_unchosen_questions(tmp_path):
    ctx, ws = prepared(tmp_path, kind="explore_dataset", settings={"outcome_tasks": True})
    candidate = {"id": "Q1", "text": "What relates to satisfaction?", "variables": ["JobSat"]}
    put(ws, "questions", {"questions": [candidate]})
    with as_researcher():
        declared = call(ctx, ws, "define_outcome", column="JobSat", question_id="Q1")
    assert declared["outcome"] == "JobSat", declared
    assert not ws.get("question_map")
    assert items.check_split(ws).ok and not items.check_split(ws).not_applicable
    read = call(ctx, ws, "record_leads", target="JobSat", leads=[{"column": "YearsCode", **NOTE}])
    assert "error" not in read, read
    snapshot = handoff.build_snapshot(ws)
    (lead,) = snapshot.leads
    assert lead.id == "lead:JobSat:YearsCode"
    assert lead.call["args"]["rows"] == screen.exploration_rows(ws)
    assert lead.mask_digest == snapshot.split["mask_digest"]
    assert lead.recipe_hash == snapshot.cleaning_recipe["hash"]
    (pair,) = snapshot.pair_fitness
    assert (pair.exposure, pair.outcome, pair.exploratory_lead_id) == (
        "YearsCode",
        "JobSat",
        lead.id,
    )
    assert pair.sample_strength.status == "unknown" and pair.mde is None
    assert pair.timing.status == "unknown"
    assert snapshot.question_map == [] and snapshot.fitness_verdict == {}
    brief = handoff.build_brief(ws)
    assert brief is not None and brief.get("chosen") is None
    assert [q["id"] for q in brief["questions"]] == ["Q1"]


def test_an_open_case_with_no_outcome_yet_has_its_split_and_can_scan(tmp_path):
    """In ``auto`` mode with the researcher away the outcome waits in the inbox: the split of the
    rows and the exploration rows stand all the same, and a scan reads them."""
    ctx, ws = prepared(
        tmp_path, kind="explore_dataset", settings={"outcome_tasks": True}, away=True
    )
    assert not (ws.get("outcome") or {}).get("column")
    split = items.check_split(ws)
    assert split.ok and not split.not_applicable, split
    rows = screen.exploration_rows(ws)
    assert rows is not None and rows["parts"] == ["exploration"]
    read = call(ctx, ws, "scan_relations", target="JobSat", columns=["YearsCode"])
    assert "error" not in read, read
    assert read["rows"] == "exploration"
    reads = ["distribution", "missingness", "balance", "collinearity"]
    more = call(ctx, ws, "scan_relations", target="JobSat", columns=["YearsCode"], reads=reads)
    assert "error" not in more, more
    assert more["rows"] == "exploration" and more["read_as"]
    assert all("error" not in more[op] for op in ("marginals", "missing_by", "balance"))
    # fitness is judged against a question; an open case has none, so it waits for no map
    fit = items.check_fitness(ws)
    assert fit.ok and fit.not_applicable, fit


def _table_with_copies_that_differ_in_the_outcome() -> bytes:
    """500 rows of ten columns and 200 rows that repeat the first 200 but for ``Score``: which rows
    are copies of each other, and so drawn together, depends on whether ``Score`` is left out."""
    rng = np.random.default_rng(3)
    base = pd.DataFrame(rng.integers(0, 50, size=(500, 10)), columns=[f"x{i}" for i in range(10)])
    base["Score"] = rng.integers(0, 10, size=500)
    twin = base.iloc[:200].copy()
    twin["Score"] = (twin["Score"] + 1) % 10
    return pd.concat([base, twin]).to_csv(index=False).encode()


def test_a_working_outcome_recorded_while_away_is_the_agents_and_leaves_the_split_as_it_was(
    tmp_path,
):
    """The call queues for the researcher; the agent's part is recorded as the agent's, awaiting
    the researcher, and no row the agent read can change part (S2): the mask stays."""
    ctx, ws = prepared(
        tmp_path,
        kind="explore_dataset",
        settings={"outcome_tasks": True},
        away=True,
        primary=_table_with_copies_that_differ_in_the_outcome(),
        validation=False,
    )
    read = call(ctx, ws, "scan_relations", target="x1", columns=["x2"])
    assert "error" not in read, read
    before = ws.get("split")
    held = next(t for t in dataset_tools() if t.tool.name == "define_outcome")
    with bound_workspace(ws):
        kept = held.when_queued(ctx, held.tool.args(column="Score"))
    assert kept["working_outcome"] == "Score", kept
    assert ws.get("outcome")["status"] == "awaiting_researcher"
    after = ws.get("split")
    assert after["mask_digest"] == before["mask_digest"]
    assert after["parts"] == before["parts"]
    assert items.check_split(ws).ok
    # the exploration rows can still be scanned with the outcome as the target
    reads = ["distribution", "missingness", "balance", "collinearity"]
    more = call(ctx, ws, "scan_relations", target="Score", columns=["x2"], reads=reads)
    assert "error" not in more, more
    assert all("error" not in more[op] for op in ("marginals", "missing_by", "balance"))


def test_the_snapshot_and_the_brief_name_the_working_outcome_and_who_stands_behind_it(tmp_path):
    ctx, ws = prepared(
        tmp_path, kind="explore_dataset", settings={"outcome_tasks": True}, away=True
    )
    candidate = {"id": "Q1", "text": "What relates?", "variables": ["JobSat"]}
    put(ws, "questions", {"questions": [candidate]})
    assert handoff.build_snapshot(ws).working_outcome is None
    held = next(t for t in dataset_tools() if t.tool.name == "define_outcome")
    with bound_workspace(ws):
        held.when_queued(ctx, held.tool.args(column="JobSat"))
    snapshot = handoff.build_snapshot(ws)
    assert snapshot.working_outcome.model_dump() == {"column": "JobSat", "by": "agent"}
    assert handoff.build_brief(ws)["working_outcome"] == {"column": "JobSat", "by": "agent"}
    with as_researcher():
        call(ctx, ws, "define_outcome", column="JobSat")
    assert handoff.build_snapshot(ws).working_outcome.by == "researcher"


@pytest.mark.parametrize(
    ("columns", "flag"),
    [(["YearsCode", "Education"], True), ([], True), (["YearsCode"], False)],
)
def test_a_recorded_lead_reaches_the_snapshot_with_its_computed_numbers(tmp_path, columns, flag):
    ctx, ws = prepared(tmp_path, settings={"outcome_tasks": flag})
    mapped(ctx, ws)
    result = call(
        ctx, ws, "record_leads", target="JobSat", leads=[{"column": c, **NOTE} for c in columns]
    )
    leads = handoff.build_snapshot(ws).model_dump(mode="json").get("leads", [])
    if not flag:
        assert "error" in result and leads == []
        return
    assert [lead["column"] for lead in leads] == columns
    for lead in leads:
        assert lead["call"]["op"] == "lead_scan"
        assert lead["candidates"] == len(columns)
        assert 0 <= lead["p_value"] <= 1 and 0 <= lead["noise_bar"] <= 1 and lead["n"] > 0
        assert lead["why"] == NOTE["why"] and "finding_id" not in lead
        # a confounder relates to both ends: the lead carries its relation with the exposure too
        assert lead["other_end"] == "RemoteWork" and lead["other_n"] > 0
        assert 0 <= lead["other_p_value"] <= 1 and 0 <= lead["other_noise_bar"] <= 1
        assert lead["exposure_smd"] >= 0


#: Per read of ``scan_relations``: the arguments that make its call, the answer key and the number
#: of rows its answer counts (None when the answer refuses the rows asked).
READS = {
    "balance": ({}, lambda found: sum(found["balance"]["arms"].values())),
    "distribution": (
        {},
        lambda found: sum(e["n"] + e["missing"] for e in found["marginals"].values()),
    ),
    "partial": (
        {"given": ["Education"]},
        lambda found: found.get("partial_association", {}).get("n_rows"),
    ),
}


@pytest.mark.parametrize("read", READS)
def test_the_relations_the_agent_scans_read_the_exploration_rows_only(tmp_path, read, monkeypatch):
    from logos_contract import TableCall

    from logos_dataset import derived, screen, tables
    from logos_dataset.tools import leads
    from logos_dataset.workspace import PRIMARY, limits_of

    ctx, ws = prepared(tmp_path)
    mapped(ctx, ws)
    more, counted = READS[read]
    args = leads.ScanRelationsArgs(target="RemoteWork", columns=["YearsCode"], reads=[read], **more)
    got = call(ctx, ws, "scan_relations", **args.model_dump())
    (made,) = leads._scan_calls(ws, args, leads._kinds(ws))
    assert made.args["rows"] == screen.exploration_rows(ws) and limits_of(ws).min_cell > 1

    def rows_of(part):
        wide = TableCall(op=made.op, args={**made.args, "rows": part})
        (found,) = tables.ask(ctx, ws, PRIMARY, [wide], derived.recipe_of(ws))
        return counted(found)

    exploration = screen.exploration_rows(ws)
    everything = {**exploration, "parts": ["exploration", "confirmation", "reserve"]}
    assert counted(got) == rows_of(exploration)
    # a call that asks for the other parts is read on the exploration rows too, or refused
    assert rows_of(everything) in (rows_of(exploration), None)
    # positive control: with no split to enforce, the same ask does read the other parts
    monkeypatch.setattr(tables, "run_split", lambda _ws: None)
    assert rows_of(everything) != rows_of(exploration)


def test_a_value_read_as_missing_in_a_scan_changes_that_scan_and_not_the_recipe(tmp_path):
    ctx, ws = prepared(tmp_path)
    mapped(ctx, ws)
    recipe = ws.get("cleaning_recipe")
    scan = {"target": "RemoteWork", "columns": ["YearsCode"], "reads": ["distribution"]}
    base = call(ctx, ws, "scan_relations", **scan)["marginals"]["YearsCode"]
    wrong = call(ctx, ws, "scan_relations", **scan, treat_as_missing={"YearsCode": ["5"]})
    assert wrong["marginals"]["YearsCode"]["missing"] > base["missing"]
    assert ws.get("cleaning_recipe") == recipe


@pytest.mark.parametrize("second", [["Education"], []], ids=["another_lead", "no_lead"])
def test_recording_leads_for_one_target_keeps_the_leads_of_the_other_targets(tmp_path, second):
    ctx, ws = prepared(tmp_path)
    mapped(ctx, ws)
    note = {"column": "YearsCode", **NOTE}
    call(ctx, ws, "record_leads", target="JobSat", leads=[note])
    call(
        ctx, ws, "record_leads", target="RemoteWork", leads=[{"column": c, **NOTE} for c in second]
    )
    held = handoff.build_snapshot(ws).model_dump(mode="json").get("leads", [])
    assert [(lead["target"], lead["column"]) for lead in held] == [
        ("JobSat", "YearsCode"),
        *(("RemoteWork", c) for c in second),
    ]
    # the same target again replaces its own leads
    call(ctx, ws, "record_leads", target="JobSat", leads=[])
    held = handoff.build_snapshot(ws).model_dump(mode="json").get("leads", [])
    assert {lead["target"] for lead in held} == ({"RemoteWork"} if second else set())


def test_a_later_call_for_a_target_keeps_its_other_leads_and_a_lead_carries_its_given_relation(
    tmp_path,
):
    ctx, ws = prepared(tmp_path)
    mapped(ctx, ws)
    first = {"column": "YearsCode", "given": ["Education"], **NOTE}
    call(ctx, ws, "record_leads", target="JobSat", leads=[first])
    call(ctx, ws, "record_leads", target="JobSat", leads=[{"column": "Education", **NOTE}])
    held = handoff.build_snapshot(ws).model_dump(mode="json").get("leads", [])
    assert [(lead["target"], lead["column"]) for lead in held] == [
        ("JobSat", "YearsCode"),
        ("JobSat", "Education"),
    ]
    lead = held[0]
    assert lead["given"] == ["Education"] and "given" not in held[1]
    assert lead["given_call"]["op"] == "partial_association"
    assert lead["given_call"]["args"]["rows"] == screen.exploration_rows(ws)
    assert 0 <= lead["given_p_value"] <= 1 and 0 <= lead["given_partial_r2"] <= 1
    assert lead["given_n"] > 0
    # the same column again replaces that lead only
    call(ctx, ws, "record_leads", target="JobSat", leads=[{"column": "YearsCode", **NOTE}])
    held = handoff.build_snapshot(ws).model_dump(mode="json").get("leads", [])
    assert sorted(lead["column"] for lead in held) == ["Education", "YearsCode"]
    assert "given" not in next(lead for lead in held if lead["column"] == "YearsCode")


def test_a_lead_kept_on_a_scan_reaches_the_snapshot_like_a_recorded_one(tmp_path):
    ctx, ws = prepared(tmp_path, settings={"outcome_tasks": True})
    mapped(ctx, ws)
    read = call(
        ctx,
        ws,
        "scan_relations",
        target="JobSat",
        columns=["YearsCode"],
        reads=["association", "partial"],
        given=["Education"],
        keep=[{"column": "YearsCode", "given": ["Education"], **NOTE}],
    )
    assert "error" not in read and read["kept"]["recorded"] == 1, read
    assert "to_hand_over" not in read
    # a later keep of another column merges with the first by (target, column)
    more = call(
        ctx,
        ws,
        "scan_relations",
        target="JobSat",
        columns=["Education"],
        keep=[{"column": "Education", **NOTE}],
    )
    assert more["kept"]["recorded"] == 1, more
    leads = handoff.build_snapshot(ws).model_dump(mode="json")["leads"]
    assert [lead["column"] for lead in leads] == ["YearsCode", "Education"]
    lead = leads[0]
    assert lead["call"]["op"] == "lead_scan" and lead["why"] == NOTE["why"]
    assert 0 <= lead["p_value"] <= 1 and lead["n"] > 0 and lead["other_end"] == "RemoteWork"
    assert lead["given"] == ["Education"] and lead["given_call"]["op"] == "partial_association"

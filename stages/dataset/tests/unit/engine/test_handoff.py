"""The prelude's refusals and what the review step publishes."""

from __future__ import annotations

import copy
import hashlib
import json

import pytest
from logos_contract import PLATFORM_DATASET
from logos_contract.artifacts import DatasetBrief
from logos_contract.handoff import DatasetSnapshot, Fitness
from logos_engine import StepError
from logos_engine.harness import bound_workspace
from logos_engine.store import encode

from logos_dataset import derived, handoff, items
from logos_dataset.prelude import prelude_sources
from logos_dataset.tools.fitness import accepted_at_the_end, verdict_lines
from logos_dataset.workspace import dictionary_of, limits_of, put
from tests.support import StubCtx, as_researcher, asks, call, mapped, one_check, prepared, with_row


def test_a_run_with_no_dataset_starts_with_no_source_and_hands_off_nothing():
    from logos_engine.harness import Workspace

    from logos_dataset.settings import DatasetSettings

    ctx = StubCtx(DatasetSettings(), {}, [])
    ws = Workspace(ctx)  # type: ignore[arg-type]
    prelude_sources(ctx, ws)  # type: ignore[arg-type]
    assert ws.get("sources") == [] and ws.get("data_card") is None
    with pytest.raises(StepError, match="Upload a dataset, then start a new run"):
        handoff.build_data_card(ws)
    put(ws, "public_data", {"searches": [{"id": "S1"}]})
    with pytest.raises(StepError, match="listed in candidates.md"):
        handoff.build_data_card(ws)


def test_an_extra_source_that_was_not_sent_is_a_clear_error(tmp_path):
    ctx, ws = prepared(tmp_path)
    ctx.inputs = [i for i in ctx.inputs if i.ref.artifact_id == "in-primary"]
    with pytest.raises(StepError, match="were not sent as inputs"):
        prelude_sources(ctx, ws)  # type: ignore[arg-type]


def test_the_prelude_stores_one_table_per_source(tmp_path):
    ctx, _ = prepared(tmp_path)
    assert sorted(n for n in ctx.files if n.startswith("tables.")) == [
        "tables.primary.parquet",
        "tables.validation.parquet",
    ]
    assert {i.ref.schema_id for i in ctx.inputs} == {PLATFORM_DATASET}


def test_the_prelude_keeps_every_threshold_an_admin_set(tmp_path):
    ctx, ws = prepared(tmp_path, settings={"split_min_units": 7, "outlier_distance": 3.0})
    assert limits_of(ws).split_min_units == 7 and limits_of(ws).outlier_distance == 3.0
    assert limits_of(ws) == ctx.settings


def test_the_card_takes_roles_and_meanings_from_the_dictionary(tmp_path):
    ctx, ws = prepared(tmp_path)
    mapped(ctx, ws)
    card = {v["name"]: v for v in handoff.build_data_card(ws)["variables"]}
    assert card["RemoteWork"]["role"] == "input" and card["JobSat"]["role"] == "target"
    assert card["ResponseId"]["role"] == "none"
    assert card["RemoteWork"]["description"]


def test_the_card_gaps_carry_plan_requirements_and_leakage(tmp_path):
    ctx, ws = prepared(tmp_path)
    mapped(ctx, ws)
    put(ws, "plan_requirements", [{"what": "select_rows on Pay", "reason": "a plan choice"}])
    put(ws, "leakage", {"outcome": "JobSat", "flags": [{"column": "Twin", "flag": "predicts"}]})
    gaps = handoff.build_data_card(ws)["gaps"]
    assert "plan: select_rows on Pay: a plan choice" in gaps and "Twin: predicts" in gaps


def test_the_card_says_what_the_snapshot_says(tmp_path, monkeypatch):
    ctx, ws = prepared(tmp_path)
    mapped(ctx, ws)
    snapshot = handoff.build_snapshot(ws)
    (primary, *others) = snapshot.sources
    changed = snapshot.model_copy(
        update={
            "dictionary": [
                {**r, "role": "outcome" if r["column"] == "Pay" else r["role"]}
                for r in snapshot.dictionary
            ],
            "sources": [{**primary, "attributes": {"sampling": "census"}}, *others],
            "cleaning_recipe": {
                **snapshot.cleaning_recipe,
                "plan_requirements": [{"what": "keep adults", "reason": "a plan choice"}],
            },
            "data_checks": [
                {"id": "leakage:Twin", "kind": "leakage_flag", "columns": ["Twin"], "flag": "copy"}
            ],
        }
    )
    monkeypatch.setattr(handoff, "build_snapshot", lambda _ws: changed)
    card = handoff.build_data_card(ws)
    assert next(v for v in card["variables"] if v["name"] == "Pay")["role"] == "target"
    assert "plan: keep adults: a plan choice" in card["gaps"] and "Twin: copy" in card["gaps"]
    assert any(g.startswith("source attributes:") for g in card["gaps"])
    assert "the agent read it as every unit of the group" in handoff.build_data_card_markdown(ws)


def test_a_column_the_model_could_not_place_is_a_gap_of_the_card(tmp_path):
    ctx, ws = prepared(tmp_path)
    mapped(ctx, ws)
    timeline = handoff.build_snapshot(ws).timeline
    unplaced = [
        column
        for column, claim in timeline.columns.items()
        if claim.status == "unknown" and role_of(ws, column) != "key"
    ]
    gaps = handoff.build_data_card(ws)["gaps"]
    assert unplaced and [g for g in gaps if "timeline" in g] == [
        f"dictionary: {c}: no place on the timeline" for c in unplaced
    ]


def test_a_column_no_one_answered_is_a_gap_and_says_who_left_it_unknown(tmp_path):
    ctx, ws = prepared(tmp_path)
    mapped(ctx, ws)
    with_row(ws, "Bonus", time_axis=None)
    assert "dictionary: Bonus: no place on the timeline" in handoff.build_data_card(ws)["gaps"]
    claims = handoff.build_snapshot(ws).timeline.columns
    assert (claims["Bonus"].source, claims["Bonus"].status) == ("code", "unknown")
    row = next(r for r in dictionary_of(ws) if r["column"] == "Bonus")
    with_row(
        ws, "Bonus", time_axis="unknown", source_marks={**row["source_marks"], "time_axis": "code"}
    )
    assert handoff.build_snapshot(ws).timeline.columns["Bonus"].source == "code"


def role_of(ws, column: str) -> str | None:
    return next(r for r in dictionary_of(ws) if r["column"] == column).get("role")


def test_the_snapshot_validates_and_hides_small_counts(tmp_path):
    ctx, ws = prepared(tmp_path, settings={"min_cell": 10})
    mapped(ctx, ws)
    one_check(
        ctx,
        ws,
        kind="range",
        columns=["Pay"],
        params={"max": 1_000_000},
        source_mark="model",
    )
    snapshot = handoff.build_snapshot(ws)
    assert DatasetSnapshot.model_validate(snapshot.model_dump(mode="json"))
    run = next(c for c in snapshot.model_dump(mode="json")["data_checks"] if c["id"] == "range:Pay")
    assert run["run"]["failing"] is None and run["run"]["above"] is None


def test_the_snapshot_states_the_limits_of_the_whole_table_from_the_verdict(tmp_path):
    ctx, ws = prepared(tmp_path)
    assert handoff.build_snapshot(ws).table_limits == []  # no verdict yet, so nothing to state
    mapped(ctx, ws)
    _attributes(ctx, ws)
    reasons = derived.verdict(ws)[1]
    assert reasons and handoff.build_snapshot(ws).table_limits == reasons


def test_a_run_with_its_own_question_has_no_brief(tmp_path):
    ctx, ws = prepared(tmp_path)
    mapped(ctx, ws)
    assert handoff.build_brief(ws) is None and handoff.build_brief_markdown(ws) is None


def test_the_brief_of_an_exploring_run_names_the_exact_card_bytes(tmp_path):
    ctx, ws = prepared(tmp_path, kind="explore_dataset")
    mapped(ctx, ws)
    questions = [
        {
            "id": "Q1",
            "text": "How does the work setting relate to job satisfaction?",
            "variables": ["RemoteWork", "JobSat"],
        },
        {
            "id": "Q2",
            "text": "How does experience relate to pay in the survey?",
            "variables": ["WorkExp", "Pay"],
        },
    ]
    put(ws, "questions", {"questions": questions, "access": []})
    put(ws, "outcome", {"column": "JobSat", "question_id": "Q1", "concerns": []})
    brief = handoff.build_brief(ws)
    assert brief is not None
    assert DatasetBrief.model_validate(brief).chosen.question_id == "Q1"
    card_bytes = encode(handoff.build_data_card(ws))
    assert brief["data_card_sha256"] == hashlib.sha256(card_bytes).hexdigest()
    assert json.loads(card_bytes)["variables"]
    assert "Q1" in handoff.build_brief_markdown(ws)
    # a changed card gives another sha: the brief is bound to the bytes, not to the run
    put(ws, "plan_requirements", [{"what": "w", "reason": "r"}])
    assert handoff.build_brief(ws)["data_card_sha256"] != brief["data_card_sha256"]


def test_a_chosen_question_that_is_not_proposed_gives_no_brief(tmp_path):
    ctx, ws = prepared(tmp_path, kind="explore_dataset")
    mapped(ctx, ws)
    put(ws, "questions", {"questions": [], "access": []})
    put(ws, "outcome", {"column": "JobSat", "question_id": "Q9", "concerns": []})
    assert handoff.build_brief(ws) is None


def _attributes(ctx, ws, sampling="self_selected"):
    call(
        ctx,
        ws,
        "set_source_attributes",
        measurement="self_report",
        design="cross_section",
        sampling=sampling,
        source="model",
    )


def test_the_card_shows_the_verdict_its_reasons_and_its_rules(tmp_path):
    ctx, ws = prepared(tmp_path)
    mapped(ctx, ws)
    assert "not computed yet" in handoff.build_data_card_markdown(ws)
    _attributes(ctx, ws)
    text = handoff.build_data_card_markdown(ws)
    kind, reasons, rules = derived.verdict(ws)
    assert "Verdict: usable, with limits" in text and kind.value not in text
    assert kind.value != "fit" and reasons and rules
    for line in reasons:
        assert f"- {line}" in text
    assert "Rules:" not in text  # the ids of the rules are the code's, not the reader's
    assert "not accepted" in text
    call(ctx, ws, "accept_fitness")
    still = handoff.build_data_card_markdown(ws)
    assert "not accepted" in still and "accepted by the agent" not in still
    with as_researcher():
        call(ctx, ws, "accept_fitness")
    assert "(accepted by the researcher)" in handoff.build_data_card_markdown(ws)


def test_the_researcher_accepting_at_the_end_of_the_stage_is_what_the_card_records(tmp_path):
    ctx, ws = prepared(tmp_path)
    mapped(ctx, ws)
    _attributes(ctx, ws)
    put(ws, "sources", [{**s, "tentative": True} for s in ws.get("sources")])
    assert "not accepted" in handoff.build_data_card_markdown(ws)
    assert {s["tentative"] for s in handoff.build_snapshot(ws).sources} == {True}
    with bound_workspace(ws):
        accepted_at_the_end(ws)
    assert "(accepted by the researcher)" in handoff.build_data_card_markdown(ws)
    assert {s["tentative"] for s in handoff.build_snapshot(ws).sources} == {False}
    _outcome_gap(ctx, ws)  # a verdict that changed afterwards was not the one accepted
    assert "(accepted by" not in handoff.build_data_card_markdown(ws)


def test_the_question_at_the_end_of_the_stage_shows_the_verdict_and_its_limits(tmp_path):
    ctx, ws = prepared(tmp_path)
    mapped(ctx, ws)
    assert verdict_lines(ws) == []  # no verdict yet, so nothing to answer for
    _attributes(ctx, ws)
    kind, reasons, _ = derived.verdict(ws)
    (head, *limits) = verdict_lines(ws)
    assert kind.value in head and "Accepting the stage" in head
    assert limits == [f"- {reason}" for reason in reasons]


def _outcome_gap(ctx, ws):
    """The researcher approved a map whose outcome no column covers: the table is not fit."""
    with as_researcher():
        asks(ws, "How does resting blood pressure relate to job satisfaction?")
        call(
            ctx,
            ws,
            "map_question",
            question="How does resting blood pressure relate to job satisfaction?",
            requirements=[
                {"label": "exposure", "kind": "exposure", "columns": ["Pay"], "coverage": "exact"},
                {"label": "outcome", "kind": "outcome", "columns": [], "coverage": "gap"},
            ],
        )


def test_a_verdict_accepted_before_a_change_is_not_published_as_accepted(tmp_path):
    ctx, ws = prepared(tmp_path)
    mapped(ctx, ws)
    _attributes(ctx, ws)
    with as_researcher():
        call(ctx, ws, "accept_fitness")
    accepted = handoff.build_snapshot(ws).table_limits
    assert accepted and "(accepted by the researcher)" in handoff.build_data_card_markdown(ws)
    _outcome_gap(ctx, ws)
    kind, reasons, _ = derived.verdict(ws)
    assert kind is Fitness.not_fit
    assert handoff.build_snapshot(ws).table_limits == reasons != accepted
    text = handoff.build_data_card_markdown(ws)
    assert "Verdict: not fit for the question (not accepted)" in text
    assert "(accepted by" not in text and "verdict accepted by" not in text
    assert "has not been accepted by the researcher" in text


def _with_summary(ws, column: str, **summary) -> None:
    card = copy.deepcopy(ws.get("data_card"))
    next(v for v in card["variables"] if v["name"] == column)["summary"].update(summary)
    put(ws, "data_card", card)


def test_a_split_that_no_longer_stands_is_published_nowhere_and_leaves_a_gap(tmp_path):
    ctx, ws = prepared(tmp_path)
    mapped(ctx, ws)
    assert handoff._card(ws).split is not None  # positive control: the split of the run is there
    assert handoff.build_snapshot(ws).split["fractions"]
    asks(ws, "How does a thing nobody measured relate to another one?")
    call(
        ctx,
        ws,
        "map_question",
        question="How does a thing nobody measured relate to another one?",
        requirements=[
            {"label": "exposure", "kind": "exposure", "columns": [], "coverage": "gap"},
            {"label": "outcome", "kind": "outcome", "columns": [], "coverage": "gap"},
        ],
    )
    assert ws.get("split")  # the split of the earlier question is still stored
    assert handoff.build_snapshot(ws).split == {}
    card = handoff._card(ws)
    assert card.split is None
    assert any(g.startswith("split:") and "no longer stands" in g for g in card.gaps)


def test_the_published_card_carries_the_split_the_run_uses(tmp_path):
    ctx, ws = prepared(tmp_path)
    mapped(ctx, ws)
    stored = ws.get("split")
    sha = next(s["sha256"] for s in ws.get("sources") if s["id"] == "primary")
    built = handoff.build_data_card(ws)["split"]
    assert built["mask_sha256"] == stored["mask_digest"]
    assert built["seed"] == int(sha[:8], 16)
    assert built["n_confirmation"] == stored["parts"]["confirmation"]
    assert built["method"] == stored["method"]
    # the prelude's draft of the split digests another mask, which no later stage uses
    assert ws.get("data_card")["split"]["mask_sha256"] != built["mask_sha256"]


def test_a_run_with_no_exploration_part_says_no_exploration_rows(tmp_path):
    ctx, ws = prepared(tmp_path, settings={"split_keeps_exploration": False})
    mapped(ctx, ws)
    stored = ws.get("split")
    assert "exploration" not in stored["fractions"]
    built = handoff.build_data_card(ws)["split"]
    assert (built["exploration_fraction"], built["n_exploration"]) == (0.0, 0)
    assert "exploration rows" not in handoff.build_data_card_markdown(ws)


def test_a_run_split_whose_counts_are_withheld_is_not_on_the_card(tmp_path):
    ctx, ws = prepared(tmp_path)
    mapped(ctx, ws)
    split = {**ws.get("split"), "n_complete": 3, "parts": {"confirmation": 3}}
    put(ws, "split", {**split, "sizes": {"confirmation": 3}})
    assert handoff.build_data_card(ws)["split"] is None


def test_a_split_older_than_what_it_depends_on_is_not_on_the_card(tmp_path):
    ctx, ws = prepared(tmp_path)
    mapped(ctx, ws)
    assert handoff.build_data_card(ws)["split"] is not None  # positive control: a current split
    put(ws, "cleaning_recipe", {**ws.get("cleaning_recipe"), "hash": "another table"})
    assert handoff.build_data_card(ws)["split"] is None


def test_the_draft_split_is_not_published_before_the_run_decides_one(tmp_path):
    _, ws = prepared(tmp_path)
    assert ws.get("split") is None and ws.get("data_card")["split"]  # the draft exists
    assert handoff.build_data_card(ws)["split"] is None


def test_a_small_count_of_empty_cells_is_withheld_on_the_card(tmp_path):
    ctx, ws = prepared(tmp_path)
    mapped(ctx, ws)
    rows = ws.get("data_card")["n_rows"]
    _with_summary(ws, "Pay", n_missing=3, n_valid=rows - 3)
    built = next(v for v in handoff.build_data_card(ws)["variables"] if v["name"] == "Pay")
    assert built["summary"]["n_missing"] is None and built["summary"]["n_valid"] is None
    line = next(x for x in handoff.build_data_card_markdown(ws).splitlines() if "| Pay |" in x)
    assert line.count("withheld") == 2 and "| 3 " not in line and str(rows - 3) not in line
    assert items.check_disclosure(ws).ok
    assert ws.get("data_card")["variables"]  # the workspace keeps what the code reads


def test_a_small_count_of_filled_cells_is_withheld_with_its_complement(tmp_path):
    ctx, ws = prepared(tmp_path)
    mapped(ctx, ws)
    rows = ws.get("data_card")["n_rows"]
    _with_summary(ws, "Pay", n_missing=rows - 2, n_valid=2)
    built = next(v for v in handoff.build_data_card(ws)["variables"] if v["name"] == "Pay")
    assert built["summary"]["n_missing"] is None and built["summary"]["n_valid"] is None


def test_a_larger_count_of_empty_cells_stays_on_the_card(tmp_path):
    ctx, ws = prepared(tmp_path)
    mapped(ctx, ws)
    rows = ws.get("data_card")["n_rows"]
    _with_summary(ws, "Pay", n_missing=7, n_valid=rows - 7)
    built = next(v for v in handoff.build_data_card(ws)["variables"] if v["name"] == "Pay")
    assert built["summary"]["n_missing"] == 7


def test_no_defined_outcome_marks_no_row_as_the_defined_outcome(tmp_path):
    ctx, ws = prepared(tmp_path)
    mapped(ctx, ws)
    _outcome_gap(ctx, ws)
    put(ws, "outcome", None)
    assert not any(r.get("defined_outcome") for r in handoff.build_snapshot(ws).question_map)


def test_unconfirmed_source_attributes_read_as_the_agents_guess_with_a_gap(tmp_path):
    ctx, ws = prepared(tmp_path)
    mapped(ctx, ws)
    _attributes(ctx, ws, sampling="census")
    text = handoff.build_data_card_markdown(ws)
    assert "Sampling: not confirmed" in text and "Sampling: census" not in text
    assert any("not confirmed" in g for g in handoff.build_data_card(ws)["gaps"])
    with as_researcher():
        call(ctx, ws, "confirm_source_attributes")
    text = handoff.build_data_card_markdown(ws)
    assert "Sampling: every unit of the group (confirmed by the researcher)" in text
    assert not any("not confirmed" in g for g in handoff.build_data_card(ws)["gaps"])
    stated = text.split("## Source attributes")[1].split("## Open items")[0]
    assert "not confirmed" not in stated


def _flag(ws, column: str, flag: str) -> None:
    card = copy.deepcopy(ws.get("data_card"))
    next(v for v in card["variables"] if v["name"] == column)["flags"].append(flag)
    put(ws, "data_card", card)


def test_a_flagged_column_without_a_reply_leaves_no_design_and_a_gap_that_names_it(tmp_path):
    ctx, ws = prepared(tmp_path)
    mapped(ctx, ws)
    _flag(ws, "Pay", "possible_weight")
    _flag(ws, "Education", "possible_cluster")
    card = handoff.build_data_card(ws)
    assert card["design"] is None
    gaps = [g for g in card["gaps"] if g.startswith("survey design:")]
    assert len(gaps) == 2 and "Pay may be a weight" in gaps[0] and "Education may be a" in gaps[1]
    assert not any("simple random sample" in g for g in gaps)
    assert "Survey design: none recorded" in handoff.build_data_card_markdown(ws)


def test_the_researchers_reply_fills_the_survey_design_of_the_card(tmp_path):
    ctx, ws = prepared(tmp_path)
    mapped(ctx, ws)
    _flag(ws, "Pay", "possible_weight")
    _flag(ws, "Education", "possible_cluster")
    with as_researcher():
        call(ctx, ws, "set_survey_design", column="Pay", role="weight")
        call(ctx, ws, "set_survey_design", column="Education", role="none")
    card = handoff.build_data_card(ws)
    assert card["design"] == {"weight": "Pay", "cluster": None, "strata": None}
    assert not any(g.startswith("survey design:") for g in card["gaps"])
    assert "Survey design: weight Pay" in handoff.build_data_card_markdown(ws)


def test_the_card_shows_the_larger_set_and_whether_the_sample_represents_it_as_unconfirmed(
    tmp_path,
):
    ctx, ws = prepared(tmp_path)
    mapped(ctx, ws)
    call(
        ctx,
        ws,
        "set_source_attributes",
        measurement="self_report",
        design="cross_section",
        sampling="self_selected",
        larger_set="all developers",
        represents="no",
        source="model",
    )
    text = handoff.build_data_card_markdown(ws)
    assert "Larger set: not confirmed by the researcher; the agent read it as all dev" in text
    assert "Sample represents the larger set: not confirmed" in text and "as no" in text
    with as_researcher():
        call(ctx, ws, "confirm_source_attributes")
    text = handoff.build_data_card_markdown(ws)
    assert "Larger set: all developers (confirmed by the researcher)" in text
    assert "Sample represents the larger set: no (confirmed by the researcher)" in text


def _signals(ws):
    return [s for s in ws.get("signals") or [] if s["kind"] == "dataset_fitness"]


def test_a_not_fit_verdict_raises_its_signal_at_the_end_though_it_was_never_accepted(tmp_path):
    ctx, ws = prepared(tmp_path)
    mapped(ctx, ws)
    _outcome_gap(ctx, ws)
    _attributes(ctx, ws)
    assert derived.verdict(ws)[0] is Fitness.not_fit and ws.get("fitness") is None
    assert _signals(ws) == []
    handoff.build_final_card(ws)
    (signal,) = _signals(ws)
    assert signal["status"] == "open" and "no column covers the outcome" in signal["detail"]
    assert ctx.files["signals.json"]
    handoff.build_final_card(ws)
    assert len(_signals(ws)) == 1


def test_a_fit_table_ends_with_no_fitness_signal(tmp_path):
    ctx, ws = prepared(tmp_path)
    mapped(ctx, ws)
    _attributes(ctx, ws, sampling="probability")
    assert derived.verdict(ws)[0] is not Fitness.not_fit
    handoff.build_final_card(ws)
    assert _signals(ws) == []


def test_a_dictionary_row_of_the_snapshot_says_who_wrote_each_field(tmp_path):
    ctx, ws = prepared(tmp_path)
    mapped(ctx, ws)
    call(ctx, ws, "set_dictionary_row", rows=[{"column": "Bonus", "unit": "euros"}])
    with as_researcher():
        call(ctx, ws, "confirm_key_meaning", column="ResponseId")
    rows = {r["column"]: r for r in handoff.build_snapshot(ws).dictionary}
    assert rows["Bonus"]["origin"]["unit"] == "model"
    assert rows["ResponseId"]["origin"]["meaning"] == "researcher"  # control: not always model
    assert "source_marks" not in rows["Bonus"]

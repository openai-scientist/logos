"""Each tool refuses what it must, with a reason that says what to do next, and writes its object
when the call is sound."""

import pytest
from logos_contract.artifacts import RowFilter
from logos_contract.artifacts.project import ProjectViews, TriedCount
from logos_contract.handoff_dataset import NO_TIMELINE, Claim, Timeline
from logos_engine.harness import no_unreferenced_digits

from logos_execution import programs
from logos_execution.data.subgroups import PROCEDURE
from logos_execution.handoff import candidates_of
from logos_execution.tools import exploration as exploration_tools
from logos_execution.tools.exploration import _categorical_covariates, _from_entry
from logos_execution.workspace import card_for, lock_of, mapping, plan_of, put
from tests.support import world


@pytest.fixture(scope="module")
def w(tmp_path_factory):
    return world.build(tmp_path_factory.mktemp("tools"))


@pytest.fixture
def sealed(w):
    return world.prepared(w)


@pytest.fixture
def unsealed(w):
    ctx, ws = world.prepared(w)
    assert world.call(ctx, ws, "request_unseal")["ok"]
    return ctx, ws


SEALED = "results are sealed until request_unseal succeeds"


@pytest.mark.parametrize(
    ("tool", "args"),
    [
        ("explore", {"hypothesis_id": "H1", "modifiers": ["site"]}),
        ("propose_candidate", {"ledger_index": 0, "statement": "x"}),
        ("set_aside", {"ledger_index": 0, "reason": "x"}),
        ("confirm_candidates", {}),
        ("post_hoc", {"hypothesis_id": "H1", "reason": "x", "covariates": []}),
    ],
)
def test_the_exploration_tools_refuse_while_the_results_are_sealed(sealed, tool, args):
    ctx, ws = sealed
    assert world.call(ctx, ws, tool, **args) == {"error": SEALED}


def test_request_unseal_writes_the_unseal_the_results_and_everything_judged(unsealed):
    ctx, ws = unsealed
    assert ws.get("unseal")["approved_by"] == "user"
    assert set(ws.get("results")) == set(ctx.platform.entries)
    assert {
        v["hypothesis_id"] for v in ws.get("verdicts") if v["experiment_id"].endswith("main")
    } == {
        "H1",
        "H2",
    }
    assert set(ws.get("grades")) >= {"H1-main", "H2-main"}
    assert ws.get("evalues")["H1"]["point"] > 1 and ws.get("evalues")["H2"]["point"] > 1
    assert ws.get("replicator")["all_equal"] is True
    assert ws.get("replication")["H1"]["result"]["kind"] == "validation"
    assert [e["kind"] for e in ws.get("envelope_log")].count("unseal") == 1


def test_a_second_unseal_is_refused(unsealed):
    ctx, ws = unsealed
    assert world.call(ctx, ws, "request_unseal") == {"error": "the results are unsealed already"}


def test_the_unseal_waits_for_the_items_before_it(w):
    ctx, ws = world.prepared(world.tampered(w))
    result = world.call(ctx, ws, "request_unseal")
    assert result["error"].startswith("the run ended before the unseal: the lock check found")


def test_a_refusal_of_the_platform_reaches_the_agent_as_an_observation(w):
    ctx, ws = world.prepared(w)
    del ctx.platform.entries["H2-main"]
    result = world.call(ctx, ws, "request_unseal")
    assert result == {
        "error": "the Platform refused the unseal (ENTRIES_MISSING): "
        "No confirmatory result for: H2-main"
    }
    assert ws.get("unseal") is None


def test_a_released_result_that_is_not_its_receipt_is_not_used(w):
    ctx, ws = world.prepared(w)
    entry = ctx.platform.entries["H2-main"]
    from logos_contract.envelope import result_sha256

    # the released result is not the one that was posted

    ctx.platform.entries["H2-main"] = entry.model_copy(
        update={
            "result": {**entry.result, "n_used": 1},
            "result_sha256": result_sha256({**entry.result, "n_used": 1}),
        }
    )
    assert world.call(ctx, ws, "request_unseal")["ok"]
    assert "H2-main" not in ws.get("results")
    verdict = next(v for v in ws.get("verdicts") if v["experiment_id"] == "H2-main")
    assert verdict["verdict"] == "not_computed"
    assert any("does not match the receipt" in d["why"] for d in ws.get("deviations"))


def test_rerun_refuses_a_posted_result_an_unknown_program_and_an_unsealed_run(unsealed, sealed):
    ctx, ws = sealed
    assert (
        "a posted result is final"
        in world.call(ctx, ws, "rerun_program", entry_id="H1-main")["error"]
    )
    assert (
        "not a program of the plan"
        in world.call(ctx, ws, "rerun_program", entry_id="nope")["error"]
    )
    ctx, ws = unsealed
    assert "envelope is closed" in world.call(ctx, ws, "rerun_program", entry_id="H1-main")["error"]


def test_explore_scans_a_modifier_and_logs_the_entry(unsealed):
    ctx, ws = unsealed
    entry = world.call(ctx, ws, "explore", hypothesis_id="H1", modifiers=["site"])
    assert entry["index"] == 0 and entry["part"] == "exploration" and entry["surprise"] is True
    assert entry["signal"] > entry["noise_bar"]
    assert ws.get("ledger") == [entry]
    assert entry["arguments"]["seed"] == int(ws.get("lock")["spec_hash"][:8], 16) + 1000


def test_explore_without_modifiers_scans_the_categorical_covariates_of_the_main_program(w):
    ctx, ws = world.prepared(w)
    world.call(ctx, ws, "request_unseal")
    # the covariate of H1 in this world is a number, so there is nothing to scan by default
    refused = world.call(ctx, ws, "explore", hypothesis_id="H1")
    assert "has no categorical covariate; name the modifiers" in refused["error"]
    main = programs.main_program(plan_of(ws), "H1")
    widened = main.model_copy(update={"covariates": ["age", "site"]})
    card = card_for(ctx, ws, "H1", ["site"])
    assert _categorical_covariates(widened, card, 8) == ["site"]
    assert _categorical_covariates(widened, card, 0) == []
    filtered = widened.model_copy(
        update={"population": [RowFilter(variable="site", levels=["s"], min=None, max=None)]}
    )
    assert _categorical_covariates(filtered, card, 8) == []
    exposed = widened.model_copy(update={"exposure": ["site"], "covariates": ["site"]})
    assert _categorical_covariates(exposed, card, 8) == []


def test_explore_refuses_an_unknown_hypothesis_a_bad_modifier_and_too_many(unsealed):
    ctx, ws = unsealed
    assert (
        "not a hypothesis"
        in world.call(ctx, ws, "explore", hypothesis_id="H9", modifiers=["site"])["error"]
    )
    assert (
        "is the exposure"
        in world.call(ctx, ws, "explore", hypothesis_id="H1", modifiers=["group"])["error"]
    )
    assert (
        "is a number"
        in world.call(ctx, ws, "explore", hypothesis_id="H1", modifiers=["age"])["error"]
    )
    many = [f"m{i}" for i in range(9)]
    assert (
        "at most 8 modifiers"
        in world.call(ctx, ws, "explore", hypothesis_id="H1", modifiers=many)["error"]
    )
    assert ws.get("ledger") == []


def test_the_same_scan_is_not_run_twice_with_a_new_noise_bar(unsealed):
    ctx, ws = unsealed
    first = world.call(ctx, ws, "explore", hypothesis_id="H1", modifiers=["site"])
    assert "error" not in first
    refused = world.call(ctx, ws, "explore", hypothesis_id="H1", modifiers=["site"])["error"]
    assert "already scanned" in refused and "noise bar" in refused
    assert len(ws.get("ledger")) == 1
    # positive control: the same modifier on another hypothesis is another question
    other = world.call(ctx, ws, "explore", hypothesis_id="H2", modifiers=["site"])
    assert "already scanned" not in other.get("error", "")


def test_explore_stops_at_the_maximum_and_after_a_streak_under_the_bar(w, monkeypatch):
    # the synthetic table has one modifier, and this test needs several procedures
    monkeypatch.setattr(exploration_tools, "_same_scan", lambda *_: None)
    ctx, ws = world.prepared(w, settings={"explore_max_procedures": 1})
    world.call(ctx, ws, "request_unseal")
    world.call(ctx, ws, "explore", hypothesis_id="H1", modifiers=["site"])
    assert (
        "1 procedures are done"
        in world.call(ctx, ws, "explore", hypothesis_id="H1", modifiers=["site"])["error"]
    )
    ctx, ws = world.prepared(w, settings={"explore_noise_streak": 2})
    world.call(ctx, ws, "request_unseal")
    world.call(ctx, ws, "explore", hypothesis_id="H2", modifiers=["site"])
    world.call(ctx, ws, "explore", hypothesis_id="H2", modifiers=["site"])
    # H1 has no scan yet, so the streak does not end the exploration
    assert world.call(ctx, ws, "explore", hypothesis_id="H1", modifiers=["site"])["surprise"]
    world.call(ctx, ws, "explore", hypothesis_id="H2", modifiers=["site"])
    world.call(ctx, ws, "explore", hypothesis_id="H2", modifiers=["site"])
    stopped = world.call(ctx, ws, "explore", hypothesis_id="H2", modifiers=["site"])
    assert stopped == {
        "error": "stop exploring: 2 procedures in a row stayed under their noise bar"
    }


def test_a_candidate_needs_a_surprising_entry_and_numbers_from_it(unsealed):
    ctx, ws = unsealed
    assert (
        "no entry 0"
        in world.call(ctx, ws, "propose_candidate", ledger_index=0, statement="x")["error"]
    )
    world.call(ctx, ws, "explore", hypothesis_id="H2", modifiers=["site"])
    assert (
        "stayed under its noise bar"
        in world.call(ctx, ws, "propose_candidate", ledger_index=0, statement="x")["error"]
    )
    world.call(ctx, ws, "explore", hypothesis_id="H1", modifiers=["site"])
    refused = world.call(
        ctx, ws, "propose_candidate", ledger_index=1, statement="The effect is 42 points larger."
    )
    assert "number 42 is not taken from a computed value" in refused["error"]
    entry = ws.get("ledger")[1]
    z = f"{entry['best_cell']['z']:.2f}"
    accepted = world.call(
        ctx, ws, "propose_candidate", ledger_index=1, statement=f"Site s differs, z about {z}."
    )
    assert accepted["candidate"] == "C1"
    card = mapping(ws, "candidates")["cards"][0]
    assert (card["modifier"], card["level"], card["direction"]) == ("site", "s", "positive")
    assert card["tier"] is None and ws.get("ledger")[1]["candidate"] == "C1"
    again = world.call(ctx, ws, "propose_candidate", ledger_index=1, statement="Site s differs.")
    assert "has a candidate or a reason already" in again["error"]


def test_the_number_of_candidates_is_capped_by_the_settings(w):
    ctx, ws = world.prepared(w, settings={"explore_max_candidates": 0})
    world.call(ctx, ws, "request_unseal")
    world.call(ctx, ws, "explore", hypothesis_id="H1", modifiers=["site"])
    refused = world.call(ctx, ws, "propose_candidate", ledger_index=0, statement="Site s differs.")
    assert "at most 0 candidates" in refused["error"]


@pytest.fixture
def full(w):
    """Unsealed, with no room for a candidate, so a surprise may be set aside."""
    ctx, ws = world.prepared(w, settings={"explore_max_candidates": 0})
    world.call(ctx, ws, "request_unseal")
    return ctx, ws


def test_a_surprise_is_proposed_not_set_aside_while_the_run_has_room(unsealed):
    ctx, ws = unsealed
    world.call(ctx, ws, "explore", hypothesis_id="H1", modifiers=["site"])
    refused = world.call(ctx, ws, "set_aside", ledger_index=0, reason="a known site effect")
    assert (
        "propose it instead" in refused["error"] and "costs the others nothing" in refused["error"]
    )
    assert "set_aside" not in ws.get("ledger")[0]


def test_set_aside_needs_a_reason_and_records_it(full):
    ctx, ws = full
    world.call(ctx, ws, "explore", hypothesis_id="H1", modifiers=["site"])
    assert (
        "reason in words" in world.call(ctx, ws, "set_aside", ledger_index=0, reason=" ")["error"]
    )
    assert world.call(ctx, ws, "set_aside", ledger_index=0, reason="a known site effect")["ok"]
    assert mapping(ws, "candidates")["set_aside"] == [
        {"ledger_index": 0, "reason": "a known site effect"}
    ]
    assert ws.get("ledger")[0]["set_aside"] == "a known site effect"


def test_a_set_aside_reason_may_hold_only_numbers_of_its_ledger_entry(full):
    ctx, ws = full
    world.call(ctx, ws, "explore", hypothesis_id="H1", modifiers=["site"])
    refused = world.call(ctx, ws, "set_aside", ledger_index=0, reason="only 17.3 percent differ")
    assert "use only numbers of ledger entry 0" in refused["error"]
    assert "set_aside" not in ws.get("ledger")[0]


def test_confirm_needs_a_candidate_and_sets_the_tier_from_the_reserve_and_the_validation(unsealed):
    ctx, ws = unsealed
    assert "no candidate waits" in world.call(ctx, ws, "confirm_candidates")["error"]
    world.call(ctx, ws, "explore", hypothesis_id="H1", modifiers=["site"])
    world.call(ctx, ws, "propose_candidate", ledger_index=0, statement="Site s differs.")
    assert world.call(ctx, ws, "confirm_candidates") == {"candidates": {"C1": "replicated"}}
    card = mapping(ws, "candidates")["cards"][0]
    assert card["confirmation"]["part"] == "reserve"
    assert card["confirmation"]["test"]["p_adjusted"] < 0.05
    assert ws.get("ledger")[0]["candidate_outcome"] == "tier replicated"


def _placed(**axes):
    """A timeline with each column on its confirmed tier."""
    claims = {
        c: Claim(value=tier, source="codebook", status="confirmed") for c, tier in axes.items()
    }
    return Timeline(tiers=["before", "concurrent", "after"], columns=claims)


def _axes(ws, **axes):
    """Place columns in time, each on a confirmed tier of the timeline of the snapshot."""
    timeline = _placed(**axes)
    put(ws, "snapshot", {**ws.get("snapshot"), "timeline": timeline.model_dump(mode="json")})


def test_a_modifier_the_timeline_places_after_the_exposure_is_refused_with_the_reason(unsealed):
    ctx, ws = unsealed
    _axes(ws, group="before", site="after")
    refused = world.call(ctx, ws, "explore", hypothesis_id="H1", modifiers=["site"])["error"]
    assert "site is measured after the exposure" in refused and "may have changed it" in refused
    assert ws.get("ledger") == []
    # positive control: a modifier measured before the exposure is scanned
    _axes(ws, group="concurrent", site="before")
    assert world.call(ctx, ws, "explore", hypothesis_id="H1", modifiers=["site"])["timing"] == {
        "site": "before"
    }


def test_the_default_scan_leaves_out_a_covariate_measured_after_the_exposure(w):
    ctx, ws = world.prepared(w)
    main = programs.main_program(plan_of(ws), "H1")
    widened = main.model_copy(update={"covariates": ["age", "site"]})
    card = card_for(ctx, ws, "H1", ["site"])
    assert _categorical_covariates(widened, card, 8, _placed(group="before", site="after")) == []
    earlier = _placed(group="before", site="before")
    assert _categorical_covariates(widened, card, 8, earlier) == ["site"]
    assert _categorical_covariates(widened, card, 8, NO_TIMELINE) == ["site"]


def test_an_unknown_timing_is_kept_on_the_candidate_and_read_by_its_rating(unsealed):
    ctx, ws = unsealed
    entry = world.call(ctx, ws, "explore", hypothesis_id="H1", modifiers=["site"])
    assert entry["timing"] == {"site": "unknown"}
    world.call(ctx, ws, "propose_candidate", ledger_index=0, statement="Site s differs.")
    assert mapping(ws, "candidates")["cards"][0]["timing"] == "unknown"
    # the rating changes no tier: the tier is the one the reserve rows and the validation set
    assert world.call(ctx, ws, "confirm_candidates") == {"candidates": {"C1": "replicated"}}
    card = mapping(ws, "candidates")["cards"][0]
    record = card["iceman"]
    assert record["items"]["timing"]["effect"] == "probably reduces"
    assert record["items"]["direction"]["rating"] == "Definitely no"
    assert record["items"]["chance"]["rating"] == "Chance an unlikely explanation"
    assert record["overall"] in {"very low", "low", "moderate"}
    assert "randomised trials" in record["adaptation"]
    (lane,), _ = candidates_of(ws)
    assert lane.details["card"]["iceman"] == record


def test_a_modifier_measured_before_the_exposure_does_not_lower_the_rating(unsealed):
    ctx, ws = unsealed
    _axes(ws, group="concurrent", site="before")
    world.call(ctx, ws, "explore", hypothesis_id="H1", modifiers=["site"])
    world.call(ctx, ws, "propose_candidate", ledger_index=0, statement="Site s differs.")
    world.call(ctx, ws, "confirm_candidates")
    record = mapping(ws, "candidates")["cards"][0]["iceman"]
    assert record["items"]["timing"]["effect"] == "does not reduce"
    assert record["overall"] == "moderate"


def test_a_candidate_the_reserve_rows_do_not_show_gets_no_tier(unsealed):
    ctx, ws = unsealed
    world.call(ctx, ws, "explore", hypothesis_id="H1", modifiers=["site"])
    # a cell without the planted interaction: the reserve rows show no difference there
    ledger = ws.get("ledger")
    ledger[0]["best_cell"] = {**ledger[0]["best_cell"], "level": "e", "interaction": 0.9}
    from logos_execution.workspace import put

    put(ws, "ledger", ledger)
    world.call(ctx, ws, "propose_candidate", ledger_index=0, statement="Site e differs.")
    assert world.call(ctx, ws, "confirm_candidates") == {"candidates": {"C1": None}}
    card = mapping(ws, "candidates")["cards"][0]
    assert (
        card["tier"] is None
        and card["confirmation"]["outcome"] == "not confirmed on the reserve rows"
    )


def _statement_passes(text, names, entry):
    return no_unreferenced_digits(text, _from_entry(entry, names, text)).ok


def test_a_statement_number_is_a_whole_token_of_a_name_or_an_entry_number_with_its_sign():
    entry = {"best_cell": {"interaction": 0.31, "z": 2.5}, "df": 1200}
    names = ["age_group", "18-24", "H1"]
    assert _statement_passes("Ages 18-24 differ in H1.", names, entry)
    assert _statement_passes("The interaction is 0.31.", names, entry)
    assert _statement_passes("The z is about 2.5.", names, entry)
    assert not _statement_passes("It is 2 times larger for 18-24.", names, entry)
    assert not _statement_passes("The interaction is -0.31.", names, entry)
    assert not _statement_passes("About 8 in H1.", names, entry)
    assert _statement_passes("The interaction is -0.31.", names, {"best_cell": {"x": -0.31}})
    assert not _statement_passes("The interaction is 0.31.", names, {"best_cell": {"x": -0.31}})


def test_a_deviation_or_post_hoc_reason_holds_no_number_outside_a_plan_identifier(unsealed):
    ctx, ws = unsealed
    refused = world.call(
        ctx, ws, "deviate", what="three more covariates", why="a gain of 12 percent"
    )
    assert "number 12 is not taken from a computed value" in refused["error"]
    assert "numbers come from code" in refused["error"]
    assert ws.get("deviations") == []
    assert world.call(ctx, ws, "deviate", what="H1-fork-1 uses a rank test", why="skew in H1")["ok"]
    refused = world.call(
        ctx, ws, "post_hoc", hypothesis_id="H1", reason="a 20 percent drop", covariates=[]
    )
    assert "numbers come from code" in refused["error"] and not ws.get("post_hoc")
    done = world.call(
        ctx, ws, "post_hoc", hypothesis_id="H1", reason="H1 without covariates", covariates=[]
    )
    assert done["label"] == "post hoc"


def _unreserved(tmp_path, release=None):
    ctx, ws = world.prepared(world.build(tmp_path, reserve=0))
    world.call(ctx, ws, "request_unseal")
    world.call(ctx, ws, "explore", hypothesis_id="H1", modifiers=["site"])
    world.call(ctx, ws, "propose_candidate", ledger_index=0, statement="Site s differs.")
    if release:
        from logos_execution.workspace import log_event

        log_event(ws, release)
    return ctx, ws


def test_without_reserve_rows_a_candidate_no_release_related_is_untouched(tmp_path):
    ctx, ws = _unreserved(tmp_path)
    assert world.call(ctx, ws, "confirm_candidates") == {"candidates": {"C1": "unsealed_untouched"}}
    assert mapping(ws, "candidates")["cards"][0]["confirmation"]["part"] == "confirmation"


def test_without_reserve_rows_a_release_that_related_the_modifier_touches_the_candidate(tmp_path):
    release = {
        "kind": "release",
        "columns": ["group", "site"],
        "related": ["group", "site"],
        "population": [],
    }
    ctx, ws = _unreserved(tmp_path, release)
    assert world.call(ctx, ws, "confirm_candidates") == {"candidates": {"C1": "unsealed_touched"}}


def test_without_reserve_rows_a_candidate_the_confirmation_rows_do_not_show_gets_no_tier(tmp_path):
    from logos_execution.workspace import put

    ctx, ws = world.prepared(world.build(tmp_path, reserve=0))
    world.call(ctx, ws, "request_unseal")
    world.call(ctx, ws, "explore", hypothesis_id="H1", modifiers=["site"])
    ledger = ws.get("ledger")
    ledger[0]["best_cell"] = {**ledger[0]["best_cell"], "level": "e", "interaction": 0.9}
    put(ws, "ledger", ledger)
    world.call(ctx, ws, "propose_candidate", ledger_index=0, statement="Site e differs.")
    assert world.call(ctx, ws, "confirm_candidates") == {"candidates": {"C1": None}}
    card = mapping(ws, "candidates")["cards"][0]
    assert card["tier"] is None
    assert card["confirmation"]["outcome"] == "not confirmed on the confirmation rows"


def test_post_hoc_is_labelled_and_never_a_verdict(unsealed):
    ctx, ws = unsealed
    verdicts = len(ws.get("verdicts"))
    assert (
        "changes nothing"
        in world.call(ctx, ws, "post_hoc", hypothesis_id="H1", reason="x")["error"]
    )
    done = world.call(ctx, ws, "post_hoc", hypothesis_id="H1", reason="no covariate", covariates=[])
    assert done["label"] == "post hoc" and done["experiment_id"] == "H1-main-post-hoc-1"
    assert done["result"]["kind"] == "post_hoc"
    assert len(ws.get("verdicts")) == verdicts and len(ws.get("post_hoc")) == 1


def test_deviate_appends_what_why_and_when(sealed):
    ctx, ws = sealed
    assert "what departs" in world.call(ctx, ws, "deviate", what=" ", why="x")["error"]
    assert world.call(ctx, ws, "deviate", what="another covariate", why="a typo in the plan")["ok"]
    (entry,) = ws.get("deviations")
    assert entry["what"] == "another covariate" and entry["why"] == "a typo in the plan"
    assert entry["at"].endswith("Z")


def test_a_candidate_confirmed_alone_gets_the_adjusted_p_of_a_round_with_all_of_them(
    unsealed, monkeypatch
):
    # the synthetic table has one modifier, and this test needs several procedures
    monkeypatch.setattr(exploration_tools, "_same_scan", lambda *_: None)
    ctx, ws = unsealed
    for _ in range(2):
        world.call(ctx, ws, "explore", hypothesis_id="H1", modifiers=["site"])
    world.call(ctx, ws, "propose_candidate", ledger_index=0, statement="Site s differs.")
    world.call(ctx, ws, "confirm_candidates")
    world.call(ctx, ws, "propose_candidate", ledger_index=1, statement="Site s differs.")
    world.call(ctx, ws, "confirm_candidates")
    first, second = (c["confirmation"]["test"] for c in mapping(ws, "candidates")["cards"])
    most = ws.get("limits")["explore_max_candidates"]
    for test in (first, second):
        assert test["p_adjusted"] == pytest.approx(min(1.0, test["p_one_sided"] * most), rel=1e-6)
    assert first["p_adjusted"] > first["p_one_sided"]


def test_a_program_that_fails_again_on_rerun_is_posted_without_an_estimate(w, monkeypatch):
    from logos_execution import programs

    real = programs.program_result

    def failing(program, *args, **kwargs):
        if program.experiment_id == "H2-main":
            raise RuntimeError("singular matrix")
        return real(program, *args, **kwargs)

    monkeypatch.setattr(programs, "program_result", failing)
    ctx, ws = world.prepared(w)
    assert ws.get("envelope")["H2-main"] == {"error": "the computation raised RuntimeError"}
    assert world.call(ctx, ws, "request_unseal")["error"].startswith("these items are not met")
    assert world.call(ctx, ws, "rerun_program", entry_id="H2-main")["ok"]
    posted = ctx.platform.entries["H2-main"].result
    assert posted["estimate"] is None
    assert (
        posted["not_computed"]
        == "the computation failed twice: the computation raised RuntimeError"
    )
    unsealed = world.call(ctx, ws, "request_unseal")
    assert unsealed["ok"] and unsealed["verdicts"]["H2"] == "not_computed"
    replicated = {e["entry_id"]: e["equal"] for e in ws.get("replicator")["entries"]}
    assert replicated["H2-main"] is True


def test_a_rerun_that_finds_no_data_stays_an_error_entry_and_is_not_posted_as_failed(
    w, monkeypatch
):
    from logos_execution.workspace import DataUnavailable

    ctx, ws = world.prepared(w)
    slot = next(s for s in programs.slots(plan_of(ws)) if s.entry_id == "H2-main")

    def missing(*_args, **_kwargs):
        raise DataUnavailable("the primary file was not sent")

    monkeypatch.setattr(programs, "compute", missing)
    posted = len(ctx.platform.entries)
    assert programs.compute_and_post(ctx, ws, slot, rerun=True) == {
        "error": "the primary file was not sent"
    }
    assert len(ctx.platform.entries) == posted

    def broken(*_args, **_kwargs):
        raise RuntimeError("singular matrix")

    monkeypatch.setattr(programs, "compute", broken)
    assert "result_sha256" in programs.compute_and_post(ctx, ws, slot, rerun=True)


def test_earlier_tests_on_the_same_rows_raise_the_bar_and_a_first_run_keeps_it(
    unsealed, monkeypatch
):
    ctx, ws = unsealed
    digest = lock_of(ws).split_digest
    seen = {}
    real_scan, real_confirm = exploration_tools.subgroup_scan, exploration_tools.confirm

    def scan(*args, **kwargs):
        seen["scans"] = kwargs["prior_scans"]
        return real_scan(*args, **kwargs)

    def confirm(*args, **kwargs):
        seen["reserve"] = kwargs["prior_reserve_tests"]
        return real_confirm(*args, **kwargs)

    monkeypatch.setattr(exploration_tools, "subgroup_scan", scan)
    monkeypatch.setattr(exploration_tools, "confirm", confirm)
    tried = [
        TriedCount(snapshot_sha256="s", rows=digest, procedure=PROCEDURE, count=3),
        TriedCount(snapshot_sha256="s", rows=digest, procedure="reserve", count=2),
        TriedCount(snapshot_sha256="s", rows="other rows", procedure=PROCEDURE, count=9),
        TriedCount(snapshot_sha256="another", rows=digest, procedure=PROCEDURE, count=9),
    ]
    views = ProjectViews(run_id="r", snapshot_sha256="s", tried=tried)
    monkeypatch.setattr(exploration_tools, "load_views", lambda _ctx: views)
    world.call(ctx, ws, "explore", hypothesis_id="H1", modifiers=["site"])
    world.call(ctx, ws, "propose_candidate", ledger_index=0, statement="Site s differs.")
    world.call(ctx, ws, "confirm_candidates")
    assert seen == {"scans": 3, "reserve": 2}


def test_a_run_without_project_views_tests_at_the_bar_of_a_first_run(unsealed, monkeypatch):
    ctx, ws = unsealed
    seen = {}
    real_scan = exploration_tools.subgroup_scan

    def scan(*args, **kwargs):
        seen["scans"] = kwargs["prior_scans"]
        return real_scan(*args, **kwargs)

    monkeypatch.setattr(exploration_tools, "subgroup_scan", scan)
    world.call(ctx, ws, "explore", hypothesis_id="H1", modifiers=["site"])
    assert seen == {"scans": 0}


def _unsplit(tmp_path, planted=None):
    ctx, ws = world.prepared(world.build(tmp_path, reserve=0, exploration=0, extra=planted))
    assert world.call(ctx, ws, "request_unseal")["ok"]
    return ctx, ws


def test_a_plan_with_no_split_locks_and_scans_on_its_only_rows(tmp_path):
    ctx, ws = _unsplit(tmp_path)
    entry = world.call(ctx, ws, "explore", hypothesis_id="H1", modifiers=["site"])
    assert entry["part"] == "confirmation"


def test_a_candidate_scanned_on_the_rows_that_would_test_it_gets_no_tier(tmp_path):
    ctx, ws = _unsplit(tmp_path)
    world.call(ctx, ws, "explore", hypothesis_id="H1", modifiers=["site"])
    world.call(ctx, ws, "propose_candidate", ledger_index=0, statement="Site s differs.")
    assert world.call(ctx, ws, "confirm_candidates") == {"candidates": {"C1": None}}
    card = next(c for c in mapping(ws, "candidates")["cards"] if c["id"] == "C1")
    assert card["tier"] is None
    assert card["confirmation"]["outcome"].startswith("no rows left to test it")
    assert card["confirmation"]["test"]["computed"] is False
    assert card["confirmation"]["replication"] is None
    assert card["iceman"]["interaction_p"] is None


def test_a_screen_card_on_a_split_with_no_part_to_test_it_gets_no_tier(tmp_path):
    ctx, ws = _unsplit(tmp_path, "planted")
    cards = mapping(ws, "candidates")["cards"]
    assert cards, "the planted table gives the screen a candidate"
    result = world.call(ctx, ws, "confirm_candidates")
    assert set(result["candidates"].values()) == {None}
    for card in mapping(ws, "candidates")["cards"]:
        assert card["confirmation"]["outcome"].startswith("no rows left to test it")


def test_a_split_with_exploration_rows_and_no_reserve_keeps_its_unsealed_tier(tmp_path):
    ctx, ws = _unreserved(tmp_path)
    assert world.call(ctx, ws, "confirm_candidates") == {"candidates": {"C1": "unsealed_untouched"}}


def _reserved_without_validation(unsealed, release=None):
    from logos_execution.workspace import log_event

    ctx, ws = unsealed
    put(ws, "plan", {**ws.get("plan"), "external_validation": None})
    world.call(ctx, ws, "explore", hypothesis_id="H1", modifiers=["site"])
    world.call(ctx, ws, "propose_candidate", ledger_index=0, statement="Site s differs.")
    if release:
        log_event(ws, release)
    return ctx, ws


def test_a_reserve_candidate_whose_modifier_a_release_related_is_touched(unsealed):
    release = {
        "kind": "release",
        "columns": ["group", "site"],
        "related": ["group", "site"],
        "population": [],
    }
    ctx, ws = _reserved_without_validation(unsealed, release)
    assert world.call(ctx, ws, "confirm_candidates") == {"candidates": {"C1": "unsealed_touched"}}
    assert mapping(ws, "candidates")["cards"][0]["confirmation"]["part"] == "reserve"


def test_a_reserve_candidate_no_release_related_keeps_the_reserve_tier(unsealed):
    other = {
        "kind": "release",
        "columns": ["group", "age"],
        "related": ["group", "age"],
        "population": [],
    }
    ctx, ws = _reserved_without_validation(unsealed, other)
    assert world.call(ctx, ws, "confirm_candidates") == {"candidates": {"C1": "reserve"}}

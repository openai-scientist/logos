"""The exposure screen: code tests every column against each outcome of the plan right after the
unseal, controls the false discovery rate, and makes a candidate of what stays under it."""

import copy
import json

import numpy as np
import pytest
from logos_contract.artifacts.project import ProjectViews, TriedCount
from logos_contract.handoff import AnalysisPlan, DatasetSnapshot
from logos_tables import firewall

from logos_execution import screening
from logos_execution.data.screen import SCREEN, adjustment, level_of, reaches_margin, screen
from logos_execution.data.subgroups import PROCEDURE
from logos_execution.workspace import lock_of, mapping, put
from tests.data.builders import clustered
from tests.support import world

TOKEN = "Zq7-cell-token-4417"
# sorts after the other value of ``pilot``, so it is the value the screen counts as 1
RARE = "zz-rare-cell-4417"


@pytest.fixture(scope="module")
def planted(tmp_path_factory):
    return world.build(tmp_path_factory.mktemp("planted"), extra="planted")


@pytest.fixture(scope="module")
def noise(tmp_path_factory):
    return world.build(tmp_path_factory.mktemp("noise"), extra="noise")


def unsealed(w, **settings):
    ctx, ws = world.prepared(w, settings=settings or None)
    assert world.call(ctx, ws, "request_unseal")["ok"]
    return ctx, ws


def found(ws):
    return {(c["exposure"], c["outcome"]): c for c in ws.get("screen")["candidates"]}


def test_the_screen_lists_a_planted_binary_exposure_as_a_candidate(planted):
    ctx, ws = unsealed(planted)
    screen = ws.get("screen")
    assert screen["ran"] is True and screen["outcomes"] == ["y", "z"]
    candidate = found(ws)[("pilot", "y")]
    assert candidate["estimate"] > 0.5 and candidate["q_value"] < 1e-6
    assert candidate["effect"] > screen["margin"]
    # a positive control: the matcher sees the planted pair and nothing for the outcome it lacks
    assert ("pilot", "z") not in found(ws)
    card = next(c for c in mapping(ws, "candidates")["cards"] if c["exposure"] == "pilot")
    assert card["outcome"] == "y" and card["one"] == "yes" and card["direction"] == "positive"
    assert card["tier"] is None and card["confirmation"] is None
    assert card["adjusted_for"] == ["age"]


def test_a_pair_the_plan_already_tests_is_listed_and_never_a_candidate(planted):
    ctx, ws = unsealed(planted)
    screen = ws.get("screen")
    listed = {(r["exposure"], r["outcome"]) for r in screen["in_plan"]}
    assert listed == {("group", "y"), ("group", "z")}
    # the pair is strong enough to be a candidate: only the plan keeps it out
    strong = next(r for r in screen["in_plan"] if r["outcome"] == "y")
    assert strong["q_value"] < screen["level"] and strong["effect"] > screen["margin"]
    assert ("group", "y") not in found(ws)


def test_a_table_of_noise_gives_no_candidate_and_the_count_of_tests_is_right(noise):
    ctx, ws = unsealed(noise)
    screen = ws.get("screen")
    # 4 exposures (group, age, w, pilot; site has three levels, y and z are outcomes) x 2 outcomes
    assert screen["exposures"] == 4 and screen["tests"] == 8 and screen["skipped"] == 0
    assert screen["candidates"] == []
    assert mapping(ws, "candidates").get("cards", []) == []


def test_the_screen_runs_only_after_the_unseal_and_only_once(planted):
    ctx, ws = world.prepared(planted)
    assert ws.get("screen") is None
    for tool, args in (("explore", {"hypothesis_id": "H1"}), ("confirm_candidates", {})):
        world.call(ctx, ws, tool, **args)
    assert ws.get("screen") is None
    assert world.call(ctx, ws, "request_unseal")["ok"]
    first = json.dumps(ws.get("screen"), sort_keys=True)
    put(ws, "screen", {**ws.get("screen"), "mark": 1})
    screening.screen_exposures(ctx, ws)
    assert ws.get("screen")["mark"] == 1 and json.loads(first)["tests"] == ws.get("screen")["tests"]


def test_exploring_runs_a_screen_that_is_missing_after_a_restart(planted):
    ctx, ws = unsealed(planted)
    put(ws, "screen", None)
    world.call(ctx, ws, "explore", hypothesis_id="H1")
    assert ws.get("screen")["ran"] is True


def test_the_record_holds_names_numbers_and_levels_of_candidates_only(planted):
    ctx, ws = unsealed(planted)
    screen = ws.get("screen")
    assert set(screen) == {
        "ran", "fdr", "prior_scans", "level", "margin", "rows", "outcomes", "adjusted_for",
        "cluster", "exposures", "tests", "skipped", "in_plan", "near_copy_pairs", "outcome_side",
        "candidates", "room",
    }  # fmt: skip
    for entry in [*screen["in_plan"], *screen["candidates"]]:
        assert {"estimate", "p_value", "q_value", "n", "effect"} <= set(entry)
        assert not any(isinstance(v, list) for v in entry.values())


def test_an_agent_cannot_drop_a_candidate_of_the_screen(planted):
    ctx, ws = unsealed(planted)
    before = mapping(ws, "candidates")["cards"]
    assert len(before) == 1
    for tool, args in (
        ("set_aside", {"ledger_index": 0, "reason": "not interesting"}),
        ("propose_candidate", {"ledger_index": 0, "statement": "x"}),
    ):
        assert "error" in world.call(ctx, ws, tool, **args)
    assert mapping(ws, "candidates")["cards"] == before
    assert mapping(ws, "candidates").get("set_aside", []) == []


def test_a_screen_candidate_is_confirmed_on_the_reserve_rows_and_gets_its_tier_from_code(planted):
    ctx, ws = unsealed(planted)
    result = world.call(ctx, ws, "confirm_candidates")
    assert result == {"candidates": {"C1": "replicated"}}
    card = mapping(ws, "candidates")["cards"][0]
    test = card["confirmation"]["test"]
    assert card["confirmation"]["part"] == "reserve" and test["computed"] is True
    # Bonferroni over the most candidates a run may have (5), as for every candidate
    assert test["p_adjusted"] == pytest.approx(min(1.0, test["p_one_sided"] * 5), rel=1e-6)
    assert card["confirmation"]["replication"]["tier"] == "replicated"


def test_a_pair_the_reserve_rows_do_not_show_gets_no_tier(noise):
    ctx, ws = unsealed(noise)
    card = {
        "id": "C1",
        "kind": "screen",
        "ledger_index": None,
        "hypothesis_id": "H1",
        "exposure": "w",
        "outcome": "y",
        "one": None,
        "adjusted_for": ["age"],
        "modifier": None,
        "level": None,
        "direction": "positive",
        "timing": "unknown",
        "statement": "x",
        "tier": None,
        "confirmation": None,
    }
    put(ws, "candidates", {"cards": [card]})
    world.call(ctx, ws, "confirm_candidates")
    agrees = mapping(ws, "candidates")["cards"][0]["confirmation"]["test"]["sign_agrees"]
    # read in the direction opposite to the estimate's sign, a pair of noise cannot earn a tier
    opposite = "negative" if agrees else "positive"
    put(ws, "candidates", {"cards": [{**card, "direction": opposite}]})
    assert world.call(ctx, ws, "confirm_candidates") == {"candidates": {"C1": None}}
    done = mapping(ws, "candidates")["cards"][0]["confirmation"]
    assert done["outcome"] == "not confirmed on the reserve rows"
    assert done["test"]["sign_agrees"] is False and done["part"] == "reserve"


def test_a_second_run_on_the_project_raises_the_bar_through_the_prior_tests(planted, monkeypatch):
    ctx, ws = world.prepared(planted)
    digest = lock_of(ws).split_digest
    tried = [
        TriedCount(snapshot_sha256="s", rows=digest, procedure=PROCEDURE, count=3),
        TriedCount(snapshot_sha256="s", rows=digest, procedure=SCREEN, count=1),
        TriedCount(snapshot_sha256="s", rows="other rows", procedure=PROCEDURE, count=9),
        TriedCount(snapshot_sha256="another", rows=digest, procedure=PROCEDURE, count=9),
    ]
    views = ProjectViews(run_id="r", snapshot_sha256="s", tried=tried)
    monkeypatch.setattr(screening, "load_views", lambda _ctx: views)
    assert world.call(ctx, ws, "request_unseal")["ok"]
    screen = ws.get("screen")
    assert screen["prior_scans"] == 4
    assert screen["level"] == pytest.approx(0.05 / 5)


def test_the_level_is_shared_among_the_earlier_scans():
    assert level_of(0.05, 0) == 0.05
    assert level_of(0.05, 3) == pytest.approx(0.0125)
    assert level_of(0.05, -2) == 0.05


def test_earlier_scans_on_the_same_rows_raise_the_bar_until_a_candidate_falls_under_it(
    planted, monkeypatch
):
    ctx, ws = unsealed(planted)
    q = found(ws)[("pilot", "y")]["q_value"]
    ctx, ws = world.prepared(planted)
    tried = [
        TriedCount(
            snapshot_sha256="s",
            rows=lock_of(ws).split_digest,
            procedure=SCREEN,
            count=2 * int(0.05 / q),
        )
    ]
    views = ProjectViews(run_id="r", snapshot_sha256="s", tried=tried)
    monkeypatch.setattr(screening, "load_views", lambda _ctx: views)
    assert world.call(ctx, ws, "request_unseal")["ok"]
    assert ws.get("screen")["candidates"] == []
    assert ws.get("screen")["level"] < q


def test_the_screen_leaves_no_room_to_the_candidates_beyond_the_settings(planted):
    ctx, ws = unsealed(planted, explore_max_candidates=0)
    screen = ws.get("screen")
    assert screen["room"] == 0
    assert (
        screen["candidates"][0]["exposure"] == "pilot" and screen["candidates"][0]["card"] is None
    )
    assert mapping(ws, "candidates").get("cards", []) == []


def test_the_bundle_lists_the_screen_under_the_exploration(planted):
    from logos_execution.handoff import build_bundle, build_results_md

    ctx, ws = unsealed(planted)
    world.call(ctx, ws, "confirm_candidates")
    bundle = build_bundle(ws)
    (entry,) = [d for d in bundle.diagnostics if d.get("kind") == "exposure_screen"]
    assert entry["candidates"][0]["tier"] == "replicated"
    text = build_results_md(ws)
    assert "Exposure screen." in text and "pilot and y" in text
    assert "association" in text and "post hoc" in text
    assert [c.confirmation_tier.value for c in bundle.candidates] == ["replicated"]


def test_an_effect_is_ruled_out_only_when_its_whole_interval_is_below_the_margin():
    near = {"estimate": 2.0, "se": 0.2, "effect": 0.19}
    assert reaches_margin(near, 0.2)
    assert not reaches_margin({"estimate": 2.0, "se": 0.02, "effect": 0.15}, 0.2)
    assert reaches_margin({"estimate": -2.0, "se": 0.2, "effect": 0.19}, 0.2)


def _copy_plan(w, fork_covariates):
    """The plan of ``w`` with a comparison fork of H1 that adjusts for ``fork_covariates``."""
    plan = AnalysisPlan.model_validate(copy.deepcopy(w.plan))
    fork = copy.deepcopy(plan.robustness["H1"]["forks"][0])
    fork.update({"name": "wide_adjustment", "comparison": "adjustment_set"})
    fork["program"]["covariates"] = fork_covariates
    plan.robustness["H1"]["forks"].append(fork)
    return plan


def test_the_adjustment_leaves_out_the_covariates_of_a_comparison_fork(planted):
    without = adjustment(AnalysisPlan.model_validate(planted.plan), planted.frame)
    plan = _copy_plan(planted, ["age", "site", "w"])
    assert adjustment(plan, planted.frame) == without == {"y": ["age"], "z": []}
    # positive control: a fork of the agent without the key still counts
    del plan.robustness["H1"]["forks"][-1]["comparison"]
    assert adjustment(plan, planted.frame)["y"] == ["age", "site", "w"]


def test_a_real_effect_is_a_candidate_although_a_comparison_fork_holds_a_copy_of_the_outcome(
    planted,
):
    frame = planted.frame.copy()
    noise = np.random.default_rng(3).normal(0, 0.02, len(frame))
    frame["y_copy"] = (frame["y"] + noise).round(4)
    plan = _copy_plan(planted, ["age", "y_copy"])
    keep = np.ones(len(frame), dtype=bool)
    snapshot = DatasetSnapshot.model_validate(planted.snapshot)
    found = screen(
        frame, keep, plan, snapshot, fdr=0.05, margin=0.2, min_rows=30, min_cell=5, prior_scans=0
    )
    assert found["adjusted_for"]["y"] == ["age"]
    assert any(c["exposure"] == "pilot" and c["outcome"] == "y" for c in found["candidates"])


def _with_near_copy(w, frame):
    snapshot = DatasetSnapshot.model_validate(
        {
            **w.snapshot,
            "findings": [
                {
                    "id": "near_copy:y+y_copy",
                    "check_id": "near_copy",
                    "category": "plausibility",
                    "columns": ["y_copy", "y"],
                }
            ],
        }
    )
    plan = AnalysisPlan.model_validate(copy.deepcopy(w.plan))
    keep = np.ones(len(frame), dtype=bool)
    return screen(
        frame, keep, plan, snapshot, fdr=0.05, margin=0.2, min_rows=30, min_cell=5, prior_scans=0
    )


def test_an_outcome_and_its_near_copy_are_listed_and_never_a_candidate(planted):
    frame = planted.frame.copy()
    frame["y_copy"] = (frame["y"] + np.random.default_rng(3).normal(0, 0.02, len(frame))).round(4)
    frame["y_lookalike"] = (
        frame["y"] + np.random.default_rng(4).normal(0, 0.02, len(frame))
    ).round(4)
    found = _with_near_copy(planted, frame)
    assert [(r["exposure"], r["outcome"]) for r in found["near_copy_pairs"]] == [("y_copy", "y")]
    pairs = {(c["exposure"], c["outcome"]) for c in found["candidates"]}
    assert ("y_copy", "y") not in pairs
    # positive controls: the same copy not named by the snapshot, and the planted effect, stay
    assert ("y_lookalike", "y") in pairs and ("pilot", "y") in pairs


def _timeline(placed):
    """A timeline that places each column of ``placed`` (column: (tier, status))."""
    return {
        "tiers": ["before", "concurrent", "after"],
        "columns": {
            c: {"value": tier, "status": status, "source": "model" if status == "proposed" else
                "researcher"}
            for c, (tier, status) in placed.items()
        },
    }  # fmt: skip


def _with_common_cause(w, frame, placed=None):
    raw = copy.deepcopy(w.snapshot)
    if placed is not None:
        raw["timeline"] = _timeline(placed)
    snapshot = DatasetSnapshot.model_validate(raw)
    plan = AnalysisPlan.model_validate(copy.deepcopy(w.plan))
    keep = np.ones(len(frame), dtype=bool)
    return screen(
        frame, keep, plan, snapshot, fdr=0.05, margin=0.2, min_rows=30, min_cell=5, prior_scans=0
    )


#: The order that lets ``cause`` stand in an adjustment: a confirmed claim before the outcome.
CAUSE_BEFORE = {"cause": ("before", "confirmed")}


def _weakened_table(planted, filled=None, placed=CAUSE_BEFORE):
    rng = np.random.default_rng(5)
    frame = planted.frame.copy()
    # the outcome moves with the common cause, the fake exposure follows it and does nothing
    cause = (frame["y"] - frame["y"].mean()) / frame["y"].std()
    frame["cause"] = (cause + rng.normal(0, 1.0, len(frame))).round(4)
    frame["follows"] = (frame["cause"] + rng.normal(0, 1.0, len(frame))).round(4)
    if filled is not None:
        frame.loc[frame.index[filled:], "cause"] = np.nan
    record = _with_common_cause(planted, frame, placed)
    return {(c["exposure"], c["outcome"]): c for c in record["candidates"]}, record


def test_a_candidate_a_measured_common_cause_weakens_says_so_and_stays(planted):
    pairs, _ = _weakened_table(planted)
    weak = pairs[("follows", "y")]["attenuated"]
    assert "cause" in weak["columns"] and abs(weak["after"]) <= 0.5 * abs(weak["before"])
    # positive control: the planted effect is not weakened
    assert "attenuated" not in pairs[("pilot", "y")]


@pytest.mark.parametrize(
    "placed",
    [{}, {"cause": ("before", "proposed")}],
    ids=["unknown order", "proposed order"],
)
def test_a_column_whose_order_nobody_confirmed_never_adjusts_a_candidate(planted, placed):
    # the same common cause as above: only a confirmed order lets it into the refit
    pairs, _ = _weakened_table(planted, placed=placed)
    assert "attenuated" not in pairs[("follows", "y")]
    confirmed, _ = _weakened_table(planted)
    assert "cause" in confirmed[("follows", "y")]["attenuated"]["columns"]


def _descendant_table(planted):
    """The planted table with ``later``, a column the outcome causes, and ``drifts``, an exposure
    that only goes with ``later``."""
    rng = np.random.default_rng(9)
    frame = planted.frame.copy()
    frame["later"] = (frame["y"] + rng.normal(0, 0.7 * frame["y"].std(), len(frame))).round(4)
    frame["drifts"] = (frame["later"] + rng.normal(0, 1.0, len(frame))).round(4)
    return frame


@pytest.mark.parametrize("status", ["proposed", "confirmed"])
def test_a_column_placed_after_the_outcome_is_never_a_candidate_nor_an_adjustment(planted, status):
    frame = _descendant_table(planted)
    placed = {"later": ("after", status), "drifts": ("before", "confirmed")}
    record = _with_common_cause(planted, frame, placed)
    pairs = {(c["exposure"], c["outcome"]): c for c in record["candidates"]}
    assert ("later", "y") not in pairs and "later" in record["outcome_side"]
    assert "later" not in (pairs[("drifts", "y")].get("attenuated") or {}).get("columns", [])
    # positive control: with no claim on it, the same column is a candidate whose order is unknown
    # and it may weaken a candidate whose order is confirmed only when its own order is confirmed
    open_ = _with_common_cause(planted, frame, {"drifts": ("before", "confirmed")})
    shown = {(c["exposure"], c["outcome"]): c for c in open_["candidates"]}
    assert shown[("later", "y")]["order"] == "unknown"
    assert shown[("drifts", "y")]["order"] == "confirmed"
    assert "later" not in open_["outcome_side"]
    # and the refit would take it in if a confirmed claim (wrongly) put it first
    wrong = _with_common_cause(
        planted, frame, {"later": ("before", "confirmed"), "drifts": ("before", "confirmed")}
    )
    weak = next(c for c in wrong["candidates"] if c["exposure"] == "drifts")["attenuated"]
    assert "later" in weak["columns"]


def test_a_column_the_dictionary_calls_an_outcome_is_never_a_candidate(planted):
    frame = _descendant_table(planted)
    raw = copy.deepcopy(planted.snapshot)
    raw["dictionary"] = [*raw["dictionary"], {"column": "later", "role": "outcome"}]
    snapshot = DatasetSnapshot.model_validate(raw)
    plan = AnalysisPlan.model_validate(copy.deepcopy(planted.plan))
    keep = np.ones(len(frame), dtype=bool)
    record = screen(
        frame, keep, plan, snapshot, fdr=0.05, margin=0.2, min_rows=30, min_cell=5, prior_scans=0
    )
    assert "later" in record["outcome_side"]
    assert not any(c["exposure"] == "later" for c in record["candidates"])
    # positive control: without the dictionary's word the same column is a candidate
    assert any(
        c["exposure"] == "later" for c in _with_common_cause(planted, frame, {})["candidates"]
    )


def test_a_candidate_of_unknown_order_says_the_outcome_may_act_on_it_and_never_confirmed():
    from logos_execution.report.render import _screen_lines

    def text(order):
        candidate = {
            "exposure": "late_visits", "outcome": "recovery", "estimate": 2.1, "q_value": 1e-9,
            "n": 900, "result": "tier reserve", "order": order,
        }  # fmt: skip
        diagnostics = [
            {"kind": "exposure_screen", "ran": True, "candidates": [candidate],
             "outcome_side": ["recovery_6m"]}
        ]  # fmt: skip
        return "\n".join(_screen_lines(type("Bundle", (), {"diagnostics": diagnostics})()))

    unknown = text("unknown")
    assert "recovery may have acted on late_visits" in unknown
    assert "order of late_visits and recovery is unknown" in unknown
    assert "confirmed" not in unknown.replace("not confirmed", "")
    assert "recovery_6m" in unknown and "consequence" in unknown
    # positive control: a confirmed order carries no caution
    assert "may have acted on" not in text("confirmed")


def test_the_tier_tests_of_a_weakened_candidate_adjust_for_the_tied_columns(planted):
    pairs, record = _weakened_table(planted)
    found = screening.card_adjustment(record, pairs[("follows", "y")])
    assert "cause" in found and "age" in found and "follows" not in found
    assert screening.card_adjustment(record, pairs[("pilot", "y")]) == ["age"]


def test_a_column_filled_on_few_rows_cannot_weaken_a_candidate(planted):
    pairs, _ = _weakened_table(planted, filled=40)
    assert "cause" not in (pairs[("follows", "y")].get("attenuated") or {}).get("columns", [])


def test_results_say_what_the_tied_columns_did_to_a_candidate():
    from logos_execution.report.render import _screen_lines

    candidate = {
        "exposure": "visits", "outcome": "change", "estimate": -1.1, "q_value": 1e-5, "n": 900,
        "attenuated": {"columns": ["baseline"], "before": -1.1, "after": -0.01, "n": 880},
    }  # fmt: skip
    bundle = type(
        "Bundle",
        (),
        {"diagnostics": [{"kind": "exposure_screen", "ran": True, "candidates": [candidate]}]},
    )()
    text = "\n".join(_screen_lines(bundle))
    assert "Adjusting also for baseline took the estimate from -1.1 to -0.01" in text
    assert "on the same 880 rows" in text


def test_the_validation_test_clusters_by_the_unit_the_table_repeats():
    frame = clustered(3, clusters=20, size=5)
    assert screening.validation_cluster(frame, {"group", "y"}) == "school_id"
    assert screening.validation_cluster(frame, {"school_id", "y"}) is None
    assert screening.validation_cluster(frame.drop(columns="school_id"), {"y"}) is None


def _rare_valued(planted, count: int) -> tuple:
    """The planted table with ``pilot`` holding a token that no other column has in ``count`` rows,
    and ``y`` raised where the token stands."""
    frame = planted.frame.copy()
    frame["pilot"] = "no"
    frame.loc[frame.index[:count], "pilot"] = RARE
    frame["y"] = (frame["y"] + 0.8 * (frame["pilot"] == RARE)).round(4)
    plan = AnalysisPlan.model_validate(planted.plan)
    snapshot = DatasetSnapshot.model_validate(planted.snapshot)
    keep = np.ones(len(frame), dtype=bool)
    found = screen(
        frame, keep, plan, snapshot, fdr=0.05, margin=0.2, min_rows=30, min_cell=5, prior_scans=0
    )
    return frame, found


def test_a_value_in_fewer_rows_than_the_floor_never_reaches_a_candidate(planted):
    frame, found = _rare_valued(planted, 3)
    assert RARE in frame["pilot"].to_list()  # the matcher finds the token where it is
    assert not any(c["exposure"] == "pilot" for c in found["candidates"])
    assert RARE not in json.dumps(found, default=str)
    # positive control: the same token in as many rows as the floor needs is a candidate's ``one``
    _, shown = _rare_valued(planted, 120)
    (candidate,) = [c for c in shown["candidates"] if c["exposure"] == "pilot"]
    assert candidate["one"] == RARE


def test_a_screen_the_firewall_withheld_is_recorded_without_the_cell_and_without_candidates(
    planted, monkeypatch
):
    real = firewall._UNLISTED["exposure_scan"]
    raw: list[dict] = []

    def leaking(frame, args):
        found = real(frame, args)
        raw.append({"exposure_scan": {**found["exposure_scan"], "first": TOKEN}})
        return raw[-1]

    monkeypatch.setitem(firewall._UNLISTED, "exposure_scan", leaking)
    ctx, ws = unsealed(planted)
    # positive control: the token is in the raw answer of the operation
    assert TOKEN in json.dumps(raw)
    record = ws.get("screen")
    assert record == {"ran": False, "gaps": ["the screen failed: ValueError"]}
    assert TOKEN not in json.dumps(record)
    assert mapping(ws, "candidates").get("cards", []) == []


def test_a_confirmation_the_firewall_withheld_is_recorded_as_a_test_that_cannot_run(
    planted, monkeypatch
):
    ctx, ws = unsealed(planted)
    real = firewall._UNLISTED["exposure_scan"]
    monkeypatch.setitem(
        firewall._UNLISTED,
        "exposure_scan",
        lambda f, a: {"exposure_scan": {**real(f, a)["exposure_scan"], "first": TOKEN}},
    )
    world.call(ctx, ws, "confirm_candidates")
    card = mapping(ws, "candidates")["cards"][0]
    assert card["tier"] is None
    assert card["confirmation"]["test"]["computed"] is False
    assert "withheld" in card["confirmation"]["test"]["reason"]
    assert TOKEN not in json.dumps(card)

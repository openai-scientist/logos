"""The exposure screen: code tests every column against each outcome of the plan right after the
unseal, controls the false discovery rate, and makes a candidate of what stays under it."""

import json

import numpy as np
import pytest
from logos_contract.artifacts.project import ProjectViews, TriedCount
from logos_contract.handoff import AnalysisPlan, DatasetSnapshot
from logos_tables import firewall

from logos_execution import screening
from logos_execution.data.screen import SCREEN, screen
from logos_execution.data.subgroups import PROCEDURE
from logos_execution.workspace import lock_of, mapping, put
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

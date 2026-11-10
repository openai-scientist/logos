"""An agent searches for leads from a finding; code relates the columns on the exploration rows
only, keeps a lead only below the noise bar of shuffles, and hands the leads on as exploratory, each
with the call that computes it again."""

from __future__ import annotations

import io

import numpy as np
import pandas as pd
import pytest
from logos_tables.covariate_screen import related_p
from logos_tables.ops import OPS, cleaned
from logos_tables.recipe import kept_words
from logos_tables.relations import Rows, _part_rows

from logos_dataset import derived, handoff, leads, tables
from logos_dataset.tools import dataset_tools
from logos_dataset.tools.leads import _schema
from logos_dataset.workspace import PRIMARY, put
from tests.support import call, mapped, pair, prepared

TARGET = "YearsCode"


def _primary() -> bytes:
    frame = pd.read_csv(io.BytesIO(pair.primary_csv()))
    rng = np.random.default_rng(11)
    years = pd.to_numeric(frame[TARGET], errors="coerce").fillna(10)
    frame["Planted"] = years + rng.normal(scale=years.std(), size=len(frame))
    frame["Noise"] = rng.normal(size=len(frame))
    return frame.to_csv(index=False).encode()


@pytest.fixture
def state(tmp_path):
    ctx, ws = prepared(tmp_path, primary=_primary())
    mapped(ctx, ws)  # the split is drawn
    return ctx, ws


def _exploration(ctx, ws) -> pd.DataFrame:
    recipe = derived.recipe_of(ws)
    frame = cleaned(tables.read_table(ctx, PRIMARY, kept_words(recipe.steps)), recipe)
    return frame, _part_rows(frame, Rows.model_validate(leads.screen.exploration_rows(ws)))


def _numbers(frame: pd.DataFrame) -> pd.DataFrame:
    return frame[[TARGET, "Planted"]].apply(pd.to_numeric, errors="coerce").dropna()


def test_the_description_holds_every_rule_and_the_target_is_an_enum_of_finding_columns(state):
    held = next(t for t in dataset_tools() if t.tool.name == "investigate")
    for rule in leads.RULES:
        assert f"- {rule.text}" in held.tool.description
    offered = _schema(state[1])["properties"]["target"]["enum"]
    assert TARGET in offered and "Noise" not in offered  # no finding is about Noise


def test_a_planted_relation_is_a_lead_and_noise_is_not(state):
    ctx, ws = state
    result = call(ctx, ws, "investigate", target=TARGET, candidates=["Planted", "Noise"])
    assert result["check"] == "accepted"
    assert result["leads"] == ["Planted"]
    (lead,) = handoff.build_snapshot(ws).leads
    assert (lead.target, lead.column, lead.label, lead.kind) == (
        TARGET,
        "Planted",
        "exploratory",
        "relation",
    )
    assert lead.finding_id == leads.targets(ws)[TARGET]
    assert lead.p_value < lead.noise_bar and lead.candidates == 2
    (line,) = leads.lines(ws)
    assert "Planted relates to YearsCode" in line and "changes no verdict" in line
    assert "## Leads for your hypotheses (exploratory)" in handoff.build_data_card_markdown(ws)


def test_a_lead_is_computed_on_the_exploration_rows_and_its_call_gives_it_again(state):
    ctx, ws = state
    call(ctx, ws, "investigate", target=TARGET, candidates=["Planted", "Noise"])
    (lead,) = leads.snapshot(ws)
    assert lead.call["args"]["rows"]["parts"] == ["exploration"]
    frame, part = _exploration(ctx, ws)
    assert 0 < len(part) < len(frame)
    both = _numbers(part)
    assert lead.n == len(both)
    shown = related_p(both[TARGET], True, both["Planted"], True)
    assert lead.p_value == pytest.approx(shown, rel=1e-9, abs=0)
    # the control: every row of the table gives another p value
    whole = _numbers(frame)
    assert len(whole) > len(both)
    assert related_p(whole[TARGET], True, whole["Planted"], True) != pytest.approx(
        shown, rel=1e-3, abs=0
    )
    again = OPS["lead_scan"](frame, lead.call["args"])["lead_scan"]
    assert again["noise_bar"]["p_value"] == lead.noise_bar
    assert next(t for t in again["tests"] if t["column"] == "Planted")["p_value"] == lead.p_value


def test_each_way_to_break_a_search_comes_back_with_the_rule_and_the_fix(state):
    ctx, ws = state
    broken = {
        "a column no finding is about": {"target": "Noise"},
        "a candidate the table lacks": {"target": TARGET, "candidates": ["Nowhere"]},
        "the target as its own candidate": {"target": TARGET, "candidates": [TARGET]},
    }
    for label, args in broken.items():
        result = call(ctx, ws, "investigate", **args)
        assert "error" in result and result["check"] and result["next"], label
    assert leads.recorded(ws)["runs"] == []
    call(ctx, ws, "investigate", target=TARGET, candidates=["Noise"])
    again = call(ctx, ws, "investigate", target=TARGET, candidates=["Noise"])
    assert "searched already" in again["error"]


def test_the_budget_of_searches_ends_the_investigation(state):
    ctx, ws = state
    put(ws, "limits", {**(ws.get("limits") or {}), "investigate_max_ops": 1})
    assert leads.check_investigation(ws).ok is False
    call(ctx, ws, "investigate", target=TARGET, candidates=["Noise"])
    assert leads.check_investigation(ws).ok is True  # targets are left, but the budget is spent
    other = next(t for t in leads.open_targets(ws))
    refused = call(ctx, ws, "investigate", target=other, candidates=["Noise"])
    assert "searches of the investigation are spent" in refused["error"]


def test_no_lead_may_be_kept_when_leads_are_turned_off(state):
    _, ws = state
    put(ws, "limits", {**(ws.get("limits") or {}), "leads_max": 0})
    check = leads.check_investigation(ws)
    assert check.ok and check.not_applicable

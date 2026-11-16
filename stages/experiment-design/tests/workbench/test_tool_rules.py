"""The workbench tools declare their hard rules once: each description prints them word for word,
the same list checks the call, a refusal names the rule broken and its fix, and a call that breaks
none answers ``accepted``."""

from __future__ import annotations

from logos_engine.harness.tool_rules import ACCEPTED

from logos_experiment_design.tools import design_tools
from logos_experiment_design.tools.workbench_rules import (
    ADJUSTMENT_RULES,
    COLUMNS,
    COMPARISON_RULES,
    DIFFER,
    FAMILY_RULES,
    GROUPS,
    KNOWN,
    MARGIN_RULES,
    NOT_ENDS,
    ON_MENU,
    TRY_RULES,
)
from tests.support import world
from tests.workbench.test_design import _built
from tests.workbench.test_tools import _with_a_choice

DECLARED = {
    "change_family": FAMILY_RULES,
    "set_adjustment": ADJUSTMENT_RULES,
    "try_adjustment": TRY_RULES,
    "set_comparison": COMPARISON_RULES,
    "ask_margin": MARGIN_RULES,
}
REASON = "the model does not compute with the other columns held fixed"


def test_each_workbench_tool_prints_every_rule_it_checks():
    tools = {t.tool.name: t.tool.description for t in design_tools()}
    for name, rules in DECLARED.items():
        assert "Hard rules" in tools[name], name
        assert all(f"- {rule.text}" in tools[name] for rule in rules), name


def test_a_broken_rule_comes_back_with_its_words_and_its_fix(tmp_path):
    ctx, ws, _ = _built(tmp_path)
    refused = world.call(ctx, ws, "change_family", hypothesis_id="H1", family="kruskal")
    assert "not on the menu" in refused["error"] and "second path" in refused["error"]
    assert refused["check"] == ON_MENU.text and refused["next"] == ON_MENU.fix
    # positive control: a family of the menu passes every rule and says so
    hid, family = _with_a_choice(ws)
    done = world.call(ctx, ws, "change_family", hypothesis_id=hid, family=family)
    assert done["ok"] is True and done["check"] == ACCEPTED and "error" not in done


def test_every_rule_an_adjustment_breaks_is_named(tmp_path):
    ctx, ws, _ = _built(tmp_path)
    hid, program = next((h, p) for h, p in ws.get("programs").items() if p["covariates"])
    before = list(program["covariates"])
    outcome = program["outcome"][0]
    refused = world.call(
        ctx,
        ws,
        "set_adjustment",
        hypothesis_id=hid,
        covariates=["NotAColumn", outcome],
        reason=REASON,
    )
    assert "NotAColumn is not a column of the table" in refused["error"]
    assert f"{outcome} is the exposure or the outcome" in refused["error"]
    assert refused["check"] == f"{COLUMNS.text} | {NOT_ENDS.text}"
    assert ws.get("programs")[hid]["covariates"] == before
    # positive control: the columns the plan already holds break no rule
    kept = world.call(
        ctx, ws, "set_adjustment", hypothesis_id=hid, covariates=before[:1], reason=REASON
    )
    assert kept["check"] == ACCEPTED, kept


def test_a_rule_that_needs_a_known_hypothesis_stays_quiet_until_it_is_known(tmp_path):
    ctx, ws, _ = _built(tmp_path)
    refused = world.call(ctx, ws, "try_adjustment", hypothesis_id="H9", covariates=["NotAColumn"])
    assert refused["check"] == KNOWN.text and "H9 is not a hypothesis" in refused["error"]
    # control: outside a workbench run only the first rule is named, with the repair tool
    (tmp_path / "plain").mkdir()
    plain, plain_ws = world.world(tmp_path / "plain")
    outside = world.call(plain, plain_ws, "change_family", hypothesis_id="H9", family="x")
    assert outside["check"] == FAMILY_RULES[0].text and "set_program" in outside["next"]
    assert "not a workbench run" in outside["error"]


def test_a_comparison_of_one_group_with_itself_is_refused_by_its_rule(tmp_path):
    ctx, ws, _ = _built(tmp_path)
    hid, program = next(
        (h, p) for h, p in ws.get("programs").items() if p.get("reference_level") is not None
    )
    group = program["reference_level"]
    same = world.call(
        ctx,
        ws,
        "set_comparison",
        hypothesis_id=hid,
        compared=group,
        reference=group,
        reason="the hypothesis is about this group",
    )
    assert same["check"] == DIFFER.text and "must differ" in same["error"]
    mars = world.call(
        ctx,
        ws,
        "set_comparison",
        hypothesis_id=hid,
        compared="Mars",
        reference=group,
        reason="the hypothesis is about Mars",
    )
    assert mars["check"] == GROUPS.text and "is not a group of" in mars["error"]

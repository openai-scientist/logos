"""The core of the Writing Workspace on a research package Execution froze."""

from __future__ import annotations

import json
from pathlib import Path

from logos_paper import cards, checks, facts, render

CONTENTS = json.loads((Path(__file__).parent / "fixtures" / "contents.json").read_text("utf-8"))


def _sheet():
    found = facts.sheet(CONTENTS)
    return found, facts.numbers(found)


def test_the_sheet_names_each_claim_by_the_result_it_rests_on():
    found, _ = _sheet()
    assert set(found["claims"]) == {"H1", "H2"}
    h1 = found["claims"]["H1"]
    assert h1["rows"] == "sealed" and h1["conclusion"] == "equivalent"
    assert all(r["id"].startswith("R") for r in found["results"])
    assert not any("-" * 4 in json.dumps(r) for r in found["results"])  # no platform id needed


def test_a_number_the_package_holds_passes_rounded_and_an_invented_one_fails():
    found, values = _sheet()
    est = found["claims"]["H1"]
    r = next(x for x in found["results"] if x["id"] == est["result"])
    good = {"Results": f"For H1 the difference was {r['estimate']:.3f} "
                       f"(95% interval {r['low']:.2f} to {r['high']:.2f})."}  # fmt: skip
    assert not checks.numbers(good, values)
    bad = {"Results": "For H1 the difference was 0.173."}
    failed = checks.numbers(bad, values)
    assert failed and "0.173" in failed[0].why


def test_a_marker_names_a_kept_paper():
    found, _ = _sheet()
    failed = checks.citations({"Introduction": "Earlier work agrees [S1]."}, [])
    assert failed and "[S1]" in failed[0].why


def test_the_results_must_carry_the_conclusion_the_rule_reached():
    found, _ = _sheet()
    claims = found["claims"]
    ok = {"Abstract": "H1 and H2 were practically equivalent.",
          "Results": "H1: practically equivalent. H2: practically equivalent."}  # fmt: skip
    assert not checks.conclusions(ok, claims)
    wrong = {"Abstract": "H1 was significantly better.", "Results": "H1 outperformed."}
    assert checks.conclusions(wrong, claims)


def test_an_exploration_confirms_nothing_and_an_association_names_no_cause():
    failed = checks.claim_level({"Discussion": "This confirms the idea. Age causes saying yes."},
                                "exploration", "associational")  # fmt: skip
    assert {f.why.split(":")[0] for f in failed} >= {
        "an exploration confirms nothing",
        "the plan claims no cause",
    }
    assert not checks.claim_level({"Results": "The results in Table 2 hold."}, "exploration", None)


def test_the_cards_carry_the_record_and_wait_for_a_warrant():
    found, _ = _sheet()
    made = cards.cards(found)
    assert [c["id"] for c in made] == ["H1", "H2"]
    assert made[0]["warrant"] is None and made[0]["claim"]["conclusion"] == "equivalent"
    graph = cards.aif(cards.with_warrants(made, {"H1": "Shares compare by risk difference."}))
    assert {n["type"] for n in graph["nodes"]} >= {"I", "RA"}


def test_the_paper_renders_to_latex_with_its_figures():
    found, _ = _sheet()
    sections = {"Abstract": "A **short** abstract with 50% and ± signs.", "Results": "R."}
    tex = render.latex("A title", sections, found,
                       [{"id": "Figure 1", "file": "fig1.png", "title": "Effect"}])  # fmt: skip
    assert "\\begin{abstract}" in tex and "\\textbf{short}" in tex and "50\\%" in tex
    assert "\\includegraphics" in tex and "Figure 1" in tex
    md = render.markdown("A title", sections, found)
    assert render.sections_of(md)["Results"] == "R."


def test_a_long_hypothesis_id_reaches_the_paper_as_h1():
    long = json.loads(json.dumps(CONTENTS).replace('"H1"', '"hypothesis-5eb0d91ffed7e629"'))
    found = facts.sheet(long)
    assert "H1" in found["claims"] and "hypothesis-5eb0" not in json.dumps(found)


def test_a_denied_claim_is_not_a_claim():
    said = {"Limitations": "File order has not been established as time. It does not confirm H1."}
    assert not checks.claim_level(said, "exploration", None)
    assert checks.claim_level(
        {"Discussion": "The study establishes the order."}, "exploration", None
    )

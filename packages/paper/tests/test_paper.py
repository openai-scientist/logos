"""The core of the Writing Workspace on a research package Execution froze."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from logos_paper import cards, checks, exhibits, facts, render

CONTENTS = json.loads((Path(__file__).parent / "fixtures" / "contents.json").read_text("utf-8"))
FAMILY = Path(__file__).parent / "fixtures" / "family.json"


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
    made = exhibits.exhibits(CONTENTS, found)
    tex = render.latex("A title", sections, found, made)
    assert "\\begin{abstract}" in tex and "\\textbf{short}" in tex and "50\\%" in tex
    assert "\\begin{tikzpicture}" in tex and made[0]["title"].split(":")[0] in tex
    md = render.markdown("A title", sections, found)
    assert render.sections_of(md)["Results"] == "R."


def test_a_long_hypothesis_id_reaches_the_paper_as_h1():
    long = json.loads(json.dumps(CONTENTS).replace('"H1"', '"hypothesis-5eb0d91ffed7e629"'))
    found = facts.sheet(long)
    assert "H1" in found["claims"] and "hypothesis-5eb0" not in facts.text(found)


def test_a_denied_claim_is_not_a_claim():
    said = {"Limitations": "File order has not been established as time. It does not confirm H1."}
    assert not checks.claim_level(said, "exploration", None)
    assert checks.claim_level(
        {"Discussion": "The study establishes the order."}, "exploration", None
    )


def test_the_counts_of_the_groups_are_told():
    """A live run wrote that the study held no group counts: only its figure did."""
    found, values = _sheet()
    groups = next(f for f in found["figures"] if f["key"] == "groups")
    assert all(r["n"] in values for r in groups["rows"])


def test_a_fix_changes_the_failing_sentences_and_nothing_else():
    """A live run answered a fix with two sentences, and the Results lost every number."""
    body = "H1 was\nworse. The gap was -0.061 (R12).\n\nIt causes harm. The end."
    failed = [checks.Failure("level", "Results", "It causes harm.", "no cause"),
              checks.Failure("number", "Results", "H1 was worse.", "a"),
              checks.Failure("conclusion", "Results", "H1 was worse.", "b"),
              checks.Failure("conclusion", "Results", "", "H2 is not named")]  # fmt: skip
    made = checks.mended(body, failed,
                         {"1": "It goes with harm.", "2": "H1 was equivalent.", "3": r"H2 \1 too."})
    assert made == ("H1 was equivalent. The gap was -0.061 (R12).\n\nIt goes with harm. The end."
                    "\n\nH2 \\1 too.")  # fmt: skip
    # an answer that is missing or no text leaves its sentence, and moves no other
    some = checks.mended(body, failed, {"1": None, "2": "H1 was equivalent."})
    assert some == body.replace("H1 was\nworse.", "H1 was equivalent.")
    assert checks.mended(body, failed, ["H1 was equivalent."]) == body
    # a rewrite that says the sentence beside it again does not say it twice
    twice = checks.mended(body, failed, {"2": "H1 was equivalent. The gap was -0.061 (R12)."})
    assert twice == some
    # a doubt of the reader about the end of a sentence code faults whole: a live run printed
    # "19,604 reais.spective groups; ... 19,604 reais."
    both = [
        checks.Failure("number", "Results", "The gap was -0.061 (R12).", "a"),
        checks.Failure("reading", "Results", "H1 was worse. The gap was -0.061 (R12).", "b"),
    ]
    assert checks.mended(body, both, {"1": "It was small.", "2": "Both were small."}) == (
        "Both were small.\n\nIt causes harm. The end.")  # fmt: skip


def test_a_table_beside_the_plan_keeps_its_units():
    """Live runs captioned shares as percentage points, and a mean weight as US dollars."""
    shares = {"rate_a": 0.0773, "rate_b": 0.1104, "difference": 0.1104 - 0.0773}
    of = {"designs": [{"design": "d", "metric": "risk_difference"}]}
    at = {"design": "d", "key": "extra"}
    assert exhibits._in_points(of, {"rows": [shares]}, at)
    assert not exhibits._in_points(of, {"rows": [{**shares, "difference": 0.5}]}, at)
    row = {"analysis": "a", "by": "assistant", "estimate": 0.693, "n": 90}
    (made,) = exhibits._linked({}, {"rows": [row]})
    assert made["estimate"] is None and made["other value"] == 0.693


def test_true_sentences_of_a_live_run_pass():
    found, values = _sheet()
    said = {
        "Abstract": "For H1 the gap was −0.061. R2 therefore supports practical equivalence. "
        "H2 is equivalent.",
        "Results": "H1 and H2 are equivalent.",
        "Discussion": "Neither hypothesis tests a causal effect of age or region. They describe "
        "group differences without showing that group membership caused them. It does not overturn "
        "the sealed-row result or establish a causal association.",
    }
    assert not checks.run(said, found, values)
    said["Discussion"] = "The result is not small but age caused it."
    assert checks.run(said, found, values)


def test_a_formula_is_set_and_no_other_command_runs():
    said = r"""Fitted:
\[
Y_i=\beta_0+\beta_1S_i
\]
with \(S_i\), \(n_{\text{all}}\). \(\input{x}\) \(a_{1\)"""
    tex = render.latex("T", {"Methods": said}, {})
    assert r"\[ Y_i=\beta_0+\beta_1S_i \]" in tex and r"\(S_i\)" in tex
    assert r"\(n_{\mbox{all}}\)" in tex
    assert r"\input" not in tex and r"\(a_{1\)" not in tex
    # TeX reads "^^5c" as a backslash: a file of the server was printed in a paper this way
    hidden = render.latex("T", {"Methods": r"\(x=^^5cinput{secret.txt}\) \(a}b{\)"}, {})
    assert "^^" not in hidden and r"\(a}b{\)" not in hidden


def test_the_sheet_holds_the_sealed_rows_of_a_long_table():
    """A live run said a table held no sealed row: the sheet had cut them off."""
    rows = [{"part": p, "column": f"c{i}", "mean": 1.5} for p in ("development", "sealed")
            for i in range(70)]  # fmt: skip
    table = {"state": "delivered", "key": "characteristics", "rows": rows}
    bars = [{"part": "sealed", "group": g, "n": 80, "from": i, "to": i + 1,
             "share": 0.5 if i < 2 else 0.01 * (i == 19)}
            for g in "ab" for i in range(20)]  # fmt: skip
    found = facts.sheet({"tables": [table], "figures": [
        {"state": "delivered", "key": "groups", "rows": bars}]})  # fmt: skip
    (t,), (f,) = found["tables"], found["figures"]
    assert sum(r["part"] == "sealed" for r in t["rows"]) == 70
    assert len(t["rows"]) == 140  # and no other: the paper prints them all
    assert json.loads(facts.text(found))["tables"][0]["rows"] == t["rows"]
    # a live run captioned a figure of both samples with the held-out one alone
    drawn = {"state": "delivered", "key": "effect",
             "rows": [{"part": "development"}, {"part": "sealed"}]}  # fmt: skip
    (effect,) = facts.sheet({"figures": [drawn]})["figures"]
    assert effect["draws"] == ["development sample", "held-out sample"]
    # a figure's bars are one row a group, with how far its values reach
    assert f["rows"] == [{"part": "sealed", "group": g, "n": 80, "nearly_all_values_up_to": 2,
                          "last_range_holds_all_values_from": 19,
                          "share_beyond_at_least": 0.01} for g in "ab"]


def test_a_long_exhibit_takes_several_pages_under_one_number():
    table = {"id": "Table 2", "kind": "table", "title": "Groups", "under": ["Not run: one."],
             "rows": [{"mean": i} for i in range(100)]}  # fmt: skip
    plot = {"marks": [{"label": f"m{i}", "bar": float(i)} for i in range(30)], "lines": [],
            "axis": "Share"}  # fmt: skip
    figure = {"id": "Figure 1", "kind": "figure", "title": "Bars", "under": [], "plot": plot,
              "rows": []}  # fmt: skip
    tex = render.latex("T", {"Results": "See Table 2."}, {}, [figure, table])
    assert tex.count(r"\setcounter{table}{1}") == tex.count(r"\@captype{table}") == 3
    assert tex.index("Appendix") < tex.index("Groups")  # it does not push the argument apart
    assert tex.count("Groups (continued)") == 2 and tex.count("Not run: one.") == 1
    assert tex.count(r"\begin{figure}") == 2 and "99 " in tex


def test_the_sheet_carries_what_a_paper_is_written_from():
    """A limitation cut short lost its end: that the reviewer had closed it."""
    closed = "The plan names two models. " * 30 + "(closed by the reviewer)"
    contents = {
        "designs": [{"member": "H1", "design": "D", "rivals": [
            {"statement": f"rival {i}", "testable": False, "why_not": "not recorded"}
            for i in range(6)], "variables": [{"column": "age", "use": "adjust"}],
            "forks": [{"name": "kept", "why": "w", "kept": True}, {"name": "no", "kept": False}]}],
        "limitations": [{"source": "plan", "text": closed}],
        "question": {"state": "delivered", "search": {"counts": {"identified": 50, "included": 1}},
                     "papers": [{"label": "p1", "kept": True, "appraisal": "small sample"}]},
        "literature": [{"paper": "p1", "member": "H1", "relation": "agrees", "why": "same sign"}],
        "data": {"cleaning": [{"kind": "to_missing", "columns": ["age"], "reason": "impossible"}],
                 "dictionary": [{"column": c, "meaning": c} for c in ("age", "unused")]},
        "explorations": {"analyses": [{"member": "H1", "purpose": "by city", "items": [
            {"label": "Hanoi", "estimate": 0.42}]}]},
    }  # fmt: skip
    found = facts.sheet(contents)
    assert found["limitations"][0]["text"] == closed.strip()
    (design,), (paper,) = found["designs"], found["papers"]
    assert len(design["rivals"]) == 6 and [x["name"] for x in design["other_analyses_planned"]] == [
        "kept"]  # fmt: skip
    assert paper["appraisal"] and paper["against_the_results"][0]["hypothesis"] == "H1"
    assert found["question"]["literature_search"]["counts"]["included"] == 1
    assert found["data"]["cleaning"][0]["reason"] == "impossible"
    assert [c["column"] for c in found["data"]["columns"]] == ["age"]
    assert 0.42 in facts.numbers(found)


def test_an_editor_changes_its_passages_and_nothing_else():
    """The whole sections said again took a call past the limit of a provider."""
    body = "### Data\nOne row\nper house. Said twice.\n\n- a \\(\\beta_0\\)\n\nThe end."
    said = ("<<<\nOne row per house.\n===\nEach row is a house.\n>>>\n\n"
            "<<<\nSaid twice.\n===\n>>>\n<<<\nNowhere here.\n===\nLost.\n>>>\n"
            "<<<\nThe end.\n===\nWith \\(\\beta_0\\), the end.\n>>>")  # fmt: skip
    assert checks.edited(body, said) == (
        "### Data\nEach row is a house.\n\n- a \\(\\beta_0\\)\n\nWith \\(\\beta_0\\), the end.", 1
    )
    assert checks.edited(body, "No change") == (body, 0)


@pytest.mark.parametrize(("body", "said", "made"), [
    ("A: Low. B: Low.", "<<<\nLow.\n===\nHigh.\n>>>", ("A: Low. B: Low.", 1)),
    ("A: 10.5 mg.", "<<<\n0.5\n===\n0.2\n>>>", ("A: 10.5 mg.", 1)),
    ("A. B.", "<<<\nA.\n===\nB.\n>>>\n<<<\nB.\n===\nC.\n>>>", ("B. C.", 0)),
    ("A. B.", "<<<\nA.\n===\nX\n===\nY\n>>>", ("A. B.", 1)),
])  # fmt: skip
def test_an_editor_never_changes_a_passage_it_did_not_point_at(body, said, made):
    assert checks.edited(body, said) == made


def test_the_sheet_says_what_a_live_run_misread():
    """Failed searches told as failed sources, a share of the development rows as one of all rows,
    the study's own opening as an earlier one, and a billion degrees of freedom."""
    result = {"key": "k", "member": "H1", "level": "confirmation", "part": "sealed",
              "estimate": 1.0, "sensitivity": {"se": 0.5, "df": 1e9}}  # fmt: skip
    contents = {
        "designs": [{"member": "H1", "design": "D",
                     "missing": {"rows": [{"column": "y", "share": 0.09}]}}],
        "results": [result],
        "question": {"state": "delivered", "search": {"sources": ["a", "b"], "sources_failed": 7}},
        "how_opened": "these rows were already opened in this project",
    }  # fmt: skip
    found = facts.sheet(contents)
    search = found["question"]["literature_search"]
    assert search["searches_that_failed"] == 7 and "sources_failed" not in search
    assert found["designs"][0]["missing_values"]["in_the_development_rows"][0]["share"] == 0.09
    assert found["results"][0]["sensitivity"] == {"se": 0.5}
    assert found["data"]["sealed_opened"] == "opened once, for the final check of this study"
    result["part"] = "development"  # confirmed on every row: nothing was sealed, nothing opened
    assert facts.sheet(contents)["data"]["sealed_opened"] == contents["how_opened"]
    result["level"] = "exploration"
    assert facts.sheet(contents)["data"]["sealed_opened"] == contents["how_opened"]


def test_lists_and_subheadings_are_set_as_such():
    text = "### Data\nRows.\n1. one\n2. two\n- a dot\n#### Detail\nEnd."
    tex = render.latex("T", {"Methods": text}, {"papers": [{"id": "S1", "doi": "10.1/a_b"}]})
    assert r"\subsection*{Data}" in tex and r"\subsubsection*{Detail}" in tex
    assert tex.count(r"\begin{enumerate}") == tex.count(r"\end{enumerate}") == 1
    assert tex.index(r"\end{enumerate}") < tex.index(r"\begin{itemize}")
    assert r"10.\allowbreak{}1/\allowbreak{}a\_\allowbreak{}b" in tex


def test_another_analysis_is_linked_to_the_result_it_checks_and_p_is_told():
    contents = json.loads(FAMILY.read_text("utf-8"))
    design = contents["designs"][0]["design"]
    main = contents["results"][0]
    table = next(x for x in contents["tables"]
                 if x["key"] == "robustness" and x["design"] == design)  # fmt: skip
    table["rows"].append({"analysis": "other_seeds", "part": main["part"], "kind": "run",
                          "result": main["result"], "estimate": 0.18273})  # fmt: skip
    found = facts.sheet(contents)
    of = {r["estimate"]: r["result"] for t in found["tables"] for r in t["rows"]
          if t["key"] == "robustness" and r.get("estimate")}  # fmt: skip
    assert of[0.18273] == "R1"
    printed = [r for x in exhibits.exhibits(contents, found) for r in x["rows"]
               if str(r.get("estimate")).startswith("0.18")]  # fmt: skip
    assert printed and all(r["result"] == "R1" for r in printed)
    assert found["results"][0]["p"] == main["p"]


def test_a_card_says_why_a_result_gave_no_conclusion():
    contents = json.loads(FAMILY.read_text("utf-8"))
    contents.pop("answers", None)
    for r in contents["results"]:
        r |= {"conclusion": None, "rule_says": None, "why_no_conclusion": "The code check failed."}
    assert {c["claim"]["text"] for c in cards.cards(facts.sheet(contents))} == {
        "The code check failed."}  # fmt: skip


def test_a_reference_names_who_wrote_the_paper_and_when():
    p = {"id": "S1", "title": "Staging and price", "doi": "10.1/x"}
    known = {**p, "authors": ["Ann Lee", "Bo Kim"], "year": 2014}
    many = {**known, "authors": [f"A{i}" for i in range(9)]}
    said = [render.markdown("T", {}, {"papers": [x]}).splitlines()[-1] for x in (p, known, many)]
    assert said == [
        "- [S1] Staging and price. doi:10.1/x",
        "- [S1] Ann Lee, Bo Kim (2014). Staging and price. doi:10.1/x",
        "- [S1] A0, A1, A2, A3, A4, A5, et al (2014). Staging and price. doi:10.1/x",
    ]


def test_points_of_an_outcome_in_percent_are_its_own_unit():
    """A live paper on a share of processor time was told 14 times that its numbers were wrong."""
    found = facts.sheet({
        "data": {"outcome": "usr", "dictionary": [{"column": "usr", "unit": "percent"}]},
        "designs": [{"variables": [{"column": "usr"}]}],
        "results": [{"member": "H1", "estimate": 7.287, "low": 6.55, "high": 8.02}],
    })  # fmt: skip
    said = "The gap was {} percentage points (95% interval, 6.6 to 8.0)."
    values = facts.numbers(found)
    assert checks.numbers({"Results": said.format("7.3")}, values) == []
    assert checks.numbers({"Results": said.format("9.1")}, values)

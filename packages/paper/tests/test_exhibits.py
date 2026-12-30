"""The exhibits of a paper, made from the rows of a package of either format."""

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest
from logos_design import rules

from logos_paper import checks, exhibits, facts, render

HERE = Path(__file__).parent / "fixtures"


def _made(name: str, change=None):
    contents = json.loads((HERE / f"{name}.json").read_text("utf-8"))
    if change:
        change(contents)
    found = facts.sheet(contents)
    return contents, found, exhibits.exhibits(contents, found)


@pytest.mark.parametrize("name", ["contents", "family"])
def test_an_exhibit_is_drawn_from_the_rows_of_its_own_design(name):
    contents, found, made = _made(name)
    for x in made:
        held = found["trace"]["figures" if x["kind"] == "figure" else "tables"][x["id"]]
        raw = next(f for f in contents[f"{x['kind']}s"]
                   if all(f[k] == held[k] for k in held))  # fmt: skip
        if x["key"] == "effect":
            design = next(d for d in contents["designs"] if d["design"] == raw["design"])
            points = 100 if design["metric"] == "risk_difference" else 1  # as a reader says it
            assert ("percentage points" in x["plot"]["axis"]) == (points == 100)
            assert [m["at"] for m in x["plot"]["marks"]] == pytest.approx(
                [points * r["estimate"] for r in raw["rows"]])  # fmt: skip
            assert {abs(v["at"]) for v in x["plot"]["lines"]} == {
                points * abs(r["value"]) for r in raw["references"]}  # fmt: skip
    turned = _made(name, lambda c: (c["figures"].reverse(), c["tables"].reverse()))[2]
    marks = {x["title"]: x["plot"]["marks"] for x in made if x["key"] == "effect"}
    assert marks == {x["title"]: x["plot"]["marks"] for x in turned if x["key"] == "effect"}
    platform = [d["design"] for d in contents["designs"]]
    assert not any(d in json.dumps([x["rows"] for x in made]) for d in platform)


def test_a_figure_that_is_not_there_is_not_pointed_at():
    _, _, made = _made("family", lambda c: c["figures"][1].update(rows=[]))
    gone = next(x["id"] for x in made if x["key"] == "effect")
    said = {"Results": f"It is better (Figure 4). The gain ({gone}) is small. {gone} shows it. "
            "So does Figure 99."}  # fmt: skip
    sections, there, notes = exhibits.printed(said, made)
    # the one that is there is the first a reader meets, and is numbered so
    assert sections["Results"] == ("It is better (Figure 1). The gain is small. A figure that is "
                                   "not printed shows it. So does a figure that is not printed.")
    assert [x["id"] for x in there] == ["Figure 1"]
    assert len(notes) == 2 and "no rows" in " ".join(notes) and "Figure 99" in " ".join(notes)


def _paper(name: str) -> tuple[str, str]:
    _, found, made = _made(name)
    text = " ".join(f"See {x['id']}." for x in made)
    sections = {"Abstract": "Tỷ lệ 5% & more_or_less {x} \\ ~ ^ $9 #1.",
                "Results": "- [S1] first\n- β ≠ 0, κ = 0.61, ηθπφω √Ω → **bold** −0.2\n\n"
                + text}  # fmt: skip
    sections, there, notes = exhibits.printed(sections, made)
    title = "Nghiên cứu số 1: “A_b” & 50% of Δ"
    return (render.markdown(title, sections, found, there, notes),
            render.latex(title, sections, found, there, notes))  # fmt: skip


@pytest.mark.parametrize("name", ["contents", "family"])
def test_a_paper_carries_its_exhibits_and_its_notes_in_both_forms(name):
    md, tex = _paper(name)
    assert "Nghiên cứu số 1" in md and "Nghiên cứu số 1" in tex
    assert "| sample |" in md and tex.count(r"\begin{tikzpicture}") >= 6
    assert r"\includegraphics" not in tex  # it needs no other file
    assert "not printed" not in md  # every kind of figure is drawn


@pytest.mark.slow
@pytest.mark.skipif(shutil.which("tectonic") is None, reason="tectonic is not installed")
@pytest.mark.parametrize("name", ["contents", "family"])
def test_the_latex_compiles(name, tmp_path):
    (tmp_path / "paper.tex").write_text(_paper(name)[1], encoding="utf-8")
    done = subprocess.run(["tectonic", "paper.tex"], cwd=tmp_path, capture_output=True, text=True,
                          encoding="utf-8")  # fmt: skip
    assert done.returncode == 0, done.stderr[-3000:]
    assert "could not represent" not in done.stderr


def test_a_numeric_outcome_is_drawn_by_its_ranges_and_equal_values_still_have_an_axis():
    def numeric(c):
        for f in c["figures"]:
            if f["key"] == "groups":
                f["rows"] = [{"part": "sealed", "group": "A", "n": 9, "from": 0.0, "to": 5.0,
                              "share": 0.0}]  # fmt: skip

    _, found, made = _made("contents", numeric)
    figure = next(x for x in made if x["key"] == "groups")
    curve = figure["plot"]["curves"][0]
    assert curve["label"] == "A" and curve["points"][0][0] == 2.5
    assert figure["title"].endswith("(held-out sample)")  # said once, where it holds for all
    assert "each range" in figure["plot"]["axis"]
    assert r"\begin{tikzpicture}" in render.latex("T", {"Results": "R."}, found, made)
    assert all(len(exhibits.ticks(x, x)) >= 2 for x in (0.0, 0.5, -3.0))


def test_curves_and_differences_are_drawn_and_an_unknown_kind_is_printed_as_its_rows():
    def held(key, rows, references=()):
        return {"state": "delivered", "key": key, "title": key, "rows": rows,
                "references": list(references), "design": "D", "member": "H1",
                "id": key}  # fmt: skip

    contents = {"designs": [{"design": "D", "member": "H1",
                             "configs": [{"id": "C1", "model": "random_forest"}]}],
                "figures": [
        held("balance", [{"part": "sealed", "column": "age", "standardized_difference": -0.4}],
             [{"axis": "x", "value": 0.1, "kind": "balance_line"}]),
        held("folds", [{"part": "sealed", "fold": 1, "difference": 0.02}]),
        held("calibration", [{"config": "C1", "part": "sealed", "predicted": 0.1 * i,
                              "observed": 0.05 * i} for i in range(4)], [{"kind": "diagonal"}]),
        held("decision_curve", [{"config": "C1", "part": "sealed", "threshold": 0.1 * i,
                                 "net_benefit": 0.1, "act_on_all": -0.1 * i} for i in range(3)]),
        held("a_new_kind", [{"level": "north", "estimate": 0.3}]),
    ]}  # fmt: skip
    found = facts.sheet(contents)
    made = {x["key"]: x for x in exhibits.exhibits(contents, found)}
    assert made["balance"]["plot"]["marks"][0]["at"] == -0.4
    assert "fold 1" in made["folds"]["plot"]["marks"][0]["label"]
    (curve,) = made["calibration"]["plot"]["curves"]
    assert curve["label"] == "C1 random forest" and len(curve["points"]) == 4
    assert made["calibration"]["plot"]["diagonal"]
    assert [c["dashed"] for c in made["decision_curve"]["plot"]["curves"]] == [False, True]
    said = {"Results": " ".join(f"See {x['id']}." for x in made.values())}
    sections, there, notes = exhibits.printed(said, made.values())
    tex = render.latex("T", sections, found, there, notes)
    assert not notes and tex.count(r"\begin{figure}") == 5
    # each point stands where its value is: the predicted risk is twice the observed share
    points = re.findall(r"\\fill\[blue!70!black\] \(([\d.]+),([\d.]+)\)", tex)
    assert [float(x) for x, _ in points[:4]] == [0.0, 3.0, 6.0, 9.0]
    assert [float(y) for _, y in points[:4]] == [0.0, 1.0, 2.0, 3.0]
    assert "(dashed: 0.1)" in made["balance"]["plot"]["axis"]
    assert "dashed" not in made["folds"]["plot"]["axis"]  # none is drawn
    assert tex.count(r"\begin{tikzpicture}") == 4 and "north" in tex


def test_a_curve_is_not_drawn_over_a_point_nobody_measured():
    points = ((0.1, 0.2), (0.2, 0.15), (0.3, None), (0.4, 0.05), (0.5, 0.0))
    rows = [{"config": "C1", "part": "sealed", "threshold": x, "net_benefit": y} for x, y in points]
    plot, _ = exhibits._plot({"key": "decision_curve", "rows": rows}, {}, {})
    path = next(x for x in render._curve(plot) if x.startswith(r"\draw[thick"))
    assert path.count(" -- ") == 2 and ") (" in path  # two pieces, and nothing between them


def test_a_very_small_value_still_has_an_axis():
    assert exhibits.ticks(0.0, 1e-12)[-1] == 1e-12
    assert exhibits.ticks(0.0, 0.3) == [0.0, 0.1, 0.2, 0.3]


def test_two_categories_of_the_data_stay_two():
    for one in (["A_B", "A B"], ["not_usable", "not usable"]):
        rows = [{"column": "region", "level": x, "share": 0.5} for x in one]
        assert [r["level"] for r in exhibits._shown(rows, {})["rows"]] == one
    ours = exhibits._shown([{"level": "not_usable"}], {})["rows"]
    assert ours == [{"level": "not usable"}]


def test_several_exhibits_named_at_once_are_each_looked_up():
    said = {"Results": "Figures 3 and 4, Fig. 5, Tables 2–4, and Figure 1 and 40 patients."}
    sections, _, notes = exhibits.printed(said, [])
    assert [n.split(" of the ")[0] for n in notes] == [
        "Figure 3", "Figure 4", "Figure 5", "Table 2", "Table 3", "Table 4", "Figure 1"]
    assert "40 patients" in sections["Results"] and "Figure 40" not in sections["Results"]


@pytest.mark.parametrize("said, named", [
    ("Figures 1 and 2, 40 patients recovered.", [1, 2]),
    ("Figures 1, 2 and 4 agree.", [1, 2, 4]),
    ("Tables 1–3, 5 and 6.", [1, 2, 3, 5, 6]),
    ("It held (Figures 1, 2).", [1, 2]),
    ("In Tables 1 and 2, 3.5% failed.", [1, 2]),
])  # fmt: skip
def test_a_list_of_exhibits_ends_where_the_sentence_goes_on(said, named):
    kind = "Table" if "Table" in said else "Figure"
    made = [{"id": f"{kind} {i}", "kind": "table", "key": i, "why_not": None}
            for i in range(1, 50)]  # fmt: skip
    sections, there, missing = exhibits.printed({"Results": said}, made)
    assert not missing and [x["key"] for x in there] == named
    tail = said.rsplit(str(named[-1]), 1)[1]
    assert sections["Results"].endswith(f"{len(named)}{tail}")  # numbered in the order named


def test_a_range_of_too_few_rows_leaves_a_gap_in_its_curve():
    rows = [{"group": "a", "part": "sealed", "from": i, "to": i + 1, "share": s}
            for i, s in enumerate((0.4, None, 0.6))]  # fmt: skip
    plot, _ = exhibits._plot({"key": "groups", "rows": rows}, {}, {})
    assert plot["curves"][0]["points"] == [(0.5, 0.4), (1.5, None), (2.5, 0.6)]


def test_an_exhibit_of_a_result_waits_for_the_results_and_has_the_number_of_its_place():
    made = [{"id": f"Table {i}", "kind": "table", "key": key, "title": key, "why_not": None,
             "rows": [{"mean": i}], "under": [], "plot": None}
            for i, key in enumerate(("robustness", "characteristics_groups"), 1)]  # fmt: skip
    said = {"Methods": "Table 1 holds the checks and Table 2 the groups.", "Results": "All held."}
    sections, there, _ = exhibits.printed(said, made)
    assert sections["Methods"] == "Table 2 holds the checks and Table 1 the groups."
    tex = render.latex("T", sections, {}, there)
    assert tex.index("characteristics") < tex.index("section{Results}") < tex.index("robustness")


def test_a_few_far_values_do_not_flatten_a_distribution():
    def drawn(*shares):
        return exhibits._plot({"key": "groups", "rows": [
            {"group": "a", "from": i, "to": i + 1, "share": s} for i, s in enumerate(shares)]}, {})

    plot, _ = drawn(0.3, 0.4, 0.28, 0.01, 0.0, 0.0, 0.01)
    assert len(plot["curves"][0]["points"]) == 3 and "Not drawn" in plot["under"][0]
    assert "in a, at least 2.0% of its rows." in plot["under"][0]
    # a tail that thins out is drawn, and its last range is no maximum
    (said,) = drawn(0.3, 0.4, 0.28, 0.01, 0.01)[0]["under"]
    assert "the last range also hold the values beyond" in said
    assert drawn(0.98, 0.01, 0.0, 0.01)[0] is None  # one point tells no distribution


def test_the_marks_of_a_figure_stand_at_their_values():
    marks = [{"label": "R1", "at": 1000000.0, "low": None, "high": None},
             {"label": "R2", "at": 1000001.0, "low": None, "high": None}]  # fmt: skip
    plot = {"marks": marks, "lines": [], "axis": "Difference"}
    drawn = "\n".join(render._figure(plot, marks))
    at = {float(x) for x in re.findall(r"\((\d+\.\d+),[-\d.]+\) circle", drawn)}
    assert at == {0.0, float(render.WIDE)}, drawn
    labels = re.findall(r"node\[below\] \{([^}]*)\}", drawn)
    assert len(set(labels)) == len(labels) > 3


@pytest.mark.parametrize("formula, set_", [
    (r"\(x_i^2 + y_{ij}\)", True), (r"\(\frac{a_1}{b_1}\)", True), (r"\(\text{smoke_ban}\)", False),
    (r"\(\mu_i_j\)", False), (r"\(x_{a}^2_b\)", False), (r"\(\left( x \)", False),
    (r"\(\left( x_1 \right)\)", True),
])  # fmt: skip
def test_a_formula_tex_would_stop_at_is_printed_as_text(formula, set_):
    assert render._formula(formula) is set_


def test_a_list_of_exhibits_ends_where_a_count_begins_and_is_printed_as_written():
    made = [{"id": f"Figure {i}", "kind": "figure", "key": "x", "why_not": None}
            for i in range(1, 60)]  # fmt: skip

    def shown(text):
        said, there, notes = exhibits.printed({"Results": text}, made)
        return said["Results"], [x["id"] for x in there], notes

    text = "As shown in Figures 1–3, 15 and 16 patients recovered."
    assert shown(text) == (text, ["Figure 1", "Figure 2", "Figure 3"], [])
    assert shown("Figures 1, 2, 3 show this.")[1] == ["Figure 1", "Figure 2", "Figure 3"]
    assert len(shown("Figures 1–51 show this.")[1]) == 51
    assert shown("Figures 1–900000000 show this.")[2] == []
    said, _, notes = shown("Figures 59 and 60 show this.")
    assert said == "Figure 1 and a figure that is not printed show this." and len(notes) == 1
    assert shown("See Figure 7, then Figures 3 and 7.")[0] == "See Figure 1, then Figures 1 and 2."


def test_a_table_is_shown_as_a_reader_reads_it():
    rows = [{"part": "sealed", "column": "age", "group": g, "kind": "number", "mean": m, "sd": s,
             "median": 3.0, "q25": 1.0, "q75": 4.0} for g, m, s in (("A", 2.543, 2.29),
                                                                   ("B", 5.361, 2.89))]  # fmt: skip
    rows.append({"part": "sealed", "column": "age", "group": "standardized difference",
                 "value": -1.08})  # fmt: skip
    row, middle = exhibits._shown(rows, {})["rows"]  # the groups stand side by side
    assert row["characteristic"] == "age, mean (SD)" and row["A"] == "2.54 (2.29)"
    assert middle["characteristic"] == "age, median (quartiles)"
    assert middle["B"] == "3.00 (1.00 to 4.00)"
    assert row["standardized difference"] == "−1.08" and row["sample"] == "held-out sample"

    other = [{"analysis": "platform_method", "name": "The platform's own method", "part": "sealed",
              "estimate": 6.554, "low": 1.317, "high": 11.792, "conclusion": "worse",
              "kind": "run", "why": None},
             {"analysis": "main", "part": "sealed", "estimate": 8.647, "low": 5.381, "high": 11.912,
              "conclusion": "better_size_unclear"}]  # fmt: skip
    said = {"designs": [{"design": "D", "rule": {"text": "It lies on the higher side"}}]}
    one, main = exhibits._shown(other, {}, exhibits._ruled(said, "D"))["rows"]
    # as many decimals in every row, and a conclusion in the words of the rule
    assert (one["estimate"], one["interval"]) == ("6.55", "1.32 to 11.79")
    assert one["analysis"] == "Second estimation method" and one["conclusion"] == "Lower"
    assert main["conclusion"] == "Higher, but the size is unclear" and "kind" not in main


def test_no_row_of_a_table_is_lost_or_told_as_nothing():
    base = {"part": "sealed", "column": "cut", "group": "A", "kind": "category"}
    rows = [{**base, "level": "all others", "share": 0.5}, {**base, "level": None, "share": 0.1},
            {**base, "level": "rare", "share": 0.0003}, {**base, "level": "few", "share": None},
            {"part": "sealed", "column": "age", "group": "standardized difference",
             "value": 0.3}]  # fmt: skip
    shown = exhibits._shown(rows, {})["rows"]
    assert [r["A"] for r in shown] == ["50.0%", "10.0%", "<0.1%", None, None]
    assert shown[-1]["standardized difference"] == "0.30"

    ends = [{"analysis": "rival:1", "name": "Rival 1", "label": x, "estimate": e, "low": low,
             "high": high} for x, e, low, high in (("A - B", 2.0, 2.0, 2.0),
                                                   ("A - C", 3e-9, 1e-9, 5e-9))]  # fmt: skip
    one, two = exhibits._shown(ends, {})["rows"]
    assert (one["analysis"], one["interval"]) == ("Rival 1: A - B", "2 to 2")
    assert (two["analysis"], two["interval"]) == ("Rival 1: A - C", "1e−09 to 5e−09")


@pytest.mark.parametrize("sesoi", [None, 1.5])
@pytest.mark.parametrize("groups", [True, False])
@pytest.mark.parametrize("higher", [True, False])
def test_a_conclusion_is_told_in_the_words_of_its_rule(sesoi, groups, higher):
    rule = rules.comparison(sesoi=sesoi, higher_is_better=higher, compared="A", reference="B",
                            groups=groups)  # fmt: skip
    said = exhibits._ruled({"designs": [{"design": "D", "rule": {"text": rule.text}}]}, "D")
    for key, words in said.items():
        assert rules.text_of(rule, key).split(":")[0] == words
    assert set(said) == set(exhibits.RULED)


def test_a_group_named_like_a_side_turns_no_conclusion():
    rule = rules.comparison(sesoi=0.1, higher_is_better=True, groups=True,
                            compared="Age is lower than 50",
                            reference="Age on the lower side")  # fmt: skip
    said = exhibits._ruled({"designs": [{"design": "D", "rule": {"text": rule.text}}]}, "D")
    assert said["better_meaningful"] == rules.text_of(rule, "better_meaningful")


def _site(level, share, group="A", **more) -> dict:
    return {"part": "sealed", "column": "site", "group": group, "kind": "category",
            "level": level, "share": share, "missing": 0.0, **more}  # fmt: skip


def test_what_is_said_of_a_whole_column_stands_on_no_category_of_it():
    rows = [_site(x, 0.5, g, missing=m) for g, m in (("A_B", 0.2), ("A B", 0.0))
            for x in ("X", "Y")]  # fmt: skip
    rows.append({"part": "sealed", "column": "site", "group": "standardized difference",
                 "value": 0.74})  # fmt: skip
    made = exhibits._shown(rows, {})
    whole, one, _ = made["rows"]
    assert whole["characteristic"] == "site" and whole["standardized difference"] == "0.74"
    assert (whole["A_B: missing"], whole["A B: missing"]) == ("20.0%", "0.0%")
    assert one["characteristic"] == "site: X" and one["standardized difference"] is None
    assert any("largest over its categories" in u for u in made["under"])
    # two groups of the data stay two in both forms of the paper
    exhibit = {"id": "Table 1", "kind": "table", "title": "T", **made}
    for text in (render.markdown("T", {}, {}, [exhibit]),
                 render.latex("T", {}, {}, [exhibit]).replace("\\_", "_")):  # fmt: skip
        assert "A_B: missing" in text and "A B: missing" in text or r"\\missing" in text


def test_a_category_is_told_from_the_rest_of_its_column_and_a_blank_from_no_blank():
    made = exhibits._shown([_site("all others", 0.4), _site(None, 0.2), _site("A  B", 0.2),
                            _site("A B", 0.2)], {})  # fmt: skip
    assert len({r["characteristic"] for r in made["rows"]}) == 4
    assert made["under"] == ["No cell of these characteristics was empty."]
    unknown = exhibits._shown([_site("X", 1.0, missing=float("nan"))], {})
    assert "nan" not in json.dumps(unknown) and not unknown["under"]


@pytest.mark.parametrize("value, spread, said", [
    (0.0003, 0.2, "0.0003"), (0.0, 0.2, "0.000"), (0.123451, 8e-6, "0.123451"),
    (1805.31, 1231.25, "1,805"), (-0.00004, 0.09, "−0.00004"), (3e-9, 4e-9, "3e−09"),
])  # fmt: skip
def test_no_value_is_rounded_to_what_it_is_not(value, spread, said):
    assert exhibits._digits(value, spread) == said


def test_a_small_group_keeps_its_digits_beside_a_large_one():
    rows = [{"part": "sealed", "column": "dose", "group": g, "kind": "number", "mean": m, "sd": s,
             "median": m, "q25": m, "q75": m} for g, m, s in (("A", 0.003, 0.001),
                                                             ("B", 1300.0, 1250.0))]  # fmt: skip
    row, _ = exhibits._shown(rows, {})["rows"]
    assert row["A"] == "0.00300 (0.00100)"
    # a mean over codes is no amount
    assert "codes" in exhibits._shown(rows, {}, None, {"dose"})["under"][0]
    assert not any(r.get("A") for r in exhibits._shown(rows, {}, None, {"dose"})["rows"])


def test_an_analysis_that_failed_in_part_is_told_and_two_rivals_stay_two():
    def change(c):
        table = next(t for t in c["tables"] if t["key"] == "robustness")
        base = {"part": "sealed", "kind": "run"}
        table["rows"] += [
            {**base, "analysis": "other_seeds", "name": "Other seeds", "result": "E1",
             "estimate": 0.021},
            {**base, "analysis": "other_seeds", "name": "Other seeds", "result": None,
             "not_carried_out": "C3 could not be fitted."},
            *({"part": "sealed", "analysis": k, "name": n, "kind": "agent",
               "not_carried_out": "Carried out by the assistant."}
              for k, n in (("rival:1", "Rival 1"), ("rival:2", "Rival 2"))),
            *({"part": "sealed", "analysis": k, "label": "estimate", "by": "assistant",
               "estimate": v, "n": 55} for k, v in (("rival:1", 0.21), ("rival:2", 0.78))),
        ]  # fmt: skip

    made = next(x for x in _made("contents", change)[2]
                if x["key"] == "robustness" and x["kind"] == "table")  # fmt: skip
    assert "Other seeds: C3 could not be fitted." in made["under"]
    assert not any("assistant" in u for u in made["under"])
    assert [r["analysis"] for r in made["rows"][-2:]] == ["Rival 1", "Rival 2"]


def test_a_study_that_keeps_no_rows_apart_is_read_on_its_whole_sample():
    def blind(c):
        c["designs"][0]["ceiling"]["basis"] = "blind_all_rows"
        for k in ("results", "figures", "tables"):
            c[k] = [x for x in c[k] if x["member"] == "H1"]

    _, found, made = _made("contents", blind)
    seen = {r["sample"] for x in made for r in x["rows"] if r.get("sample")}
    assert seen == {"whole sample", "held-out sample"}  # the second is left in by the fixture
    assert found["results"][0]["rows"] == "all_rows"
    assert all(x["title"].startswith("H1: ") for x in made)  # H2 is a claim without an exhibit


@pytest.mark.parametrize("tail", ["died", "were excluded", "patients recovered"])
def test_a_count_after_a_list_of_figures_names_none(tail):
    text = f"As shown in Figures 1–3, 15 and 16 {tail}."
    made = [{"id": f"Figure {i}", "kind": "figure", "key": "x", "why_not": None}
            for i in (1, 2, 3)]  # fmt: skip
    sections, there, notes = exhibits.printed({"Results": text}, made)
    assert sections["Results"] == text and len(there) == 3 and not notes
    failed = checks.numbers({"Results": text}, [1.0], {"Figure": 3})
    assert [f.why.split()[0] for f in failed] == ["15", "16"]


def test_the_tables_of_an_extra_analysis_reach_the_author_and_the_paper():
    def change(c):
        c["explorations"] = {"analyses": [{
            "design": c["designs"][0]["design"], "member": c["designs"][0]["member"],
            "part": "sealed", "items": [{"label": "all", "estimate": 0.5}],
            "tables": [{"title": "By block", "columns": ["block", "gain"],
                        "rows": [{"block": 1, "gain": 0.0331}, {"block": 2, "gain": -0.0105}]}],
        }]}  # fmt: skip

    _, found, made = _made("contents", change)
    (extra,) = found["extra_analyses"]
    assert extra["id"] == "X1" and extra["tables"] == [made[-1]["id"]]
    assert "-0.0105" in facts.text(found) and "held-out sample" in made[-1]["title"]
    assert [r["block"] for r in made[-1]["rows"]] == [1, 2]
    said = {"Results": f"The gain turned in block 2, -0.0105 [{extra['tables'][0]}]."}
    failed = checks.run(said, found, facts.numbers(found))
    assert {f.check for f in failed} == {"conclusion"}  # it says none
    assert "[Table" not in exhibits.printed(said, made)[0]["Results"]


def test_a_passage_of_an_exhibit_is_found_by_its_caption_or_its_row():
    _, _, made = _made("contents")
    x = next(x for x in made if x["kind"] == "table" and x["rows"])
    row = " | ".join(exhibits.number(v) for v in x["rows"][0].values())
    assert exhibits.holding(made, f"| {row} |") == (x, False)
    assert exhibits.holding([x], f"**{x['id']}.** {x['title']}") == (x, True)
    cell = exhibits.number(next(iter(x["rows"][0].values())))
    assert exhibits.holding([x], f"city: {cell}") == (x, False)
    assert exhibits.holding([x | {"under": ["Not run: one."]}], "- Not run: one.")[1] is False
    assert exhibits.holding(made, "Nothing of the kind.") is None


def test_a_wide_table_goes_on_below_and_keeps_its_letters():
    rows = [{"sample": s, "analysis": f"a{i}", **{f"a long name {c}": "0.123 to 0.456"
             for c in range(9)}} for s in ("one", "two") for i in range(2)]  # fmt: skip
    x = {"id": "Table 1", "kind": "table", "title": "T", "rows": rows, "under": []}
    drawn = "\n".join(render._exhibit(x))
    assert drawn.count(r"\begin{tabular}") == 2 and drawn.count("a0") == 4
    assert drawn.count(r"\emph{One}") == 2 and "sample" not in drawn

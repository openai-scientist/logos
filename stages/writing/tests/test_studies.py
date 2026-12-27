"""A paper on several studies: each keeps its plan, its numbers and its verdicts, what they share is
said once, by shared hypothesis, and nothing is computed over them.

The record is that of three public benchmarks (German Credit, Adult Income, COIL 2000), joined by
``management.workspace.writing.studies.combine``."""

import gzip
import json
import re
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from logos_contract.artifacts import ExperimentResultPackage
from logos_contract.artifacts.experiment_result import Attempt

from logos_writing import craft, exhibits, figures, studies
from logos_writing.argument import Statement
from logos_writing.blueprint import skeleton
from logos_writing.desk import essentials
from logos_writing.evidence import (
    build_evidence,
    flag_readings,
    grouped_conditions,
    required_groups,
    required_verdicts,
)
from logos_writing.frame import derive_profile
from logos_writing.journal import GENERIC
from logos_writing.package import supplement
from logos_writing.paper import (
    DraftParagraph,
    Frame,
    OutlineSection,
    Paper,
    Sentence,
    abstract_verdict_problems,
    exhibit_claim_problems,
    hypothesis_label_problems,
    internal_ids,
    introduced_hypotheses,
    reading_problems,
    table_title,
    typed_numbers,
)
from logos_writing.steps.axis import seed
from logos_writing.steps.common import studies_brief
from logos_writing.steps.intake import split_of_seed
from logos_writing.steps.outline import exhibits as outline_exhibits
from logos_writing.steps.reader import _marks
from logos_writing.synthesis import attributes_of_study
from logos_writing.threat_signals import study_facts
from logos_writing.tokens import (
    equivalence_supported,
    mend_marks,
    render,
    typed_number_problems,
    verdict_problems,
)
from logos_writing.verbalize import code_sections

FIXTURE = Path(__file__).parent / "fixtures" / "studies_erp.json.gz"
RECORD = json.loads(gzip.decompress(FIXTURE.read_bytes()))
PKG = ExperimentResultPackage.model_validate(RECORD)
EVIDENCE = build_evidence(PKG)
NAMES = ["German Credit", "Adult Income", "COIL 2000"]
SEEDS = {s.statement_id: s for s in seed(EVIDENCE, [])}
FRAME = Frame(EVIDENCE, GENERIC, [], set(), set(), SEEDS, cards=True)
SECTIONS = code_sections(EVIDENCE, [], {})


def printed(section: str) -> str:
    said = " ".join(x.text for p in SECTIONS[section].paragraphs for x in p.sentences)
    labels = {k: k for k in ("tab:studies", "tab:main", "tab:models")}
    return render(said, EVIDENCE.ledger, labels, str)


# ---- what is computed ----------------------------------------------------------------------------


def test_each_shared_hypothesis_holds_its_studies_and_no_verdict_of_its_own():
    assert studies.names(PKG) == NAMES
    assert studies.shared_ids(PKG) == {
        "H1a": "H1", "H1b": "H1", "H1c": "H1", "H2b": "H2", "H2c": "H2",
        "H3a": "H3", "H3b": "H3", "H3c": "H3",
    }  # fmt: skip
    assert not {"H1.verdict", "H2.verdict", "H3.verdict"} & set(EVIDENCE.ledger)


def test_the_skill_score_is_one_minus_the_model_over_the_constant_of_its_own_study():
    scores = studies.sealed_scores(PKG)
    metric = next(m.metric_id for m in PKG.protocol.specification.metrics if m.primary)
    for letter in "abc":
        entry = EVIDENCE.ledger[f"skill-LR-NONE-{letter}"]
        mine, floor = (scores[(letter, t, metric)].value for t in ("LR-NONE", "CONST"))
        assert entry.value == pytest.approx(1 - mine / floor)
        assert "after the results were known" in entry.label and "decides nothing" in entry.label
    assert not any(k.startswith("spread-") for k in EVIDENCE.ledger)


def test_no_value_of_the_ledger_is_taken_over_two_studies():
    letter = re.compile(r"-([abc])(?:$|[-.])")
    for key, entry in EVIDENCE.ledger.items():
        used = {m[1] for x in entry.inputs if (m := letter.search(x))}
        assert len(used) <= 1, key


# ---- the tables, the figure ----------------------------------------------------------------------


def test_the_main_table_lists_the_deciding_comparisons_by_shared_hypothesis_then_study():
    held = {t.key: t for t in exhibits.tables(EVIDENCE).values()}
    assert list(held) == ["tab:studies", "tab:main", "tab:models"]
    rows = [" ".join(r) for r in held["tab:main"].rows]
    order = [m[0] for r in rows if (m := re.search(r"\bH\d[abc]\b", r))]
    assert order == ["H1a", "H1b", "H1c", "H2b", "H2c", "H3a", "H3b", "H3c"]
    assert [r[0] for r in held["tab:studies"].rows] == NAMES
    assert all(table_title(k, PKG) != k for k in held)


def test_the_deciding_comparisons_are_one_figure_with_a_panel_for_each_shared_hypothesis():
    first, _ = [e for e in figures.plan(PKG) if not e.appendix]
    assert (first.key, [f.title for f in first.panels]) == ("fig:decisions", ["H1", "H2", "H3"])
    h1, h2, h3 = first.panels
    assert [r["study"] for r in h1.rows] == NAMES
    # what the rule needs of the whole interval: beyond the margin, or within it
    assert {(r["region_low"], r["region_high"]) for r in h1.rows} == {(None, -0.01)}
    assert (h2.rows[1]["region_low"], h2.rows[1]["region_high"]) == (-0.005, 0.005)
    assert "estimate" not in h2.rows[0]  # German Credit tested no correction
    by_id = {c.comparison_id: c for c in PKG.results.comparisons}
    assert [r["estimate"] for r in h3.rows] == [by_id[x].estimate for x in ("A7a", "A9b", "A9c")]
    # an interval drawn wholly in its region is one the rule supported, and the reverse
    for r in [r for f in first.panels for r in f.rows if "estimate" in r]:
        low, high = r["region_low"], r["region_high"]
        inside = (low is None or r["ci_low"] > low) and (high is None or r["ci_high"] < high)
        assert inside == (r["verdict"] in ("supported", "equivalent"))
    caption = exhibits.exhibit_caption(PKG, "fig:decisions")
    assert "no estimate combines studies" in caption and "LBPC, logistic regression" in caption
    for language in ("en", "vi"):
        drawn = exhibits.render_exhibit(PKG, "fig:decisions", "png", language)
        assert drawn.startswith(b"\x89PNG")


def test_the_curves_of_the_studies_are_one_figure_that_no_table_repeats():
    _, one = [e for e in figures.plan(PKG) if not e.appendix]
    assert (one.key, len(one.panels)) == ("fig:calibration", 3)
    assert exhibits.repeated_figures(EVIDENCE) == []
    caption = exhibits.exhibit_caption(PKG, "fig:calibration")
    assert "one of 10 groups" in caption and "LBPC, logistic regression" in caption
    assert exhibits.render_exhibit(PKG, "fig:calibration", "png").startswith(b"\x89PNG")
    assert [f["key"] for f in exhibits.exhibits_file(EVIDENCE)["figures"]] == [
        "fig:decisions",
        "fig:calibration",
    ]


def test_a_curve_keeps_its_mark_in_every_panel_whatever_the_study_drew():
    order = [t.treatment_id for t in PKG.protocol.specification.treatments]
    panel = figures._Calibration(PKG.figures, order, figures.words("en"))
    assert set(panel.marks) == {"LR-NONE", "LR-CW", "LBPC"}
    assert len({m["marker"] for m in panel.marks.values()}) == 3


# ---- what code writes ----------------------------------------------------------------------------


def test_the_data_and_the_methods_name_every_study_and_leave_no_mark_unread():
    for section in ("data", "methods"):
        text = printed(section)
        assert all(name in text for name in NAMES), section
        assert "{{" not in text and "None" not in text


def test_the_methods_print_why_these_studies_and_that_the_plans_followed_one_another():
    text = printed("methods")
    assert RECORD["study_choice"]["reason"].rstrip(".")[:60].lower() in text.lower()
    assert "not written blind to one another" in text


def test_the_supplement_holds_the_comparisons_no_table_of_the_text_shows():
    text = supplement.supplementary(EVIDENCE)
    decided = {c.comparison_id for c in studies.deciding(PKG)}
    beside = [c.comparison_id for c in PKG.results.comparisons if c.comparison_id not in decided]
    part = text.split("## Supplementary Table S2")[1].split("\n## ")[0]
    assert beside and all(f"| {c} |" in part for c in beside)


# ---- the plan of the paper -----------------------------------------------------------------------


def test_a_limit_one_check_found_in_several_studies_is_one_statement():
    limits = [s for s in SEEDS.values() if any(o.startswith("flag-") for o in s.obligations)]
    kinds = [f.model_extra["kind"] for f in PKG.results.flags]
    alone = sum(k in studies.WORDED for k in kinds)
    assert len(limits) == len({k for k in kinds if k not in studies.WORDED}) + alone == 13
    owed = [o for s in limits for o in s.obligations if o.startswith("flag-")]
    assert sorted(owed) == sorted(f"flag-{f.flag_id}" for f in PKG.results.flags)


def test_two_reviewers_remarks_are_never_one_limit():
    remarks = [g for g in studies.kin_flags(PKG) if g[0].model_extra["kind"] == "review"]
    assert [len(g) for g in remarks] == [1, 1]


def test_what_the_studies_explored_is_one_note_of_what_adds_to_the_tests():
    """Three paragraphs, 662 of the 1,506 words of the Results, went through the repeats over the
    development folds one by one, nearly all to say again what the sealed rows had said."""
    (note,) = [s for s in SEEDS.values() if s.type == "note" and s.status == "exploratory"]
    assert note.obligations == ["explored", "explored-added"]
    # the repeats that say something else: German Credit's was read as a meaningful difference,
    # COIL's leaves zero on the other side of the sealed estimate
    assert [c.comparison_id for c in studies.repeats_apart(PKG)] == ["A1a", "A7c"]
    # the other pair of models, on the sealed rows alone
    beside = studies.beside_tests(PKG)
    assert {c.comparison_id for c in beside} == {"A4a", "A8a", "A4b", "A10b", "A4c", "A10c"}
    assert {"A1a", "A7c", "A4a", "E6a-2", "E6b-5"} <= set(note.keys)
    assert not {"A1b", "A5b", "A5c", "A2a"} & set(note.analysis_ids)
    assert all(k in EVIDENCE.ledger for k in note.keys)
    # nothing is lost: every analysis with a result is in a note or in the supplement
    supplement_s2 = "\n".join(supplement.s2(PKG))
    for c in PKG.results.comparisons:
        assert c.comparison_id in supplement_s2 or c.analysis_id in {
            x.analysis_id for x in studies.deciding(PKG)
        }


def test_the_writer_is_told_when_each_analysis_added_on_the_sealed_rows_was_made():
    owed = {o.obligation_id: o for o in EVIDENCE.obligations}["explored-added"]
    added = studies.added_on_sealed(PKG)
    assert [a.analysis_id for a, _ in added] == ["E3a", "E6a", "E2b", "E4b", "E5b", "E6b"]
    for (a, _), group in zip(added, owed.requires, strict=True):
        assert a.analysis_id in owed.what and a.method.rstrip(".") in owed.what
        assert {k.split("-")[0] for k in group} == {a.analysis_id}
    # the comparison German Credit's plan did not test and an analysis added there gives
    assert "H2 was not tested in German Credit" in owed.what


def test_an_analysis_the_researcher_leaves_out_is_not_in_the_note():
    added = [a.analysis_id for a in PKG.results.added_analyses]
    (note,) = [s for s in seed(EVIDENCE, added) if s.statement_id == "N-explored"]
    assert not set(added) & set(note.analysis_ids)
    assert not [k for k in note.keys if k.startswith("E")]


def test_an_equivalence_within_a_wide_margin_is_read_beside_what_the_models_gain():
    """COIL 2000: "practically the same Brier score", where the whole gain over a constant is
    smaller than the margin of the equivalence."""
    owed = {o.obligation_id: o for o in EVIDENCE.obligations}
    assert [x for x in owed if x.startswith("skill-")] == ["skill-H2c"]
    assert owed["skill-H2c"].requires == [["skill-LR-NONE-c"], ["skill-LBPC-c"]]
    held = [s for s in SEEDS.values() if "skill-H2c" in s.obligations]
    assert [s.hypothesis_id for s in held] == ["H2c"] and "skill-LBPC-c" in held[0].keys


def test_the_reasoning_recorded_before_the_runs_is_said_with_the_hypotheses():
    from logos_writing.steps.axis import reasons_background, reasons_background_problems

    reasons = reasons_background(PKG)
    assert reasons is not None and reasons.type == "background" and not reasons.sources
    frame = replace(FRAME, statements={**SEEDS, reasons.statement_id: reasons})
    hypotheses = [s.statement_id for s in SEEDS.values() if s.type == "hypothesis"]
    plan = OutlineSection(
        section_id="introduction",
        purpose="p",
        moves=["territory", "occupy"],
        statements=[reasons.statement_id, "Q1", *hypotheses],
    )
    slot = next(s for s in skeleton(plan, frame).slots if "H1a" in s.statements)
    assert slot.statements.index(reasons.statement_id) == slot.statements.index("H1a") - 1
    # it is an expectation: no value of the study, no word of what others reported
    assert not reasons_background_problems(
        "We expected balanced class weights to move every predicted log odds by nearly one "
        "constant, because they count the two classes as if they were equally common."
    )
    assert reasons_background_problems("We expected it, and the difference was {{A3b}}.")
    assert reasons_background_problems("Prior studies found that weights shift the intercept.")


def test_the_reasons_never_stand_in_for_the_common_ground():
    """What the study expected is no setting: a reader who knows the problem is given no setting,
    and still reads why each hypothesis was expected."""
    from logos_writing.steps.axis import reasons_background

    reasons = reasons_background(PKG)
    setting = Statement(
        statement_id="BG1",
        type="background",
        text="Scores are read as risks.",
        status="established",
    )
    held = {**SEEDS, reasons.statement_id: reasons, "BG1": setting}
    frame = replace(FRAME, statements=held)
    hypotheses = [s.statement_id for s in SEEDS.values() if s.type == "hypothesis"]
    plan = OutlineSection(
        section_id="introduction",
        purpose="p",
        moves=["territory", "occupy"],
        statements=["BG1", reasons.statement_id, "Q1", *hypotheses],
    )
    slots = skeleton(plan, frame).slots
    homes = [s for s in slots if reasons.statement_id in s.statements]
    assert len(homes) == 1 and "H1a" in homes[0].statements
    assert "BG1" not in homes[0].statements


def test_a_package_that_records_no_theory_has_no_such_statement():
    from logos_writing.steps.axis import reasons_background

    spec = PKG.protocol.specification
    bare = [
        h.model_copy(update={"theory": None, "mechanism": h.model_extra.get("mechanism")})
        for h in spec.hypotheses
    ]
    protocol = PKG.protocol.model_copy(
        update={"specification": spec.model_copy(update={"hypotheses": bare})}
    )
    assert reasons_background(PKG.model_copy(update={"protocol": protocol})) is None


def test_the_methods_give_the_reason_of_each_margin_and_cite_what_it_rests_on():
    from logos_writing.sources import Source

    named = Source(
        key="goorbergh2022",
        citation="van den Goorbergh et al. 2022",
        note="",
        status="verified",
        title="The harm of class imbalance corrections",
        authors=["Goorbergh, Ruben van den", "Smeden, Maarten van", "Timmerman, Dirk"],
        year=2022,
    )
    methods = code_sections(EVIDENCE, [named], {})["methods"].paragraphs
    said = [s.text for p in methods for s in p.sentences if s.text.startswith("The margin of ")]
    assert [s.split(",")[0] for s in said] == [f"The margin of {h}" for h in ("H1", "H2", "H3")]
    assert "0.01, was first locked in the plan of German Credit" in said[0]
    assert "0.005, was first locked in the plan of Adult Income" in said[1]
    assert "van den Goorbergh et al. (2022) found" in said[2]
    assert said[2].endswith("[@goorbergh2022].")
    # only the margins a later plan held again are said to be kept, each by its family's name
    kept = next(s.text for p in methods for s in p.sentences if "later plans kept" in s.text)
    assert kept.startswith("The later plans kept the margins of H1, H2 and H3; ")
    whole = "\n".join(supplement.s4(PKG))
    for h in ("H1a", "H1b", "H1c", "H2b", "H2c", "H3a", "H3b", "H3c"):
        assert whole.count(f"- Margin of {h} (") == 1


def test_the_data_say_which_rows_of_a_file_were_left_out():
    """German Credit holds 997 rows of a file its readers know as 1,000."""
    from logos_writing.rows_reading import sentences_of

    held = [(a, t) for a, t in sentences_of(PKG) if "left out before upload" in t]
    assert [a for a, _ in held] == ["a", "b"]
    read = replace(EVIDENCE, left_out_rows={a: [t] for a, t in held})
    said = {p.paragraph_id: p.text for p in code_sections(read, [], {})["data"].paragraphs}
    assert held[0][1] in said["data-1"] and held[1][1] in said["data-2"]
    assert "left out before upload" not in said["data-3"]
    assert "left out before upload" not in " ".join(p.text for p in SECTIONS["data"].paragraphs)


def test_the_methods_say_what_the_scored_models_were_fitted_on():
    said = " ".join(p.text for p in SECTIONS["methods"].paragraphs)
    assert "were each fitted on every development row" in said


def test_the_results_have_one_paragraph_for_each_shared_hypothesis():
    findings = [s.statement_id for s in SEEDS.values() if s.type == "finding"]
    plan = OutlineSection(
        section_id="results", purpose="p", moves=["hypotheses"], statements=findings
    )
    slots = skeleton(plan, FRAME).slots
    assert [s.name for s in slots] == ["hypothesis H1", "hypothesis H2", "hypothesis H3"]
    assert [len(s.statements) for s in slots] == [3, 2, 3]


def test_the_paper_says_what_no_analysis_of_it_can_tell():
    said = {o.obligation_id: o for o in EVIDENCE.obligations}
    assert "no analysis compares one with another" in said["studies-apart"].what
    assert "no planned replication" in said["studies-chosen"].what
    assert {"LIM-studies-apart", "LIM-studies-chosen"} <= set(SEEDS)


# ---- the verdicts --------------------------------------------------------------------------------


def test_each_verdict_a_shared_hypothesis_got_is_owed_once():
    groups = required_groups(EVIDENCE.judgements, PKG)
    assert groups == [["H1a"], ["H1b", "H1c"], ["H2b", "H2c"], ["H3a", "H3b", "H3c"]]
    assert required_verdicts(EVIDENCE.judgements, PKG) == ["H1a", "H1b", "H2b", "H3a"]
    (owed,) = [o for o in EVIDENCE.obligations if o.kind == "verdicts"]
    assert owed.requires == [[f"{h}.verdict" for h in g] for g in groups]


def test_an_abstract_that_leaves_out_the_study_with_another_verdict_is_refused():
    others = "{{H1b.verdict}}, {{H2c.verdict}} and {{H3b.verdict}}."
    assert "H1a" in abstract_verdict_problems(others, FRAME)[0]
    assert abstract_verdict_problems(f"{{{{H1a.verdict}}}}; {others}", FRAME) == []


def test_a_hypothesis_of_a_study_is_read_as_a_hypothesis():
    said = equivalence_supported("H3a, H3b and H3c were {{H3a.verdict}}.", EVIDENCE.ledger)
    assert said == "H3a, H3b and H3c were supported."
    shared = equivalence_supported("H3a, H3b and H3c were each {{H3a.verdict}}.", EVIDENCE.ledger)
    assert shared == "H3a, H3b and H3c were each supported."
    apart = "H3a was {{H3a.verdict}} and H3b was {{H3b.verdict}}."
    assert "H3a and H3b were" in verdict_problems(apart, EVIDENCE.ledger)[0]
    known = introduced_hypotheses(PKG)
    assert hypothesis_label_problems("H1 held in H1b and H1c.", known) == []
    assert hypothesis_label_problems("H1d held.", known) and "H1" in internal_ids(FRAME)


# ---- what is read study by study -----------------------------------------------------------------


def test_every_essential_of_the_method_is_told_for_every_study():
    told = {e.item: e.value for e in essentials(PKG)}
    for item in ("how the data were split", "how the hyperparameters were chosen"):
        assert all(f"{name}: " in told[item] for name in NAMES), item
    assert "COIL 2000: none" in told["how the hyperparameters were chosen"]


def test_the_data_of_this_paper_are_those_of_every_study():
    assert all(d.name in attributes_of_study(PKG)["dataset"] for d in PKG.provenance.data)


def test_one_seed_may_stand_for_another_split_in_another_study():
    record = json.loads(json.dumps(RECORD))
    record["design"]["randomization"]["seeds"] = [1]
    for job in record["design"]["jobs"]:
        job["seed"], job["split_id"] = 1, f"sealed-{job['study_id']}"
    held = split_of_seed(ExperimentResultPackage.model_validate(record))
    assert held == {(x, 1): {f"sealed-{x}"} for x in "abc"}


def test_the_facts_are_counted_within_a_study():
    facts = study_facts(PKG)
    assert facts["datasets"] == 3 and facts["runs_per_condition"] == 6
    assert facts["untuned_comparisons"] == 1  # the corrected model of one study was not tuned


def test_what_only_one_study_does_is_claimed_of_none_together():
    facts = derive_profile(PKG, 0).facts
    assert facts["split"] == "random" and facts["sites"] == 3


def test_the_writer_is_told_what_may_not_be_said_of_the_studies_together():
    told = studies_brief(PKG)
    assert "no analysis pools them" in told["read_as"]
    assert [s["name"] for s in told["studies"]] == NAMES
    assert all(s["locked_at"] < s["first_run_at"] for s in told["studies"])


def test_the_number_of_studies_may_be_typed_and_a_result_may_not():
    allowed = typed_numbers(EVIDENCE)
    assert {2, 3} <= allowed.lists["studies"] and 7 not in allowed.lists["studies"]
    assert "0.273" not in allowed.parameters


# ---- what the whole run on this record found -----------------------------------------------------


def test_the_figure_of_the_curves_holds_the_numbers_that_sum_them_up():
    """Without them no value of the paper could send its reader to the figure."""
    shown = exhibits.shown(EVIDENCE)["fig:calibration"]
    assert "D-LR-CW-calibration_intercept-sealed-c" in shown
    assert "D-GB-CW-calibration_intercept-sealed-c" not in shown  # not a curve it draws
    assert exhibits.repeated_figures(EVIDENCE) == []


def test_the_outline_offers_only_what_a_sentence_can_print():
    frame = Frame(EVIDENCE, GENERIC, [], {"fig:calibration"}, set(), SEEDS)
    frame.shown = exhibits.shown(EVIDENCE)
    offered = {e["key"]: e["shows"] for e in outline_exhibits(frame)}
    assert offered["fig:calibration"]
    assert all(k in EVIDENCE.ledger for shows in offered.values() for k in shows)


def test_the_answers_to_the_ethics_check_are_no_reading_whatever_study_gave_them():
    kinds = {f.flag_id: f.model_extra["kind"] for f in PKG.results.flags}
    assert "ethics_answers" in kinds.values()
    assert not [f for f in flag_readings(PKG) if kinds[f] == "ethics_answers"]


def test_a_sentence_is_held_to_the_flags_of_the_study_it_is_about():
    said = "The equivalence shows that the two models score alike in this score."
    about = {f.flag_id: studies.study_of(f) for f in PKG.results.flags}
    held = [f for f in flag_readings(PKG) if reading_problems(said, PKG, {about[f]})]
    assert [about[f] for f in held] == ["c"]
    assert reading_problems(said, PKG) and not reading_problems(said, PKG, {"a"})
    assert FRAME.studies_told("", ["H1a"]) == {"a"}
    assert FRAME.studies_told("It was {{A6b}} {{A6b.ci}}.") == {"b"}
    assert FRAME.studies_told("Nothing is named here.") == set()


def test_a_condition_on_a_column_is_read_with_the_name_of_its_study_before_it():
    told = [
        (1, "Adult Income: age holds whole numbers"),
        (2, "Adult Income: fee holds whole numbers"),
    ]
    assert grouped_conditions(told, {"age"}) == [
        ("condition-1", "Adult Income: age holds whole numbers")
    ]


def test_a_count_of_folds_takes_no_digit_out_of_a_margin():
    """ "5" folds, held as a name, left "0.00" of the "0.005" a hypothesis states."""
    allowed = typed_numbers(EVIDENCE)
    said = SEEDS["H2b"].text
    assert "0.005" in said
    assert typed_number_problems(said, EVIDENCE.ledger, allowed, set()) == []


def test_a_margin_a_writer_types_stays_a_margin():
    allowed = typed_numbers(EVIDENCE).parameters
    said = "lower by at least 0.01"
    assert mend_marks(said, EVIDENCE.ledger, [], allowed) == said
    # the value that prints so is a penalty of another analysis
    assert mend_marks(said, EVIDENCE.ledger, []) == "lower by at least {{P3c-1}}"


def test_the_data_say_how_far_apart_the_studies_are_and_what_no_file_misses_once():
    data = printed("data")
    assert "from 997 to 48,839 rows" in data and "from 6.0% to 30.0% (tab:studies)" in data
    assert data.count("found no missing value") == 1


def test_a_share_prints_as_its_table_prints_it_with_or_without_the_format():
    frame = Frame(EVIDENCE, GENERIC, [], set(), typed_numbers(EVIDENCE), SEEDS)
    for mark in ("{{data-c.positive_rate}}", "{{data-c.positive_rate|pct}}"):
        assert render(mark, EVIDENCE.ledger, {}, str) == "6.0%"
        assert not [p for p in frame.text_problems("results-1.s1", f"It was {mark}.") if "pct" in p]


def test_the_grids_of_the_studies_that_tuned_are_told():
    assert "Supplementary Table S3 gives each grid" in printed("methods")
    card = supplement.model_card(EVIDENCE, [], [])
    assert "grid in German Credit and Adult Income: C ∈ {0.01," in card
    assert "grid in COIL 2000: none" in card
    assert "Adult Income | LR-CW" in (s3 := supplement.supplementary(EVIDENCE)) and "C ∈ {" in s3


def test_the_first_table_is_named_with_a_value_it_shows():
    paper = Paper(title="T", abstract="", keywords=[], sections=list(SECTIONS.values()))
    frame = Frame(EVIDENCE, GENERIC, [], set(), set(), SEEDS)
    assert exhibit_claim_problems(paper, frame)
    frame.shown = exhibits.shown(EVIDENCE)
    assert exhibit_claim_problems(paper, frame) == []


def test_a_mark_the_record_does_not_hold_is_read_as_it_stands():
    """An abstract under repair is read by its editor too: one wrong key stopped the run."""
    p = DraftParagraph(paragraph_id="abstract-1", sentences=[Sentence(text="It was {{A99}}.")])
    assert _marks(p, FRAME) == {"{{A99}}": "{{A99}}"}


def test_a_quotation_keeps_its_own_number_words():
    said = craft.polish(
        "We chose the three studies because “They are the three studies of one line of work”.",
        numbers="cse",
    )
    assert said == (
        "We chose the 3 studies because “They are the three studies of one line of work”."
    )


def test_methods_claim_no_count_of_failed_runs_the_record_does_not_keep():
    """The bridge wrote every run as succeeded at its first attempt, so each paper said "no failed
    runs and no retries", I16 beside its own rerun after a software error."""
    from logos_writing.verbalize import reproduce_sentences

    kept = [
        Attempt(
            attempt_id=f"{r.run_id}-1",
            run_id=r.run_id,
            retry_index=0,
            exit_reason="succeeded",
            environment_id=None,
            worker=None,
        )
        for r in PKG.execution.runs
    ]
    counted = PKG.model_copy(
        update={"execution": PKG.execution.model_copy(update={"attempts": kept})}
    )
    said = " ".join(reproduce_sentences(replace(EVIDENCE, pkg=counted)))
    assert "All planned runs completed" in said and "{{runs.failed}}" in said
    assert not PKG.execution.attempts
    said = " ".join(reproduce_sentences(EVIDENCE))
    assert "All planned runs completed ({{runs.completed}})" in said
    assert "{{runs.failed}}" not in said and "{{runs.retries}}" not in said


def test_the_text_points_to_the_analyses_withdrawn_after_they_ran():
    from logos_contract.artifacts.experiment_result import WITHDRAWN

    from logos_writing.verbalize import withdrawn_too

    def pkg(ran):
        return SimpleNamespace(
            protocol=SimpleNamespace(deviations=[SimpleNamespace(ran=ran)]),
        )

    assert withdrawn_too(pkg("as described")) == ""
    assert "withdrawn after they ran" in withdrawn_too(pkg(WITHDRAWN))


def test_the_results_by_group_name_their_study_in_a_column_of_its_own():
    """Run 1 of the merged paper: "repeat 0 (number 1 of 5), fold 0 in German Credit (number 1 of
    5)", and a difference of −0.000039 printed as "−0.0000"."""
    lines = supplement.s2(PKG)
    head = next(i for i, x in enumerate(lines) if x.startswith("| Study | Group |"))
    rows = [x.split(" | ") for x in lines[head + 2 :] if x.startswith("| ")]
    names = set(studies.names(PKG))
    assert rows and {r[0].removeprefix("| ") for r in rows} <= names
    assert not any(f" in {n}" in r[1] for r in rows for n in names)
    assert supplement._num(-0.000039) == "−0.000039" and supplement._num(0.0) == "0.0000"
    assert supplement._num(0.1525) == "0.1525"


def test_a_plan_locked_a_second_time_is_not_said_to_be_unchanged():
    said = "\n".join(supplement.s5(PKG))
    assert PKG.protocol.deviations and not PKG.protocol.amendments
    assert "The plan was not amended after the lock." not in said
    assert "The record holds no other change to a plan after its lock." in said


def test_the_methods_name_the_models_a_plan_s_reason_speaks_of():
    """COIL's reason for tuning nothing says "all three models"; the study ran six."""
    methods = printed("methods")
    untuned = [s for s in PKG.studies if s.tuning == "none"]
    assert untuned
    assert "in the main comparisons, those of LR-CW, LR-NONE and LBPC" in methods
    # why the studies were brought together is said, not quoted
    assert "for this reason: “" not in methods


def test_the_points_of_a_curve_are_not_matched_against_the_numbers_that_sum_it_up():
    from logos_writing.steps.evidence import not_recomputed, recompute

    assert all(x["match"] for x in recompute(PKG))
    assert {f.figure_id for f in PKG.figures} == set(not_recomputed(PKG))


def test_a_value_is_printed_one_decimal_finer_than_the_margin_it_is_read_against():
    """An interval of 0.0006 to 0.0036 inside a margin of 0.004 printed as [0.001, 0.004]."""
    from types import SimpleNamespace

    from logos_writing.evidence import finer, shared_places

    assert [finer(m) for m in (None, 0.02, 0.01, 0.005, 0.004, 0.0005)] == [3, 3, 3, 4, 4, 5]

    def c(cid, role):
        return SimpleNamespace(comparison_id=cid, analysis_id="A6", role=role,
                               estimate=0.0022, ci_low=0.0006, ci_high=0.0036)  # fmt: skip

    both = [c("A6", "primary"), c("A6-R1", "robustness")]
    assert shared_places(both, {"A6": 0.004}) == {"A6": 4, "A6-R1": 4}
    assert shared_places(both, {"A6": 0.02}) == {"A6": 3, "A6-R1": 3}


def test_texts_that_differ_in_their_figures_are_one_text():
    from logos_writing.studies import in_one_text

    said = "a tenth of the score of a constant, which is about {} here, rounded"
    assert in_one_text([said.format(x) for x in ("0.085", "0.087", "0.036")]) == said.format(
        "0.085, 0.087 and 0.036"
    )
    assert in_one_text(["about 0.1, as here", "about 0.2, as here"]) == "about 0.1 and 0.2, as here"
    assert in_one_text(["about 0.1", "near 0.1"]) is None
    assert in_one_text(["about 0.1", "about 0.1 here"]) is None

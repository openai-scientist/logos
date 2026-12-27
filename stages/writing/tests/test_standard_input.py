"""The standard input of the stage (a result package, its case and its literature) reads whole:
what the contract, the evidence builder, the literature filter and the code-written sections make
of it. The three files are copies of the standard package kept beside the deliverables; they are
replaced together when that package is built again."""

import json
from pathlib import Path

from logos_contract.artifacts import EvidenceArtifact, ExperimentResultPackage
from logos_contract.artifacts.experiment_result import check_result_package
from logos_contract.case import ResearchCase

from logos_writing.evidence import build_evidence
from logos_writing.journal import PROFILES
from logos_writing.package import supplement
from logos_writing.paper import TO_COMPLETE
from logos_writing.record_prose import carried_problems
from logos_writing.settings import WritingSettings
from logos_writing.sources import Source
from logos_writing.steps.common import evidence_for, headings
from logos_writing.verbalize import code_sections, method_references

HERE = Path(__file__).parent / "fixtures" / "standard"
PKG = ExperimentResultPackage.model_validate_json((HERE / "erp.json").read_bytes())
CASE = ResearchCase.model_validate_json((HERE / "case.json").read_bytes())
LITERATURE = EvidenceArtifact.model_validate_json((HERE / "evidence.json").read_bytes())
EVIDENCE = build_evidence(PKG)


def _source(family: str, year: int) -> Source:
    return Source(
        key=f"{family.lower()}{year}",
        citation=f"{family} ({year})",
        note="",
        status="verified",
        title="A work the record names",
        authors=[f"{family}, A."],
        year=year,
    )


#: The works the record cites, as the intake resolves them (first author and year).
SOURCES = [
    _source("Realinho", 2022),
    _source("Pedregosa", 2011),
    _source("Efron", 1993),
    _source("Nadeau", 2003),
]


def test_the_package_passes_every_check_of_the_contract():
    assert check_result_package(PKG) == []
    assert CASE.status == "settled" and CASE.problem.text == PKG.protocol.specification.question


def test_each_hypothesis_has_the_verdict_its_rule_gives():
    verdicts = {j.hypothesis_id: j.verdict for j in EVIDENCE.judgements}
    assert verdicts == {
        "H1": "supported",
        "H2": "not_shown",
        "H4": "not_shown",
        "H3": "deferred",
        "H5": "deferred",
        "H6": "deferred",
    }


def test_every_card_is_read_and_every_sentence_of_it_is_a_sentence_of_its_abstract():
    held = {h.hypothesis_id for h in PKG.protocol.specification.hypotheses}
    read = evidence_for(LITERATURE, held)
    assert len(read.cards) == len(LITERATURE.cards) == 17
    assert {h for c in LITERATURE.cards for h in c.hypothesis_ids} <= held
    for card in LITERATURE.cards:
        abstract = " ".join((card.abstract or "").split())
        for field, said in card.quotes.items():
            assert said and getattr(card, field) == " ".join(said), (card.card_id, field)
            assert all(sentence in abstract for sentence in said), (card.card_id, field)
    known = {c.card_id for c in LITERATURE.cards}
    assert all(f.card_id in known and f.quote for f in LITERATURE.findings)
    # A reported value stands in the sentence quoted for it.
    assert all(f"{f.value:g}" in f.quote for f in LITERATURE.findings if f.value is not None)


def test_every_work_the_record_cites_is_a_reference_of_the_case():
    cited = [*(d.citation for d in PKG.provenance.data), *method_references(PKG)]
    listed = " ".join(r.citation for r in CASE.references)
    for citation in cited:
        family = citation.split(" ")[0].strip(",")
        assert family in listed, citation
    assert [r.role for r in CASE.references].count("data") == 1


def test_data_and_methods_are_written_whole_from_the_record():
    profile = PROFILES[WritingSettings().journal_profile]
    sections = code_sections(EVIDENCE, SOURCES, headings(profile))
    text = " ".join(p.text for s in sections.values() for p in s.paragraphs)
    # Nothing is left to the authors, no stated absence prints as a value, no article doubles.
    assert TO_COMPLETE.split("{")[0] not in text
    assert "none:" not in text and " the the " not in text and "cited as" not in text
    assert all(f"[@{s.key}]" in text for s in SOURCES)
    # An analysis added after the lock is named with what it estimates and how it was made,
    # and a method the planned analyses do not use is cited from the work the record names.
    assert "A1-split (A1 with its interval corrected for the overlap of the five splits)" in text
    # An added analysis repeats the planned analysis making its comparison: A2 again in the runs
    # as first made is made as A2 is, not as A1 is.
    assert (
        "R1 (A1 without the students who sat no first-semester evaluation) and A1-first (A1 in "
        "the runs as first made, with the model's own handling of categories) each used the "
        "method of A1" in text
    )
    assert (
        "categories) used the method of A2" in text and "categories) used the method of A3" in text
    )
    # Each added analysis is named once, where its method is, not in a list before it.
    assert "They were" not in text and "They also were" not in text
    assert text.count("A1-split (") == 1
    assert "The methods of A1-split and A3-split were used as published [@nadeau2003]" in text
    # The analyses that share a method say it once, and each paragraph carries itself.
    assert text.count("paired bootstrap over test students") == 1
    for section in sections.values():
        for p in section.paragraphs:
            facts = [s.text for s in p.sentences]
            assert carried_problems(facts, facts) == [], p.paragraph_id


def test_the_ledger_a_writer_is_given_stays_small():
    from logos_writing.steps.common import ledger_lines

    lines = ledger_lines(EVIDENCE)
    assert len(lines) < 400 and sum(map(len, lines)) < 30_000
    assert len(json.dumps(PKG.model_dump(mode="json"))) < 200_000


def test_methods_gives_each_topic_of_a_move_a_paragraph_that_opens_on_what_it_was_for():
    profile = PROFILES[WritingSettings().journal_profile]
    methods = code_sections(EVIDENCE, SOURCES, headings(profile))["methods"].paragraphs
    # The models, the hypotheses and the fitting; the planned analyses, those added, and how the
    # added ones were made: no paragraph runs to the seventeen sentences one move once took.
    assert [p.move for p in methods].count("models") == 3
    assert [p.move for p in methods].count("analysis") == 3
    assert max(len(p.sentences) for p in methods) <= 9
    assert [p.paragraph_id for p in methods] == [f"methods-{n}" for n in range(1, len(methods) + 1)]
    assert all(p.sentences[0].text.startswith("To ") for p in methods)
    # Nothing is said twice and nothing is lost: the software is cited with the models.
    text = [s.text for p in methods for s in p.sentences]
    assert len(text) == len(set(text))
    assert any("[@pedregosa2011]" in s.text for s in methods[1].sentences)


def test_the_topics_of_a_move_share_a_paragraph_while_it_holds_them():
    from logos_writing.verbalize import _paragraphs_of

    def topic(letter: str, n: int) -> list[str]:
        return [f"{letter}{i}" for i in range(n)]

    # A small record: every topic fits one paragraph, and no opening is added.
    small = [("", topic("a", 3)), ("To b", topic("b", 2)), ("To c", topic("c", 2))]
    assert _paragraphs_of(small) == [topic("a", 3) + topic("b", 2) + topic("c", 2)]
    # A topic that starts a paragraph opens on what it was for; a short last one joins it.
    large = [("", topic("a", 6)), ("To b", topic("b", 6)), ("To c", topic("c", 1))]
    assert _paragraphs_of(large) == [topic("a", 6), ["To b", *topic("b", 6), *topic("c", 1)]]
    # A topic is never cut, and one with nothing to say leaves no paragraph.
    assert _paragraphs_of([("", topic("a", 10)), ("To b", [])]) == [topic("a", 10)]


def test_methods_say_how_the_plan_was_amended_and_how_each_robustness_check_was_made():
    """A reviewer found "version 1" in the Methods and "version 3" in the supplement and could
    not tell which plan was locked: the record's plan had been amended after the lock, which the
    paper never said. And the Results reported the interval of a course-level bootstrap no
    sentence of the Methods described."""
    profile = PROFILES[WritingSettings().journal_profile]
    methods = code_sections(EVIDENCE, SOURCES, headings(profile))["methods"]
    text = " ".join(p.text for p in methods.paragraphs)
    lock, spec = PKG.protocol.lock, PKG.protocol.specification
    assert str(lock.ees_version) != str(spec.version) and len(PKG.protocol.amendments) == 1
    amended = (
        "After the lock the protocol was amended once, on 26 November 2026, to version "
        f"{spec.version}, after the outcomes had been seen; Supplementary Table S5 gives the "
        "reason for each amendment and what it changed"
    )
    assert amended in text
    # Both digests stand together where the record's checksums are given: the supplement's S6,
    # which the Methods names (the Methods gives what a reader needs to judge the results).
    s6 = supplement.supplementary(EVIDENCE).split("## Supplementary Table S6", 1)[1]
    assert lock.ees_sha256[:12] in s6 and spec.sha256[:12] in s6
    assert "Supplementary Table S6 lists each" in text and lock.ees_sha256[:12] not in text
    # The amendment is said with the lock, in the paragraph that tells the plan's history.
    history = next(p for p in methods.paragraphs if "the analysis plan was locked" in p.text)
    assert amended in history.text
    assert (
        "As robustness checks, A1-course and A3-course repeated A1 and A3, respectively, by "
        "bootstrap over courses, 10,000 resamples"
    ) in text
    # A plan never amended says nothing of amendments, and a record with no check none of those.
    from logos_writing.verbalize import amendment_sentences, robustness_sentences

    protocol = PKG.protocol.model_copy(update={"amendments": []})
    assert amendment_sentences(PKG.model_copy(update={"protocol": protocol})) == []
    results = PKG.results.model_copy(
        update={"comparisons": [c for c in PKG.results.comparisons if c.role != "robustness"]}
    )
    assert robustness_sentences(PKG.model_copy(update={"results": results})) == []


def test_the_supplement_gives_the_plan_as_locked_and_as_it_stands_with_each_amendment():
    """A reviewer read "plan version 1" under the locked plan and "version 3" beside the plan's
    checksum. Both were true of an amended plan; the tables now say which is which, and list
    each amendment with its reason."""
    lock, spec = PKG.protocol.lock, PKG.protocol.specification
    text = supplement.supplementary(EVIDENCE)
    assert (
        f"| Plan as locked | {spec.ees_id} | version {lock.ees_version} | {lock.ees_sha256} |"
        in text
    )
    stands = f"| Plan as it stands | {spec.ees_id} | version {spec.version}, after 1 amendments"
    assert stands in text and spec.sha256 in text
    assert "Amendments to the plan after the lock:" in text
    first = PKG.protocol.amendments[0]
    row = f"| {first.amendment_id} | {first.from_version} to {first.to_version} | "
    assert row in text and "| yes |" in text and first.reason.replace("|", "/") in text
    # Moments read as dates, never as machine stamps, and a yes is not printed as "True".
    assert "T10:" not in text and "+00:00" not in text
    assert "Locked on 27 October 2026, 10:50 UTC by" in text
    assert "| True |" not in text and "| False |" not in text
    # A plan that was not amended has one row, and says so.
    same = PKG.protocol.model_copy(
        update={
            "amendments": [],
            "lock": lock.model_copy(update={"ees_version": spec.version}),
        }
    )
    plain = "\n".join(supplement.s6(PKG.model_copy(update={"protocol": same})))
    assert f"| Plan | {spec.ees_id} | version {spec.version} |" in plain
    assert "Plan as locked" not in plain
    card = supplement.model_card(EVIDENCE, ["A ranking supports a decision by people."], [])
    assert f"version {lock.ees_version}, locked" in card
    assert f"amended after the lock to version {spec.version}" in card


def test_a_robustness_check_the_plan_asked_for_says_so_and_one_made_late_says_when():
    """The record of version 5: the locked plan asked for the course-level check on A1 to A3, and
    the runs left out the check of A2, made later from the stored scores."""
    from logos_writing.verbalize import robustness_sentences

    def marked(c, **extra):
        return type(c).model_validate({**c.model_dump(), **extra})

    late = next(c for c in PKG.results.comparisons if c.comparison_id == "A1-course")
    late = marked(
        late,
        comparison_id="A2-course",
        analysis_id="A2",
        planned=True,
        made_at="2026-11-29T09:00:00Z",
    )
    comparisons = [
        marked(c, planned=True) if c.role == "robustness" else c for c in PKG.results.comparisons
    ]
    comparisons.insert(
        next(n for n, c in enumerate(comparisons) if c.comparison_id == "A3-course"), late
    )
    pkg = PKG.model_copy(
        update={"results": PKG.results.model_copy(update={"comparisons": comparisons})}
    )
    (said,) = robustness_sentences(pkg)
    assert said.startswith(
        "As the locked plan asked, as robustness checks, A1-course, A2-course and A3-course "
        "repeated A1, A2 and A3, respectively, by bootstrap over courses"
    )
    assert said.endswith(
        f"; the runs of {PKG.execution.started_at.day} {PKG.execution.started_at:%B %Y} left out "
        "A2-course, which was made on 29 November 2026 from the scores the planned runs stored"
    )


def test_an_amendment_that_takes_back_an_earlier_change_says_so_in_methods_and_the_table():
    """A reviewer read AM-1 judging H1 by one rule and AM-2 by the locked plan's, and had to infer
    that the second took the first back."""
    from logos_writing.verbalize import amendment_sentences

    first = PKG.protocol.amendments[0]
    second = type(first).model_validate(
        {
            **first.model_dump(),
            "amendment_id": "AM-2",
            "from_version": 2,
            "to_version": 3,
            "undoes": [{"amendment_id": "AM-1", "what": "the change to the decision rule of H1"}],
        }
    )
    protocol = PKG.protocol.model_copy(update={"amendments": [first, second]})
    pkg = PKG.model_copy(update={"protocol": protocol})
    said = amendment_sentences(pkg)
    assert said[-1] == (
        "AM-2 took back the change to the decision rule of H1 that AM-1 had made, so the rule in "
        "force is that of the locked plan"
    )
    table = "\n".join(supplement.s5(pkg))
    assert "AM-2 took back the change to the decision rule of H1." in table
    # A history with nothing taken back says nothing of it.
    assert not any("took back" in x for x in amendment_sentences(PKG))


def test_the_comparison_table_says_what_its_rows_are_taken_over():
    from logos_writing.exhibits import main_table

    table = main_table(EVIDENCE)
    # An exploratory row may be taken over other records than the design's splits (without some
    # students, over folds of entry groups): the splits are said of the other rows only.
    assert any(r[3] == "exploratory" for r in table.rows)
    assert "Rows not marked exploratory are each taken over 5 splits of 726 test records." in (
        table.caption
    )
    assert "Each value is taken over" not in table.caption


def test_a_figure_of_shares_names_its_measure_and_colours_no_meaning():
    import matplotlib

    matplotlib.use("Agg")
    from logos_writing.figures import build, plan

    bars = next(ex for ex in plan(PKG) if ex.layout == "proportion")
    fig = build(bars, PKG)
    ax = fig.axes[-1]
    # The axes say what the data names (the measure and the grouping), not a generic "Share".
    assert ax.get_ylabel() == bars.lead.y.label != "Share"
    assert ax.get_xlabel() == bars.lead.x.label
    # The bars are levels of one variable: one colour for all of them.
    assert len({tuple(p.get_facecolor()) for p in ax.patches}) == 1


def test_the_record_s_conventions_of_counting_are_given_where_its_checksums_are():
    s6 = supplement.supplementary(EVIDENCE).split("## Supplementary Table S6", 1)[1]
    # How 20% of a test set is counted (rounded up) is the record's own words, in S6.
    assert "The record's conventions, in its words:" in s6
    assert all(n.strip() in s6 for n in PKG.conventions.notes)
    profile = PROFILES[WritingSettings().journal_profile]
    methods = " ".join(
        p.text for p in code_sections(EVIDENCE, SOURCES, headings(profile))["methods"].paragraphs
    )
    assert "with the record's conventions of counting and rounding" in methods


def test_a_deviation_with_no_rerun_check_leaves_no_empty_verdict_column():
    """v143 Supplementary Table S5: D1 has no rerun check, and its “Verdicts unchanged” cell was
    empty; its remediation already says the verdicts are the same."""
    table = "\n".join(supplement.s5(EVIDENCE.pkg))
    assert "| D1 |" in table and "Verdicts unchanged" not in table


def test_the_input_groups_table_has_its_own_words():
    """v143 Supplementary Table S3: the second table had no words over it."""
    table = "\n".join(supplement.s3(PKG))
    assert supplement.INPUTS_LABEL in table
    assert table.index(supplement.INPUTS_LABEL) < table.index("| Group |")


def test_the_discussion_weighs_the_records_checks_of_its_findings():
    """An outside review of v143: the Discussion restated H1, H2 and H4 and weighed none of the
    checks the record holds (course-level, overlap-corrected, widened, first runs, without some
    students, held-out groups) nor the spread across courses."""
    from logos_writing.argument import Statement
    from logos_writing.free import checks_of
    from logos_writing.journal import GENERIC
    from logos_writing.paper import Frame, typed_numbers

    def note(sid: str, keys: list[str], kind: str = "note") -> Statement:
        return Statement(statement_id=sid, type=kind, status="established", keys=keys)

    statements = {
        "F1": Statement(
            statement_id="F1", type="finding", status="supported", keys=["A1"], hypothesis_id="H1"
        ),
        "R-A1": note("R-A1", ["A1-course"]),
        "N-A1-split": note("N-A1-split", ["A1-split"]),
        "N-A1-adj": note("N-A1-adj", ["A1-adj"]),
        "N-A1-cohort": note("N-A1-cohort", ["A1-cohort"]),
        "N-R1": note("N-R1", ["R1"]),
        "N-A4": note("N-A4", ["A4-171", "A4-8014"]),
        "N-SA": note("N-SA", ["SA"]),
        "R-A3": note("R-A3", ["A3-course"]),
        "LIM-independence": note("LIM-independence", ["A1-course"], kind="limitation"),
    }
    frame = Frame(EVIDENCE, GENERIC, [], set(), typed_numbers(EVIDENCE), statements)
    got = checks_of(frame, ["F1"])
    assert got == ["R-A1", "N-A1-split", "N-A1-adj", "N-A1-cohort", "N-R1", "N-A4"]
    assert checks_of(frame, []) == []


def test_a_note_kept_as_values_alone_is_a_premise_of_its_values():
    """v142pf7: “The course-level resampling interval for the primary difference lay above 0.05”
    was refused as insufficient evidence; its note carried no words, only the values' keys."""
    from logos_writing.argument import Statement
    from logos_writing.journal import GENERIC
    from logos_writing.paper import Frame, typed_numbers
    from logos_writing.verify import premises

    st = {
        "N-A1-split": Statement(
            statement_id="N-A1-split", type="note", status="exploratory", keys=["A1-split"]
        )
    }
    frame = Frame(EVIDENCE, GENERIC, [], set(), typed_numbers(EVIDENCE), st)
    said = premises("The overlap-corrected interval lay above 0.05.", ["N-A1-split"], frame)[
        "S:N-A1-split"
    ]
    assert "[0.084, 0.145]" in said and said.count("the interval lies above zero") == 1
    # one that says what the locked rule read keeps its values beside those words
    read = st["N-A1-split"].model_copy(update={"text": "The locked rule reads it as A1."})
    frame = Frame(EVIDENCE, GENERIC, [], set(), typed_numbers(EVIDENCE), {"N-A1-split": read})
    said = premises("The recheck read as A1 did.", ["N-A1-split"], frame)["S:N-A1-split"]
    assert "The locked rule reads it as A1. Its values: " in said and "[0.084, 0.145]" in said


def test_methods_tell_a_deviation_in_one_sentence_and_leave_withdrawn_analyses_to_the_table():
    """An outside review of I16: Methods printed each deviation's why (a "platform fault", a
    "NameError", the "harness") and told 17 withdrawn "interface probes" as deviations D3 and D4,
    which the Limitations repeated. A deviation is one sentence there; why it arose and what was
    done sit in Supplementary Table S5, with analyses withdrawn after they ran."""
    from logos_contract.artifacts.experiment_result import AS_DESCRIBED, AS_LOCKED, WITHDRAWN

    from logos_writing.steps.axis import seed

    raw = json.loads((HERE / "erp.json").read_bytes())
    first = raw["protocol"]["deviations"][0]
    first["remediation"] = "A fault of the software stopped it; it ran again unchanged."
    raw["protocol"]["deviations"].append(
        {**first, "deviation_id": "D2", "kind": "adjustment", "planned": "not in the plan",
         "ran": WITHDRAWN, "check": None, "severity": "minor",
         "description": "Three added analyses were withdrawn after they ran, and none of their "
                        "results is reported.",
         "remediation": "Probes of the interface."}
    )  # fmt: skip
    pkg = ExperimentResultPackage.model_validate(raw)
    evidence = build_evidence(pkg)
    profile = PROFILES[WritingSettings().journal_profile]
    methods = " ".join(
        p.text for p in code_sections(evidence, SOURCES, headings(profile))["methods"].paragraphs
    )
    assert "deviation D1" in methods and "A fault of the software" not in methods
    assert "D2" not in methods and "Probes of the interface" not in methods
    assert "Supplementary Table S5 gives why each deviation arose and what was done" in methods
    assert "deviation-D2" not in {o.obligation_id for o in evidence.obligations}
    assert "LIM-D2" not in {s.statement_id for s in seed(evidence, [])}
    table = "\n".join(supplement.s5(pkg))
    assert "| Deviation | What |" in table and "Why, and what was done" in table
    assert "| D2 | Three added analyses were withdrawn" in table
    assert "Probes of the interface." in table
    # A departure its description tells whole adds no "planned; ran" of the bridge's own words.
    told = {**first, "planned": AS_LOCKED, "ran": AS_DESCRIBED, "check": None}
    for deviation, noted in ((told, False), ({**told, "ran": "without the cap"}, True)):
        raw["protocol"]["deviations"] = [deviation]
        kept = build_evidence(ExperimentResultPackage.model_validate(raw))
        methods = code_sections(kept, SOURCES, headings(profile))["methods"]
        assert ("(planned: " in " ".join(p.text for p in methods.paragraphs)) is noted


def test_a_secondary_analysis_is_weighed_in_words_and_is_no_spread_over_groups():
    """COIL run 7: two secondary analyses and three descriptions of the development rows were
    taken for spreads "to be said by their extremes", and the Discussion gave two paragraphs to
    fourteen values the Results had printed."""
    from logos_writing.argument import Statement
    from logos_writing.free import SECONDARY, checked_of, section_printable, spreads_over_groups
    from logos_writing.journal import GENERIC
    from logos_writing.paper import Frame, typed_numbers

    pkg = EVIDENCE.pkg
    (one, *_) = [d for d in pkg.results.descriptives if d.analysis_id == "A5"]
    (planned, *_) = [a for a in pkg.protocol.specification.analyses if a.analysis_id == "A4"]
    p2 = planned.model_copy(update={"analysis_id": "P2", "secondary": True})
    held = [
        one.model_copy(update={"descriptive_id": f"P2-{n}", "analysis_id": "P2", "metric_id": m})
        for n, m in ((1, None), (2, "recall_at_20"))
    ]
    spec = pkg.protocol.specification
    spec = spec.model_copy(update={"analyses": [*spec.analyses, p2]})
    pkg = pkg.model_copy(
        update={
            "protocol": pkg.protocol.model_copy(update={"specification": spec}),
            "results": pkg.results.model_copy(
                update={"descriptives": [*pkg.results.descriptives, *held]}
            ),
        }
    )
    assert "A4" in spreads_over_groups(pkg) and not {"P2", "A5"} & spreads_over_groups(pkg)

    def note(sid: str, keys: list[str], kind: str = "note", **kw) -> Statement:
        return Statement(statement_id=sid, type=kind, status="established", keys=keys, **kw)

    evidence = build_evidence(pkg)
    statements = {
        "F1": note("F1", ["A1"], "finding", hypothesis_id="H1"),
        "R-A1": note("R-A1", ["A1-course"]),
        "N-P2": note("N-P2", ["P2-1", "P2-2"]),
        "N-A4": note("N-A4", ["A4-171", "A4-8014"]),
        "N-A5": note("N-A5", ["A5"]),
    }
    frame = Frame(evidence, GENERIC, [], set(), typed_numbers(evidence), statements)
    assert checked_of(frame, ["F1"]) == {"R-A1": "A1", "N-P2": SECONDARY, "N-A4": ""}
    allowed = section_printable("discussion", ["F1"], [], frame)
    assert {"A1", "A1-course", "A4-171"} <= allowed and not {"P2-1", "P2-2"} & allowed

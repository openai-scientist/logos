import pytest

from logos_writing import style


@pytest.mark.parametrize(
    ("sentence", "strength"),
    [
        ("These results show that recall rose.", "show"),
        ("{{tab:main}} shows the planned comparisons.", "none"),
        ("Table 2 shows the planned comparisons.", "none"),
        ("The gain indicates that the record adds to enrolment data.", "indicate"),
        ("The ranking may help advisers.", "suggest"),
        ("Recall rose by {{A1}} {{A1.ci}}.", "none"),
        ("The data do not establish when a flag was raised.", "none"),
        ("Temporal transfer has not been shown.", "none"),
        ("They suggest a candidate but do not by themselves establish a benefit.", "suggest"),
        ("The gain not only shows a rise but holds.", "show"),
        ("H2 was not shown, but the gain shows the record adds to enrolment data.", "show"),
    ],
)
def test_strength_of_a_sentence(sentence, strength):
    assert style.strength_of(sentence) == strength


@pytest.mark.parametrize(
    "sentence,strength",
    [
        # Run v88: "supports" claimed past a claim capped at suggest.
        ("Thus, the evidence supports a bounded claim about the added information.", "indicate"),
        ("The data provide clear evidence that the gain holds.", "indicate"),
        ("A ranking supports a decision by people.", "none"),
        ("H1 was supported.", "none"),
        ("This is consistent with what Berens et al. (2019) reported.", "suggest"),
        ("The course values point to a wide spread.", "suggest"),
    ],
)
def test_the_claim_words_of_the_verb_table(sentence, strength):
    assert style.strength_of(sentence) == strength


def test_hard_problems_catch_overclaiming_causes_significance_and_null_overstatement():
    problems = style.hard_problems(
        "First-semester grades cause dropout and significantly show no difference.",
        allowed="indicate",
        causes=False,
        significant=False,
        inconclusive=True,
        claim=True,
    )
    assert len(problems) == 4
    assert (
        style.hard_problems(
            "There was no clear difference {{A3.ci}}.",
            allowed="indicate",
            causes=False,
            significant=False,
            inconclusive=True,
            claim=True,
        )
        == []
    )


def test_academic_results_are_not_read_as_a_cause():
    assert not style.CAUSAL.search("It weighs first-semester results in an early-warning ranking.")
    assert style.CAUSAL.search("Tutoring resulted in fewer dropouts.")
    assert style.CAUSAL.search("Tutoring may result in fewer dropouts.")


def test_a_negated_claim_verb_is_found():
    assert style.negated_claim("The analyses did not show a difference.") == "not show"
    assert style.negated_claim("The analyses suggest that neither group differed.") is None
    # Run v82: a limit said as "neither … nor … was established" claims nothing.
    limit = (
        "The result suggests that a ranked list may help advisers, while neither performance on "
        "later cohorts nor authorization for automated decisions was established."
    )
    assert style.negated_claim(limit).startswith("neither performance")
    assert style.strength_of(limit) == "suggest"


def test_wordy_phrases_are_replaced_and_marks_kept():
    text, changed = style.unwordy(
        "It should be noted that in order to rank students prior to January we utilized {{A1}}."
    )
    assert text == "To rank students before January we used {{A1}}."
    assert sorted(c.lower() for c in changed) == [
        "in order to",
        "it should be noted that",
        "prior to",
        "utilized",
    ]


def test_title_and_abstract_rules():
    problems = style.title_problems("A study of GB-ES1 for dropout prediction", {"GB-ES1"})
    assert any("subject" in p for p in problems) and any("GB-ES1" in p for p in problems)
    assert style.abstract_problems("We found a gain [@kapoor2023] ({{fig:fig1}}).") == [
        "no citations in an abstract",
        "an abstract names no figure or table",
        "an abstract gives the main results with their numbers",
    ]


def test_sentence_style_problems():
    assert style.sentence_style_problems("20 runs were made.") == [
        "a sentence never opens with a numeral"
    ]
    assert style.sentence_style_problems("It is clearly shown in {{tab:main}} that X rose.")
    assert style.sentence_style_problems("Smith failed to test it [@smith2020].")


def test_abbreviations_must_be_defined_before_use():
    body = [
        "GB-E was the baseline.",
        "Gradient boosting on enrolment data (GB-E) was tuned.",
        "Logistic regression on enrolment data (LR-E) came first, then LR-E again.",
    ]
    known = {
        "GB-E": "Gradient boosting on enrolment data",
        "LR-E": "Logistic regression on enrolment data",
    }
    assert style.undefined_abbreviations(body, known) == ["GB-E"]


def test_readability_measures_long_sentences_openings_and_term_variants():
    sentences = ["It is known that the participants and the subjects differ."] + [
        " ".join(["word"] * 40) + "."
    ]
    r = style.readability(sentences)
    assert r.sentences == 2 and len(r.long) == 1 and len(r.it_there) == 1
    assert r.term_variants["people studied"] == ["participants", "subjects"]


def test_a_sentence_that_says_again_what_an_earlier_one_said_is_a_repeat():
    first = "Prior studies predicted dropout from administrative data in universities [@a; @b]."
    again = "Earlier studies predicted dropout from administrative data in universities [@a; @b]."
    other = "We compared three models on five stratified splits of the same students."
    assert style.repeats([("i-1.s1", first), ("i-2.s1", other), ("i-2.s2", again)]) == [
        "i-2.s2: repeats i-1.s1; say it once"
    ]
    assert style.repeats([("i-1.s1", first), ("i-2.s1", other)]) == []
    # Two sentences code writes in its one form are not repeats; a writer's copy of one is.
    pair = [("r-5.s2", first), ("r-5.s3", again)]
    assert style.repeats(pair, frozenset({"r-5.s2", "r-5.s3"})) == []
    assert style.repeats(pair, frozenset({"r-5.s2"})) == ["r-5.s3: repeats r-5.s2; say it once"]


def test_two_sentences_that_report_different_values_in_one_form_are_no_repeat():
    first = "The difference in the first group was {{A2-a}} points (95% interval {{A2-a.ci}})."
    other = "The difference in the second group was {{A2-b}} points (95% interval {{A2-b.ci}})."
    assert style.repeats([("r-3.s2", first), ("r-3.s3", other)], frozenset({"r-3.s3"})) == []
    # The same value said twice is one result said twice, whoever wrote the second.
    again = "In the first group the difference was {{A2-a}} points (95% interval {{A2-a.ci}})."
    assert style.repeats([("r-3.s2", first), ("r-3.s4", again)]) == [
        "r-3.s4: repeats r-3.s2; say it once"
    ]


def test_a_title_is_a_label_never_a_sentence_that_states_the_result():
    from logos_writing.style import title_problems

    said = title_problems("First-Semester Results Improve Dropout Prediction at One School", set())
    assert said and "states the result" in said[0]
    assert not title_problems("First-Semester Results and Dropout Prediction at One School", set())
    asked = "Do First-Semester Results Improve Dropout Prediction at One Polytechnic?"
    assert not title_problems(asked, set())


def test_an_exhibit_mark_prints_its_word_and_only_code_prints_what_the_authors_complete():
    from logos_writing.style import sentence_style_problems

    typed = sentence_style_problems("Table {{tab:main}} lists them.")
    assert any("prints “Table n”" in p for p in typed)
    assert sentence_style_problems("The gains are listed ({{tab:main}}).") == []
    note = "[Authors: compare the finding with relevant literature.]"
    assert any("only code prints" in p for p in sentence_style_problems(note))
    real = "[[To be completed by the authors: comparison with prior studies]]"
    assert sentence_style_problems(real) == []


def test_an_abbreviation_s_full_stop_does_not_end_the_sentence():
    text = "Martins et al. (2023) reported the same pattern. Fig. 2 shows it. Next."
    assert style.split_sentences(text) == [
        "Martins et al. (2023) reported the same pattern.",
        "Fig. 2 shows it.",
        "Next.",
    ]


def test_a_title_case_heading_keeps_its_capitals():
    from logos_writing import craft

    title = "Predicting Student Dropout at the First-Semester Decision Point"
    assert style.title_cased(title)
    assert craft.polish(title, terms=["student"]) == title
    assert craft.polish("We ranked each Student.", terms=["student"]) == "We ranked each student."
    # A preposition one style keeps in lower case leaves the heading title case.
    title = "Recall at 20% Flagged for Student Dropout Prediction from Enrollment Data"
    assert craft.polish(title, terms=["student"]) == title


@pytest.mark.parametrize(
    ("sentence", "slight"),
    [
        ("Smith et al. [@smith] ignored the time split.", True),
        ("The authors failed to report recall at 20% flagged [@lee].", True),
        ("[@lee] overlooked students who left in the first semester.", True),
        ("Naive researchers [@lee] tuned on the test part.", True),
        ("The analysis overlooks students who left early [@lee].", False),
        ("The argument for a single cutoff is simplistic [@lee].", False),
        ("A naive baseline [@lee] flagged students at random.", False),
        ("Naive Bayes [@lee] ranked the students by their admission grade.", False),
        ("Prior work [@lee] did not examine recall at a fixed capacity.", False),
        ("The study failed to split by entry year [@lee].", False),
    ],
)
def test_a_criticism_is_aimed_at_the_work_never_at_the_people(sentence, slight):
    said = style.sentence_style_problems(sentence)
    assert any("aims at other authors" in p for p in said) is slight, said


def test_a_sentence_that_carries_no_claim_words_no_claim_of_the_results():
    use = "For the tutoring team, the results suggest evaluating a ranking that people review."
    assert "words a claim of the results" in style.unclaimed_problems(use)[0]
    assert style.unclaimed_problems("A ranking supports decisions made by people.") == []
    assert style.unclaimed_problems("The evidence did not show a larger gain.") == []


def test_initials_with_full_stops_are_not_an_abbreviation_to_define():
    from logos_writing import style

    text = "Hourly data from Washington, D.C., and the U.S. census; MAE and GB-CW."
    assert style.ABBREV.findall(text) == ["MAE", "GB-CW"]


def test_a_name_inside_a_sentence_keeps_the_capitals_of_a_proper_name():
    from logos_writing.style import running

    assert running("Gradient boosting on enrolment data") == "gradient boosting on enrolment data"
    assert running("Capital Bikeshare") == "Capital Bikeshare"
    # A person's name further on explains its capital: the phrase is not a proper name.
    assert running("Mean Poisson deviance") == "mean Poisson deviance"
    assert (
        running("Poisson regression on calendar inputs") == "Poisson regression on calendar inputs"
    )
    assert running("MAE") == "MAE"


@pytest.mark.parametrize(
    ("one", "many"),
    [("score", "scores"), ("study", "studies"), ("class", "classes"), ("analysis", "analysis")],
)
def test_a_word_and_its_plural_share_a_stem(one, many):
    """COIL run 52a0fa62: an abstract that opened on "Brier scores" was told four times that it
    carried no key term."""
    assert style.stem(one) == style.stem(many)

import pytest

from logos_writing import craft


@pytest.mark.parametrize(
    ("sentence", "word"),
    [
        ("The gain was clearly above the minimum.", "clearly"),
        ("This novel approach adds first-semester results.", "novel"),
        ("The difference showed a trend towards a gain.", "trend"),
        ("GB-E and LR-E were similar in recall.", "similar"),
        ("The gain was statistically reliable.", "statistically"),
        ("Grades correlated with dropout.", "correlated"),
        ("It is well established that grades predict dropout.", "well established"),
        ("The model doesn't flag students late.", "doesn't"),
        ("Note that the splits share students.", "Note that"),
        ("Grades predict dropout (see [@a]).", "see"),
    ],
)
def test_a_word_that_claims_more_than_the_evidence_is_refused(sentence, word):
    told = craft.hard_problems(sentence)
    assert told and word.lower() in told[0].lower()


def test_robust_and_state_of_the_art_are_the_records_words_only_where_it_uses_them():
    # Writing Craft 6.8: "robust" only of a robustness analysis of the record, "state-of-the-art"
    # only inside the name of a baseline the record compares.
    robust = "The A1 comparison was robust to clustering by course {{A1-course.ci}}."
    assert "robust" in craft.hard_problems(robust)[0]
    assert craft.hard_problems(robust, robustness=True) == []
    # The exception is for "robust" alone: other hype in the sentence is still told.
    assert (
        "remarkably"
        in craft.hard_problems(
            "The A1 gain was remarkably robust {{A1-course.ci}}.", robustness=True
        )[0].lower()
    )
    named = "The gain over the state-of-the-art ensemble was {{A1}} {{A1.ci}}."
    assert "state-of-the-art" in craft.hard_problems(named, claim=True)[0]
    assert craft.hard_problems(named, claim=True, names=["state-of-the-art ensemble"]) == []
    assert craft.hard_problems(named, claim=True, names=["gradient boosting"])


def test_a_sentence_that_keeps_to_the_evidence_passes():
    assert craft.hard_problems("GB-ES1 exceeded GB-E by {{A1}} {{A1.ci}}.", claim=True) == []
    assert craft.hard_problems("There was no clear difference {{A3.ci}}.", claim=True) == []


def test_better_and_promising_need_a_supported_result():
    assert craft.hard_problems("GB-ES1 outperformed GB-E by {{A1}}.")
    assert craft.hard_problems("GB-ES1 outperformed GB-E by {{A1}}.", supported=True) == []
    assert craft.hard_problems("It is unclear whether GB-E outperformed LR-E {{A3.ci}}.") == []
    assert craft.hard_problems("The gain is promising {{A1}}.", supported=True, exploratory=True)


def test_higher_than_needs_its_estimate_and_a_question_only_in_the_introduction():
    assert craft.hard_problems("Recall was higher than with enrolment data alone.")
    assert craft.hard_problems("Recall was higher than with enrolment data by {{A1}}.") == []
    asked = "Do first-semester results add to enrolment data?"
    assert craft.hard_problems(asked)
    assert craft.hard_problems(asked, question=True) == []


def test_safe_substitutions_and_one_spelling_leave_marks_alone():
    out, changed = craft.substitute("The data is split, i.e. five times.")
    assert out == "The data are split, that is, five times." and len(changed) == 2
    printed = craft.polish(
        "We analysed enrolment data with {{enrolment.n}} [@enrolment2020].",
        "en-US",
        ["recall at 20% flagged"],
    )
    assert printed == "We analyzed enrollment data with {{enrolment.n}} [@enrolment2020]."
    assert (
        craft.polish("The highest Recall at 20% flagged.", "en-US", ["recall at 20% flagged"])
        == "The highest recall at 20% flagged."
    )
    assert craft.polish("Recall at 20% flagged rose.", "en-US", ["recall at 20% flagged"]) == (
        "Recall at 20% flagged rose."
    )


def test_the_sentence_pass_reads_the_first_and_last_words():
    windows = craft.diagnose(
        "The evaluation of the models was conducted on five splits of students."
    )
    assert windows == {
        "opens": "The evaluation of the models was conducted",
        "ends": "conducted on five splits of students.",
    }
    told = [
        i.why
        for i in craft.sentence_issues(
            "m-1.s2",
            "The team conducted an evaluation of the five models on the splits.",
            "methods",
        )
    ]
    assert any("make the action a verb" in w for w in told)
    told = [i.why for i in craft.sentence_issues("r-1.s1", "It is clear that the gain held.", "r")]
    assert any("It is" in w for w in told)


def test_a_reference_back_to_something_never_named_is_found():
    paragraph = [
        ("l-4.s1", "The boosting runs were repeated as planned."),
        ("l-4.s2", "Code review identified this deviation after the first full run."),
    ]
    told = [i.why for i in craft.paragraph_issues("l-4", paragraph, "limitations", [])]
    assert any("“this deviation” refers back" in w for w in told)
    named = [
        ("l-4.s1", "Gradient boosting used native categories, a deviation from the plan."),
        ("l-4.s2", "Code review identified this deviation after the first full run."),
    ]
    told = [i.why for i in craft.paragraph_issues("l-4", named, "limitations", [])]
    assert not any("refers back" in w for w in told)


def test_a_sentence_that_says_again_what_another_said_is_found_across_the_paper():
    first = "Educational institutions record enrolment information and academic results each term."
    again = "The dataset combines enrolment information with academic results for each term."
    other = "We compared three models on five stratified splits of the same students."
    told = craft.near_repeats(
        [("i-1.s1", first, False), ("i-1.s2", other, False), ("d-1.s1", again, False)]
    )
    assert [i.sentence_id for i in told] == ["d-1.s1"]
    assert craft.near_repeats([("m-1.s1", first, True), ("r-1.s1", first, True)]) == []


def test_two_sentences_that_print_different_results_do_not_repeat_each_other():
    """The Results of a paper on three studies give one kind of result for each: the words are
    alike and the values are not."""
    one = (
        "r-6.s3",
        "Over these folds the exploratory difference in ROC AUC was {{A5a}} (weighted − "
        "unweighted; 95% interval {{A5a.ci}}) for logistic regression.",
        False,
    )
    other = (
        "r-7.s3",
        "The exploratory weighted − unweighted difference in ROC AUC over the folds was {{A7b}} "
        "(95% interval {{A7b.ci|.3f}}) for logistic regression.",
        False,
    )
    assert craft.near_repeats([one, other]) == []
    # The same result told twice is a repeat, whatever of it each sentence prints.
    twice = ("r-7.s3", other[1].replace("A7b.ci|.3f", "A7b.ci").replace("A7b", "A5a"), False)
    assert [i.sentence_id for i in craft.near_repeats([one, twice])] == ["r-7.s3"]
    # So is a sentence that prints no result, or only points to a table, beside one that does.
    bare = (
        "r-7.s3",
        "The exploratory weighted − unweighted difference in ROC AUC over these folds was small "
        "for logistic regression ({{tab:main}}).",
        False,
    )
    assert [i.sentence_id for i in craft.near_repeats([one, bare])] == ["r-7.s3"]


def test_a_discussion_paragraph_says_how_it_follows_the_one_before():
    paragraphs = [
        ("d-1", [("d-1.s1", "First-semester results added to enrolment data.")]),
        ("d-2", [("d-2.s1", "The splits share students across courses.")]),
        ("d-3", [("d-3.s1", "In contrast, the subgroup contrast was inconclusive.")]),
    ]
    assert [i.sentence_id for i in craft.discussion_openers(paragraphs)] == ["d-2.s1"]


def _whys(text, section="results"):
    return " | ".join(i.why for i in craft.sentence_issues("results-1.s1", text, section))


def test_the_words_schimel_cuts_are_marked_for_the_sentence_pass():
    assert "names no action" in _whys("Dropout occurred less often among advised students.")
    assert "makes an adjective a noun" in _whys("There was a large difference between the models.")
    assert "makes an adjective a noun" not in _whys(
        "There was no clear difference between the models."
    )
    assert "say the result itself" in _whys("We found that aniline did not react with benzene.")
    assert "three “of” phrases" in _whys("The rate of the decay of the signal of the probe rose.")
    assert "four nouns in a row" in _whys("The first semester grade data quality was low.")
    assert "consider “show”" in _whys("The analyses demonstrate a gain in recall.")
    assert "intensifies" in _whys("The ranking was highly accurate for most courses.")
    assert "intensifies" not in _whys("The ranking used grades rather than enrolment data.")


def test_a_long_sentence_whose_main_clause_comes_first_is_left_whole():
    tail = ", which " + " ".join(["held"] + ["across the courses and the splits"] * 5) + "."
    lead = "The gain held for every course in the record" + tail
    assert craft.words(lead) > craft.LONG
    assert "split it" not in _whys(lead)
    buried = "Across the courses, the splits, the seeds and the folds" + tail
    assert "split it" in _whys(buried)


def test_the_conclusion_never_ends_on_a_call_for_more_work():
    weak = "More research is needed to confirm the gain."
    assert any("ends on what was learned" in p for p in craft.hard_problems(weak, conclusion=True))
    assert not any("ends on what was learned" in p for p in craft.hard_problems(weak))


def test_a_significant_result_is_said_with_its_size():
    bare = "The gain was statistically significant."
    assert any("size of the result" in p for p in craft.hard_problems(bare, significant=True))
    sized = "The gain was {{A1}} {{A1.ci}}, statistically significant."
    assert not any("size of the result" in p for p in craft.hard_problems(sized, significant=True))


def test_a_short_repeat_and_one_thing_said_of_each_id_are_found():
    sentences = [
        ("l-1.s1", "The rerun for A1 left its verdict unchanged.", False),
        ("l-1.s2", "The rerun for A2 left its verdict unchanged.", False),
        ("l-1.s3", "The rerun for A3 also left its verdict unchanged.", False),
        (
            "r-4.s1",
            "The analyses suggested no clear difference for H2, and H4 was not shown.",
            False,
        ),
        ("r-4.s2", "H4 was not shown.", False),
    ]
    found = {i.sentence_id: i.why for i in craft.near_repeats(sentences)}
    assert found["l-1.s1"].endswith("say it here once, of A1, A2, A3")
    assert found["l-1.s3"].startswith("drop it: l-1.s1")
    assert "r-4.s1, just before it" in found["r-4.s2"]


def test_a_writers_sentence_that_says_what_code_prints_after_it_is_the_one_said_twice():
    answer = (
        "The estimate went in the predicted direction; its interval includes zero, so a "
        "difference as large as the upper end of that interval cannot be ruled out."
    )
    found = craft.near_repeats(
        [
            (
                "d-2.s1",
                "The second comparison likewise leaves open whether the first model is better: "
                "its estimate went in the predicted direction, but the interval includes zero, so "
                "a difference as large as its upper end cannot be ruled out.",
                False,
            ),
            ("d-2.s2", answer, True),
        ]
    )
    assert [(i.sentence_id, i.why) for i in found] == [("d-2.s1", f"{craft.CODE_SAYS_IT} d-2.s2")]
    # Code's sentences alone are never taken for each other.
    assert craft.near_repeats([("a.s1", answer, True), ("a.s2", answer, True)]) == []


def test_a_short_sentence_the_next_one_says_again_in_full_is_dropped():
    found = craft.near_repeats(
        [
            ("s1", "A1 was in the protocol locked before the first run.", False),
            (
                "s2",
                "The A1 comparison was specified in the protocol locked before the first run.",
                False,
            ),
        ]
    )
    assert [(i.sentence_id, i.why) for i in found] == [
        ("s1", "says nothing s2, just after it, does not say: drop it")
    ]


def test_paragraphs_develop_their_idea_hold_to_it_and_never_open_alike():
    long = [(f"p.s{n}", "Recall rose for the planned comparison of models here.") for n in range(9)]
    short = [("q.s1", "Recall rose for the planned comparison.")]
    told = craft.paragraph_shape_issues(
        "results",
        [("results-1", long), ("results-2", short), ("results-3", short), ("results-4", short)],
    )
    whys = [(i.sentence_id, i.why) for i in told]
    assert any(sid == "results-1" and "may wander" in why for sid, why in whys)
    assert any(sid == "results-4" and "three short paragraphs" in why for sid, why in whys)
    assert any(
        sid == "results-3" and "opens like the paragraph before it" in why for sid, why in whys
    )
    assert any(sid == "results-1" and "laid out" in why for sid, why in whys)


def test_a_short_body_paragraph_is_told_to_develop_its_point_unless_declared_one_sentence():
    two = [("r.s1", "Recall rose for the planned comparison."), ("r.s2", "The interval was wide.")]
    told = craft.paragraph_shape_issues("results", [("results-2", two)])
    assert any("too short to develop its point" in i.why for i in told)
    one = [("t.s1", "The next section turns from the results to what they mean for advisers.")]
    declared = craft.paragraph_shape_issues(
        "results", [("results-3", one)], single_sentence=frozenset({"results-3"})
    )
    assert not any("too short" in i.why for i in declared)


def test_an_introduction_keeps_its_road_map_short():
    mapped = [
        ("i.s1", "Section 2 describes the data."),
        ("i.s2", "Section 3 presents the methods."),
        ("i.s3", "Section 4 reports the results."),
    ]
    told = craft.paragraph_shape_issues("introduction", [("introduction-3", mapped)])
    assert any("road map of 3 sentences" in i.why for i in told)


def test_the_opening_is_the_papers_own_not_a_cliche_or_the_brief():
    brief = "Decide whether the tutoring team can rely on a first-semester early warning list."
    assert craft.opening_issues("s1", "In recent years, dropout has risen.", brief)
    echo = "The tutoring team must decide whether it can rely on a first-semester warning list."
    assert any("research brief" in i.why for i in craft.opening_issues("s1", echo, brief))
    own = "Each January, advisers at one polytechnic choose which first-year students to call."
    assert craft.opening_issues("s1", own, brief) == []


def test_the_article_goes_by_how_the_abbreviation_is_said_and_people_are_not_a_deficit():
    def whys(text: str) -> list[str]:
        return [i.why for i in craft.sentence_issues("s", text, "discussion")]

    assert any("article" in w for w in whys("We fit a AUROC-based model."))
    assert any("article" in w for w in whys("We fit an GB-E model."))
    assert not any("article" in w for w in whys("We fit a GB-E model and an LR-E model."))
    assert any("deficit" in w for w in whys("The list flags weak students early."))


def test_a_sentence_frame_left_unfilled_is_refused():
    assert any(
        "slot of a sentence frame" in p
        for p in craft.hard_problems("{Phenomenon} affects students.")
    )
    assert not any(
        "slot" in p for p in craft.hard_problems(r"The $\mathrm{AUROC}$ rose by {{A1}}.")
    )


def test_a_writer_gets_the_recipes_of_its_moves_only():
    from logos_writing.moves import recipes_for

    got = recipes_for("discussion", ["answer", "strengths", "answer"])
    assert [r["move"] for r in got] == ["answer", "strengths"]
    assert all(r["frames"] for r in got)
    assert recipes_for("methods", ["design"]) == []


def test_the_scientific_style_prints_counts_as_numerals_but_never_to_open_a_sentence():
    name = "GB-ES1 with the three undated columns added"
    text = f"Three models were fit. We compared four models on five splits, two-sided; {name}."
    printed = craft.polish(text, terms=[name], numbers="cse")
    assert printed == f"Three models were fit. We compared 4 models on 5 splits, two-sided; {name}."
    assert craft.polish(text, terms=[name]) == text
    # A count that stands for the things themselves has no noun to count, and stays a word.
    for kept in ("The rule reads the two as equivalent.", "Of the metrics, these two, and only"):
        assert craft.polish(kept, numbers="cse") == kept
    assert craft.polish("We read the two models as one.", numbers="cse") == (
        "We read the 2 models as one."
    )


def test_people_are_named_for_what_happened_to_them_not_by_a_class_of_the_data():
    labels = {"Dropout", "Graduate"}
    assert craft.class_label_issues("s", "The list flagged most Dropout students early.", labels)
    assert not craft.class_label_issues(
        "s", "The model's Dropout class was the positive one.", labels
    )
    assert not craft.class_label_issues(
        "s", "Dropout was predicted at the end of the semester.", labels
    )


def test_a_double_negative_around_a_result_is_rejected_but_a_plain_negation_is_not():
    from logos_writing.craft import hard_problems

    def blurred(text: str) -> bool:
        return any("blurs how strong" in p for p in hard_problems(text, claim=True))

    assert blurred("The gain was not insignificant.")
    assert blurred("It is not inconsistent with H1.")
    assert not blurred("Units are not independent, so the interval resamples by course.")


def test_one_hedge_a_clause_never_two():
    from logos_writing.craft import sentence_issues

    def stacked(text: str) -> bool:
        return any("hedges one clause twice" in i.why for i in sentence_issues("d.s1", text, "x"))

    assert stacked("The results suggest that the ranking could serve as an aid.")
    assert stacked("The gain may possibly hold elsewhere.")
    assert not stacked("The results suggest that the gain held in these splits.")
    assert not stacked("The gain may hold, but it could differ elsewhere.")
    # An aside set off by commas does not end the clause the claim verb governs.
    assert stacked(
        "The results suggest that, for this system and setup, the model may merit consideration."
    )
    assert stacked("The results indicate that, in these months, the model could help planning.")
    assert not stacked("The results suggest that the model helped, although it may not transfer.")


@pytest.mark.parametrize(
    ("text", "term", "uses"),
    [
        ("Recall at 20% flagged rose.", "recall at 20% flagged", True),
        ("Recall at 10% flagged rose.", "recall at 20% flagged", False),
        ("first-semester academic results", "first-semester results", True),
        ("its best results at the end of the first semester", "first-semester results", False),
        ("enrollment data at entry", "enrolment data", True),
        ("the normalised features", "normalized features", True),
        ("the gradient-boosting model", "gradient boosting", True),
    ],
)
def test_a_term_is_used_with_its_numbers_close_together_in_either_spelling(text, term, uses):
    assert craft.has_term(text, term) is uses


def test_two_names_differing_in_case_or_spelling_are_one_term():
    assert craft.same_term("Recall at 20% flagged", "recall at 20% flagged")
    assert craft.same_term("enrollment data", "Enrolment data")
    assert not craft.same_term("first-semester academic results", "first-semester results")


def _paragraphs(n_with: int, n_without: int):
    with_term = [("s1", "Recall at 20% flagged rose."), ("s2", "It held in every split.")]
    without = [("s1", "The splits were stratified."), ("s2", "Each held a fifth of students.")]
    return [(f"results-{i}", with_term) for i in range(n_with)] + [
        (f"results-{n_with + i}", without) for i in range(n_without)
    ]


def test_a_section_holds_to_its_key_terms_when_most_of_its_paragraphs_use_one():
    terms = ["recall at 20% flagged"]

    def wander(paragraphs, **kw):
        return [
            i
            for i in craft.section_issues("results", paragraphs, terms, **kw)
            if "wanders" in i.why
        ]

    assert wander(_paragraphs(4, 1)) == []  # four of five: most paragraphs
    assert len(wander(_paragraphs(3, 2))) == 2
    assert wander(_paragraphs(3, 2), limits=craft.Limits(key_term_share=0.6)) == []
    # The term is reminded where the paragraph lands its point, never pressed into its opening.
    assert {i.sentence_id for i in wander(_paragraphs(3, 2))} == {"s2"}


def test_the_limits_the_books_give_no_number_for_come_from_the_settings():
    from logos_writing.settings import WritingSettings

    limits = craft.Limits.of(WritingSettings(paragraph_sentences_max=9, key_term_share=0.5))
    assert limits.paragraph_sentences == (3, 9) and limits.key_term_share == 0.5
    assert craft.Limits.of(WritingSettings()) == craft.Limits()
    long = [
        ("results-1", [(f"s{n}", "Recall at 20% flagged rose in the split.") for n in range(8)])
    ]
    assert any("may wander" in i.why for i in craft.paragraph_shape_issues("results", long))
    assert not any(
        "may wander" in i.why for i in craft.paragraph_shape_issues("results", long, limits)
    )


def _why(text: str, section: str = "discussion") -> list[str]:
    return [i.why for i in craft.sentence_issues("s", text, section)]


def test_an_opener_that_hides_who_acts_behind_it_is_flagged():
    # v120 opened two paragraphs "It must be acknowledged that …": throat-clearing before the
    # point, which names no one who grants it.
    for text in (
        "It must be acknowledged that the check covers one city.",
        "It should be noted that the check covers one city.",
        "It is worth noting that the check covers one city.",
    ):
        assert any("say who does it" in w for w in _why(text)), text
    assert not any("say who does it" in w for w in _why("We cannot rule out that it fails."))


def test_a_claim_announced_by_its_scope_is_flagged():
    # v120's results-4: "For PR-C, the results indicate that GB-C had a lower MAE …" names the
    # control as the subject; v118 opened its claims "For recall at 20% flagged …, the results
    # suggest …".
    for text in (
        "For the baseline, the results indicate that the boosted model had a lower error.",
        "Within the evaluated months, these findings suggest that the gain held.",
    ):
        assert any("opens on the claim's scope" in w for w in _why(text, "results")), text
    flat = "The boosted model had a lower error than the baseline within the evaluated months."
    assert not any("scope" in w for w in _why(flat, "results"))


def test_while_for_a_contrast_is_flagged_for_the_sentence_pass():
    # v120's introduction-1.s3 set two studies side by side with ", while".
    told = _why("One study reported a gain, while another study reported none.", "introduction")
    assert any("“while” is for time" in w for w in told)


def test_the_words_code_chooses_for_a_sentence_obey_the_sentence_rules():
    import re

    from logos_writing.moves import RECIPES
    from logos_writing.story import ACK_OPENERS, EVIDENCE_OPENER

    # An opener code picks, or a frame a prompt offers, is never one the next check sends back:
    # "It is easy to think …" and "It must be acknowledged that …" both were.
    ruled = ("“It is”", "say who does it", "“This” alone", "is for time", "claim's scope")

    def filled(frame: str) -> str:
        return re.sub(r"\{[^}]*\}|⟨[^⟩]*⟩|\[@[^\]]*\]|…", "the model", frame)

    frames = [(r.section, f) for r in RECIPES for f in r.frames]
    frames += [
        ("discussion", w)
        for w in (*(w for ws in ACK_OPENERS.values() for w in ws), EVIDENCE_OPENER)
    ]
    for section, frame in frames:
        said = [w for w in _why(filled(frame) + " failed.", section) if any(r in w for r in ruled)]
        assert not said, (frame, said)


def test_a_first_sentence_points_back_to_nothing_and_a_scope_names_what_came_before():
    assert craft.back_reference("Records have also been used to study models.") == "also"
    assert craft.back_reference("Such records hold every hour.") is not None
    assert craft.back_reference("In this study, we compare two models.") is None
    # A thing named by a demonstrative in its first words, before it has named anything (v128's
    # abstract); later in the sentence it points to what the sentence said (v126's abstract).
    assert craft.back_reference("This study aimed to assess that value and compare models.") == (
        "that value"
    )
    assert (
        craft.back_reference(
            "We tested whether boosting with first-semester results improved recall over boosting "
            "with enrolment data by the margin, and whether that gain differed by grade."
        )
        is None
    )
    assert craft.back_reference("We found that results improved at the first semester.") is None
    before = "The boosted model had a lower error in every test month."
    assert craft.back_reference("In this exploratory analysis, the gain held.", before) == (
        "this exploratory"
    )
    assert craft.back_reference("In this month-by-month view, the gain held.", before) == (
        "this view"
    )
    named = "An exploratory analysis split the test months."
    assert craft.back_reference("In this exploratory analysis, the gain held.", named) is None


def test_a_denied_sameness_and_a_readers_view_claim_no_sameness():
    from logos_writing.craft import hard_problems

    def same(text: str) -> bool:
        return any("claims sameness" in p for p in hard_problems(text))

    assert same("The two models had comparable recall.")
    assert same("The groups showed no difference in recall.")
    # The clause denies it: the paper says the two are not alike.
    assert not same("The recall estimates cannot be treated as directly comparable.")
    assert not same("The two settings are not the same as this one.")
    # The reader's view the next sentence answers is not the paper's claim.
    assert not same(
        "A natural first reading is that no clear difference means no difference exists."
    )
    assert not same("It may seem that the two groups gain the same as each other.")
    # A concession grants a point: its words are the paper's.
    assert same("Admittedly, the two groups had comparable recall.")


def test_what_a_sentence_asks_or_sets_aside_it_does_not_claim():
    """COIL run 52a0fa62: "rather than treating similar ranking as evidence of similar
    probability accuracy", a warning against the claim, was refused as the claim."""
    for said in (
        "Assess accuracy separately, rather than treating similar ranking as evidence of it.",
        "We asked whether the corrected model has a similar score.",
        "The two cannot be treated as comparable.",
    ):
        assert craft.sameness_claimed(said) is None
    assert craft.sameness_claimed("The two models had a similar score.")
    said = "The margin admits both readings rather than that either outperformed the other."
    assert not [p for p in craft.hard_problems(said, supported=False) if "outperformed" in p]
    beaten = "Self-organizing maps outperformed k-means."
    assert [p for p in craft.hard_problems(beaten, supported=False) if "outperformed" in p]
    assert not [
        p for p in craft.hard_problems(beaten, supported=False, reported=True) if "outperf" in p
    ]


def test_a_count_before_a_number_stays_a_word():
    from logos_writing.craft import numerals

    assert numerals("over three 1:1 strategies and four models") == (
        "over three 1:1 strategies and 4 models"
    )

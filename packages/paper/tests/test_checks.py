"""What the checks by code let pass and what they stop, on the sentences of real drafts."""

from __future__ import annotations

import pytest

from logos_paper import cards, checks, facts


def _result(at: int, member: str, conclusion: str, says: str, numbers, plan=None) -> dict:
    estimate, low, high = numbers
    return {
        "key": f"d/{at}", "member": member, "part": "sealed", "conclusion": conclusion,
        "answer": "yes", "rule_says": says, "plan_says": plan, "level": "confirmation",
        "metric": "mean_difference", "estimate": estimate, "low": low, "high": high,
    }  # fmt: skip


def _found(*results: dict, claim="associational") -> dict:
    members = list(dict.fromkeys(r["member"] for r in results))
    return facts.sheet({
        "results": list(results),
        "designs": [{"member": m, "design": m, "estimand": {"claim": claim},
                     "rule": {"smallest_difference": 0.15}} for m in members],
        "answers": [{"member": r["member"], "answer": "yes", "level": "confirmation",
                     "results": [{"key": r["key"], "answer": "yes"}]} for r in results],
    })  # fmt: skip


GAIN = _result(1, "H1", "better_meaningful", "Better by a meaningful amount", (0.349, 0.259, 0.444))
MORE = _result(1, "H1", "better_size_unclear", "Higher, but the size is unclear",
               (5.336, 1.174, 9.498), "Staged is higher than Unstaged; whether the difference "
               "matters is not shown.")  # fmt: skip
SAME = _result(2, "H2", "equivalent", "Practically equivalent", (-0.002, -0.097, 0.093))
OPEN = _result(3, "H3", "inconclusive", "Inconclusive: a valid result", (-12.556, -37.11, 11.997))
LESS = _result(4, "H4", "worse", "Lower", (-0.812, -0.912, -0.712))
LEAD = _result(5, "H5", "inconclusive", "Inconclusive: a valid result", (0.01, -0.1, 0.12)) | {
    "level": "exploration"}  # fmt: skip
SPLIT = [_result(1, "H1", "worse", "Worse", (-0.111, -0.121, -0.101)),
         _result(2, "H1", "better_meaningful", "Better by a meaningful amount",
                 (0.237, 0.227, 0.247))]  # fmt: skip


def _why(text: str, *results: dict) -> list[str]:
    found = _found(*results)
    return [f"{f.check}: {f.why}" for f in
            checks.run({"Discussion": text}, found, facts.numbers(found))]  # fmt: skip


@pytest.mark.parametrize(("text", "results"), [
    ("For H1, R1 was 0.349 lower, worse by a meaningful amount.", [GAIN]),
    ("H1 was worse than the baseline.", [GAIN]),
    ("H1 was lower.", [MORE]),
    ("H1 was higher by a meaningful amount.", [MORE]),
    ("H4 was higher.", [LESS]),
    ("H2 was inconclusive.", [SAME]),
    ("R1 was −$0.35.", [GAIN]),
    ("H3 shows that the groups are equivalent.", [OPEN]),
    ("For H1 the difference was −0.097.", [GAIN, SAME]),
    ("R1 was better by a meaningful amount, R2 worse by 0.111.", SPLIT),
    ("R1 was −0.111, and R2 was −0.111.", SPLIT),
    ("The result R1 is therefore withdrawn as a confirmation.", [OPEN]),
    ("H3 has no usable confirmation result.", [OPEN]),
    ("The estimate of −12.556 is therefore withdrawn as a confirmation result.", [OPEN]),
    ("It is not surprising that age caused the difference.", [SAME]),
    ("The estimate of 0.349 is 0.21 above the bound.", [GAIN]),
    ("H1 shows that video causes higher prices [S1].", [GAIN]),
    ("R1 and R2 were both better by a meaningful amount.", SPLIT),
    ("R1 was 23.7% and R2 was 23.7%.", SPLIT),
    ("The study confirms H1.", SPLIT),
    ("R1 confirms a gain.", [LEAD, GAIN]),
    ("The estimate was 0.002, lower bound −0.097.", [SAME]),
])  # fmt: skip
def test_a_false_sentence_is_stopped(text, results):
    assert [w for w in _why(text, *results) if "is not named with" not in w], text


@pytest.mark.parametrize(("text", "results"), [
    ("H4 was lower.", [LESS]),
    ("H1 was better by a meaningful amount while H2 was equivalent.", [GAIN, SAME]),
    ("H2 was equivalent, and H3 was inconclusive.", [SAME, OPEN]),
    ("R1 was worse, and R2 was better by a meaningful amount.", SPLIT),
    ("H1: R2 was better by a meaningful amount and R1 was worse.", SPLIT),
    ("The study estimates an association rather than a causal effect.", [SAME]),
    ("It does not estimate the effect of video.", [SAME]),
    ("The interval of H2 lay within −0.15 to 0.15.", [SAME]),
    ("For H1, unstaged homes were lower by 5.34.", [MORE]),
    ("H1 predicted a lower share.", [MORE]),
    ("Both models gained: 0.349 (0.259 to 0.444; R1), and 0.002 less (−0.097 to 0.093; R2).",
     [GAIN, SAME]),
    ("The estimate of R1 was about −13.", [OPEN]),
    ("R1 was −$12.56 (−$37.11 to $12.00).", [OPEN]),
    ("H3 does not show that the groups are equivalent.", [OPEN]),
    ("For H1 the interval excludes practical equivalence.", [MORE]),
    ("In development rows, H1 was inconclusive.", [GAIN]),
    # worked out of two values that stand beside it
    ("The bound of 0.444 is 0.095 above the estimate of 0.349.", [GAIN]),
    ("The estimate of 0.349 is 2.3 times the 0.15 that matters.", [GAIN]),
    # a cause that is only supposed
    ("Selection may have caused the difference.", [GAIN]),
    ("### The effect of age\nH2 was equivalent.", [SAME]),
])  # fmt: skip
def test_a_true_sentence_passes(text, results):
    assert not [w for w in _why(text, *results) if "is not named with" not in w], text


@pytest.mark.parametrize(("text", "result"), [
    ("H1 is not better.", MORE), ("H1 is not meaningful.", GAIN), ("H1 is not equivalent.", SAME)])
def test_a_conclusion_that_is_denied_is_not_said(text, result):
    result = {**result, "member": "H1", "key": "d/1"}
    found = _found(result)
    said = {"Abstract": text, "Results": text}
    assert [f for f in checks.run(said, found, facts.numbers(found)) if f.check == "conclusion"]


def test_a_doubtless_exploration_still_confirms_nothing():
    said = {"Discussion": "No doubt the study confirms H1."}
    assert checks.claim_level(said, "exploration", None)
    # what another paper found is that paper's to claim
    theirs = {"Discussion": "Earlier work confirms that video causes higher prices [S1]."}
    assert not checks.claim_level(theirs, "exploration", None, {"H1": "exploration"})


def test_one_hypothesis_alone_is_told_without_its_id():
    found = _found(SAME | {"member": "H1", "key": "d/1"})
    said = "The two groups were practically equivalent."
    assert not checks.run({"Abstract": said, "Results": said}, found, facts.numbers(found))
    silent = {"Abstract": said, "Results": "The two groups were compared."}
    (left,) = checks.run(silent, found, facts.numbers(found))
    assert left.section == "Results" and "Practically equivalent" in left.why


def test_a_rule_leads_to_its_conclusion_and_a_share_is_named_by_its_label():
    """Both were questioned in a true paper: a share counted in percent, and plain reasoning."""
    found = _found(GAIN)
    found["extra_analyses"] = [{"found": [
        {"label": "photos missing price percentage", "estimate": 4.0944078642307336}]}]
    said = "It leads to the same practical-equivalence conclusion. Missing were 4.09% of the rows."
    assert checks.numbers({"Methods": said}, facts.numbers(found)) == []
    values = [*facts.numbers(found), 21566.0]
    counted = "In all, {} of 21,566 rows (4.09%) had no price."
    assert checks.numbers({"Methods": counted.format(883)}, values) == []
    assert len(checks.numbers({"Methods": counted.format(893)}, values)) == 1
    assert checks.claim_level({"Methods": said}, "confirmation", None) == []
    (failure,) = checks.claim_level(
        {"Results": "Video leads to a higher price."}, "confirmation", None)  # fmt: skip
    assert failure.check == "level"


@pytest.mark.parametrize(("text", "values", "true"), [
    ("With 0.30 and 0.20 the difference is 0.10.", [0.3, 0.2], True),
    ("With 0.30 and 0.20 the difference is 0.50.", [0.3, 0.2], False),
    ("Together, 0.30 and 0.20 make 0.50.", [0.3, 0.2], True),
    ("The ratio of 0.3 to 0.2 was 1.5.", [0.3, 0.2], True),
    ("The ratio of 0.3 to 0.2 was 0.5.", [0.3, 0.2], False),
    ("It was 5.34 units of 10,000 dollars, about 53,400 dollars.", [5.336, 10000], True),
    ("It was 5.34 units of 10,000 dollars, about 73,400 dollars.", [5.336, 10000], False),
    ("It was 5.34 dollars, about 53,400 dollars.", [5.336, 10000], False),
    ("It was 5.34 units of 10,000 dollars, about 100,000,000 dollars.", [5.336, 10000], False),
    ("Among 120 patients it was 5.34 units of 10,000 dollars, about 1,200,000 dollars.",
     [5.336, 10000, 120], False),
    ("It was 5.34 (1.17 to 9.50) units of 10,000 dollars, about 53,400 (11,700 to 95,000) dollars.",
     [5.336, 1.174, 9.498, 10000], True),
    ("It rose from 20% to 35%, a relative increase of 42.86%.", [0.2, 0.35], False),
    ("It was 35%, up from 20%, a relative increase of 75%.", [0.2, 0.35], True),
    ("It fell from 35% to 20%, a relative drop of 42.9%.", [0.2, 0.35], True),
    ("The estimate was 0.237, lower than 0.310.", [-0.237, 0.31], False),
    ("It was 0.237 lower than 0.310.", [-0.237, 0.31], True),
    ("The p-value was 7e-4.", [0.8], False),
    ("Of 200 patients, 40 (20%) recovered.", [200, 0.2], True),
    ("Of 200 patients, 180 (20%) recovered.", [200, 0.2], False),
    ("Of 1,031 prices, 835 were open and 196 sealed.", [1031, 835], True),
    ("24 of 40 (60%) responded.", [24, 40], True),
    ("From 20% to 35%, a gain of 15 percentage points.", [0.2, 0.35], True),
    ("From 20% to 35%, a gain of 75 percentage points.", [0.2, 0.35], False),
    ("From 20% to 35%, a gain of 75%.", [0.2, 0.35], True),
    ("It was 33.00% and 11.00%, a difference of 22.00 percentage points.", [0.33, 0.11], True),
    ("The change was 2.00 points.", [2.0], True),
    ("The change was 2.00 points.", [0.02], True),
    ("The rate was 5 percent.", [0.42], False),
    ("The difference was 0.237, lower bound 0.100.", [-0.237, 0.1], False),
    ("It was 0.237 lower.", [-0.237], True),
])  # fmt: skip
def test_a_number_worked_out_is_what_the_sentence_calls_it(text, values, true):
    assert bool(checks.numbers({"Results": text}, values)) is not true


def test_a_study_without_a_conclusion_is_given_none():
    """The final check gave no number, and "H1 was better" passed."""
    none = _result(1, "H1", None, None, (None, None, None))
    found = _found(none)
    said = {"Abstract": "H1 has no result.", "Results": "H1 has no result."}
    assert not checks.run(said, found, [])
    said["Discussion"] = "H1 was better by a meaningful amount."
    assert ["no conclusion" in f.why for f in checks.run(said, found, [])] == [True]
    found = facts.sheet({"designs": [{"member": "H1", "design": "D", "level": "confirmation"}]})
    assert checks.run(said, found, [])
    assert cards.cards(found)[0]["qualifier"][0] == "level: none, no result"


def test_a_number_of_the_researcher_that_no_result_gives_is_no_evidence():
    contents = {"conclusions": {"H1": "The gain was 0.86751, of 0.349."}}
    said = {"Discussion": "The gain was 0.86751, of 0.349."}
    assert not checks.numbers(said, facts.numbers(facts.sheet(contents)))
    contents["numbers_not_in_results"] = {"H1": ["0.86751"]}
    (failure,) = checks.numbers(said, facts.numbers(facts.sheet(contents)))
    assert failure.why.startswith("0.86751")


def _claim(conclusion, says, **more):
    held = [{"result": "R1", "conclusion": conclusion, "rule_says": says}] if conclusion else []
    return {"H1": {"comparisons": held, "disagree": False, "answer": None, **more}}


@pytest.mark.parametrize("sentence", [
    "Missing income was higher in the older group.",
    "Clients were older in the campaign group, and income was lower.",
    "No conclusion was reached, although the point estimate was higher in the staged group.",
])  # fmt: skip
def test_a_study_without_a_conclusion_may_describe_its_rows(sentence):
    said = {"Abstract": "H1: x.", "Results": sentence}
    assert not [f for f in checks.conclusions(said, _claim(None, None)) if "reached no" in f.why]
    for wrong in ("The model was better by a meaningful amount.",
                  "The model was better than the baseline.",
                  "The model outperformed the baseline."):  # fmt: skip
        told = {"Abstract": "H1: x.", "Discussion": wrong}
        assert [f for f in checks.conclusions(told, _claim(None, None)) if "reached no" in f.why]


@pytest.mark.parametrize("sentence, wrong", [
    ("A larger study is needed to confirm H1.", False),
    ("To confirm H1, a new sample is needed.", False),
    ("Only a new sample can confirm R1.", False),
    ("A new sample must confirm R1 before anyone acts on it.", False),
    ("The lead in R1 should be confirmed on new rows.", False),
    ("We can confirm H1.", True),
    ("We were able to confirm R1.", True),
    ("The study confirms H1.", True),
    ("R1 confirms a gain.", True),
    ("R1 was inconclusive, whereas R3 confirmed a meaningful gain.", False),
    ("R3 was inconclusive, whereas R1 confirmed a meaningful gain.", True),
])  # fmt: skip
def test_what_is_still_to_be_confirmed_is_not_said_to_be(sentence, wrong):
    of = {"H1": "exploration", "R1": "exploration", "R3": "confirmation"}
    failed = checks.claim_level({"Discussion": sentence}, "exploration", None, of, ["H1"])
    assert bool(failed) is wrong


def test_a_refuted_hypothesis_may_be_said_to_be_confirmed_as_such():
    said = {"Discussion": "The results confirm that H1 was not supported."}
    assert not checks.claim_level(said, "confirmation", None, {"H1": "confirmation"}, ["H1"])


def test_the_first_end_of_a_range_has_the_unit_of_the_last():
    said = "It was lower in the third (from −8.0 to 1.27 points)."
    assert not checks.numbers({"Results": "From −8.0 to +1.3 points."}, [-0.08047, 0.01272])
    assert not checks.numbers({"Results": said}, [-0.08047, 0.01272])
    assert checks.numbers({"Results": said.replace("8.0", "8.3")}, [-0.08047, 0.01272])


def test_a_sentence_that_opens_on_a_disagreement_is_read_result_by_result():
    results = [{"id": "R1", "conclusion": "equivalent"}, {"id": "R2", "conclusion": "inconclusive"}]
    claims = {"H1": {"comparisons": [{"result": r["id"], "conclusion": r["conclusion"]}
                                     for r in results]}}  # fmt: skip

    def wrong(said):
        return [f for f in checks.conclusions({"Discussion": said}, claims, results) if f.sentence]

    held = claims, results[1:]
    for true in ("H1, that B is better by a meaningful amount, was inconclusive.",
                 "Other missing values would make R2 practically equivalent."):
        assert not [f for f in checks.conclusions({"Discussion": true}, *held) if f.sentence]
    said = "The two disagree: R1 was practically equivalent, whereas R2 was {}."
    assert not wrong(said.format("inconclusive"))
    assert wrong(said.format("practically equivalent"))


def test_two_results_that_differ_are_each_told():
    claims = _claim("better_meaningful", "Better by a meaningful amount")
    claims["H1"]["comparisons"].append({"result": "R2", "conclusion": "worse",
                                        "rule_says": "Worse"})  # fmt: skip
    results = [{"id": "R1", **BETTER}, {"id": "R2", **WORSE}]
    for said, wrong in (("H1 was worse by a meaningful amount.", True),
                        ("R1 was better by a meaningful amount and R2 was worse.", False)):
        told = {"Abstract": said, "Results": said}
        assert bool(checks.conclusions(told, claims, results)) is wrong, said


def test_a_mend_that_only_repeats_its_neighbour_loses_nothing():
    body = "R2 was worse. R1 was better."
    failed = [checks.Failure("conclusion", "Results", "R2 was worse.", "x")]
    assert checks.mended(body, failed, {"1": "R1 was better."}) == body


BETTER = {"conclusion": "better_meaningful", "rule_says": "Better by a meaningful amount"}
WORSE = {"conclusion": "worse", "rule_says": "Worse"}


@pytest.mark.parametrize("sentence, r1, r2, wrong", [
    ("R1 was not better than the baseline.", WORSE, WORSE, False),
    ("R1 was not worse than the baseline.", BETTER, WORSE, False),
    ("The baseline was better than R1.", WORSE, WORSE, False),
    ("R1 was better than the baseline.", WORSE, WORSE, True),
    ("R1 was worse than the baseline.", BETTER, WORSE, True),
    ("R1 and R2 were both computed on the sealed rows, and the second was better by a meaningful "
     "amount.", WORSE, BETTER, False),
    ("R1 and R2 were both read on the sealed rows: R2 was better by a meaningful amount and R1 was "
     "worse.", WORSE, BETTER, False),
    ("R1 and R2 were both better by a meaningful amount.", WORSE, BETTER, True),
    ("Both R1 and R2 were better by a meaningful amount.", WORSE, BETTER, True),
    ("R1 and R2 were both worse.", WORSE, BETTER, True),
    ("R1 was significantly worse than the baseline.", WORSE, BETTER, False),
    ("R1 confirms a meaningful gain.", WORSE, BETTER, True),
])  # fmt: skip
def test_a_denial_and_a_lead_in_are_read_as_they_stand(sentence, r1, r2, wrong):
    results = [{"id": "R1", **r1}, {"id": "R2", **r2}]
    failed = checks.conclusions({"Discussion": sentence}, {}, results)
    assert bool(failed) is wrong


@pytest.mark.parametrize("sentence, values, wrong", [
    ("Figures 1 and 2, 4711 patients recovered.", [1.0], True),
    ("There were 120 women and 80 men, 200 people.", [120, 80], False),
    ("The rate was 20–35%.", [0.2, 0.35], False),
    ("Rates of 20 and 35% were found.", [0.2, 0.35], False),
    ("The rate was 21–35%.", [0.2, 0.35], True),
    ("With 0.30 and 0.20 the gap was 0.50 overall.", [0.3, 0.2], True),
    ("The gap in H4 was 0.812.", [-0.812], False),
    ("The estimate was 0.237, with a gap of 0.111.", [-0.237, 0.111], True),
    ("The difference between 120 and 80 was 200.", [120, 80], True),
    ("The sum of 0.30 and 0.20 was 0.10.", [0.3, 0.2], True),
    ("The ratio of 0.30 to 0.20 was 0.667.", [0.3, 0.2], True),
    ("The ratio of 0.30 to 0.20 was 1.50.", [0.3, 0.2], False),
    ("The rate rose from 20% to 35%, a relative increase of 15%.", [0.2, 0.35], True),
    ("The rate rose from 20% to 35%, a relative increase of 75%.", [0.2, 0.35], False),
    ("The groups held 120 and 120 rows, 240 in total.", [120], False),
    ("Of 200 patients, 40 (20 percent) recovered.", [200, 0.2], False),
    ("From 20 to 35%, a gain of 15 percentage points.", [0.2, 0.35], False),
    ("The difference between 0.35 and 0.20 was 15 percentage points.", [0.35, 0.2], False),
    ("The change was 5 points.", [0.42], True),
    ("The gain was 8.6751e-1.", [0.3], True),
    ("The p-value was 6.6e-3 (p < 0.01).", [0.006644], False),
    ("The gap was +3.3 percentage points (95% interval, −4.2 to +6.1).",
     [0.0331, -0.0417, 0.0613, 0.95], False),
    ("The gap was +3.3 percentage points (95% interval, −4.2 to +7.1).",
     [0.0331, -0.0417, 0.0613, 0.95], True),
    ("The gap was 3.3 (95% interval, −4.2 to +6.1).", [3.3, -0.0417, 0.0613, 0.95], True),
])  # fmt: skip
def test_ordinary_ways_to_give_a_number(sentence, values, wrong):
    assert bool(checks.numbers({"Results": sentence}, values)) is wrong


def test_a_sign_and_the_mark_of_an_item_survive_a_change():
    said = "<<<\n0.5\n===\n-0.2\n>>>"
    assert checks.edited("Gap: -0.5 mg.", said) == ("Gap: -0.5 mg.", 1)
    body = "Two things:\n\n- The rate was 9.\n- The rest."
    (item,) = [s for s in checks._sentences(body) if "9" in s]
    failed = [checks.Failure("number", "Results", item, "wrong")]
    assert checks.mended(body, failed, {"1": "The rate was 8."}).endswith(
        "- The rate was 8.\n- The rest.")  # fmt: skip


def _bad(section: str, sentence: str) -> checks.Failure:
    return checks.Failure("reading", section, sentence, "wrong")


def test_a_mend_lands_on_its_own_sentence_and_loses_no_finding():
    said = "We predicted that H1 was positive. H1 was positive."
    mend = checks.mended(said, [_bad("Results", "H1 was positive.")], {"1": "H1 was unclear."})
    assert mend == "We predicted that H1 was positive. H1 was unclear."
    # a sentence another part says too is no repetition of its neighbour
    two = "### H1\n\nNo effect.\n\n### H2\n\nHarm observed."
    failed = [_bad("Results", "No effect."), _bad("Results", "Harm observed.")]
    assert checks.mended(two, failed, {"1": "Harm observed.", "2": "Benefit observed."}) == (
        "### H1\n\nHarm observed.\n\n### H2\n\nBenefit observed."
    )
    listed = "- One.\n- Two is wrong.\n- Three."
    assert checks.mended(listed, [_bad("Results", "- Two is wrong.")], {"1": "Two."}) == (
        "- One.\n- Two.\n- Three."
    )


def test_an_editor_never_changes_a_part_of_a_number_or_one_of_several_places():
    assert checks.edited("Gap: 10.5 mg.", "<<<\n.5\n===\n.2\n>>>") == ("Gap: 10.5 mg.", 1)
    three = "Elevated. Elevated. Elevated."
    assert checks.edited(three, "<<<\nElevated. Elevated.\n===\nHigh.\n>>>") == (three, 1)


def test_a_number_said_of_both_results_is_a_value_of_each():
    found = {"results": [{"id": "R3", "estimate": 0.237}, {"id": "R4", "estimate": 0.31}]}
    said = {"Results": "R3 and R4 were both 23.7%. R3 reached 23.7% and R4 was at 31.0%."}
    (one,) = checks.cited(said, found)
    assert one.sentence == "R3 and R4 were both 23.7%." and "no value of R4" in one.why


@pytest.mark.parametrize(("sentence", "wrong"), [
    ("R1 had p < 0.001.", True), ("R1 had p < 0.2.", False), ("One test gave p < 0.001.", True),
    ("A result counts as significant when p < 0.001.", False), ("R1 had p = 0.121.", False),
])  # fmt: skip
def test_a_p_value_is_that_of_the_result_it_is_said_of(sentence, wrong):
    found = {"results": [{"id": "R1", "hypothesis": "H1", "estimate": 0.0,
                          "p": {"better": 0.121}, "p_adjusted": {"better": 0.242}}]}  # fmt: skip
    failed = checks.numbers({"Results": sentence}, facts.numbers(found)) + checks.cited(
        {"Results": sentence}, found)  # fmt: skip
    assert bool(failed) is wrong


@pytest.mark.parametrize(("sentence", "wrong"), [
    ("The interval for R1 includes both a meaningful gain and a loss.", False),
    ("For R1, a meaningful gain remains possible.", False),
    ("For R1, the test of superiority gave no answer.", False),
    ("R1 showed a meaningful gain, and its interval includes zero.", True),
    ("R1 was superior.", True),
    ("R1 was inconclusive: its interval extended beyond the range for practical equivalence.",
     False),
    ("The interval of R1 passed zero, and R1 showed practical equivalence.", True),
])  # fmt: skip
def test_what_an_interval_leaves_open_is_no_conclusion(sentence, wrong):
    assert bool([w for w in _why(sentence, OPEN) if w.startswith("conclusion: R1")]) is wrong


def test_a_share_said_of_both_and_a_cause_of_a_result_are_read():
    found = {"results": [{"id": "R1", "estimate": 0.237}, {"id": "R2", "estimate": 0.31}]}
    (one,) = checks.cited({"Results": "R1 and R2 were both 24%."}, found)
    assert "no value of R2" in one.why
    said = "R1 shows that treatment caused recovery, consistent with [S1]."
    assert checks.claim_level({"Discussion": said}, "confirmation", "associational")
    other = "One trial found that treatment caused recovery [S1]."
    assert not checks.claim_level({"Discussion": other}, "confirmation", "associational")


def test_a_mend_empties_no_item_and_guesses_no_place():
    body = "- R1 failed.\n- R2 passed."
    for said in ("- R2 passed.", "R2 passed.", "- "):
        assert checks.mended(body, [_bad("Results", "- R1 failed.")], {"1": said}) == body
    twice = "### H1\n\nNo effect.\n\n### H2\n\nNo effect."
    assert checks.mended(twice, [_bad("Results", "No effect.")], {"1": "A gain."}) == twice
    by_code = [checks.Failure("number", "Results", "No effect.", "wrong")]
    assert checks.mended(twice, by_code, {"1": "A gain."}).count("A gain.") == 2


@pytest.mark.parametrize(("body", "now", "then"), [
    ("The change was 1e-5.", "-5", "-2"), ("RR = 1.25.", "= 1", "= 2"),
    ("RR = 1.25.", "= 1.", "2."),
])  # fmt: skip
def test_an_editor_changes_whole_numbers_only(body, now, then):
    assert checks.edited(body, f"<<<\n{now}\n===\n{then}\n>>>") == (body, 1)


def _two_samples() -> dict:
    """A study whose development rows gave 8.65 and whose held-out rows gave 5.34."""
    r = {"hypothesis": "H1", "conclusion": "better_size_unclear", "rule_says": "Higher, unclear",
         "interval": "95%"}  # fmt: skip
    return {"results": [
        r | {"id": "R1", "rows": "development", "estimate": 8.6466, "low": 5.3809, "high": 11.912},
        r | {"id": "R2", "rows": "sealed", "estimate": 5.3361, "low": 1.1738, "high": 9.4984}],
        "extra_analyses": [{"id": "X1", "found": [{"label": "Known prices", "estimate": 8.6466}]}],
        "tables": [{"id": "Table 4", "rows": [{"block": 1, "rate": 0.773}]}],
        "designs": [{"smallest_difference": 1.5}]}  # fmt: skip


@pytest.mark.parametrize(("sentence", "why"), [
    ("Staged homes sold for 5.34 more (95% interval, 1.17 to 9.50) [R2].", None),
    ("Staged homes sold for 8.65 more (95% interval, 5.38 to 11.91) [R2].", "a value of R1"),
    ("The gap was 5.34 [R2], against 8.65 in the development sample [R1].", None),
    ("The gap was 8.65 [R2], against 5.34 in the development sample [R1].", "a value of R1"),
    ("The gap of 5.34 lies above the 1.5 that staging costs [R2].", None),
    ("The gap fell by 3.31, from 8.65 to 5.34 [R1; R2].", None),
    ("The share was 77.3% in the first block [Table 4].", None),
    ("The gap was 5.34 [R9].", "no source"),
])  # fmt: skip
def test_a_marked_number_is_one_of_its_source(sentence, why):
    found = _two_samples()
    failed = checks.marked({"Results": sentence}, found)
    assert not checks.numbers({"Results": sentence}, facts.numbers(found))
    assert not failed if why is None else why in failed[0].why


def test_an_estimate_without_a_source_is_asked_for_one():
    said = {"Results": "The gap was 5.34. It cost 1.5. In R2 it was 5.34. It was 5.34 [R2]."}
    assert [f.sentence for f in checks.unmarked(said, _two_samples())] == ["The gap was 5.34."]

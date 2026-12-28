"""What a person said stands, whatever an assistant writes after it."""

from logos_data.statements import (
    AFTER_OUTCOME,
    BEFORE_GROUPS,
    BEFORE_OUTCOME,
    STUDY,
    Standing,
    Statement,
    before_groups,
    before_outcome,
    size,
    standing,
)


def _one(value, status, by, words=""):
    return Statement("carat", "timing", value, status, words, "record", by)


def test_an_assumption_never_replaces_what_was_said_and_a_person_may_correct_themself():
    # run 1227-111602-f8d1: the person said the stone's features came first, then the assistant
    # wrote "unknown" over it, twice
    said = _one(BEFORE_GROUPS, "said", "user:1", "a stone is weighed before it is filmed")
    guess = _one(None, "assumed", "agent:a")
    assert standing([guess, said, guess])["carat", "timing"].now == said
    changed = _one(AFTER_OUTCOME, "said", "user:1")
    found = standing([said, guess, changed])["carat", "timing"]
    assert (found.now, found.against) == (changed, ())
    # a document quoted later lifts nothing they said: both are shown
    late = _one(AFTER_OUTCOME, "sourced", "document:x")
    for told in ([late, said], [said, late]):
        assert standing(told)["carat", "timing"] == Standing(said, (late,))
    unknown = _one(None, "not_known", "user:1")
    assert standing([unknown, guess])["carat", "timing"].now == unknown


def test_a_person_may_take_an_exact_moment_back():
    said, vaguer = (_one(m, "said", "user:1") for m in (BEFORE_GROUPS, BEFORE_OUTCOME))
    assert standing([said, vaguer])["carat", "timing"] == Standing(vaguer)


def test_a_size_is_of_one_outcome_and_a_guess_on_it_stands_below_an_older_word():
    def sized(subject, amount, status):
        return Statement(subject, "size_that_matters", {"amount": amount, "unit": "minutes"},
                         status, "", "", status)  # fmt: skip

    price, wait = sized("price", 1, "assumed"), sized("wait", 9, "said")
    assert size(standing([price, wait]), ["price"]) == price
    assert size(standing([wait]), ["price"]) is None
    old = sized(STUDY, 5, "said")
    assert size(standing([old, price]), ["price"]) == old


def test_one_moment_answers_both_questions_of_before():
    assert (before_outcome(BEFORE_GROUPS), before_groups(BEFORE_GROUPS)) == (True, "yes")
    assert (before_outcome(BEFORE_OUTCOME), before_groups(BEFORE_OUTCOME)) == (True, "unknown")
    assert (before_outcome(AFTER_OUTCOME), before_groups(AFTER_OUTCOME)) == (False, "no")
    assert (before_outcome(None), before_groups(None)) == (None, "unknown")

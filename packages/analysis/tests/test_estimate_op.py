"""The table operation ``estimate``: a first answer on the exploration rows and on no others."""

import pandas as pd
from logos_contract.jobs import TableAsk, TableCall
from logos_tables.firewall import anchored, answer_gated, answer_screened
from logos_tables.masks import as_missing
from logos_tables.ops import stored
from logos_tables.split import EXPLORATION, split_labels

from tests.helpers import SEED, experiment, make_card, survey

SHA = "ab" * 32
FRACTIONS = {"exploration": 0.3}


def _split() -> dict:
    return {"seed_sha256": SHA, "fractions": FRACTIONS}


def _args(**changes) -> dict:
    program = experiment(rows="all", outcome=["y"], exposure=["group"]).model_dump(mode="json")
    card = make_card(SHA).model_dump(mode="json")
    return {"program": program, "card": card, "split": _split(), "seed": SEED, **changes}


def _frame() -> pd.DataFrame:
    return as_missing(stored(survey()), None)


def _ask(args: dict, *, unsealed: bool = False) -> TableAsk:
    return TableAsk(
        filename="survey.csv",
        calls=[TableCall(op="estimate", args=args)],
        unsealed=unsealed,
        outcome="y",
        exposure="group",
    )


def _answer(args: dict, *, unsealed: bool = False) -> dict:
    return answer_gated(_frame(), _ask(args, unsealed=unsealed))[0]["estimate"]


def test_the_first_answer_has_an_estimate_an_interval_and_no_p_value():
    found = _answer(_args())
    assert found["metric"] == "mean_difference"
    assert set(found) == {"metric", "value", "ci_low", "ci_high", "n_used", "n_rows"}
    # the planted difference of the survey is 6: the sign and the size travel apart
    assert found["value"]["negative"] is False
    assert 4.5 < found["value"]["abs"] < 7.5
    assert found["ci_low"]["abs"] < found["value"]["abs"] < found["ci_high"]["abs"]


def test_with_no_rows_named_only_the_exploration_rows_are_read():
    frame = _frame()
    labels = split_labels(len(frame), SHA, FRACTIONS)
    expected = int((labels == EXPLORATION).sum())
    found = _answer(_args())
    assert found["n_rows"] == expected
    assert 0 < found["n_used"] <= expected < len(frame)


def test_a_call_that_names_the_confirmation_rows_is_refused_even_when_it_says_unsealed():
    # positive control of the seal: the call asks for the confirmation part and claims the results
    # are open, and the answer is still the fixed reason, with no number of the rows
    rows = {**_split(), "parts": ["confirmation"]}
    for unsealed in (False, True):
        found = _answer(_args(rows=rows, unsealed=True), unsealed=unsealed)
        assert found == {"reason": "exploration_rows_only"}


def test_a_call_that_names_every_part_is_refused_too():
    rows = {**_split(), "parts": ["exploration", "confirmation", "reserve"]}
    assert _answer(_args(rows=rows), unsealed=True) == {"reason": "exploration_rows_only"}


def test_a_run_that_claims_unsealed_gets_the_exploration_rows_all_the_same():
    frame = _frame()
    expected = int((split_labels(len(frame), SHA, FRACTIONS) == EXPLORATION).sum())
    assert _answer(_args(), unsealed=True)["n_rows"] == expected


def test_the_runner_seeds_the_split_with_the_digest_of_its_own_file():
    other = "cd" * 32
    made_up = _args(split={"seed_sha256": other, "fractions": FRACTIONS})
    ask = anchored(_ask(made_up), SHA)
    assert ask.calls[0].args["split"]["seed_sha256"] == SHA
    frame = _frame()
    expected = int((split_labels(len(frame), SHA, FRACTIONS) == EXPLORATION).sum())
    assert answer_gated(frame, ask)[0]["estimate"]["n_rows"] == expected


def test_the_answer_passes_the_output_firewall_and_a_negative_effect_keeps_its_sign():
    frame = _frame()
    program = experiment(rows="all", reference_level="b").model_dump(mode="json")
    ask = _ask(_args(program=program))
    answer = answer_screened(frame, ask)[0]["estimate"]
    assert answer["metric"] == "mean_difference"
    assert answer["value"]["negative"] is True


def test_a_split_that_leaves_no_exploration_row_has_no_first_answer():
    found = _answer(_args(split={"seed_sha256": SHA, "fractions": {"exploration": 0.0}}))
    assert found["reason"] == "too_few_rows"
    assert found["n_rows"] == 0


def test_a_program_that_reads_a_missing_column_gives_the_fixed_error():
    program = experiment(rows="all", outcome=["absent"]).model_dump(mode="json")
    answer = answer_gated(_frame(), _ask(_args(program=program)))[0]
    assert set(answer) == {"error"}

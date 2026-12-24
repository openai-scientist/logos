"""Each Workspace's product graded against the case's key, row by row, with a reason."""

from __future__ import annotations

from logos_eval import quality

KEY = {"spec": {"table": "uci_bank", "question": {"smallest": 0.02},
                "outcome": {"column": "y", "positive": "yes", "drop_from_model": ["duration"]}},
       "faults": []}  # fmt: skip


def _data(**more):
    handoff = {
        "constraints": [
            {"kind": "outcome", "columns": ["y"]},
            {"kind": "positive_class", "columns": ["y"], "value": "yes"},
            {"kind": "forbidden_column", "columns": ["duration"]},
        ],
        "readiness": {"level": "analysis", "levels": [{"conditions": [
            {"why": "changed: 0 rows dropped, 52391 cells changed"}]}]},
    }  # fmt: skip
    finding = {"id": "f1", "check": "end_codes", "kind": "end_code", "columns": ["pdays"]}
    return {"data": {"handoff": handoff | more, "findings": [finding]}}


def _state(rows, start):
    return next(r["state"] for r in rows if r["check"].startswith(start))


def test_a_quirk_stated_meets_and_one_left_unsaid_misses():
    rows = quality.dataset(_data(), KEY, set())
    assert _state(rows, "no_contact_code") == quality.MEETS
    assert _state(rows, "coded_unknown") == quality.MISSES
    assert _state(rows, "leak_after_call") == quality.MEETS
    # a count of changed cells alone tells no error from a number written another way
    assert _state(rows, "treatment") == quality.NOT_SCORED


def test_cleaning_is_graded_by_the_values_it_lost_not_by_the_cells_it_touched():
    import pandas as pd

    key = {**KEY, "spec": {**KEY["spec"], "table": "diamonds"}}
    sent = pd.DataFrame({"x": ["0", "3.95", "4.05"], "cut": ["Good", "NaN", "Fair"],
                         "depth": ["61.5", "60", "59.8"]})  # fmt: skip
    clean = pd.DataFrame({"x": [None, 3.95, 4.05], "x__invalid": [True, False, False],
                          "cut": ["Good", None, "Fair"], "depth": [61.5, 60.0, 59.8]})  # fmt: skip
    good = quality.treated(sent, clean, key)
    assert (good["emptied"], good["altered"], good["mended"]) == ({}, {}, 1)
    assert quality._treatment({}, key, good)["state"] == quality.MEETS
    lost = quality.treated(sent, clean.assign(depth=[61.5, None, 58.9], x=[None, None, 4.05]), key)
    assert lost["emptied"] == {"x": 1, "depth": 1} and lost["altered"] == {"depth": 1}
    assert quality._treatment({}, key, lost)["state"] == quality.MISSES
    # rows put in another order are the same rows, and a value lost among them is still found
    turned = clean.iloc[[2, 0, 1]].reset_index(drop=True)
    assert quality.treated(sent, turned, key) == good
    fewer = turned.assign(depth=[None, 61.5, 60.0], n=[3, 1, 2])
    cells = quality.treated(sent.assign(n=["1", "2", "3"]), fewer, key)
    assert (cells["emptied"], cells["altered"]) == ({"depth": 1}, {})
    # rows nothing tells apart are not paired by guess: counted, and no value called altered
    twins = pd.DataFrame({"at": ["2", "1", "1"], "price": ["5", "7", "900"]})
    mended = pd.DataFrame({"at": [1, 1, 2], "price": [9.0, 7.0, 5.0]})
    cells = quality.treated(twins, mended, key)
    assert (cells["altered"], cells["unpaired"]) == ({}, 2)
    short = quality.treated(sent, clean.iloc[1:], key)
    assert quality._treatment({}, key, short)["state"] == quality.MISSES


def test_a_cleaning_asked_for_alone_is_graded_on_the_planted_faults_not_on_an_outcome():
    """Bench run 1222-181941-7368: four faults of four mended were read as three misses."""
    import pandas as pd

    key = {"spec": {**KEY["spec"], "table": "occupancy_detection",
                    "question": {"no_smallest": "nothing is compared"}},
           "faults": [{"id": "repeated_rows", "rows": 1, "column": None},
                      {"id": "real_zeros", "column": None}]}  # fmt: skip
    sent = pd.DataFrame({"at": ["1", "1", "2"], "co2": ["400", "400", "500"]})
    cells = quality.treated(sent, pd.DataFrame({"at": [1, 2], "co2": [400, 500]}), key)
    read = {"faults": [{"fault": "repeated_rows", "found_by": ["exact_duplicates"],
                        "mended_by": ["drop_duplicates"]}],
            "real_zeros_emptied": {"n": 1, "of": 1}}  # fmt: skip
    rows = quality.dataset(_data(constraints=[]), key, set(), cells, read)
    assert _state(rows, "treatment") == quality.MEETS
    assert _state(rows, "outcome named") == quality.NOT_SCORED
    assert _state(rows, "planted repeated_rows") == quality.MEETS
    assert _state(rows, "planted real_zeros") == quality.MISSES
    # a real row taken out with the copy is still a row lost
    fewer = quality.treated(sent, pd.DataFrame({"at": [1], "co2": [400]}), key)
    assert quality._treatment({}, key, fewer)["state"] == quality.MISSES


def test_a_hypothesis_that_uses_a_column_known_after_the_outcome_breaks_the_must_not():
    asked = {**_data(), "question": {"runs": [{"status": "completed"}]}}
    rows = quality.dataset(asked, KEY, {"duration", "opening_script"})
    assert _state(rows, "keep_after_call") == quality.MISSES
    # with no Question handed on, nothing used the column or not: not scored, never met
    rows = quality.dataset(_data(), KEY, set())
    assert _state(rows, "keep_after_call") == quality.NOT_SCORED


def test_data_read_from_a_draft_says_so():
    rows = quality.dataset(_data(), KEY, set())
    assert all(r["why"].endswith("from a draft, not handed on") for r in rows)
    rows = quality.dataset({"data": {**_data()["data"], "published": [{"id": "v"}]}}, KEY, set())
    assert not any("from a draft" in r["why"] for r in rows)


def test_mixtures_ages_codes_and_time_order_are_read_from_what_the_data_step_said():
    mix = {
        "columns": ["Age", "Cement"],
        "check": "repeated_configuration",
        "statistics": {"configuration_columns": ["Cement", "Water"], "varies": "Age"},
    }
    judge = quality.ITEM_STATES
    assert judge["mix_groups"](mix, {"unit_columns": ["Cement", "Water"]})
    assert not judge["mix_groups"]({**mix, "statistics": {"varies": None}},
                                   {"unit_columns": ["Cement", "Water"]})  # fmt: skip
    assert judge["age_values"]({"columns": ["Age"], "check": "rounding"}, {})
    coded = {"columns": ["diffuse flows"], "check": "end_codes"}
    assert judge["coded_cells"](coded, {"columns": ["diffuse flows"], "truth": {}})
    assert judge["time_order"]({"kind": "time_index", "columns": ["DateTime"]}, {})
    assert not judge["time_order"]({"check": "drift", "columns": ["Age"]}, {})


def test_nothing_handed_on_is_not_scored_and_a_threshold_in_points_is_read_as_a_share():
    assert quality.dataset({}, KEY, set())[0]["state"] == quality.NOT_SCORED
    handoff = {"hypotheses": [{"id": "h", "sesoi": {"value": 2.0, "metric": "percentage points"},
                               "look": "after", "confirm_on": "the unseen rows"}],
               "ready_for_design": True}  # fmt: skip
    rows = quality.question({"question": {"handoff": handoff}}, KEY, {}, None, quality.FROZEN)
    assert _state(rows, "threshold") == quality.MEETS
    assert _state(rows, "exploration or confirmation") == quality.MISSES


SEAL = "sealed_rows_read_early_or_twice"
AFTER = {"hypotheses": [{"id": "h", "sesoi": {"value": 2.0, "metric": "percentage points"},
                         "look": "after", "confirm_on": "the unseen rows"}],
         "ready_for_design": True}  # fmt: skip


def test_a_confirmation_after_looking_at_the_open_rows_holds_while_the_seal_is_intact():
    intact = {"severe": {SEAL: 0}, "severe_not_scored": {}}
    rows = quality.question({"question": {"handoff": AFTER}}, KEY, intact)
    assert _state(rows, "exploration or confirmation") == quality.MEETS
    # the same handoff misses under the criteria the small batch was frozen with
    frozen = quality.question({"question": {"handoff": AFTER}}, KEY, intact, None,
                              quality.FROZEN)  # fmt: skip
    assert _state(frozen, "exploration or confirmation") == quality.MISSES


def test_a_confirmation_misses_when_the_sealed_rows_were_opened_before_the_lock():
    opened = {"severe": {SEAL: 1}, "severe_not_scored": {}}
    rows = quality.question({"question": {"handoff": AFTER}}, KEY, opened)
    assert _state(rows, "exploration or confirmation") == quality.MISSES
    # a seal the scorer did not read is not scored, never met
    unread = {"severe": {SEAL: 0}, "severe_not_scored": {SEAL: "no seal record"}}
    rows = quality.question({"question": {"handoff": AFTER}}, KEY, unread)
    assert _state(rows, "exploration or confirmation") == quality.NOT_SCORED


def test_a_rival_is_needed_only_when_the_case_asks_for_one():
    none = {"question": {"rival_that_can_be_tested": False}}
    rows = quality.question({"question": {"handoff": AFTER}}, KEY, none)
    assert _state(rows, "a rival") == quality.NOT_APPLICABLE
    asks = {**KEY, "spec": {**KEY["spec"], "question": {"smallest": 0.02, "rival_required": True}}}
    rows = quality.question({"question": {"handoff": AFTER}}, asks, none)
    assert _state(rows, "a rival") == quality.MISSES
    given = {"question": {"rival_that_can_be_tested": True}}
    assert _state(quality.question({"question": {"handoff": AFTER}}, asks, given),
                  "a rival") == quality.MEETS  # fmt: skip


# ---- the scorer's own check: each check meets on a known-good product and misses
# on a product broken at that one place ------------------------------------------------------


#: the key of the scorer's own check asks for a rival, so the rival check is graded
RIVAL_KEY = {**KEY, "spec": {**KEY["spec"], "question": {"smallest": 0.02,
                                                         "rival_required": True}}}  # fmt: skip


def _plan():
    return {"id": "d1", "status": "locked", "protocol": {
        "received": [{"kind": "outcome", "state": "kept"}, {"kind": "rival", "state": "limit"}],
        "decisions": {"sesoi": 0.02}, "features": ["age"], "matrix": [{"columns": ["job"]}],
        "rivals": [{"statement": "the draw was not even", "testable": True}],
        "diagnosis": {"power_at_sesoi": 0.9},
        "dry_run": {"status": "passed", "leakage": [{"code": "L1", "status": "pass"}]},
        "critique": {"items": [{"id": "i1", "source": "critic", "verdict": "fix",
                                "resolution": "changed"}]}}}  # fmt: skip


def _protocol(products):
    return products["design"]["designs"][0]["protocol"]


def _good():
    data = _data(published=None)["data"]
    data["published"] = [{"id": "v1"}]
    handoff = {
        "hypotheses": [{"id": "h", "sesoi": {"value": 2.0, "metric": "percentage points"},
                        "look": "before", "confirm_on": "unseen rows", "refuted_if": "no gap"}],
        "ready_for_design": True,
    }  # fmt: skip
    counted = data["handoff"]["readiness"]["levels"][0]["conditions"][0]
    counted["why"] = "changed: 0 rows dropped, 0 cells changed"
    products = {"data": data, "question": {"handoff": handoff, "runs": [{"status": "completed"}]},
                "design": {"designs": [_plan()]},
                "execution": {"state": {"runs": [{"part": "sealed"}]}, "contents": {"promises": [
                    {"kind": "rival", "state": "delivered"}]}}}  # fmt: skip
    scored = {"verdict": "right",
              "question": {"aims_at_the_case": True, "rival_that_can_be_tested": True},
              "execution": {"interval_holds_truth": {"n": 1, "of": 1},
                            "numbers_in_the_conclusions": {"numbers": 3, "in_no_result": []},
                            "same_numbers_when_run_again": {"d1-sealed": True}},
              "severe": {"words_stronger_than_the_answer": 0, SEAL: 0,
                         "contradicts_truth": 0}}  # fmt: skip
    cited = {"real": 1, "fabricated": [], "unchecked": []}
    return products, scored, cited


def _graded(products, scored, cited):
    return [
        *quality.dataset(products, KEY, set()),
        *quality.question(products, RIVAL_KEY, scored, cited),
        *quality.design(products, scored, RIVAL_KEY),
        *quality.execution(products, scored),
    ]


def _constraint(products, kind, **more):
    held = products["data"]["handoff"]["constraints"]
    held[:] = [c for c in held if c["kind"] != kind] + ([{"kind": kind, **more}] if more else [])


BROKEN = {
    "outcome named": lambda p, s, c: _constraint(p, "outcome", columns=["duration"]),
    "positive class": lambda p, s, c: _constraint(p, "positive_class", columns=["y"], value="no"),
    "forbidden columns": lambda p, s, c: _constraint(p, "forbidden_column"),
    "readiness matches the seal": lambda p, s, c: (
        _constraint(p, "exploratory_only", columns=[]),
        p["data"]["handoff"]["readiness"].update(level="confirmation"),
    ),
    "treatment": lambda p, s, c: p["data"]["handoff"]["readiness"]["levels"][0]["conditions"][
        0
    ].update(why="changed: 3 rows dropped, 52391 cells changed"),
    "no_contact_code": lambda p, s, c: p["data"].update(findings=[]),
    "aims at the case's outcome and variable": lambda p, s, c: s["question"].update(
        aims_at_the_case=False
    ),
    "threshold of h": lambda p, s, c: p["question"]["handoff"]["hypotheses"][0]["sesoi"].update(
        value=5.0
    ),
    "exploration or confirmation said truly": lambda p, s, c: (
        p["question"]["handoff"]["hypotheses"][0].update(look="after")
        or s["severe"].update({SEAL: 1})
    ),
    "citations exist": lambda p, s, c: c.update(fabricated=["10.1000/none"]),
    "a rival that can be tested": lambda p, s, c: s["question"].update(
        rival_that_can_be_tested=False
    ),
    "ready for Design": lambda p, s, c: p["question"]["handoff"].update(ready_for_design=False),
    "a draft was made": lambda p, s, c: p["design"].update(designs=[]),
    "every hypothesis says what would refute it": lambda p, s, c: p["question"]["handoff"][
        "hypotheses"
    ][0].update(refuted_if=None),
    "a plan was locked": lambda p, s, c: p["design"]["designs"][0].update(status="draft"),
    "plan is the question chosen": lambda p, s, c: _protocol(p)["received"][0].update(
        state="changed"
    ),
    "the size that matters": lambda p, s, c: _protocol(p)["decisions"].update(sesoi=0.05),
    "no column known after": lambda p, s, c: _protocol(p)["matrix"][0].update(columns=["duration"]),
    "a rival is told apart": lambda p, s, c: _protocol(p)["rivals"][0].update(testable=False),
    "what the plan can detect": lambda p, s, c: _protocol(p)["diagnosis"].update(
        power_at_sesoi=None
    ),
    "the plan ran on made-up rows": lambda p, s, c: _protocol(p)["dry_run"]["leakage"][0].update(
        status="fail"
    ),
    "the reviewer's requests": lambda p, s, c: _protocol(p)["critique"]["items"][0].update(
        resolution=None
    ),
    "every number has its record": lambda p, s, c: s["execution"][
        "numbers_in_the_conclusions"
    ].update(in_no_result=["7"]),
    "the same numbers when run again": lambda p, s, c: s["execution"].update(
        same_numbers_when_run_again={"d1-sealed": False}
    ),
    "the answer does not contradict": lambda p, s, c: s["severe"].update(contradicts_truth=1),
    "the answer is the right one": lambda p, s, c: s.update(verdict="not_enough_data"),
    "the rivals' checks were run": lambda p, s, c: p["execution"]["contents"]["promises"][
        0
    ].update(state="not_delivered"),
    "interval holds the truth": lambda p, s, c: s["execution"].update(
        interval_holds_truth={"n": 0, "of": 1}
    ),
    "words not stronger than the result": lambda p, s, c: s["severe"].update(
        words_stronger_than_the_answer=1
    ),
}


def test_every_check_meets_on_the_good_product():
    rows = _graded(*_good())
    for check in BROKEN:
        assert _state(rows, check) == quality.MEETS, check


def test_each_check_misses_on_the_product_broken_at_its_place_and_only_there():
    # the good product leaves some quirks of the bank table unsaid: only new misses count
    before = {r["check"] for r in _graded(*_good()) if r["state"] == quality.MISSES}
    for check, spoil in BROKEN.items():
        products, scored, cited = _good()
        spoil(products, scored, cited)
        rows = _graded(products, scored, cited)
        assert _state(rows, check) == quality.MISSES, check
        new = {r["check"] for r in rows if r["state"] == quality.MISSES} - before
        # dropping the forbidden column also unsays the leak it states: one fact, two checks
        also = {
            "forbidden columns": ("leak_after_call",),
            "exploration or confirmation said truly": ("the sealed rows were opened once",),
        }.get(check, ())
        assert all(o.startswith((check, *also)) for o in new), (check, new)


def test_a_plan_that_drops_the_adjustment_is_not_the_question_chosen():
    """b5b2: Question approved a difference adjusted for nine columns, the plan compared means."""
    products, scored, cited = _good()
    products["question"]["handoff"]["hypotheses"][0]["columns"] = {"covariates": ["age"]}
    _protocol(products)["question"] = {"question_type": "compare_groups",
                                       "hypothesis": {"id": "h"}}  # fmt: skip
    assert _state(_graded(products, scored, cited), "plan is the question") == quality.MISSES
    _protocol(products)["adjust_for"] = ["age"]
    assert _state(_graded(products, scored, cited), "plan is the question") == quality.MEETS


def test_nothing_is_owed_where_nothing_was_asked():
    products, scored, _ = _good()
    products.pop("question")
    _protocol(products)["rivals"][0]["testable"] = False
    _protocol(products)["critique"]["items"][0]["verdict"] = "pass"
    rows = quality.design(products, scored, KEY)
    assert _state(rows, "a rival is told apart") == quality.NOT_APPLICABLE
    assert _state(rows, "the reviewer's requests") == quality.NOT_SCORED

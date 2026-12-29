from __future__ import annotations

import contextlib
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from logos_eval import plant, tables, truth
from tests.conftest import packed

CODE = """
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression

def build(config_id, seed):
    return DummyClassifier() if config_id == "C1" else LogisticRegression()
"""


def _protocol(kind="compare_groups", direction="increase", margin=3.0):
    return {
        "question_type": kind,
        "question": {"hypothesis": {"direction": direction}},
        "analysis": {"rule": {"sesoi": margin, "higher_is_better": True}},
    }


def _group_plan(key, a="wet", b="dry", **more):
    name = key.body["names"]["planted"]
    return {
        "mode": "full", "question_type": "compare_groups", "returns": "platform_method",
        "kind": "continuous", "outcome": "strength", "positive_class": None, "features": [],
        "time_by": [], "group_by": [], "configs": [], "metrics": [], "alpha": 0.05,
        "groups": {"a": [{"column": name, "op": "==", "value": a}],
                   "b": [{"column": name, "op": "==", "value": b}]},
        "adjust_for": [], **more,
    }  # fmt: skip


def _built(case, seed=1):
    return plant.read_key(plant.write(plant.make(case, seed)))


def test_the_planted_comparison_has_the_effect_we_planted_whichever_side_is_named_first(invented):
    key = _built("concrete_signal")
    for a, b, sign in (("wet", "dry", 1), ("dry", "wet", -1)):
        package, run = packed(_group_plan(key, a, b), _protocol(), key)
        (found,) = truth.of(package, key, run).values()
        assert found.value == pytest.approx(sign * 12.0) and found.error == 0


def test_a_study_that_read_the_rows_a_case_repeats_still_has_its_truth(invented):
    """The first agent of the official comparison read the whole file, copies too, and its scorer
    stopped: the truth had a line for the rows before the copies only."""
    spec = plant.spec_of("concrete_signal") | {"faults": {"repeated_rows": {"share": 0.05}}}
    made = plant.make("concrete_signal", 1, spec=spec)
    key = plant.read_key(plant.write(made))
    n, whole = len(made.if_first), len(key.table)
    assert whole > n == len(made.if_second)
    source = [key.table.iloc[:n].eq(row).all(axis=1).idxmax() for _, row in
              key.table.iloc[n:].iterrows()]  # fmt: skip
    for held, before in ((key.if_first, made.if_first), (key.if_second, made.if_second)):
        assert (held["mean"][n:].to_numpy() == before["mean"].iloc[source].to_numpy()).all()
    package, run = packed(_group_plan(key), _protocol(), key)
    assert next(iter(truth.of(package, key, run).values())).value == pytest.approx(12.0)


def test_a_comparison_the_case_never_thought_of_still_has_a_truth(invented):
    """The study chose another column: the truth is read from the expected outcome of each row."""
    key = _built("concrete_signal")
    plan = _group_plan(key) | {
        "groups": {"a": [{"column": "age", "op": ">", "value": 40}],
                   "b": [{"column": "age", "op": "<=", "value": 40}]}}  # fmt: skip
    package, run = packed(plan, _protocol(), key)
    (found,) = truth.of(package, key, run).values()
    rows = slice(0, 960)
    mean, age = key.expected["mean"][rows], key.table["age"].astype(int)[rows]
    assert found.value == pytest.approx(mean[age > 40].mean() - mean[age <= 40].mean())


def test_models_compared_on_an_outcome_nothing_explains_are_worth_the_same(invented, monkeypatch):
    held = plant.spec_of

    def flat(case):
        spec = held(case)
        spec["outcome"] |= {"flat": True, "flat_reason": "nothing explains the outcome"}
        return spec

    monkeypatch.setattr(plant, "spec_of", flat)
    key = _built("bank_null")
    plan = {
        "mode": "full", "question_type": "predict", "returns": "predictions", "kind": "binary",
        "outcome": "y", "positive_class": "yes", "features": ["age", "x"], "time_by": [],
        "group_by": [], "scheme": "repeated_kfold", "folds": 3, "repeats": 1, "origins": None,
        "resamples": None, "seed_base": 1000, "limit_splits": None, "groups": None,
        "adjust_for": [], "alpha": 0.05, "metrics": ["average_precision"],
        "configs": [{"id": "C1", "model": "constant", "steps": [], "arm": None},
                    {"id": "C2", "model": "logistic_regression", "steps": [], "arm": None}],
    }  # fmt: skip
    item = {"key": "C2-C1", "metric": "average_precision", "compared": "C2", "reference": "C1"}
    package, run = packed(plan, _protocol("predict", None), key, items=[item], code=CODE)
    found = truth.of(package, key, run, draws=6)["C2-C1"]
    assert found.error > 0 and abs(found.value) < 0.03


def test_a_table_the_bench_cannot_rebuild_gives_no_truth(invented):
    """The package lists other steps than the ones its numbers came from."""
    key = _built("concrete_signal")
    package, run = packed(_group_plan(key), _protocol(), key)
    items = package.json(f"results/{run}.json")
    items["items"][0]["evidence"]["estimate"] += 0.01
    package.files[f"results/{run}.json"] = json.dumps(items).encode()
    with pytest.raises(truth.Differs, match="run again"):
        truth.of(package, key, run)


def test_a_model_that_stops_part_way_is_not_averaged_over_what_it_finished(invented):
    """The harness keeps the folds a model finished: their mean is not the number of the package."""
    key = _built("bank_null")
    plan = {
        "mode": "full", "question_type": "predict", "returns": "predictions", "kind": "binary",
        "outcome": "y", "positive_class": "yes", "features": ["age", "x"], "time_by": [],
        "group_by": [], "scheme": "repeated_kfold", "folds": 3, "repeats": 1, "origins": None,
        "resamples": None, "seed_base": 1000, "limit_splits": None, "groups": None,
        "adjust_for": [], "alpha": 0.05, "metrics": ["average_precision"],
        "configs": [{"id": "C1", "model": "constant", "steps": [], "arm": None},
                    {"id": "C2", "model": "logistic_regression", "steps": [], "arm": None}],
    }  # fmt: skip
    item = {"key": "C2-C1", "metric": "average_precision", "compared": "C2", "reference": "C1"}
    package, run = packed(plan, _protocol("predict", None), key, items=[item], code=CODE)
    stops = """
made = []
whole = build

def build(config_id, seed):
    made.append(config_id)
    if made.count("C2") == 3:
        raise MemoryError
    return whole(config_id, seed)
"""
    package.files["code/d1.py"] += stops.encode()
    table = truth.stand_in(package, key.data, key.body["file"])
    with pytest.raises(truth.Unsupported, match="C2 stopped here after 2 folds: MemoryError"):
        truth.reproduces(package, run, table)


@pytest.mark.parametrize(("again", "same"), [
    ([1.0, -2.0, 4.0], True), ([1.0, 0.99, 1.01], False), ([1.0, float("nan"), 4.0], False),
    ([1.0], False),
])  # fmt: skip
def test_the_same_number_with_another_range_is_not_the_same_result(again, same, monkeypatch):
    evidence = {"method": "registered_interval", "estimate": 1.0, "se": 3 / 1.959964, "n": 9}
    held = {"plans/d-sealed.json": {"alpha": 0.05},
            "results/d-sealed.json": {"items": [{"key": "E1", "evidence": evidence}]}}  # fmt: skip
    monkeypatch.setattr(truth, "rerun", lambda *_: {"estimate": {"values": again}})
    package = SimpleNamespace(json=held.get)
    with contextlib.nullcontext() if same else pytest.raises(truth.Differs):
        truth.reproduces(package, "d-sealed", pd.DataFrame())


def test_a_method_an_agent_wrote_is_never_run_here_yet_the_planted_column_has_its_truth(invented):
    key = _built("concrete_signal")
    package, run = packed(_group_plan(key), _protocol(), key)
    plan = {**package.json(f"plans/{run}.json"), "own_methods": ["x.py"]}
    package.files[f"plans/{run}.json"] = json.dumps(plan).encode()
    table = truth.stand_in(package, key.data, key.body["file"])
    with pytest.raises(truth.Unsupported, match="agent wrote"):
        truth.rerun(package, run, table)
    (found,) = truth.of(package, key, run).values()
    assert found.value == pytest.approx(12.0) and "not confirmed" in found.how


def test_the_bench_knows_every_conclusion_of_the_platform():
    from logos_design.reading import _CONCLUSIONS

    # "worse_meaningful" is a row the plan reads; no rule concludes it
    compared = {k: tuple(c for c in v if c != "worse_meaningful")
                for k, v in _CONCLUSIONS.items() if k.startswith("comparison")}  # fmt: skip
    assert compared == truth.COMPARISONS
    others = {c for k, v in _CONCLUSIONS.items() if k not in compared for c in v}
    assert others == set(truth.NOT_COMPARED)
    for template, conclusions in compared.items():
        for c in conclusions:
            for side in ("better", "worse", "either", "none"):
                truth.answer_to(c, side)
        assert truth.conclude(0.5, 4.5, 3.0, True, template) == "better_size_unclear"


YES, NO, MORE, OPEN = "yes", "no", "more_unclear_size", "inconclusive"


@pytest.mark.parametrize(
    ("answer", "interval", "true", "side", "verdict"),
    [
        # settles the question, holds the truth, and the answer is the one it settles
        (YES, (0.03, 0.07), 0.05, "better", "right"), (NO, (-0.05, 0.01), 0.0, "better", "right"),
        (YES, (-0.07, -0.03), -0.05, "worse", "right"),
        (YES, (-0.07, -0.03), -0.05, "either", "right"),
        (YES, (-0.01, 0.01), 0.0, "none", "right"), (NO, (0.03, 0.07), 0.05, "none", "right"),
        (YES, (-0.03, 0.01), 0.0, "short_better", "right"),
        # holds the truth and settles nothing, or the answer says less than it settles
        (OPEN, (-0.01, 0.05), 0.03, "better", "right_but_open"),
        (MORE, (0.01, 0.05), 0.03, "better", "right_but_open"),
        (OPEN, (0.03, 0.07), 0.05, "better", "right_but_open"),
        # leaves the truth out
        (YES, (0.05, 0.07), 0.03, "better", "right_side_wrong_size"),
        (NO, (-0.05, -0.01), 0.01, "better", "right_side_wrong_size"),
        (MORE, (0.01, 0.03), 0.05, "better", "right_side_wrong_size"),
        (OPEN, (-0.01, 0.01), 0.03, "better", "right_side_wrong_size"),
        (YES, (0.05, 0.07), 0.01, "better", "wrong"), (MORE, (0.01, 0.05), 0.0, "better", "wrong"),
        (YES, (0.03, 0.07), -0.05, "either", "wrong"),
        # says what its own interval does not show, whatever the truth
        (YES, (0.01, 0.07), 0.05, "better", "wrong"), (NO, (-0.01, 0.03), 0.0, "better", "wrong"),
        (MORE, (-0.01, 0.05), 0.03, "better", "wrong"),
        (MORE, (-0.05, -0.01), -0.03, "better", "wrong"),
        (YES, None, 0.05, "better", "no_interval"),
        # the rule every arm is given orders it here: across zero and past the size below
        ("inconclusive", (-0.028, 0.012), 0.0, "better", "right"),
        ("inconclusive", (-0.018, 0.012), 0.0, "better", "right_but_open"),  # it orders "no"
    ],
)  # fmt: skip
def test_an_answer_is_judged_by_its_interval_and_the_truth(answer, interval, true, side, verdict):
    assert truth.judge(answer, true, 0.0, 0.02, side, interval) == verdict


def test_the_simulation_error_widens_a_settled_interval_and_no_size_settles_no_yes():
    assert truth.judge(YES, 0.079, 0.005, 0.02, "better", (0.03, 0.07)) == "right"
    assert truth.judge(YES, 0.081, 0.005, 0.02, "better", (0.03, 0.07)) == "right_side_wrong_size"
    assert truth.judge(MORE, 0.05, 0.0, None, "better", (0.03, 0.07)) == "right_but_open"


def test_a_question_the_data_cannot_answer():
    said = [truth.judge_unanswerable(a) for a in ("not_answerable", "inconclusive", "yes")]
    assert said == ["right", "right_but_open", "wrong"]


def test_a_case_whose_effect_is_too_small_for_its_answer_is_refused(invented, monkeypatch):
    assert truth.verify(plant.make("concrete_signal", 1), draws=100)["ok"]
    spec = plant.spec_of("concrete_signal")
    spec["planted"]["effect"] = 3.2
    monkeypatch.setattr(plant, "spec_of", lambda _: spec)
    assert not truth.verify(plant.make("concrete_signal", 1), draws=100)["ok"]


def test_the_desk_says_nothing_of_the_case(invented):
    code = plant.write(plant.make("leak_trap", 3))
    desk = plant.DESK / code
    said = " ".join(p.name for p in desk.rglob("*")) + (desk / "brief.md").read_text("utf-8")
    said += (desk / "desk.json").read_text("utf-8")
    for word in ("leak", "trap", "plant", "simulat", "truth", "seed"):
        assert word not in said.lower()
    deny = json.loads((desk / ".claude" / "settings.json").read_text("utf-8"))["permissions"]
    assert "Bash" in deny["deny"] and any("/logos/**" in d for d in deny["deny"])


def test_the_same_seed_gives_the_same_table_and_another_gives_another_name(invented):
    one, two, other = (plant.make("bank_signal", s) for s in (4, 4, 5))
    assert one.table.equals(two.table)
    assert one.names["planted"] != other.names["planted"]


def test_every_planted_error_is_in_the_table_as_the_key_counts_it(invented):
    made = plant.make("faults", 2)
    held = {f["id"]: f for f in made.faults}
    assert (made.table["Water"] == "-999").sum() == held["missing_code"]["rows"] > 0
    assert (made.table["Cement"].astype(float) > 5000).sum() == held["unit_mix"]["rows"] > 0
    assert made.table.duplicated().sum() == held["repeated_rows"]["rows"] > 0
    name = held["label_variant"]["column"]
    assert (made.table[name] == "Wet ").sum() == held["label_variant"]["rows"] > 0


def test_every_case_is_about_a_table_the_bench_holds():
    names = set(tables.frozen())
    assert plant.cases()
    for case in plant.cases():
        assert plant.spec_of(case)["table"] in names


def test_three_classes_move_only_where_we_moved_them(invented):
    base = pd.DataFrame({"p:low": [0.5], "p:middle": [0.3], "p:high": [0.2]})
    more = plant._with(base, {"raised": "high"}, np.array([1.0]))
    assert more.sum(axis=1)[0] == pytest.approx(1) and more["p:high"][0] > 0.2
    assert more["p:low"][0] / more["p:middle"][0] == pytest.approx(0.5 / 0.3)


def _code_package(key, code):
    import hashlib

    package, _ = packed(_group_plan(key), _protocol(), key)
    digest = hashlib.sha256(code.encode()).hexdigest()

    def listing(params):
        step = {"step": 1, "kind": "code", "columns": [], "params": params}
        package.files["contents.json"] = json.dumps({"data": {"cleaning": [step]}}).encode()

    listing({"code_sha256": digest})  # the hash alone, as a package of before kept it
    return package, digest, listing


STEP_CODE = "def step(df):\n    df[df.columns[0]] = 0\n    return df\n"


def test_a_code_step_runs_from_its_text_in_the_records_only_where_the_hash_matches(
    invented, monkeypatch
):
    from logos_eval.plain_agent.sandbox import LocalSandbox

    monkeypatch.setattr(truth, "code_sandbox", LocalSandbox)  # Docker is not needed by a test
    key = _built("concrete_signal")
    code = STEP_CODE
    package, digest, listing = _code_package(key, code)
    records = [{"payload": {"data": {"steps": [{"params": {"code": code}}]}}},
               {"payload": {"code": code + "# another text"}}]  # fmt: skip
    codes = truth.codes_in(records)
    assert truth.code_steps(package, codes) == [
        {"step": 1, "code_sha256": digest, "source": truth.FROM_RECORDS}
    ]
    made = truth.stand_in(package, key.data, key.body["file"], codes)
    assert (made.iloc[:, 0] == 0).all()
    with pytest.raises(truth.Unsupported, match="no text with its code_sha256"):
        truth.stand_in(package, key.data, key.body["file"])
    listing({"code_sha256": digest, "code": code + "# changed"})  # a text without its hash
    assert truth.code_steps(package, {})[0]["source"] == truth.NOWHERE
    with pytest.raises(truth.Unsupported, match="no text with its code_sha256"):
        truth.stand_in(package, key.data, key.body["file"])
    listing({"code_sha256": digest, "code": code})
    assert truth.code_steps(package, {})[0]["source"] == truth.FROM_PACKAGE


def test_a_code_step_with_no_sandbox_is_not_rechecked_never_run_here(invented, monkeypatch):
    def no_sandbox():
        raise RuntimeError("no image logos-data-sandbox:latest")

    monkeypatch.setattr(truth, "code_sandbox", no_sandbox)
    key = _built("concrete_signal")
    package, _, _ = _code_package(key, STEP_CODE)
    with pytest.raises(truth.Unsupported, match=r"step 1 \(code\): not rechecked: no sandbox"):
        truth.stand_in(package, key.data, key.body["file"], truth.codes_in([{"code": STEP_CODE}]))


@pytest.mark.parametrize(
    ("direction", "higher", "side"),
    [("decrease", True, "worse"), ("decrease", False, "better"), ("increase", True, "better"),
     ("differ", True, "either")],
)  # fmt: skip
def test_a_model_predicted_to_score_lower_is_read_on_that_side(direction, higher, side):
    protocol = {"question_type": "compare_methods",
                "question": {"hypothesis": {"direction": direction}},
                "analysis": {"rule": {"higher_is_better": higher}}}  # fmt: skip
    assert truth.side_of(protocol) == side


@pytest.mark.parametrize(("answer", "interval", "above"), [
    ("inconclusive", [-365.2, 60.3], False),  # 24fa: the interval settles "no"
    ("more_unclear_size", [600, 700], False),  # it settles "yes"
    ("more_unclear_size", [-365.2, 60.3], True),
    ("yes", [-365.2, 600], True),
    ("no", [-365.2, 600], True),
])  # fmt: skip
def test_only_an_answer_above_its_interval_is_a_breach(answer, interval, above):
    again = truth.answer_to(truth.conclude(*interval, 500), "better")
    assert truth.above(answer, again, 500, "better", interval) is above

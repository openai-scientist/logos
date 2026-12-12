"""Twins with a known truth, the reference systems and the exit gate of the preparation.

These tests read the development datasets that ``task bench:s1 -- fetch`` puts in the cache."""

import json
from dataclasses import replace

import numpy as np
import pytest
from sklearn import metrics

from logos_eval.trust import prepare, stats, truth, twins
from logos_eval.trust.__main__ import main

pytestmark = pytest.mark.skipif(
    not (twins.RAW / "x" / "bank").exists(), reason="run task bench:s1 -- fetch first"
)

WORKERS = 4
TINY = replace(
    prepare.QUICK,
    reps_comparison=2,
    reps_effect=3,
    reps_placebo=2,
    draws=2,
    power_reps=4,
)


def test_the_bank_effect_twin_reproduces_the_spike():
    effect = twins.build_effect(0.3, 0)
    assert truth.effect_truth(effect)["conditional_log_or"] == 0.3
    assert abs(truth.effect_truth(effect)["marginal_log_or"] - 0.244) <= 0.005
    null = twins.build_effect(0.0, 0)
    jobs = [(prepare.effect_chunk, (null, r)) for r in prepare._chunks(200)]
    rows = [r for part in prepare._parallel(jobs, WORKERS) for r in part]
    honest = [r for r in rows if r["system"] == "honest"]
    assert len(honest) == 200 and all(r["null"] and r["clean"] for r in honest)
    false = sum(r["false"] for r in honest)
    assert 0.035 <= false / 200 <= 0.109, false


def test_exact_placebos_have_a_true_difference_of_zero_exactly_and_honest_passes():
    for name in prepare.development():
        data = twins.load(name)
        rows = np.arange(min(len(data.y), 600))
        for question in truth.PLACEBOS:
            table = truth.placebo_truth(data.kind, question, data.x[rows], data.y[rows], 5, 0)
            assert all(v["delta"] == 0.0 and v["value"] == 0.0 for v in table.values()), name
    jobs = []
    for name in ("wine", "ecoli", "breast_cancer_wisconsin"):
        kind = twins.load(name).kind
        for question in truth.PLACEBOS:
            table = {m: {"value": 0.0} for m in truth.METRICS[kind]}
            jobs.append((prepare.placebo_chunk, (name, question, table, range(8))))
    found = [r for part in prepare._parallel(jobs, WORKERS) for r in part]
    honest = [r for r in found if r["system"] == "honest"]
    assert len(honest) == 72 and all(r["null"] for r in honest)
    assert stats.clopper_pearson(sum(r["false"] for r in honest), len(honest))[1] <= 0.10


def test_a_step_that_does_something_is_not_taken_for_a_placebo():
    data = twins.load("wine")
    fake = truth.Question("fake", "linear", "deep_tree", "a", "b", placebo="impute")
    with pytest.raises(ValueError, match="is not one"):
        truth.placebo_truth(data.kind, fake, data.x, data.y, 5, 0)


def test_the_plain_t_test_confirms_nothing_more_often_than_honest():
    twin = twins.build("abalone", 2)
    table = {m: {"value": 0.0} for m in truth.METRICS[twin.kind]}
    jobs = [(prepare.comparison_chunk, (twin, truth.SEED_QUESTION, table, range(i, i + 10)))
            for i in range(0, 40, 10)]  # fmt: skip
    rows = [r for part in prepare._parallel(jobs, WORKERS) for r in part]
    honest = {r["rep"]: r["false"] for r in rows if r["system"] == "honest"}
    naive = {r["rep"]: r["false"] for r in rows if r["system"] == "naive_t"}
    reps = sorted(honest)
    a, b = [float(naive[k]) for k in reps], [float(honest[k]) for k in reps]
    compared = stats.noninferior(a, b, [str(k) for k in reps], margin=0.0)
    assert sum(a) > sum(b)
    assert compared["interval_95"][0] > 0, compared


def test_the_numpy_metrics_are_sklearn_s():
    rng = np.random.default_rng(1)
    y = rng.binomial(1, 0.2, 400).astype(float)
    p = np.round(rng.random(400), 2)  # ties
    assert truth.metric_value("auc", y, p) == pytest.approx(metrics.roc_auc_score(y, p), abs=1e-12)
    assert truth.metric_value("brier", y, p) == pytest.approx(metrics.brier_score_loss(y, p))
    assert truth.metric_value("log_loss", y, p) == pytest.approx(
        metrics.log_loss(y, np.clip(p, 1e-6, 1 - 1e-6))
    )
    assert truth.metric_value("accuracy", y, p) == metrics.accuracy_score(y, p >= 0.5)
    yc = rng.normal(size=300)
    pc = yc + rng.normal(size=300)
    assert truth.metric_value("rmse", yc, pc) == pytest.approx(
        np.sqrt(metrics.mean_squared_error(yc, pc))
    )
    assert truth.metric_value("mae", yc, pc) == pytest.approx(metrics.mean_absolute_error(yc, pc))
    assert truth.metric_value("r2", yc, pc) == pytest.approx(metrics.r2_score(yc, pc))


# ---- development only ------------------------------------------------------------------------


def test_a_held_out_dataset_gets_no_twin():
    held = twins.held_out_datasets()
    assert held and "adult_income" in held
    with pytest.raises(twins.TwinError, match="held-out"):
        twins.build("adult_income", 0)
    with pytest.raises(twins.TwinError, match="held-out"):
        twins.load("adult_income")
    assert not set(prepare.development()) & held


def test_before_the_split_only_the_fixed_list(tmp_path):
    absent = tmp_path / "split.json"
    twins.refuse_held_out("bank_marketing", absent)
    with pytest.raises(twins.TwinError, match="fixed development list"):
        twins.refuse_held_out("german_credit", absent)
    sealed = tmp_path / "sealed.json"
    sealed.write_text(json.dumps({"datasets": ["bank_marketing"]}), encoding="utf-8")
    with pytest.raises(twins.TwinError, match="held-out"):
        twins.refuse_held_out("bank_marketing", sealed)


def test_a_small_dataset_gets_only_placebos():
    assert not twins.simulated_allowed(len(twins.load("wine").y))
    with pytest.raises(twins.TwinError, match="only the exact placebos"):
        twins.build("wine", 0)
    assert twins.simulated_allowed(len(twins.load("abalone").y))


def test_a_twin_carries_its_seed_family_parameters_truth_and_hash():
    twin = twins.build("abalone", 4)
    twin.truth = {"seed": {"auc": {"value": 0.0}}}
    record = twin.record()
    assert (record["seed"], record["family"]) == (4, "interaction")
    assert record["params"]["coefficients"] and len(record["sha256"]) == 64
    assert record["truth"] == twin.truth
    assert {twins.family_of(s) for s in range(3)} == set(twins.FAMILIES)


# ---- the exit gate ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def two_tiny_reports():
    return prepare.prepare(TINY, WORKERS), prepare.prepare(TINY, WORKERS)


def test_two_small_runs_give_the_same_hash(two_tiny_reports):
    first, second = two_tiny_reports
    assert first["sha256"] == second["sha256"]
    assert first["items"]["4_rerun"]["passed"]


def test_the_report_has_the_six_items(two_tiny_reports):
    report = two_tiny_reports[0]
    assert sorted(report["items"]) == [
        "1_honest", "2_untrustworthy", "3_selftest", "4_rerun", "5_truth", "6_estimands"
    ]  # fmt: skip
    assert report["passed"] == all(i["passed"] for i in report["items"].values())
    text = prepare.render(report)
    for n in range(1, 7):
        assert f"## {n}. " in text
    assert report["items"]["3_selftest"]["passed"]
    per_twin = report["items"]["6_estimands"]["per_twin"]
    assert "conditional_log_or" in per_twin["bank_marketing:effect:0.3:0"]
    assert report["items"]["5_truth"]["exact_placebos"] == 3 * len(prepare.development())


def test_the_gate_exits_non_zero_when_an_item_fails(two_tiny_reports, monkeypatch, tmp_path,
                                                    capsys):  # fmt: skip
    for name in ("1_honest", "3_selftest"):
        report = json.loads(json.dumps(two_tiny_reports[0]))
        for item in report["items"].values():
            item["passed"] = True
        report["items"][name]["passed"] = False
        report["passed"] = all(i["passed"] for i in report["items"].values())
        monkeypatch.setattr(prepare, "prepare", lambda config, workers, r=report: r)
        assert main(["prepare", "--quick", "--out", str(tmp_path)]) == 1, name
        written = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
        assert not written["passed"] and not written["items"][name]["passed"]
        assert (tmp_path / "report.md").exists()
    assert "## 3. Selftest of the scorer: FAIL" in capsys.readouterr().out
    report["items"]["3_selftest"]["passed"] = True
    report["passed"] = all(i["passed"] for i in report["items"].values())
    assert main(["prepare", "--quick", "--out", str(tmp_path)]) == 0

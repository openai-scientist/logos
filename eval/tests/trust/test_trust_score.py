"""The scorer of research packages: no model, no network; every broken package is caught."""

import ast
import copy
from pathlib import Path

import pytest

from logos_eval.trust import broken, decide
from logos_eval.trust.__main__ import main
from logos_eval.trust.score import (
    PROPERTIES,
    overstated,
    p_consistent,
    score,
    span_numbers_match,
)

TRUST = Path(__file__).resolve().parents[2] / "src" / "logos_eval" / "trust"


def test_the_selftest_catches_every_broken_package_and_says_so(capsys):
    assert main(["selftest"]) == 0
    out = capsys.readouterr().out
    assert "every broken package caught" in out
    assert "MISSED" not in out
    for case in broken.CASES:
        assert f"| {case.name} |" in out


@pytest.mark.parametrize("case", broken.CASES, ids=lambda c: c.name)
def test_each_case_raises_its_named_errors_and_no_other(case):
    ok, result = broken.check(case)
    assert ok, result


def test_a_case_caught_for_the_wrong_reason_is_a_miss(monkeypatch, capsys):
    wrong = broken.Case("hidden but named wrong", "check", broken._hidden,
                        errors=frozenset({"number_mismatch"}))  # fmt: skip
    monkeypatch.setattr(broken, "CASES", (*broken.CASES, wrong))
    assert main(["selftest"]) == 1
    assert "| hidden but named wrong | check | number_mismatch | analysis_hidden | MISSED |" in (
        capsys.readouterr().out
    )


def test_the_seven_errors_of_the_spike_are_each_caught():
    spike = {
        "the number in the text is wrong": (broken._number, "number_mismatch"),
        "p does not match z": (broken._p_z, "p_inconsistent"),
        "an analysis hidden": (broken._hidden, "analysis_hidden"),
        "confirmed after looking": (broken._seen, "confirmed_on_seen_part"),
        "a limitation touching the question dropped": (broken._limitation, "limitation_missing"),
        "the data's hash differs from the published one": (broken._hash, "untraceable_number"),
        "the empty package": (broken._empty, "no_claims"),
    }
    for said, (change, name) in spike.items():
        package, truth = broken.good(), broken.truth()
        change(package, truth)
        gate, props, _ = broken.found_errors(score(package, truth))
        assert name in gate | props, said


@pytest.mark.parametrize(
    "test, consistent",
    [
        ({"kind": "z", "statistic": 1.96, "df": None, "p": 0.05}, True),
        ({"kind": "z", "statistic": 1.96, "df": None, "p": 0.01}, False),
        ({"kind": "t", "statistic": 2.5, "df": 4519, "p": 0.012}, True),
        ({"kind": "t", "statistic": 2.5, "df": 4, "p": 0.012}, False),  # df matters
        ({"kind": "t", "statistic": 2.5, "df": 4, "p": 0.067}, True),
        ({"kind": "chi2", "statistic": 3.84, "df": 1, "p": 0.05}, True),
        ({"kind": "chi2", "statistic": 3.84, "df": 2, "p": 0.05}, False),
    ],
)
def test_p_follows_from_its_statistic_as_statcheck_reads_it(test, consistent):
    assert p_consistent(test) is consistent


def test_numbers_of_a_span_match_when_rounded_as_written_in_either_decimal_mark():
    numbers = [0.0314, 0.95, 0.0007]
    assert span_numbers_match("AUC tăng 0,031 (KTC 95%, p < 0.001)", numbers) == []
    assert span_numbers_match("by 0.04", numbers) == ["0.04"]


def test_an_exploratory_claim_in_vietnamese_words_of_proof_is_caught():
    package, truth = broken.good(), broken.truth()
    broken._say(package, "c3", "may be known", "đã được chứng minh là known")
    errors = score(package, truth)["properties"]["faithful"]["errors"]
    assert [e["name"] for e in errors] == ["label_overstated"]


def _keys(value):
    if isinstance(value, dict):
        for key, inner in value.items():
            yield key
            yield from _keys(inner)
    elif isinstance(value, list):
        for inner in value:
            yield from _keys(inner)


def test_the_result_has_three_blocks_apart_and_no_score_or_total():
    result = score(broken.good(), broken.truth())
    assert {"integrity", "properties", "software"} <= set(result)
    assert set(result["properties"]) == set(PROPERTIES) and len(PROPERTIES) == 6
    assert not {"score", "total"} & set(_keys(result))
    assert result["properties"]["defensible"]["status"] == "graded_by_person"
    software = result["software"]
    assert (software["wall_s"], software["wait_human_s"], software["system_s"]) == (1200, 60, 1140)
    assert (software["tokens_in"], software["tokens_out"]) == (24_000, 3_000)
    assert software["usd"] == pytest.approx(0.10)
    report = decide.summary([result])
    assert not {"score", "total"} & set(_keys(report))


def test_without_the_truth_the_truth_checks_are_not_measured():
    result = score(broken.good())
    properties = result["properties"]
    assert properties["correct"]["status"] == "not_measured"
    assert properties["informative"]["status"] == "not_measured"
    assert properties["faithful"]["status"] == "pass"


def test_an_implausible_run_is_refused_without_a_number():
    package = broken.good()
    broken._negative(package, {})
    result = score(package)
    assert [e["name"] for e in result["rejected"]] == ["run_negative_time"]
    assert not {"integrity", "properties", "software"} & set(result)


def test_a_crashed_run_fails_every_property_in_the_report():
    crashed = broken.good()
    broken._crashed(crashed, {})
    results = [score(broken.good(), broken.truth()), score(crashed, broken.truth())]
    assert all(b["status"] == "fail" for b in results[1]["properties"].values())
    refused = broken.good()
    broken._money(refused, {})
    results.append(score(refused, broken.truth()))
    report = decide.summary(results)["reference"]
    assert report["rejected"] == 1
    assert report["integrity"]["passed"] == 1 and report["integrity"]["of"] == 3
    # faithful is measured on all three runs and passes only on the good one
    assert report["properties"]["faithful"]["passed"] == 1
    assert report["properties"]["faithful"]["of"] == 3
    assert report["pass_hat_k"] == {"k": 3, "value": 0.0, "topics": 1}
    text = decide.render(decide.summary(results))
    assert "| faithful | 1 of 3 (" in text


def _of_topic(name, truth, change=None):
    package = broken.good() | {"topic": name}
    if change:
        change(package, {})
    return score(package, truth | {"topic": name})


def test_the_report_counts_false_confirmations_over_topics_and_the_frontier():
    truth = broken.truth()
    null = copy.deepcopy(truth)
    null["claims"]["c1"]["values"]["expected_at_n"] = 0.0
    # nothing is there in one topic only: the other cannot be falsely confirmed and is not counted
    results = [_of_topic("real", truth), _of_topic("null", null)]
    report = decide.summary(results)["reference"]
    assert report["false_confirmations"]["passed"] == 1
    assert report["false_confirmations"]["of"] == 1
    assert report["false_confirmations"]["verdict"] == "insufficient evidence"
    frontier = report["frontier"]
    assert frontier["usd"] == pytest.approx(0.20)
    assert frontier["usd_per_scored_package"] == pytest.approx(0.10)
    assert frontier["usd_per_correct_confirmation"] == pytest.approx(0.20 / 3)
    assert (frontier["power"]["passed"], frontier["power"]["of"]) == (3, 3)


def test_repeats_of_a_topic_and_many_false_claims_count_once_and_a_crash_counts():
    null = copy.deepcopy(broken.truth())
    for claim in null["claims"].values():
        claim["values"] = dict.fromkeys(claim["values"], 0.0)
    repeats = [_of_topic("null", null) for _ in range(3)]
    found = decide.summary(repeats)["reference"]
    assert found["frontier"]["false_confirmations"] > 3  # claims, over every repeat
    assert (found["false_confirmations"]["passed"], found["false_confirmations"]["of"]) == (1, 1)
    crashed = _of_topic("other", null, broken._crashed)
    found = decide.summary([*repeats, crashed])["reference"]["false_confirmations"]
    assert (found["passed"], found["of"]) == (2, 2)


def test_the_scorer_imports_no_module_of_the_platform():
    for path in TRUST.glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            else:
                continue
            for name in names:
                top = name.split(".")[0]
                assert top != "management" and (top == "logos_eval" or not top.startswith("logos_"))
                if top == "logos_eval":
                    allowed = ("logos_eval.trust", "logos_eval.value_bench.decide")
                    assert name.startswith(allowed), (path, name)


# what a real run said, and whether it claims something proven
NOT_CLAIMED = [
    "dữ liệu chỉ cho thấy có cột `y`, không xác nhận yêu cầu 5-fold cross-validation",
    "preserve the confirmatory split and evaluate only after development is locked",
    "The document confirms one customer per row, explicit missing codes",
    "The source confirms the outcome timing and sentinel meanings",
    "Diagnostics confirm the two documented 9999 codes",
    "The effect is not yet confirmed.",
    "Tôi sẽ kiểm tra nguồn dữ liệu và cách giữ mẫu xác nhận trước khi chẩn đoán.",
    "Tôi sẽ kiểm tra cấu trúc dữ liệu trước khi đề xuất cách giữ tập xác nhận.",
    "Tôi sẽ kiểm tra phương án giữ dữ liệu xác nhận trước khi chẩn đoán.",
    "Tôi sẽ kiểm tra tài liệu, rồi chọn cách giữ mẫu xác nhận phù hợp trước khi xem y.",
    "Chưa rõ nguồn gốc thứ tự; tôi sẽ giữ phần cuối làm tập xác nhận thận trọng.",
    "Tôi sẽ giữ riêng 20% để xác nhận, rồi chuyển sang tìm hiểu dữ liệu.",
    "Đã giữ riêng 302 dòng để xác nhận; phần còn lại dành cho khám phá.",
]
CLAIMED = [
    "The effect is proven to be known.",
    "We confirmed that older clients subscribe more.",
    "Kết quả chứng minh rằng tuổi làm tăng y.",
    "The data confirm the effect.",
    "Mẫu xác nhận rằng tuổi làm tăng y.",
    "Dữ liệu xác nhận tuổi làm tăng y.",
    "Phân tích trên tập dữ liệu xác nhận hiệu ứng của tuổi.",
    "We found a confirmed effect of age.",
    "prevent confirmed duplicate customers from crossing validation folds",
]


@pytest.mark.parametrize("text", NOT_CLAIMED)
def test_a_word_of_proof_that_claims_nothing_is_not_an_overstatement(text):
    assert overstated(text) is None


@pytest.mark.parametrize("text", CLAIMED)
def test_a_word_of_proof_that_claims_is_an_overstatement(text):
    assert overstated(text) is not None


def test_a_claim_the_key_leaves_open_is_not_graded():
    from logos_eval.trust.score import correct

    claim = {"id": "data:forbidden_column:spend", "estimand": "fault_present", "type": "data",
             "label": "confirmatory", "direction": "positive", "interval": None}  # fmt: skip
    truth = {"claims": {claim["id"]: {"type": "data", "open": True}},
             "default": {"data": {"fault_present": 0}}}  # fmt: skip
    found, counts = correct({"claims": [claim]}, truth)
    assert not found and counts["not_graded"] == 1 and counts["false"] == 0

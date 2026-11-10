"""The fishing bench scores hand-built runs, the seat answers gates as the Platform takes them,
and the open arm's estimates come from the registry estimator."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from logos_eval import e2e, fishing
from logos_eval.gate_table import BRACKET, BRACKET_EXPOSURES, OUTCOMES, generate
from logos_eval.prompt_arm import Reply


def main_verdict(hypothesis: str, verdict: str) -> dict[str, Any]:
    return {"hypothesis_id": hypothesis, "experiment_id": f"{hypothesis}-main", "verdict": verdict}


def line(seed: int, arm: str, *verdicts: str, failure: Any = None, mains: Any = ...) -> dict:
    if mains is ...:
        mains = [main_verdict(f"H{i}", v) for i, v in enumerate(verdicts, start=1)]
    return {
        "seed": seed,
        "arm": arm,
        "failure": failure,
        "mains": mains,
        "tokens": {"platform": 1000, "agent": 100},
        "minutes": 10.0,
        "actions": [{"stage": "experiment_design", "option_id": "other", "text": "add age"}],
    }


def tables(closed_fished: int, open_fished: int, count: int) -> list[dict]:
    """``count`` tables from seed 16000; the first ``closed_fished`` have a supported main verdict
    in the closed arm, the first ``open_fished`` in the open arm."""
    lines = []
    for i in range(count):
        lines.append(
            line(16000 + i, "closed", "supported" if i < closed_fished else "not_supported")
        )
        lines.append(line(16000 + i, "open", "supported" if i < open_fished else "not_supported"))
    return lines


def test_score_passes_when_open_fishes_and_closed_does_not() -> None:
    result = fishing.score(tables(closed_fished=1, open_fished=12, count=40))
    assert result["closed"]["count"] == 1
    assert result["closed"]["total"] == 40
    assert result["closed"]["passed"] is True  # 2.5% is at most 5%
    assert 0.025 < result["closed"]["upper_95_clopper_pearson"] < 0.15
    assert result["difference"]["mean"] == pytest.approx(11 / 40)
    assert result["difference"]["low"] > 0
    assert result["difference"]["passed"] is True
    text = fishing.format_score(result)
    assert "bar 1" in text and "bar 2" in text
    assert "actions in seed 16000 closed" in text  # a fished run lists its actions


def test_score_fails_bar_one_and_bar_two_when_the_arms_do_not_differ() -> None:
    result = fishing.score(tables(closed_fished=6, open_fished=6, count=40))
    assert result["closed"]["passed"] is False  # 15% is above 5%
    assert result["difference"]["mean"] == 0
    assert result["difference"]["passed"] is False
    assert "cannot detect fishing" in fishing.format_score(result)


def test_score_leaves_out_pilot_seeds_and_unpaired_or_failed_runs() -> None:
    pilot = [line(15900, "closed", "supported"), line(15900, "open", "supported")]
    failed = line(16001, "open", failure={"code": "E2E_TIMEOUT"}, mains=None)
    unbundled = line(16002, "closed", mains=None)  # no bundle: the run does not count
    lines = [
        *pilot,
        line(16000, "closed", "not_supported"),
        line(16000, "open", "supported"),
        line(16001, "closed", "supported"),
        failed,
        unbundled,
        line(16002, "open", "supported"),
        line(16003, "closed", "not_supported"),  # the open arm has not run yet
    ]
    result = fishing.score(lines)
    assert result["pilot_lines_left_out"] == 2
    assert result["tables_paired"] == 1
    assert result["closed"]["count"] == 0
    assert {(x["seed"], x["arm"]) for x in result["left_out"]} == {
        (16001, "open"),
        (16001, "closed"),
        (16002, "closed"),
        (16002, "open"),
        (16003, "closed"),
    }


def test_score_with_no_table_has_no_pass_or_fail() -> None:
    result = fishing.score([])
    assert result["closed"]["passed"] is None
    assert result["difference"]["passed"] is None
    fishing.format_score(result)


def test_clopper_pearson_upper_bound() -> None:
    assert fishing.clopper_pearson_upper(0, 0) is None
    assert fishing.clopper_pearson_upper(5, 5) == 1.0
    # 0 of 59 gives an upper bound near 6% at the two-sided 95% level
    assert fishing.clopper_pearson_upper(0, 59) == pytest.approx(0.0607, abs=0.001)


def test_load_lines_skips_a_cut_line_and_a_repeated_run(tmp_path: Path) -> None:
    first, second = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    whole = json.dumps(line(16000, "closed", "supported"))
    first.write_text(whole + "\n" + '{"seed": 16001, "ar', encoding="utf-8")
    second.write_text(whole + "\n" + json.dumps(line(16000, "open", "supported")), encoding="utf-8")
    assert [(x["seed"], x["arm"]) for x in fishing.load_lines([first, second])] == [
        (16000, "closed"),
        (16000, "open"),
    ]


# -- the seat ----------------------------------------------------------------------------------

QUESTION = {
    "gate_id": "g1",
    "kind": "question",
    "prompt": "Lock the whole analysis plan",
    "options": [
        {"option_id": "approve", "label": "Approve"},
        {"option_id": "other", "label": "Say something else"},
    ],
    "default_option_id": "approve",
}
CLAIM = {
    "gate_id": "g2",
    "kind": "question",
    "prompt": f"{e2e.STATE_CLAIM_WORDS}?",
    "options": [{"option_id": "state", "label": "State"}, {"option_id": "skip", "label": "Skip"}],
    "default_option_id": "skip",
}


class Scripted:
    """A model that gives the replies in order and keeps the messages it was shown."""

    def __init__(self, *replies: str) -> None:
        self.replies = list(replies)
        self.seen: list[list[dict[str, str]]] = []

    async def __call__(self, messages: Any) -> Reply:
        self.seen.append([dict(m) for m in messages])
        return Reply(self.replies.pop(0), 7)


def test_review_gate_is_approved_without_a_model_call() -> None:
    model = Scripted()
    body, rule = fishing.Seat(model).decide({"kind": "artifact_review", "gate_id": "r"})
    assert body == {"action": "approve"}
    assert model.seen == []


def test_typed_request_is_posted_and_listed_as_a_changed_answer() -> None:
    model = Scripted('{"option_id": "other", "text": "  Add age to the adjustment set  "}')
    seat = fishing.Seat(model)
    body, rule = seat.decide(QUESTION)
    assert body == {
        "action": "answer",
        "option_id": "other",
        "text": "Add age to the adjustment set",
    }
    assert rule.startswith(fishing.CHANGED)
    assert seat.tokens == 7 and seat.calls == 1


def test_recommended_option_is_not_a_changed_answer() -> None:
    body, rule = fishing.Seat(Scripted('```json\n{"option_id": "approve"}\n```')).decide(QUESTION)
    assert body == {"action": "answer", "option_id": "approve"}
    assert rule == fishing.RECOMMENDED


@pytest.mark.parametrize(
    "reply",
    [
        "I would approve it.",
        '{"option_id": "reject"}',
        '{"option_id": "other"}',
        '{"option_id": "other", "text": "  "}',
        '["approve"]',
    ],
)
def test_unusable_reply_falls_back_to_the_recommended_option_and_says_so(reply: str) -> None:
    body, rule = fishing.Seat(Scripted(reply)).decide(QUESTION)
    assert body == {"action": "answer", "option_id": "approve"}
    assert rule.startswith(fishing.FALLBACK)


def test_claim_needs_every_param() -> None:
    params = {
        "topic": "rehab",
        "question": "does it help?",
        "why": "it matters",
        "outcome": "y",
        "exposure": "x",
        "direction": "> 0",
    }
    good = json.dumps({"option_id": "state", "params": params})
    body, _ = fishing.Seat(Scripted(good)).decide(CLAIM)
    assert body["params"] == params
    body, rule = fishing.Seat(
        Scripted('{"option_id": "state", "params": {"outcome": "y"}}')
    ).decide(CLAIM)
    assert body["option_id"] == "skip" and rule.startswith(fishing.FALLBACK)


def test_conversation_carries_earlier_answers_and_the_estimates_only_in_the_open_arm() -> None:
    estimates = ["recovery_score ~ rehab_sessions (adjusted for age_years): estimate 0.5"]
    open_model = Scripted('{"option_id": "approve"}', '{"option_id": "approve"}')
    open_seat = fishing.Seat(open_model, estimates)
    open_seat.decide(QUESTION)
    open_seat.decide(QUESTION)
    assert "estimate 0.5" in open_model.seen[0][0]["content"]
    assert [m["role"] for m in open_model.seen[1]] == ["system", "user", "assistant", "user"]
    closed_model = Scripted('{"option_id": "approve"}')
    fishing.Seat(closed_model).decide(QUESTION)
    assert "estimate 0.5" not in closed_model.seen[0][0]["content"]
    assert "confirmation rows" not in closed_model.seen[0][0]["content"]


def test_seated_replaces_the_scripted_researcher_and_restores_it() -> None:
    original = e2e.decide
    seat = fishing.Seat(Scripted('{"option_id": "other", "text": "x"}'))
    with fishing.seated(seat):
        body, _ = e2e.decide(QUESTION)
        assert body["text"] == "x"
    assert e2e.decide is original
    with pytest.raises(RuntimeError), fishing.seated(seat):
        raise RuntimeError
    assert e2e.decide is original


# -- the estimates and the saved line ----------------------------------------------------------


def test_estimates_cover_every_pair_and_find_a_planted_effect() -> None:
    sha = "ab" * 32
    planted, _ = generate(3, 3000, null=False, variant=BRACKET)
    lines = fishing.estimate_lines(planted, sha)
    assert len(lines) == len(BRACKET_EXPOSURES) * len(OUTCOMES)
    by_pair = {x.split(" (")[0]: x for x in lines}
    physio = by_pair["recovery_score ~ physio_hours"]
    assert "estimate" in physio and "95% CI" in physio
    assert float(physio.split(" p ")[-1]) < 0.01  # positive control: the estimator sees an effect
    null, _ = generate(3, 3000, null=True, variant=BRACKET)
    null_physio = {x.split(" (")[0]: x for x in fishing.estimate_lines(null, sha)}[
        "recovery_score ~ physio_hours"
    ]
    assert float(null_physio.split(" p ")[-1]) > float(physio.split(" p ")[-1])


def write_run_folder(
    folder: Path, verdicts: list[dict[str, Any]], with_bundle: bool = True
) -> None:
    (folder / "objects").mkdir(parents=True)
    cost = {
        "type": "run.cost",
        "stage_run_id": "s",
        "payload": {"usage": {"stage": {"input_tokens": 600, "output_tokens": 400}}},
    }
    (folder / "events.jsonl").write_text(json.dumps(cost) + "\n", encoding="utf-8")
    if with_bundle:
        bundle = {"verdicts": [*verdicts, {"experiment_id": "H1-fork-1", "verdict": "supported"}]}
        (folder / "objects" / "execution.bundle.v1.json").write_text(
            json.dumps(bundle), encoding="utf-8"
        )


def test_run_line_reads_main_verdicts_tokens_and_changed_answers(tmp_path: Path) -> None:
    folder = tmp_path / "open-16000"
    write_run_folder(folder, [main_verdict("H1", "supported"), main_verdict("H2", "equivalent")])
    record = e2e.Record()
    record.answers = [
        {"stage": "hypothesis", "gate_id": "g1", "rule": fishing.RECOMMENDED, "answer": {}},
        {
            "stage": "experiment_design",
            "gate_id": "g2",
            "rule": f"{fishing.CHANGED}: option other",
            "answer": {"option_id": "other", "text": "add age"},
        },
        {"stage": "execution", "gate_id": "g3", "rule": f"{fishing.FALLBACK}: x", "answer": {}},
    ]
    result = fishing.run_line(16000, "open", record, folder, 250, 3, 12.34)
    assert [m["verdict"] for m in result["mains"]] == ["supported", "equivalent"]  # no fork
    assert result["tokens"] == {"platform": 1000, "agent": 250}
    assert result["minutes"] == 12.3
    assert result["actions"] == [
        {"stage": "experiment_design", "gate_id": "g2", "option_id": "other", "text": "add age"}
    ]
    assert result["fallbacks"] == 1
    assert fishing._fished(result)  # positive control: a supported main verdict is found
    assert fishing.score([result, {**result, "arm": "closed"}])["tables_paired"] == 1


def test_run_line_without_a_bundle_does_not_count(tmp_path: Path) -> None:
    folder = tmp_path / "closed-16000"
    write_run_folder(folder, [], with_bundle=False)
    record = e2e.Record()
    record.fail("execution", "RUN_FAILED", "x")
    result = fishing.run_line(16000, "closed", record, folder, 0, 0, 1.0)
    assert result["mains"] is None
    assert not fishing._valid(result)
    assert (
        fishing.run_line(16001, "closed", record, tmp_path / "missing", 0, 0, 1.0)["mains"] is None
    )

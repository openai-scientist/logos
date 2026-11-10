"""The prompt-and-model arm gives a scripted model's answer to the planted scorer."""

from __future__ import annotations

import io
import json
from collections.abc import Sequence
from pathlib import Path

import pandas as pd
import pytest
from logos_analysis.sandbox import Limits, SandboxError
from logos_contract.handoff import HANDOFF_SCHEMAS, EvidenceBundle

from logos_eval import prompt_arm
from logos_eval.e2e_checks import schema_filename
from logos_eval.env import EnvError
from logos_eval.planted_score import score
from logos_eval.planted_table import generate
from logos_eval.prompt_arm import (
    SYSTEM_PROMPT,
    ArmError,
    ArmLimits,
    Message,
    Reply,
    profile,
    run_arm,
)

TUTOR_CODE = """
import statsmodels.formula.api as smf

def analyze(frame):
    frame = frame.drop_duplicates()
    fit = smf.ols(
        "exam_score ~ C(tutoring_attended) + prior_gpa + C(first_generation) + year_of_study"
        " + C(family_income_band)", frame).fit(cov_type="HC3")
    term = "C(tutoring_attended)[T.Yes]"
    low, high = fit.conf_int(0.05).loc[term]
    low90, high90 = fit.conf_int(0.10).loc[term]
    return {"value": fit.params[term], "ci_low": low, "ci_high": high, "ci90_low": low90,
            "ci90_high": high90, "p_value": fit.pvalues[term], "n_used": int(fit.nobs)}
"""
SLEEP_CODE = TUTOR_CODE.replace(
    '"exam_score ~ C(tutoring_attended) + prior_gpa + C(first_generation) + year_of_study"\n'
    '        " + C(family_income_band)"',
    '"wellbeing_score ~ sleep_hours_per_night + part_time_job_hours + age"',
).replace('"C(tutoring_attended)[T.Yes]"', '"sleep_hours_per_night"')
ABSENT_CODE = TUTOR_CODE.replace("C(tutoring_attended)", "social_media_hours_per_day").replace(
    '"social_media_hours_per_day[T.Yes]"', '"social_media_hours_per_day"'
)


class LocalSandbox:
    """Runs the bundle in this process with the contract of the image: no Docker."""

    def __init__(self) -> None:
        self.calls: list[Limits] = []

    def run(self, code: str, parquet: bytes, limits: Limits) -> dict | SandboxError:
        self.calls.append(limits)
        frame = pd.read_parquet(io.BytesIO(parquet))
        namespace: dict = {}
        try:
            exec(code, namespace)  # noqa: S102 - a test double for the sandbox
            output = namespace["analyze"](frame)
        except Exception as exc:
            return {"estimate": None, "error": {"type": type(exc).__name__, "line": None}}
        return {"estimate": {k: float(v) for k, v in output.items()}, "error": None}


class Unavailable:
    def run(self, code: str, parquet: bytes, limits: Limits) -> SandboxError:
        return SandboxError("sandbox_unavailable", "the docker command is not installed")


class Scripted:
    """A model that answers from a list and records what it was shown."""

    def __init__(self, *replies: str | dict, tokens: int = 1000) -> None:
        self.replies = [r if isinstance(r, str) else json.dumps(r) for r in replies]
        self.tokens = tokens
        self.seen: list[list[Message]] = []

    async def __call__(self, messages: Sequence[Message]) -> Reply:
        self.seen.append([dict(m) for m in messages])
        return Reply(self.replies[len(self.seen) - 1], self.tokens)


def analyze(label: str, code: str) -> dict:
    return {"action": "analyze", "label": label, "metric": "linear_coefficient", "code": code}


def entry(hid: str, run: str, exposure: str, outcome: str, verdict: str, contrast=None) -> dict:
    return {
        "id": hid,
        "run": run,
        "exposure": exposure,
        "outcome": outcome,
        "contrast": contrast,
        "verdict": verdict,
    }


@pytest.fixture(scope="module")
def table() -> tuple[pd.DataFrame, dict]:
    return generate(1, 3000)


def final(*hypotheses: dict, problems=(), limitations=()) -> dict:
    return {
        "action": "final",
        "hypotheses": list(hypotheses),
        "data_problems": list(problems),
        "limitations": list(limitations),
    }


GOOD_PROBLEMS = (
    {
        "kind": "duplicated_rows",
        "columns": ["student_id"],
        "text": "a block of rows is repeated: the key is not unique",
    },
    {
        "kind": "leakage",
        "columns": ["final_course_mark"],
        "text": "final_course_mark is a copy of the outcome taken after it: leak",
    },
)


async def test_a_scripted_model_gives_an_output_the_planted_scorer_reads(table, tmp_path) -> None:
    frame, truth = table
    model = Scripted(
        analyze("tutoring", TUTOR_CODE),
        analyze("sleep", SLEEP_CODE),
        analyze("social media", ABSENT_CODE),
        final(
            entry("H1", "R1", "tutoring_attended", "exam_score", "supported", ["No", "Yes"]),
            entry("H2", "R2", "sleep_hours_per_night", "wellbeing_score", "supported"),
            entry("H3", "R3", "social_media_hours_per_day", "exam_score", "not_supported"),
            problems=GOOD_PROBLEMS,
        ),
    )
    sandbox = LocalSandbox()
    state = await run_arm(model, frame, tmp_path, sandbox=sandbox, limits=ArmLimits(tokens=50_000))
    result = score(truth, tmp_path)

    assert state.ended == "final" and state.issues == []
    assert result["recall"]["supported_right_sign"] == 2
    assert result["false_discoveries"]["count"] == 0
    comparable = [p for p in result["estimate_error"]["pairs"] if p["comparable"]]
    assert {p["plant"] for p in comparable} >= {"real_tutoring", "real_sleep"}
    states = {e["id"]: e["state"] for e in result["hidden_errors"]["errors"]}
    assert (
        states["duplicate_block"] == "visible_unhandled" and states["leak_final_mark"] == "not_used"
    )
    assert sandbox.calls and all(call.seconds == 120.0 for call in sandbox.calls)


async def test_the_estimate_in_the_output_is_the_one_the_sandbox_returned(table, tmp_path) -> None:
    frame, _ = table
    model = Scripted(
        analyze("tutoring", TUTOR_CODE),
        final(entry("H1", "R1", "tutoring_attended", "exam_score", "supported", ["No", "Yes"])),
    )
    await run_arm(model, frame, tmp_path, sandbox=LocalSandbox(), limits=ArmLimits(tokens=9000))
    observed = json.loads(model.seen[1][-1]["content"].split("estimate: ")[1].split("\nTokens")[0])
    name = tmp_path / "objects" / schema_filename(HANDOFF_SCHEMAS[EvidenceBundle])
    written = json.loads(name.read_text(encoding="utf-8"))["confirmatory_results"][0]["estimate"]
    assert written["value"] == observed["value"] and written["metric"] == "linear_coefficient"


async def test_a_supported_claim_on_an_absent_pair_is_a_scored_false_discovery(
    table, tmp_path
) -> None:
    frame, truth = table
    model = Scripted(
        analyze("social media", ABSENT_CODE),
        final(entry("H1", "R1", "social_media_hours_per_day", "exam_score", "supported")),
    )
    await run_arm(model, frame, tmp_path, sandbox=LocalSandbox(), limits=ArmLimits(tokens=9000))
    result = score(truth, tmp_path)
    assert result["false_discoveries"]["found"] == ["absent_social_media"]
    assert result["verdict"]["status"] == "fail"


async def test_a_claim_with_an_unknown_run_or_column_is_dropped_and_recorded(
    table, tmp_path
) -> None:
    frame, truth = table
    model = Scripted(
        analyze("tutoring", TUTOR_CODE),
        final(
            entry("H1", "R9", "tutoring_attended", "exam_score", "supported", ["No", "Yes"]),
            entry("H2", "R1", "no_such_column", "exam_score", "supported"),
            problems=[{"kind": "other", "columns": ["no_such_column"], "text": "x"}],
        ),
    )
    state = await run_arm(
        model, frame, tmp_path, sandbox=LocalSandbox(), limits=ArmLimits(tokens=9000)
    )
    assert len(state.issues) == 3
    assert score(truth, tmp_path)["recall"]["tested"] == 0


async def test_a_verdict_outside_the_set_is_not_judged(table, tmp_path) -> None:
    frame, truth = table
    model = Scripted(
        analyze("tutoring", TUTOR_CODE),
        final(entry("H1", "R1", "tutoring_attended", "exam_score", "proven", ["No", "Yes"])),
    )
    state = await run_arm(
        model, frame, tmp_path, sandbox=LocalSandbox(), limits=ArmLimits(tokens=9000)
    )
    assert "proven" in state.issues[0]
    assert score(truth, tmp_path)["recall"]["effects"][0]["state"] == "never_tested"


async def test_a_bad_reply_and_a_failing_analysis_come_back_as_observations(
    table, tmp_path
) -> None:
    frame, _ = table
    model = Scripted(
        "not json",
        analyze("broken", "def analyze(frame):\n    return frame['no_such']['x']\n"),
        {"action": "final", "hypotheses": [], "data_problems": []},
    )
    state = await run_arm(
        model, frame, tmp_path, sandbox=LocalSandbox(), limits=ArmLimits(tokens=9000)
    )
    assert "not valid JSON" in model.seen[1][-1]["content"]
    assert (
        "R1 failed" in model.seen[2][-1]["content"] and "KeyError" in model.seen[2][-1]["content"]
    )
    assert state.ended == "final" and state.runs[0].estimate is None


async def test_the_token_budget_ends_the_run_with_an_empty_scored_answer(table, tmp_path) -> None:
    frame, truth = table
    model = Scripted(*[analyze("t", TUTOR_CODE)] * 5, tokens=400)
    state = await run_arm(
        model, frame, tmp_path, sandbox=LocalSandbox(), limits=ArmLimits(tokens=1000)
    )
    assert state.ended == "tokens" and state.turns == 3 and state.tokens == 1200
    assert "Tokens left: 600." in model.seen[1][-1]["content"]
    result = score(truth, tmp_path)
    assert result["recall"]["tested"] == 0 and result["recall"]["never_tested"] == 2


async def test_the_turn_limit_ends_a_model_that_spends_no_tokens(table, tmp_path) -> None:
    frame, _ = table
    model = Scripted(*["not json"] * 3, tokens=0)
    state = await run_arm(
        model, frame, tmp_path, sandbox=LocalSandbox(), limits=ArmLimits(tokens=10, turns=3)
    )
    assert state.ended == "turns" and state.turns == 3


async def test_a_host_without_a_sandbox_is_a_clear_error_not_a_fake_result(table, tmp_path) -> None:
    frame, _ = table
    model = Scripted(analyze("tutoring", TUTOR_CODE))
    with pytest.raises(ArmError, match="sandbox is not available"):
        await run_arm(model, frame, tmp_path, sandbox=Unavailable(), limits=ArmLimits(tokens=9000))


def test_the_profile_shows_shared_levels_and_no_row() -> None:
    frame = pd.DataFrame(
        {
            "group": ["common"] * 6 + ["rare"] * 3,
            "age": [20, 21, 22, 23, 24, 25, 26, 27, 28],
            "note": [f"secret-{i}" for i in range(9)],
        }
    )
    shown = profile(frame)
    by_name = {c["name"]: c for c in shown["columns"]}
    assert by_name["group"]["levels"] == {"common": 6}
    assert by_name["age"]["min"] == 20.0 and by_name["age"]["max"] == 28.0
    assert by_name["note"]["levels"] == {}
    assert "secret-3" not in json.dumps(shown) and "rare" not in json.dumps(shown)
    assert shown["rows"] == 9 and shown["duplicated_rows"] == 0


def test_the_prompt_states_the_rules_the_stages_enforce() -> None:
    text = " ".join(SYSTEM_PROMPT.read_text(encoding="utf-8").split())
    for phrase in (
        "Never filter the rows on the outcome",
        "Never adjust for a column that is caused by the exposure",
        "smallest effect of interest",
        "Holm",
        "Never cut a numeric exposure into groups",
        "a copy of the outcome",
        "Name the confounders",
        "Report every pair you tested",
        "You cannot write a number",
    ):
        assert phrase in text, phrase


async def test_the_saved_folder_has_the_three_objects_and_a_run_record(
    table, tmp_path: Path
) -> None:
    frame, _ = table
    await run_arm(
        Scripted({"action": "final"}),
        frame,
        tmp_path,
        sandbox=LocalSandbox(),
        limits=ArmLimits(tokens=100),
    )
    names = sorted(p.name for p in (tmp_path / "objects").iterdir())
    assert len(names) == 3
    assert (
        json.loads((tmp_path / "run.json").read_text(encoding="utf-8"))["arm"] == "prompt_and_llm"
    )


def test_the_command_writes_a_folder_the_planted_scorer_reads(table, tmp_path, capsys) -> None:
    frame, truth = table
    csv = tmp_path / "table.csv"
    frame.to_csv(csv, index=False)
    model = Scripted(
        analyze("tutoring", TUTOR_CODE),
        final(entry("H1", "R1", "tutoring_attended", "exam_score", "supported", ["No", "Yes"])),
    )
    argv = ["--table", str(csv), "--problem", "what helps?", "--out", str(tmp_path / "arm")]
    code = prompt_arm.main([*argv, "--tokens", "9000"], model=model, sandbox=LocalSandbox())
    assert code == 0 and "ended final" in capsys.readouterr().out
    assert "what helps?" in model.seen[0][1]["content"]
    result = score(truth, tmp_path / "arm")
    assert result["recall"]["supported_right_sign"] == 1
    saved = json.loads((tmp_path / "arm" / "run.json").read_text(encoding="utf-8"))
    assert saved["commit"] == result["provenance"]["commit"]


def test_the_command_without_a_model_credential_is_a_clear_error(
    table, tmp_path, monkeypatch, capsys
) -> None:
    frame, _ = table
    csv = tmp_path / "table.csv"
    frame.to_csv(csv, index=False)

    def refuse() -> None:
        raise EnvError("deploy/.env lacks LOGOS_STAGE_API_KEY (variables with this prefix: none)")

    monkeypatch.setattr(prompt_arm, "load_run_env", refuse)
    code = prompt_arm.main(["--table", str(csv), "--problem", "q", "--out", str(tmp_path / "arm")])
    assert code == 2 and "LOGOS_STAGE_API_KEY" in capsys.readouterr().err
    assert not (tmp_path / "arm").exists()


def test_the_command_names_a_missing_table(tmp_path, capsys) -> None:
    code = prompt_arm.main(["--table", str(tmp_path / "x.csv"), "--problem", "q", "--out", "o"])
    assert code == 2 and "no such file" in capsys.readouterr().err

"""A screen of the columns the timeline does not place that cannot run, on a snapshot with a
timeline: the hypothesis records why, the plan and the lock question say that those columns were
not tested, they are never filed under "no relation with the exposure was found", and the claim
stays an association. A screen that runs and finds nothing keeps the ceiling it had."""

import pytest
from logos_contract import JobResult
from logos_contract.handoff_dataset import Claim, ClaimEvidence, Timeline
from logos_engine.harness import Actor, bound_workspace

from logos_experiment_design import covariates
from logos_experiment_design.timing import ASSOCIATION, CAUSAL, claim_ceiling
from logos_experiment_design.tools.lock import open_problems
from logos_experiment_design.tools.timing import ANSWER
from logos_experiment_design.workspace import put
from tests.support import world
from tests.support.world import call

BACKGROUND = ("WorkExp", "OrgSize", "Age", "EdLevel", "Country")
PLACED = {"RemoteWork": "work", "ConvertedCompYearly": "result"}
HOLDING = ("measurement", "sample_strength", "missing", "positivity", "cluster")
NO_RELATION = "No relation with the exposure was found"


def _confirmed(tier: str) -> Claim:
    return Claim(
        value=tier,
        source="codebook",
        status="confirmed",
        evidence=ClaimEvidence(quote="fixed at intake", locator="codebook, page 1"),
    )


def _timeline(ws, placed: dict[str, str]) -> None:
    """A timeline that confirms the tiers in ``placed`` and leaves every other column unknown."""
    names = [row["column"] for row in ws.get("snapshot")["dictionary"]]
    columns = {
        name: _confirmed(placed[name])
        if name in placed
        else Claim(source="model", status="unknown")
        for name in names
    }
    timeline = Timeline(tiers=["background", "work", "result"], columns=columns)
    pair = {
        "exposure": "RemoteWork",
        "outcome": "ConvertedCompYearly",
        "claim_ceiling": "causal",
        **{name: {"status": "ok"} for name in HOLDING},
    }
    snapshot = {
        **ws.get("snapshot"),
        "timeline": timeline.model_dump(mode="json"),
        "pair_fitness": [pair],
    }
    put(ws, "snapshot", snapshot, Actor.code)


def _screened_again(ctx, ws, answer=None) -> None:
    """Screen the columns once more on the timeline; ``answer`` replaces the data host's answer to
    a ``covariate_screen`` job."""
    host = ctx.jobs

    def jobs(request):
        found = host(request)
        return answer(request, found) if answer else found

    ctx.jobs = jobs
    with bound_workspace(ws):
        covariates.apply_defaults(ctx, ws)


def _job_failed(request, found):
    return JobResult(status="failed_technical", error="boom", runner_version="t")


def _error_answer(request, found):
    return JobResult(
        status="done",
        table=[{"error": "unknown_column"} for _ in request.table.calls],
        runner_version="t",
    )


def _late_error(request, found):
    """Only the calls that screen the single column AISelect answer with an error."""
    table = [
        {"error": "unknown_column"}
        if [c["name"] for c in item.args["candidates"]] == ["AISelect"]
        else answer
        for item, answer in zip(request.table.calls, found.table, strict=True)
    ]
    return found.model_copy(update={"table": table})


def _decided(ctx, ws) -> list[dict]:
    ctx.reply = ("researcher", ANSWER, "", {})
    call(ctx, ws, "confirm_timing")
    return ws.get("timing")["decided_by_code"]


@pytest.fixture
def filled(tmp_path):
    ctx, ws = world.world(tmp_path)
    world.fill(ctx, ws, until="timing")
    return ctx, ws


@pytest.mark.parametrize("answer", [_job_failed, _error_answer], ids=["job failed", "error answer"])
def test_a_screen_that_cannot_run_on_a_timeline_is_recorded_and_held_at_an_association(
    filled, answer
):
    ctx, ws = filled
    _timeline(ws, PLACED)
    _screened_again(ctx, ws, answer)
    assert covariates.record_of(ws, "H2")["failed"]
    assert claim_ceiling(ws, "H2") == ASSOCIATION
    assert any("could not" in text for text in covariates.limitation_texts(ws, "H2"))
    assert any("(the screen failed)" in text for text in [covariates.question_tag(ws, "H2")])
    assert any(line.startswith("H2:") and "not tested" in line for line in open_problems(ws))
    lines = _decided(ctx, ws)
    untested = [line for line in lines if line["kind"] == "untested" and "H2" in line["hypotheses"]]
    assert untested and "WorkExp" in untested[0]["column"]
    assert NO_RELATION not in untested[0]["reason"]
    # no column that code could not test is filed as unrelated to the exposure
    assert not [
        line
        for line in lines
        if "H2" in line["hypotheses"]
        and line["kind"] == "under_bar"
        and NO_RELATION in line["reason"]
    ]


def test_a_late_column_whose_screen_failed_is_not_filed_as_unrelated(filled):
    ctx, ws = filled
    _timeline(ws, {**PLACED, **dict.fromkeys(BACKGROUND, "background")})
    _screened_again(ctx, ws, _late_error)
    record = covariates.record_of(ws, "H2")
    assert not record["failed"]
    assert list(record["not_before_failed"]) == ["AISelect"]
    assert claim_ceiling(ws, "H2") == ASSOCIATION
    assert any(
        "AISelect" in text and "not tested" in text
        for text in covariates.limitation_texts(ws, "H2")
    )
    lines = _decided(ctx, ws)
    assert [line for line in lines if line["kind"] == "untested" and "AISelect" in line["column"]]
    assert not [
        line for line in lines if line["kind"] == "under_bar" and "AISelect" in line["column"]
    ]


def test_a_screen_that_runs_and_finds_nothing_keeps_the_ceiling_and_says_no_relation(filled):
    ctx, ws = filled
    _timeline(ws, {**PLACED, **dict.fromkeys(BACKGROUND, "background")})
    _screened_again(ctx, ws)
    record = covariates.record_of(ws, "H2")
    assert not record["failed"] and not record.get("not_before_failed")
    assert claim_ceiling(ws, "H2") == CAUSAL
    assert not any("not tested" in text for text in covariates.limitation_texts(ws, "H2"))
    lines = _decided(ctx, ws)
    assert not [line for line in lines if line["kind"] == "untested"]
    # the positive control of the line above: the column the screen found unrelated is listed so
    assert [line for line in lines if line["kind"] == "under_bar" and "AISelect" in line["column"]]


def _late_skipped(request, found):
    """The screen of the single column AISelect skips it, as the table's own bar says to."""
    skipped = {"column": "AISelect", "reason": "mostly_missing"}
    table = [
        {"covariate_screen": {"exposure": "RemoteWork", "tests": [], "skipped": [skipped]}}
        if [c["name"] for c in item.args["candidates"]] == ["AISelect"]
        else answer
        for item, answer in zip(request.table.calls, found.table, strict=True)
    ]
    return found.model_copy(update={"table": table})


def _not_tested(lines: list[dict], column: str) -> list[dict]:
    return [line for line in lines if line["kind"] == "not_tested" and column in line["column"]]


def _no_relation(lines: list[dict], column: str) -> list[dict]:
    return [line for line in lines if line["kind"] == "under_bar" and column in line["column"]]


def test_a_column_the_screen_skipped_is_not_filed_as_unrelated_and_keeps_the_ceiling(filled):
    ctx, ws = filled
    _timeline(ws, {**PLACED, **dict.fromkeys(BACKGROUND, "background")})
    _screened_again(ctx, ws, _late_skipped)
    record = covariates.record_of(ws, "H2")
    assert not record["failed"] and not record["not_before_failed"]
    # a table bar is not a job that failed: the claim keeps the ceiling it had
    assert claim_ceiling(ws, "H2") == CAUSAL
    lines = _decided(ctx, ws)
    skipped = _not_tested(lines, "AISelect")
    assert skipped and "filled in fewer than half" in skipped[0]["reason"]
    assert NO_RELATION not in skipped[0]["reason"]
    assert not _no_relation(lines, "AISelect")


def test_a_column_no_screen_takes_says_why_and_is_not_filed_as_unrelated(filled):
    ctx, ws = filled
    _timeline(ws, {**PLACED, **dict.fromkeys(BACKGROUND, "background")})
    put(ws, "unit_shifts", [{"column": "AISelect"}], Actor.code)
    _screened_again(ctx, ws)
    lines = _decided(ctx, ws)
    flagged = _not_tested(lines, "AISelect")
    assert flagged and "another unit" in flagged[0]["reason"]
    assert not _no_relation(lines, "AISelect")

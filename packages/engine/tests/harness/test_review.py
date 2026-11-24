from logos_contract.base import Severity

from logos_engine import StageCapReached
from logos_engine.harness import Actor, HarnessFinding, Reviewer, Verification, review_loop
from logos_engine.harness.review import REVIEWERS_FAILED, Revision


def _finding(**changes) -> HarnessFinding:
    values = {
        "category": "logic",
        "severity": Severity.blocking,
        "anchor": "plan.steps",
        "evidence": "step 2 has no input",
        "failure_scenario": "the step cannot run",
        "fix": "name the input",
    }
    return HarnessFinding(**{**values, **changes})


async def _confirm(ctx, finding):
    return Verification.confirmed


def _reviewer(make, verify=_confirm) -> Reviewer:
    async def review(ctx, obj):
        return make()

    return Reviewer("r", frozenset({"logic"}), review, verify)


def _always_blocking() -> Reviewer:
    """A blocking finding every round; each round brings a new computed fact."""
    rounds = []

    def make():
        rounds.append(1)
        return [_finding(computed_fact=f"fact {len(rounds)}")]

    return _reviewer(make)


async def _fix_all(findings):
    return Revision(frozenset({"steps"}))


async def test_loop_stops_after_two_rounds_with_known_risks(ctx, ws):
    out = await review_loop(ctx, "plan", ws, [_always_blocking()], _fix_all, max_rounds=2)
    assert out.rounds == 2 and len(out.known_risks) == 1


async def test_only_confirmed_blocking_findings_reach_the_fixer(ctx, ws):
    async def plausible(ctx, finding):
        return Verification.plausible

    sent: list[list[HarnessFinding]] = []

    async def fix(findings):
        sent.append(findings)
        return Revision(frozenset())

    reviewer = _reviewer(lambda: [_finding(), _finding(severity=Severity.major)], plausible)
    out = await review_loop(ctx, "plan", ws, [reviewer], fix)
    assert sent == [] and out.known_risks == [] and out.rounds == 1

    reviewer = _reviewer(lambda: [_finding(), _finding(severity=Severity.major)])
    await review_loop(ctx, "plan", ws, [reviewer], fix, max_rounds=1)
    await review_loop(ctx, "plan", ws, [reviewer], fix, max_rounds=2)
    assert [f.severity for f in sent[0]] == [Severity.blocking]


async def test_a_stop_inside_the_fix_makes_the_pending_blocking_findings_known_risks(ctx, ws):
    async def fix_that_stops(findings):
        raise StageCapReached("the stage token cap")

    out = await review_loop(ctx, "plan", ws, [_reviewer(lambda: [_finding()])], fix_that_stops)
    assert out.stopped == "the stage token cap" and out.rounds == 1
    assert [f.anchor for f in out.known_risks] == ["plan.steps"]
    assert len(out.findings) == 1


async def test_a_reviewer_failing_in_round_two_leaves_the_repaired_finding_a_known_risk(ctx, ws):
    calls = []

    async def review(ctx, obj):
        calls.append(1)
        if len(calls) > 1:
            ws.put(REVIEWERS_FAILED, {"r": "no readable answer"}, Actor.code)
            return []
        return [_finding()]

    reviewer = Reviewer("r", frozenset({"logic"}), review, _confirm)
    out = await review_loop(ctx, "plan", ws, [reviewer], _fix_all)
    assert out.rounds == 2 and out.stopped is None
    assert [f.anchor for f in out.known_risks] == ["plan.steps"]
    assert ws.get(REVIEWERS_FAILED) == {"r": "no readable answer"}

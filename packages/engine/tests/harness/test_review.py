from logos_contract.base import Severity

from logos_engine import StageCapReached
from logos_engine.harness import Actor, HarnessFinding, Reviewer, Verification, review_loop
from logos_engine.harness.review import REVIEWERS_FAILED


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


async def _fix_nothing(findings):
    return set()


async def _fix_all(findings):
    return {"steps"}


async def _fix_other_field(findings):
    return {"owner"}


async def test_loop_stops_after_two_rounds_with_known_risks(ctx, ws):
    out = await review_loop(ctx, "plan", ws, [_always_blocking()], _fix_all, max_rounds=2)
    assert out.rounds == 2 and len(out.known_risks) == 1


async def test_a_fix_that_changes_nothing_ends_the_loop_with_known_risks(ctx, ws):
    out = await review_loop(ctx, "plan", ws, [_always_blocking()], _fix_nothing, max_rounds=2)
    assert out.rounds == 1 and len(out.known_risks) == 1


async def test_finding_without_evidence_is_dropped(ctx, ws):
    reviewer = _reviewer(lambda: [_finding(evidence=" ")])
    out = await review_loop(ctx, "plan", ws, [reviewer], _fix_all)
    assert out.findings == [] and out.rounds == 1


async def test_finding_without_anchor_is_dropped(ctx, ws):
    out = await review_loop(ctx, "plan", ws, [_reviewer(lambda: [_finding(anchor="")])], _fix_all)
    assert out.findings == []


async def test_finding_outside_the_taxonomy_is_dropped(ctx, ws):
    reviewer = _reviewer(lambda: [_finding(category="style")])
    out = await review_loop(ctx, "plan", ws, [reviewer], _fix_all)
    assert out.findings == []


async def test_repeat_on_unchanged_field_without_new_fact_is_dropped(ctx, ws):
    reviewer = _reviewer(lambda: [_finding(computed_fact="n=4")])
    out = await review_loop(ctx, "plan", ws, [reviewer], _fix_other_field)
    assert out.rounds == 2 and len(out.findings) == 1
    assert len(out.known_risks) == 1


async def test_repeat_on_a_changed_field_is_kept(ctx, ws):
    out = await review_loop(ctx, "plan", ws, [_reviewer(lambda: [_finding()])], _fix_all)
    assert out.rounds == 2 and len(out.known_risks) == 1


async def test_only_confirmed_blocking_findings_reach_the_fixer(ctx, ws):
    async def plausible(ctx, finding):
        return Verification.plausible

    sent: list[list[HarnessFinding]] = []

    async def fix(findings):
        sent.append(findings)
        return set()

    reviewer = _reviewer(lambda: [_finding(), _finding(severity=Severity.major)], plausible)
    out = await review_loop(ctx, "plan", ws, [reviewer], fix)
    assert sent == [] and out.known_risks == [] and out.rounds == 1

    reviewer = _reviewer(lambda: [_finding(), _finding(severity=Severity.major)])
    await review_loop(ctx, "plan", ws, [reviewer], fix, max_rounds=1)
    await review_loop(ctx, "plan", ws, [reviewer], fix, max_rounds=2)
    assert [f.severity for f in sent[0]] == [Severity.blocking]


async def test_a_round_is_emitted_as_a_review_activity(ctx, ws):
    await review_loop(ctx, "plan", ws, [_reviewer(lambda: [])], _fix_all)
    assert [name for name, _ in ctx.emitted] == ["toy.review"]


async def test_a_fix_that_changes_nothing_leaves_a_known_risk(ctx, ws):
    reviewer = _reviewer(lambda: [_finding()])
    out = await review_loop(ctx, "plan", ws, [reviewer], _fix_nothing)
    assert [f.anchor for f in out.known_risks] == ["plan.steps"]
    assert len(out.known_risks) == 1


async def test_a_fix_that_changes_the_field_lets_the_next_round_decide(ctx, ws):
    rounds = []

    def make():
        rounds.append(1)
        return [_finding()] if len(rounds) == 1 else []

    out = await review_loop(ctx, "plan", ws, [_reviewer(make)], _fix_all)
    assert out.rounds == 2 and out.known_risks == []


def _stopping() -> Reviewer:
    async def review(ctx, obj):
        raise StageCapReached("the stage token cap")

    return Reviewer("stopper", frozenset({"logic"}), review, _confirm)


async def test_a_stop_in_a_later_reviewer_keeps_the_findings_of_the_first(ctx, ws):
    first = _reviewer(lambda: [_finding(), _finding(severity=Severity.major, anchor="plan.owner")])
    out = await review_loop(ctx, "plan", ws, [first, _stopping()], _fix_all)
    assert out.stopped == "the stage token cap"
    assert [f.anchor for f in out.findings] == ["plan.steps", "plan.owner"]
    assert [f.anchor for f in out.known_risks] == ["plan.steps"]  # only the blocking one


async def test_a_stop_in_round_two_keeps_the_findings_of_both_rounds(ctx, ws):
    calls = []

    async def stops_in_round_two(ctx, obj):
        calls.append(1)
        if len(calls) > 1:
            raise StageCapReached("the stage token cap")
        return []

    second = Reviewer("r2", frozenset({"logic"}), stops_in_round_two, _confirm)
    out = await review_loop(ctx, "plan", ws, [_always_blocking(), second], _fix_all)
    assert out.rounds == 2 and out.stopped is not None
    # round one's finding was repaired, but round two did not confirm it; both name the same
    # anchor and quote, so one known risk (the first) stands for them
    assert [f.computed_fact for f in out.findings] == ["fact 1", "fact 2"]
    assert [f.computed_fact for f in out.known_risks] == ["fact 1"]


async def test_a_stop_inside_the_fix_makes_the_pending_blocking_findings_known_risks(ctx, ws):
    async def fix_that_stops(findings):
        raise StageCapReached("the stage token cap")

    out = await review_loop(ctx, "plan", ws, [_reviewer(lambda: [_finding()])], fix_that_stops)
    assert out.stopped == "the stage token cap" and out.rounds == 1
    assert [f.anchor for f in out.known_risks] == ["plan.steps"]
    assert len(out.findings) == 1


async def test_a_stop_in_round_two_after_a_fix_leaves_the_repaired_finding_a_known_risk(ctx, ws):
    calls = []

    async def review(ctx, obj):
        calls.append(1)
        if len(calls) > 1:
            raise StageCapReached("the stage token cap")
        return [_finding()]

    reviewer = Reviewer("r", frozenset({"logic"}), review, _confirm)
    out = await review_loop(ctx, "plan", ws, [reviewer], _fix_all)
    assert out.rounds == 2 and out.stopped == "the stage token cap"
    assert [f.anchor for f in out.known_risks] == ["plan.steps"]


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


async def test_a_failure_of_round_one_does_not_hide_a_clean_round_two(ctx, ws):
    calls = []

    async def review(ctx, obj):
        calls.append(1)
        if len(calls) == 1:
            ws.put(REVIEWERS_FAILED, {"other": "no readable answer"}, Actor.code)
            return [_finding()]
        return []

    reviewer = Reviewer("r", frozenset({"logic"}), review, _confirm)
    out = await review_loop(ctx, "plan", ws, [reviewer], _fix_all)
    assert out.rounds == 2 and out.known_risks == []
    assert ws.get(REVIEWERS_FAILED) == {"other": "no readable answer"}


async def test_a_rerun_starts_without_the_failures_of_the_earlier_run(ctx, ws):
    ws.put(REVIEWERS_FAILED, {"old": "no readable answer"}, Actor.code)
    await review_loop(ctx, "plan", ws, [_reviewer(lambda: [])], _fix_all)
    assert not ws.get(REVIEWERS_FAILED)

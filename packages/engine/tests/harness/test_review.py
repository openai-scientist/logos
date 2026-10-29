from logos_contract.base import Severity

from logos_engine.harness import HarnessFinding, Reviewer, Verification, review_loop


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

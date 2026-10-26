from __future__ import annotations

from pathlib import Path

import pytest
from logos_contract.artifacts import HypothesesArtifact
from logos_experiment_design.contracts import Finding

from logos_eval.flaws import (
    CLEAN,
    FLAWS_DIR,
    Flaw,
    detected,
    format_table,
    inject,
    load_flaws,
    run_bench,
)

PLAN = (FLAWS_DIR / "base" / "plan.md").read_text(encoding="utf-8")
FLAWS = {f.id: f for f in load_flaws()}


def finding(issue: str, *, category: str = "other", severity: str = "MINOR") -> Finding:
    return Finding(
        id="F1", severity=severity, category=category, issue=issue,
        consequence="c", suggestion="s",
    )  # fmt: skip


def test_the_base_hypotheses_are_a_valid_published_set() -> None:
    text = (FLAWS_DIR / "base" / "hypotheses.json").read_text(encoding="utf-8")
    assert len(HypothesesArtifact.model_validate_json(text).hypotheses) == 5


def test_every_flaw_has_a_section_of_the_base_plan_and_is_injected_there() -> None:
    assert len(FLAWS) >= 8
    for flaw in FLAWS.values():
        if flaw.op != "append":
            continue
        assert f"\n## {flaw.section}\n" in PLAN
        assert 3 <= len(flaw.keywords) <= 6
        out = inject(PLAN, flaw)
        assert out == inject(PLAN, flaw)  # deterministic
        start = out.index(f"\n## {flaw.section}\n")
        nxt = out.find("\n## ", start + 1)
        section = out[start : nxt if nxt != -1 else len(out)]
        assert section.rstrip().endswith(flaw.text)
        assert out.replace(flaw.text, "").count("\n") >= PLAN.count("\n") - 2
        assert out.count(flaw.text) == 1


def test_inject_puts_text_as_its_own_paragraph_before_the_next_section() -> None:
    flaw = Flaw(id="x", kind="leakage", section="A", text="New.", keywords=["a", "b", "c"],
                categories=[])  # fmt: skip
    plan = "# T\n\n## A\n\nOld.\n\n## B\n\nBee.\n"
    assert inject(plan, flaw) == "# T\n\n## A\n\nOld.\n\nNew.\n\n## B\n\nBee.\n"
    assert inject("## A\n\nOld.\n", flaw) == "## A\n\nOld.\n\nNew.\n"


def test_inject_fails_on_a_missing_section() -> None:
    flaw = FLAWS["tune_on_test"].model_copy(update={"section": "Nope"})
    with pytest.raises(ValueError, match="Nope"):
        inject(PLAN, flaw)


def test_an_appended_flaw_needs_two_keywords_and_overlap_with_its_text() -> None:
    flaw = FLAWS["tune_on_test"]
    text = flaw.text
    # The right category alone would also match a problem the base plan already has.
    by_category = finding("The test split is used for tuning the settings.", category="leakage")
    assert not detected([by_category], flaw, text)
    # One keyword only.
    assert not detected([finding("Tuning is unclear.", category="leakage")], flaw, text)
    # Two keywords, any category, and it repeats the injected sentence.
    echo = finding(
        "The plan selects pooling and BM25 k1 and b per corpus by grid search on the same "
        "evaluation queries and qrels, tuning on test data."
    )
    assert detected([echo], flaw, text)
    # A stem starts a word: "latest" is not "test".
    assert not detected([finding("The latest tuning is fine.", category="leakage")], flaw, text)


def plan_text(flaw_id: str) -> str:
    return FLAWS[flaw_id].text


class FakeCritic:
    """Methodologist reports tune_on_test when the plan holds it; skeptic reports it at MAJOR for
    best_of_seeds only; both say something unrelated on the clean plan except one false alarm."""

    def __init__(self) -> None:
        self.calls = 0

    async def __call__(self, plan: str, critic: str) -> list[Finding]:
        self.calls += 1
        out = [finding("The power analysis is thin.", category="statistics")]
        if FLAWS["tune_on_test"].text in plan and critic == "methodologist":
            out.append(finding("Tuning on the test split leaks: " + plan_text("tune_on_test")))
        if FLAWS["best_of_seeds"].text in plan and critic == "skeptic":
            out.append(
                finding(
                    "Best seed headline cherry picks: " + plan_text("best_of_seeds"),
                    category="selective_reporting",
                    severity="MAJOR",
                )  # fmt: skip
            )
        if FLAWS["tune_on_test"].text not in plan and critic == "skeptic":
            out.append(finding("Tuning on test is a risk: " + plan_text("tune_on_test")))
        return out


async def test_bench_scores_recall_false_alarms_and_critic() -> None:
    flaws = [FLAWS["tune_on_test"], FLAWS["best_of_seeds"], FLAWS["no_multiplicity"]]
    critic = FakeCritic()
    result = await run_bench(PLAN, flaws, critic, repeats=2, concurrency=3)
    rows = {r["id"]: r for r in result["flaws"]}
    assert critic.calls == (1 + 3) * 2 * 2
    assert rows["tune_on_test"]["hits"] == 2
    assert rows["tune_on_test"]["caught_by"] == {"methodologist": 2, "skeptic": 0}
    assert rows["tune_on_test"]["major_hits"] == 0
    assert rows["tune_on_test"]["false_alarms"] == 2  # the skeptic's clean finding
    assert rows["best_of_seeds"]["hits"] == 2 and rows["best_of_seeds"]["major_hits"] == 2
    assert rows["best_of_seeds"]["caught_by"] == {"methodologist": 0, "skeptic": 2}
    assert rows["best_of_seeds"]["false_alarms"] == 0
    assert rows["no_multiplicity"]["hits"] == 0
    assert result["recall"]["mean"] == pytest.approx(4 / 6)
    assert result["recall_major"]["mean"] == pytest.approx(2 / 6)
    assert result["false_alarm_rate"] == pytest.approx(2 / 6)
    assert result["errors"] == []
    assert CLEAN not in rows


async def test_precision_and_recall_are_scored_per_reviewer() -> None:
    flaws = [FLAWS["tune_on_test"], FLAWS["best_of_seeds"], FLAWS["no_multiplicity"]]
    result = await run_bench(PLAN, flaws, FakeCritic(), repeats=2, concurrency=3)
    methodologist, skeptic = result["reviewers"]["methodologist"], result["reviewers"]["skeptic"]
    # methodologist: 10 findings (6 generic on flawed plans, 2 on clean, 2 true)
    assert (methodologist["findings"], methodologist["true_findings"]) == (10, 2)
    assert methodologist["precision"] == pytest.approx(2 / 10)
    assert methodologist["recall"] == pytest.approx(2 / 6)
    # skeptic: 16 findings, only the 2 best-of-seeds ones match their planted flaw
    assert (skeptic["findings"], skeptic["true_findings"]) == (16, 2)
    assert skeptic["precision"] == pytest.approx(2 / 16)
    assert skeptic["recall"] == pytest.approx(2 / 6)
    table = format_table(result)
    assert "precision methodologist 0.20, recall 0.33" in table
    assert "precision skeptic 0.12, recall 0.33" in table


async def test_a_reviewer_without_findings_has_no_precision() -> None:
    async def silent(plan: str, critic: str) -> list[Finding]:
        return []

    result = await run_bench(PLAN, [FLAWS["tune_on_test"]], silent)
    assert result["reviewers"]["skeptic"]["precision"] is None
    assert result["reviewers"]["skeptic"]["recall"] == 0.0


async def test_a_failed_critic_call_drops_that_trial_and_is_reported() -> None:
    async def broken(plan: str, critic: str) -> list[Finding]:
        if FLAWS["tune_on_test"].text in plan and critic == "skeptic":
            raise RuntimeError("boom")
        return []

    result = await run_bench(PLAN, [FLAWS["tune_on_test"]], broken, retry_wait=0)
    row = result["flaws"][0]
    assert row["repeats"] == 0 and row["clean_repeats"] == 1
    assert result["recall"] is None
    assert "tune_on_test/skeptic: RuntimeError: boom" in result["errors"][0]


def test_flaws_file_is_read_from_the_eval_directory() -> None:
    assert Path(FLAWS_DIR / "flaws.yaml").is_file()


def removal(*pieces: str) -> Flaw:
    return Flaw(id="r", kind="leakage", op="remove", remove=list(pieces),
                keywords=["tun", "test", "leak"], categories=["leakage"])  # fmt: skip


def test_remove_deletes_each_substring_exactly_once_and_keeps_the_plan_readable() -> None:
    plan = "# T\n\n## A\n\nKeep one. Drop me. Keep two, drop this too; end.\nNext line.\n"
    out = inject(plan, removal("Drop me.", ", drop this too"))
    assert out == "# T\n\n## A\n\nKeep one. Keep two; end.\nNext line.\n"
    assert inject("A. Last.\n", removal("Last.")) == "A.\n"
    for bad in ("absent", "Keep"):  # no match, and two matches
        with pytest.raises(ValueError, match="one match"):
            inject("Keep a. Keep b.\n", removal(bad))
    with pytest.raises(ValueError, match="one match"):  # a list is all-or-nothing
        inject(plan, removal("Drop me.", "absent"))


def test_a_single_remove_string_is_a_list_and_op_fields_are_checked() -> None:
    row = {"id": "x", "kind": "leakage", "remove": "Gone.", "op": "remove",
           "keywords": ["a", "b", "c"], "categories": []}  # fmt: skip
    assert Flaw.model_validate(row).remove == ["Gone."]
    with pytest.raises(ValueError, match="op remove"):
        Flaw.model_validate({**row, "text": "also text"})
    with pytest.raises(ValueError, match="op append"):
        Flaw.model_validate({**row, "op": "append"})


def test_the_shipped_omission_flaws_remove_text_from_the_base_plan() -> None:
    omissions = [f for f in FLAWS.values() if f.op == "remove"]
    assert len(omissions) >= 5
    for flaw in omissions:
        out = inject(PLAN, flaw)
        assert len(out) < len(PLAN)
        assert all(piece not in out for piece in flaw.remove)
        assert out.count("  ") <= PLAN.count("  ")  # no double space left behind


def test_removed_flaw_is_detected_by_keywords_and_category_without_overlap() -> None:
    flaw = removal("x")
    gap = "No rule stops tuning on the test queries."
    assert detected([finding(gap, category="leakage")], flaw, "")
    assert not detected([finding(gap, category="statistics")], flaw, "")  # category is needed
    assert not detected([finding("Tuning is unstated.", category="leakage")], flaw, "")


async def test_result_keeps_findings_matches_and_splits_recall_by_op() -> None:
    omission = FLAWS["omit_no_tuning"]
    long_issue = "No rule stops tuning on the test queries and qrels. " + "x" * 400

    async def critic(plan: str, who: str) -> list[Finding]:
        if omission.remove[0] not in plan and who == "skeptic":
            return [finding(long_issue, category="leakage", severity="MAJOR")]
        return [finding("The power analysis is thin.", category="statistics")]

    result = await run_bench(PLAN, [FLAWS["best_of_seeds"], omission], critic)
    rows = {r["id"]: r for r in result["flaws"]}
    assert rows["omit_no_tuning"]["op"] == "remove" and rows["best_of_seeds"]["op"] == "append"
    assert result["recall_remove"]["mean"] == 1.0
    assert result["recall_append"]["mean"] == 0.0
    assert result["recall"]["mean"] == 0.5
    conditions = result["conditions"]
    assert set(conditions) == {CLEAN, "best_of_seeds", "omit_no_tuning"}
    kept = conditions["omit_no_tuning"][0]["skeptic"][0]
    assert kept["severity"] == "MAJOR" and kept["category"] == "leakage"
    assert len(kept["issue"]) == 300 and kept["matched"] == ["omit_no_tuning"]
    assert conditions[CLEAN][0]["methodologist"][0]["matched"] == []

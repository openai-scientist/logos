"""The report of the package says what an id stands for (``execution.report_words``)."""

from management.workspace.execution.report_words import readable

DESIGN = "d15cd47d-a5d4-433a-be55-11055a16314f"
ONE = "hypothesis-d1feea390bfacb68"
TWO = "hypothesis-aaaaaaaaaaaaaaaa"
FULL = "Adding sleep will reduce prediction error by more than one millisecond in these records."


def _said(text: str, *members: str, items: dict[str, str] | None = None) -> str:
    return readable(
        text,
        members=[{"member": m, "design_id": DESIGN} for m in members],
        questions={DESIGN: FULL},
        items=items or {},
        columns=["sleep_hours"],
    )


def test_one_hypothesis_is_not_named_by_its_id():
    text = "\n".join(
        [
            f"Evidence ({DESIGN}/development/C3-C2): -8.064",
            "",
            f"_{ONE}_",
            "",
            f"| design | {ONE}: Adding sleep will reduce prediction error by more than one… | x |",
            f"| execution | {ONE} on the development rows | y |",
            f"| {ONE} | development | 384 |",
            f"- {ONE}: a check on sleep_hours",
            f"- A reviewer noted, on {ONE}: too strong",
            f"- A reviewer noted, on {DESIGN}: folds",
            "- A reviewer noted, on 47: zero",
            f"- #37 ({ONE}, development rows): why",
            f"**{ONE}** (the assistant's draft, accepted by the researcher unchanged): Yes.",
            f"- Design: `{DESIGN}`",
        ]
    )
    said = _said(text, ONE, items={f"{DESIGN}/development/C3-C2": "full minus smaller"})
    assert "hypothesis-" not in said
    assert "Evidence (full minus smaller): -8.064" in said
    assert f"| design | {FULL} | x |" in said
    assert "| The test on the development rows |" in said and "| The hypothesis | dev" in said
    assert "- A check on sleep_hours" in said
    assert "noted, on the hypothesis: too strong" in said and "noted, on the plan: folds" in said
    assert "noted, on the assistant's analysis #47: zero" in said
    assert "- #37 (development rows): why" in said
    assert "_The assistant's draft, accepted by the researcher unchanged:_ Yes." in said
    # the files of the package are named by the plan's id
    assert f"- Design: `{DESIGN}`" in said


def test_several_hypotheses_get_short_names():
    said = _said(f"| {ONE} | a |\n| {TWO} | b |", ONE, TWO)
    assert said == "| H1 | a |\n| H2 | b |"
    # the study's own names stay
    assert _said("| H1 | a |\n**H1** (the researcher's own words): x", "H1").startswith("| H1 |")


def test_a_code_of_a_check_is_said_in_words():
    said = _said(
        "- units_kept_together: a seal over rows that repeat a unit (person_id): rows of one unit "
        "are on both sides; seal by_group on the unit to confirm",
        ONE,
    )
    assert said.startswith("- rows with the same person_id are both in the rows kept aside")


def test_the_models_of_a_comparison_are_said_in_words() -> None:
    item = "random_forest minus linear_regression in mae, over 5 folds"
    text = readable(
        f"Evidence ({item}): 1.75\n| {item} | development |\n| development | linear_regression |\n"
        "See code/random_forest.py",
        members=[{"member": "H1", "design_id": "6f1c2a34-0000-4000-8000-000000000001"}],
        questions={},
        items={"6f1c2a34-0000-4000-8000-000000000001/primary/1": item},
    )
    assert text == (
        "Evidence (random forest minus linear regression in MAE, over 5 folds): 1.75\n"
        "| Random forest minus linear regression in MAE, over 5 folds | development |\n"
        "| development | Linear regression |\nSee code/random_forest.py"
    )

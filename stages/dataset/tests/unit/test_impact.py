"""What to know first: findings ranked by code, each with its own sentence and its consequence."""

from __future__ import annotations

from logos_contract.handoff_dataset import Finding

from logos_dataset import impact


def finding(check_id: str, columns: list[str], text: str = "a sentence", **more) -> Finding:
    counts = more.pop("counts", {"n_rows": 1000, "n_missing": 10})
    return Finding(
        id=f"screen:{check_id}:{columns}",
        check_id=check_id,
        category=more.pop("category", "plausibility"),
        columns=columns,
        counts=counts,
        text=text,
        **more,
    )


def test_a_finding_on_a_column_of_the_question_comes_before_a_larger_one_elsewhere():
    other = finding("value_completeness", ["other"], counts={"n_rows": 1000, "n_missing": 900})
    asked = finding("value_completeness", ["JobSat"], counts={"n_rows": 1000, "n_missing": 20})
    points = impact.key_points([other, asked], ["JobSat"], 5)
    assert [p["finding"] for p in points] == [asked.id, other.id]
    assert points[0]["touches_question"] and not points[1]["touches_question"]
    # positive control: with no column asked, the larger share comes first
    assert impact.key_points([other, asked], [], 5)[0]["finding"] == other.id


def test_a_finding_that_can_lower_the_claim_outranks_one_that_cannot_at_the_same_reach():
    plain = finding("rounding", ["JobSat"])
    lowering = finding("cluster_icc", ["JobSat"])
    first = impact.key_points([plain, lowering], ["JobSat"], 5)[0]
    assert first["finding"] == lowering.id and first["lowers_claim"]


def test_only_the_limit_is_kept_and_a_tie_keeps_the_order_of_the_findings():
    found = [finding("rounding", [f"c{i}"]) for i in range(4)]
    points = impact.key_points(found, [], 2)
    assert [p["finding"] for p in points] == [found[0].id, found[1].id]


def test_the_consequence_is_the_line_of_the_table_and_a_finding_without_one_has_none():
    assert (
        impact.key_points([finding("cluster_icc", ["a"])], [], 1)[0]["consequence"]
        == (impact.CONSEQUENCES["cluster_icc"])
    )
    assert impact.key_points([finding("rounding", ["a"])], [], 1)[0]["consequence"] == ""


def test_a_finding_with_no_sentence_is_not_a_point():
    assert impact.key_points([finding("rounding", ["a"], text="")], [], 5) == []


def test_a_withheld_count_leaves_the_share_out_and_a_point_names_its_finding():
    hidden = finding("rounding", ["a"], counts={"n_rows": 1000, "n_missing": None})
    [point] = impact.key_points([hidden], [], 1)
    assert point["share"] is None
    assert impact.lines([point]) == [f"- a sentence ({hidden.id})"]

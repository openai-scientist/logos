from logos_experiment_design.report.rehearsal import (
    PLAN_MAPPING,
    STROBE_ITEMS,
    rehearsal,
    rehearsal_problems,
)

from .plan_fixture import build_plan, edited

EXPECTED_ITEMS = [
    *("1a", "1b", "2", "3", "4", "5", "6a", "7", "8", "9", "10", "11"),
    *("12a", "12b", "12c", "12d", "12e", "13a", "13b", "13c", "14a", "14b", "15"),
    *("16a", "16b", "16c", "17", "18", "19", "20", "21", "22"),
]


def _by_item(result: dict) -> dict[str, dict]:
    return {row["item"]: row for row in result["strobe"]}


def test_strobe_items_cover_the_checklist() -> None:
    assert [item for item, _ in STROBE_ITEMS] == EXPECTED_ITEMS


def test_complete_plan_maps_plan_time_items_and_awaits_the_rest() -> None:
    result = rehearsal(build_plan())
    rows = _by_item(result)
    assert result["label"] == "rehearsal on the twin"
    assert set(rows) == set(EXPECTED_ITEMS)
    for item in PLAN_MAPPING:
        assert rows[item]["status"] == "mapped", item
        assert rows[item]["source"]
    for item in ("13b", "13c", "14a", "15", "16a", "17", "18", "20", "1a", "22"):
        assert rows[item]["status"] == "awaiting", item
    assert rows["16a"]["source"] == "the execution stage"
    assert rows["18"]["source"] == "the writing stage"
    assert rehearsal_problems(result, 3) == []


def test_figure_slots_list_main_before_supplement() -> None:
    plan = build_plan()
    result = rehearsal(plan)
    assert result["figure_slots"] == ["F1", "F2", "F3", "F4", "F5", "F6"]
    assert result["main_figure_count"] == 4


def test_table_shells_follow_the_plan() -> None:
    tables = {table["id"]: table for table in rehearsal(build_plan())["tables"]}
    assert tables["Table 1"]["columns"] == ["variable", "In-person", "Remote"]
    assert [row[0] for row in tables["Table 1"]["rows"]] == ["JobSat", "RemoteWork", "Age"]
    assert [row[0] for row in tables["Table 2"]["rows"]] == ["H1", "H2", "H3"]
    assert all(
        cell == "awaiting execution" for row in tables["Table 2"]["rows"] for cell in row[1:]
    )
    assert [row[:2] for row in tables["Table 3"]["rows"]] == [
        ["H1", "rank test"],
        ["H2", "rank test"],
        ["H3", "rank test"],
    ]


def test_empty_plan_field_is_a_problem_naming_the_item() -> None:
    plan = build_plan()
    hypotheses = [dict(item) for item in plan.hypotheses]
    hypotheses[1] = {**hypotheses[1], "estimand": {**hypotheses[1]["estimand"], "population": ""}}
    problems = rehearsal_problems(rehearsal(edited(plan, hypotheses=hypotheses)), 3)
    assert any("STROBE item 6a" in problem for problem in problems)


def test_missing_robustness_and_diagnosis_are_reported() -> None:
    plan = build_plan()
    problems = rehearsal_problems(
        rehearsal(edited(plan, robustness={}, design_diagnosis={"releases": [], "hypotheses": {}})),
        3,
    )
    joined = " ".join(problems)
    for item in ("9", "10", "12b", "12c", "12d", "12e"):
        assert f"STROBE item {item} " in joined


def test_missing_item_and_few_main_figures_are_problems() -> None:
    result = rehearsal(build_plan())
    result["strobe"] = [row for row in result["strobe"] if row["item"] != "19"]
    result["main_figure_count"] = 2
    problems = rehearsal_problems(result, 3)
    assert any("STROBE item 19 is missing" in problem for problem in problems)
    assert any("fewer than 3 main figure slots" in problem for problem in problems)


def test_the_figure_floor_is_the_one_given() -> None:
    result = rehearsal(build_plan())
    result["main_figure_count"] = 4
    assert rehearsal_problems(result, 4) == []
    assert any("fewer than 5 main figure slots" in p for p in rehearsal_problems(result, 5))

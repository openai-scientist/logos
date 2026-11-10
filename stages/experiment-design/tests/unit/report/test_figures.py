from logos_experiment_design.report.figures import figure_problems, figure_slots

from .plan_fixture import build_plan


def test_slots_follow_the_plan_order() -> None:
    hypotheses = build_plan().hypotheses
    slots = figure_slots(hypotheses)
    assert [slot["id"] for slot in slots] == [f"F{n}" for n in range(1, len(slots) + 1)]
    assert slots[0]["chart_key"] == "flow_diagram"
    assert slots[0]["strobe_item"] == "13"
    main = [slot for slot in slots if slot["placement"] == "main"]
    assert len(main) == 4
    assert [slot["hypothesis_id"] for slot in main[1:]] == ["H1", "H2", "H3"]
    assert main[1]["data_source"] == "bundle:H1-main"
    assert "Remote compared with In-person in RemoteWork" in main[1]["question"]
    assert "JobSat" in main[1]["question"]
    assert "one-unit change in AISelect" in main[3]["question"]


def test_supplement_has_a_dag_for_the_causal_hypothesis_and_one_diagnosis() -> None:
    slots = figure_slots(build_plan().hypotheses)
    supplement = [slot for slot in slots if slot["placement"] == "supplement"]
    assert [(slot["chart_key"], slot["hypothesis_id"]) for slot in supplement] == [
        ("dag", "H1"),
        ("design_diagnosis", None),
    ]


def test_valid_slots_have_no_problem() -> None:
    hypotheses = build_plan().hypotheses
    assert figure_problems(figure_slots(hypotheses), hypotheses, 3) == []


def test_too_few_main_slots_missing_hypothesis_and_second_flow_are_problems() -> None:
    hypotheses = build_plan().hypotheses
    slots = figure_slots(hypotheses)
    assert any("at least 5" in p for p in figure_problems(slots, hypotheses, 5))
    without_h2 = [s for s in slots if s["hypothesis_id"] != "H2"]
    assert any("H2" in p for p in figure_problems(without_h2, hypotheses, 3))
    twice = [*slots, {**slots[0], "id": "F99"}]
    assert any("exactly one flow diagram" in p for p in figure_problems(twice, hypotheses, 3))

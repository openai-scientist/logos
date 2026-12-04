"""A table of integer-valued measurements with zero codes (the shape of the Pima diabetes table):
the measure of each column is the agent's reading of its meaning, a rare zero is still asked with
its count withheld, and the published card carries what the agent read."""

from __future__ import annotations

import random

from logos_dataset import confirmations, handoff
from tests.support import call, prepared
from tests.unit.engine.test_confirmations import Asker

ROWS = 400
MEANINGS = {
    "glucose": ("Plasma glucose concentration", "scale", "a concentration, not a count"),
    "blood_pressure": ("Diastolic blood pressure", "scale", "a pressure, not a count"),
    "skin_thickness": ("Triceps skin fold thickness in mm", "scale", "a thickness in mm"),
    "insulin": ("Serum insulin concentration", "scale", "a concentration, not a count"),
    "pregnancies": ("Number of pregnancies", "count", "a number of events, counted"),
}


def pima_like() -> bytes:
    rng = random.Random(7)
    head = "pregnancies,glucose,blood_pressure,skin_thickness,insulin,bmi,age,diabetes"
    lines = [head]
    for i in range(ROWS):
        glucose = 0 if i in (3, 99, 250) else rng.randint(70, 200)  # three zeros: below the floor
        pressure = 0 if i % 20 == 0 else rng.randint(40, 110)
        skin = 0 if i % 3 == 0 else rng.randint(7, 60)
        insulin = 0 if i % 2 == 0 else rng.randint(15, 600)
        lines.append(
            f"{rng.randint(0, 12)},{glucose},{pressure},{skin},{insulin},"
            f"{rng.uniform(18, 55):.1f},{rng.randint(21, 70)},{rng.randint(0, 1)}"
        )
    return ("\n".join(lines) + "\n").encode()


def table(tmp_path):
    return prepared(
        tmp_path,
        kind="explore_dataset",
        validation=False,
        primary=pima_like(),
        settings={"min_cell": 5},
    )


def variables(ws) -> dict:
    return {v["name"]: v for v in handoff.build_data_card(ws)["variables"]}


def test_whole_numbers_are_not_read_as_a_count_by_code(tmp_path):
    _, ws = table(tmp_path)
    found = {n: v["measure"] for n, v in variables(ws).items()}
    assert "count" not in found.values()
    assert found["glucose"] == found["insulin"] == "scale"


def test_the_published_card_carries_the_measure_and_meaning_the_agent_read(tmp_path):
    ctx, ws = table(tmp_path)
    result = call(
        ctx,
        ws,
        "set_dictionary_row",
        rows=[
            {"column": c, "meaning": m, "measure": measure, "reason": why}
            for c, (m, measure, why) in MEANINGS.items()
        ],
    )
    assert result["ok"] and not result["refused"]
    shown = variables(ws)
    for column, (meaning, measure, _) in MEANINGS.items():
        assert shown[column]["measure"] == measure
        assert shown[column]["measure_source"] == "llm"
        assert shown[column]["label"] == meaning and shown[column]["description"] == meaning
    assert shown["bmi"]["measure_source"] == "code" and not shown["bmi"].get("label")


def test_a_rare_zero_is_asked_with_its_count_withheld(tmp_path):
    ctx, ws = table(tmp_path)
    asker = Asker(confirmations.CODE_KEEP)
    ctx.ask = asker
    found = call(
        ctx,
        ws,
        "confirm_codes",
        values=[
            {"column": "glucose", "value": "0"},
            {"column": "insulin", "value": "0"},
            {"column": "weight", "value": "0"},
        ],
    )
    assert "error" not in found and set(found["rejected"]) == {"weight = 0"}
    assert {"glucose = 0", "insulin = 0"} <= set(found["asked"]) and not found["not_asked"]
    [card] = asker.cards
    assert "glucose = 0 | few rows (count withheld)" in card["question"]
    assert "insulin = 0 | 200 rows" in card["question"]

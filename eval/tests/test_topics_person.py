"""The simulated person restates the confirmation holdout the brief recorded and never decides it:
every question on every desk carries that rule."""

from __future__ import annotations

import asyncio
import tomllib

from logos_eval import drive, plant


def _asked(desk) -> dict:
    async def go():
        person = drive.Person(desk, patience_s=10)
        asking = asyncio.create_task(person.ask("data", "question", {}, [drive.STOP]))
        while drive.waiting(desk) is None:
            await asyncio.sleep(0.01)
        question = drive.waiting(desk)
        drive.write_json(desk / "answer" / "001.json",
                         {"do": "stop", "why": "a test", "from": "brief"})  # fmt: skip
        await asking
        return question

    return asyncio.run(go())


def test_the_rule_says_restate_the_holdout_and_never_decide_it():
    rule = drive.RULES
    assert "confirmation holdout" in rule and "smallest difference" in rule
    assert "restate the brief's own words" in rule and "never answer them with reasoned" in rule
    assert "do not invent one" in rule


def test_every_desk_gets_the_rule_with_each_question(tmp_path):
    cases = sorted(plant.CASES.glob("*.toml"))
    assert {"bank_real", "leak_trap"} <= {c.stem for c in cases}
    for case in cases:
        tomllib.loads(case.read_text(encoding="utf-8"))  # a case the bench can read
        assert _asked(tmp_path / case.stem)["rules"] == drive.RULES

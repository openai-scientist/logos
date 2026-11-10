"""The exposure screen on an outcome of two text levels: with the plan's event level it is coded 1
at that level, tested and its candidate confirmed; without one its pairs are skipped and the
record and the results say why."""

import copy
from types import SimpleNamespace

import numpy as np
import pytest
from logos_contract.handoff import AnalysisPlan, DatasetSnapshot

from logos_execution import screening
from logos_execution.data.screen import screen
from logos_execution.report.render import _screen_lines
from tests.support import world


@pytest.fixture(scope="module")
def planted(tmp_path_factory):
    return world.build(tmp_path_factory.mktemp("planted"), extra="planted")


def _run(w, event: str | None) -> dict:
    """The screen of ``w`` with ``y`` turned into "Yes" above its median and "No" below, and the
    main program of ``y`` given ``event`` as its event level."""
    frame = w.frame.copy()
    frame["y"] = np.where(frame["y"] > frame["y"].median(), "Yes", "No")
    frame.loc[frame.index[:5], "y"] = None
    raw = copy.deepcopy(w.plan)
    for hypothesis in raw["hypotheses"]:
        if hypothesis["program"]["outcome"] == ["y"]:
            hypothesis["program"]["event_level"] = event
    return screen(
        frame,
        np.ones(len(frame), dtype=bool),
        AnalysisPlan.model_validate(raw),
        DatasetSnapshot.model_validate(w.snapshot),
        fdr=0.05,
        margin=0.2,
        min_rows=30,
        min_cell=5,
        prior_scans=0,
    )


def _confirmed(w, monkeypatch, event: str | None) -> dict:
    """The tier test of the card of ``pilot`` and ``y`` with ``y`` as text, on all rows as the
    reserve rows, then on the validation source, which spells the levels of ``y`` as "Ja" and
    "Nein" and maps them in the value map of its pair."""
    frame = w.frame.copy()
    frame["y"] = np.where(frame["y"] > frame["y"].median(), "Yes", "No")
    later = world.validation_frame(extra="planted")
    later["yv"] = np.where(later["yv"] > later["yv"].median(), "Ja", "Nein")
    snapshot = copy.deepcopy(w.snapshot)
    for source in snapshot["sources"]:
        for pair in (source.get("harmonisation") or {}).get("pairs") or []:
            if pair["primary_column"] == "y":
                pair["value_map"] = {"Yes": "Ja", "No": "Nein"}
    plan = copy.deepcopy(w.plan)
    for hypothesis in plan["hypotheses"]:
        if hypothesis["program"]["outcome"] == ["y"]:
            hypothesis["program"]["event_level"] = event
    monkeypatch.setattr(screening, "held", lambda ctx, ws: SimpleNamespace(primary=frame))
    monkeypatch.setattr(screening, "validation_frame", lambda ctx, ws, source_id: later)
    ws = {"limits": {}, "plan": plan, "snapshot": snapshot, "screen": {"cluster": None}}
    card = {
        "id": "C1", "hypothesis_id": "H1", "exposure": "pilot", "outcome": "y", "one": "yes",
        "adjusted_for": ["age"], "direction": "positive",
    }  # fmt: skip
    done = screening.confirm_cards(
        None,
        ws,
        [card],
        rows=np.ones(len(frame), dtype=bool),
        part="reserve",
        has_reserve=True,
        testable=True,
        alpha=0.05,
        prior_reserve_tests=0,
        releases=[],
    )
    return done["C1"]


def test_a_candidate_on_a_text_outcome_is_confirmed_by_its_event_level(planted, monkeypatch):
    found = _confirmed(planted, monkeypatch, "Yes")
    test = found["confirmation"]["test"]
    assert test["computed"] is True and test["sign_agrees"] is True
    replication = found["confirmation"]["replication"]
    assert replication["computed"] is True and replication["sign_agrees"] is True
    assert found["tier"] == "replicated"
    # positive control: the same card without the event level is not tested on the reserve rows
    skipped = _confirmed(planted, monkeypatch, None)
    assert skipped["confirmation"]["test"]["computed"] is False and skipped["tier"] is None


def _pairs(rows: list[dict]) -> set[tuple[str, str]]:
    return {(r["exposure"], r["outcome"]) for r in rows}


def test_a_text_outcome_with_an_event_level_is_tested_and_finds_the_planted_exposure(planted):
    record = _run(planted, "Yes")
    assert record["tests"] > 0 and "gaps" not in record
    found = {(c["exposure"], c["outcome"]): c for c in record["candidates"]}
    candidate = found[("pilot", "y")]
    # pilot raises y, so it raises the share at the event level
    assert candidate["estimate"] > 0 and candidate["q_value"] < 1e-6
    assert ("group", "y") in _pairs(record["in_plan"])


def test_a_text_outcome_without_an_event_level_records_why_its_pairs_were_skipped(planted):
    record = _run(planted, None)
    gap = f"y is text with no event level, so its {record['exposures']} pairs were skipped"
    assert record["gaps"] == [gap]
    assert record["skipped"] >= record["exposures"]
    assert not any(p[1] == "y" for p in _pairs([*record["candidates"], *record["in_plan"]]))
    bundle = type("Bundle", (), {"diagnostics": [{"kind": "exposure_screen", **record}]})()
    text = "\n".join(_screen_lines(bundle))
    assert f"were skipped; {gap}. The false discovery rate" in text
    # positive control: the screen with the event level has no gap and the results print none
    coded = _run(planted, "Yes")
    shown = type("Bundle", (), {"diagnostics": [{"kind": "exposure_screen", **coded}]})()
    assert "no event level" not in "\n".join(_screen_lines(shown))

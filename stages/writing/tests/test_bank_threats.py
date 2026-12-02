"""The writing stage's critics read the threats the Writing Bank ties to the researcher's design
and to the paper's steps, each once, with where the bank ties it."""

from __future__ import annotations

from types import SimpleNamespace

from logos_writing.bank.threats import frame_threats
from logos_writing.prompts import CRITIC


def _threat(tid: str, status: str = "draft") -> dict:
    return {
        "id": tid,
        "name": tid,
        "type": "internal",
        "mechanism": "m",
        "mitigation": "x",
        "reportingFrame": "r",
        "status": status,
        "verification": "secondary",
        "triggers": ["t"],
    }


FRAME = SimpleNamespace(
    collections={
        "threats": [_threat("vt.confounding"), _threat("vt.ambiguous-temporal-precedence")],
        "designs": [{"id": "rd.records", "threats": ["vt.ambiguous-temporal-precedence"]}],
    },
    designs={"observational_evaluation": SimpleNamespace(design="rd.records")},
    blueprint={
        "sections": [
            {"steps": [{"id": "discussion.m4.s1", "threats": [{"id": "vt.confounding"}]}]},
            {"steps": [{"id": "methods.m3.s3", "threats": [{"id": "vt.confounding"}]}]},
        ]
    },
)


def test_the_threats_of_the_design_and_of_the_steps_are_given_each_once():
    found = {t["id"]: t for t in frame_threats(FRAME)}
    assert set(found) == {"vt.confounding", "vt.ambiguous-temporal-precedence"}
    assert found["vt.confounding"]["tied_to"] == ["step:discussion.m4.s1", "step:methods.m3.s3"]
    assert found["vt.ambiguous-temporal-precedence"]["tied_to"] == ["design:rd.records"]
    # what a critic reads of a threat, and its status, so a draft entry reads as a suggestion
    assert found["vt.confounding"]["mechanism"] == "m" and found["vt.confounding"]["status"]
    assert "triggers" not in found["vt.confounding"]


def test_a_run_without_a_frame_gives_no_threat():
    assert frame_threats(None) == []


def test_the_critic_raises_a_threat_only_with_a_ground_in_the_record():
    assert "threats, when given" in CRITIC
    assert "no ground in the record" in CRITIC and "draft" in CRITIC


def test_a_frame_chosen_before_the_design_reads_the_threats_of_the_design_the_plan_chose():
    before = SimpleNamespace(collections=FRAME.collections, designs={}, blueprint={"sections": []})
    assert frame_threats(before) == []
    found = {t["id"]: t for t in frame_threats(before, "rd.records")}
    assert found["vt.ambiguous-temporal-precedence"]["tied_to"] == ["design:rd.records"]

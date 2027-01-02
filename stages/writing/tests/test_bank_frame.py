"""A run's Writing Bank snapshot and the writing frame built from it (logos spec 11, WB-201 to
WB-306, Q-B16)."""

import gzip
import json
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import pytest
from logos_contract.artifacts.writing_bank import (
    FRAME_COLLECTIONS,
    PLATFORM_WRITING_BANK_FRAME,
    WritingBankFrame,
)
from logos_engine import StepError
from pydantic import ValidationError

from logos_writing.bank.converge import CHECKS
from logos_writing.bank.data import Bank
from logos_writing.bank.profile import SETTINGS, profile_from_frame, section_order
from logos_writing.conventions import Choices, resolved, writing_frame
from logos_writing.journal import GENERIC
from logos_writing.steps.common import bank_frame_of, base_profile

FIXTURES = Path(__file__).parent / "fixtures" / "writing_bank"
RELEASE = "2026.11.13"


def _read(name: str):
    with gzip.open(FIXTURES / name) as f:
        return json.load(f)


@cache
def _release() -> dict:
    return _read(f"release-{RELEASE}.json.gz")


@cache
def _commit() -> str:
    return _read(f"parity-{RELEASE}.json.gz")["bankCommit"]


def frame_doc(context_id: str) -> dict:
    """The snapshot management takes for a context, built from the fixture release."""
    release, bank = _release(), Bank.from_release(_release())
    entry = _read(f"blueprints-{RELEASE}.json.gz")[context_id]
    return {
        "release": {
            "release": release["release"],
            "date": release["date"],
            "contentHash": release["contentHash"],
            "bankCommit": _commit(),
        },
        "journal_id": entry["journal"],
        "context_id": context_id,
        "journal": bank.get("journals", entry["journal"]),
        "context": bank.get("paper-templates", context_id),
        "blueprint": entry["blueprint"],
        "checks": [{"id": k, "severity": s, "step": t} for k, (s, t) in CHECKS.items()],
        "collections": {c: bank.entries(c) for c in FRAME_COLLECTIONS},
        "aliases": release.get("aliases") or {},
        "parity": {"release": release["release"], "bankCommit": _commit(), "cases": 8585},
        "captured_at": "2026-11-23T12:00:00Z",
    }


@cache
def frame(context_id: str) -> WritingBankFrame:
    return WritingBankFrame.model_validate(frame_doc(context_id))


CONTEXTS = [
    "pt.eswa.empirical",
    "pt.generic-cs-conference.empirical",
    "pt.ieee-access.empirical",
    "pt.nature.empirical",
    "pt.neurips.empirical",
    "pt.plos-one.empirical",
]


def test_a_snapshot_must_be_whole_and_of_the_release_its_cases_passed():
    assert frame("pt.eswa.empirical").release.bank_commit == _commit()
    doc = frame_doc("pt.eswa.empirical")
    del doc["collections"]["matrix"]
    with pytest.raises(ValidationError, match="lacks collections"):
        WritingBankFrame.model_validate(doc)
    doc = frame_doc("pt.eswa.empirical")
    doc["parity"]["bankCommit"] = "0" * 40
    with pytest.raises(ValidationError, match="another bank commit"):
        WritingBankFrame.model_validate(doc)
    doc = frame_doc("pt.eswa.empirical")
    doc["context_id"] = "pt.nature.empirical"
    with pytest.raises(ValidationError, match="not the one of the chosen research context"):
        WritingBankFrame.model_validate(doc)


@pytest.mark.parametrize("context_id", CONTEXTS)
def test_the_frame_keeps_the_venues_order_and_the_sections_logos_rules_rest_on(context_id):
    profile = profile_from_frame(frame(context_id))
    ids = [s.section_id for s in profile.sections]
    venue = [
        s["section"]
        for s in frame(context_id).blueprint["sections"]
        if s.get("section")
        in ("introduction", "related_work", "methods", "results", "discussion", "conclusion")
    ]
    assert [x for x in ids if x in venue] == list(dict.fromkeys(venue))
    for kept in ("data", "limitations", "conclusion"):
        assert ids.count(kept) == 1
    assert ids.index("limitations") == ids.index("discussion") + 1
    assert ids.index("data") < ids.index("methods")
    # Every section keeps the slots and caps of the generic profile its approved rules rest on.
    generic = {s.section_id: s for s in GENERIC.sections}
    for s in profile.sections:
        assert s.slots == generic[s.section_id].slots and s.most == generic[s.section_id].most
    # Related work is required exactly where the venue's template requires it.
    template = {
        s["section"]: s for s in frame(context_id).blueprint["sections"] if s.get("section")
    }
    if profile.section("related_work"):
        wanted = bool(template.get("related_work", {}).get("required"))
        assert profile.section("related_work").required is wanted
    assert profile.sources["citation_style"]
    assert RELEASE in profile.note


def test_nature_puts_methods_last_and_the_paper_still_ends_on_its_conclusion():
    profile = profile_from_frame(frame("pt.nature.empirical"))
    ids = [s.section_id for s in profile.sections]
    assert ids == [
        "introduction",
        "results",
        "discussion",
        "limitations",
        "conclusion",
        "data",
        "methods",
    ]
    assert section_order(frame("pt.nature.empirical").blueprint) == ids
    assert profile.section("methods").words[1] == 3000
    assert profile.abstract_words == (150, 200)
    assert profile.citation_style == "numeric"
    assert "Numbered in order of first appearance" in profile.sources["citation_style"]


def test_a_format_the_journal_does_not_state_stays_generic_and_says_so():
    eswa = profile_from_frame(frame("pt.eswa.empirical"))
    assert eswa.citation_style == GENERIC.citation_style
    assert eswa.sources["citation_style"] == SETTINGS
    assert (
        eswa.abstract_words == GENERIC.abstract_words and eswa.sources["abstract_words"] == SETTINGS
    )
    plos = profile_from_frame(frame("pt.plos-one.empirical"))
    assert plos.abstract_words == (150, 300) and plos.citation_style == "numeric"
    assert plos.section("related_work") is None


def test_the_bank_does_not_fix_the_story_structure_the_researcher_chooses():
    profile = profile_from_frame(frame("pt.eswa.empirical"))
    settings = SimpleNamespace(
        numbers="default", interval_label="interval", heading_case="sentence"
    )
    chosen = resolved(profile, Choices(structure="OCAR"), settings)
    assert chosen["structure"] == "OCAR"
    shown = writing_frame(profile, chosen)
    assert shown["profile"]["generic"] is False and RELEASE in shown["profile"]["note"]


def _ctx(path: Path | None):
    found = SimpleNamespace(path=str(path)) if path else None
    return SimpleNamespace(
        input=lambda schema: found if schema == PLATFORM_WRITING_BANK_FRAME else None,
        settings=SimpleNamespace(journal_profile="generic", review_in_introduction="never"),
    )


def test_a_run_without_a_snapshot_follows_the_generic_profile_and_a_broken_one_stops(tmp_path):
    assert bank_frame_of(_ctx(None)) is None
    assert base_profile(_ctx(None)) is GENERIC
    good = tmp_path / "frame.json"
    good.write_text(frame("pt.plos-one.empirical").model_dump_json(by_alias=True), encoding="utf-8")
    assert base_profile(_ctx(good)).profile_id == "bank:jr.plos-one/pt.plos-one.empirical"
    broken = tmp_path / "broken.json"
    broken.write_text(
        json.dumps({**frame_doc("pt.plos-one.empirical"), "collections": {}}), encoding="utf-8"
    )
    with pytest.raises(StepError, match="Writing Bank snapshot is not usable"):
        bank_frame_of(_ctx(broken))


def test_every_logos_move_draws_on_steps_the_bank_holds():
    from logos_writing.bank.mapping import MOVE_STEPS

    bank = Bank.from_release(_release())
    steps = {st["id"] for m in bank.entries("moves") for st in m["steps"]}
    assert [s for v in MOVE_STEPS.values() for s in v if s not in steps] == []
    assert [
        (s.section_id, m)
        for s in GENERIC.sections
        for m in s.moves
        if (s.section_id, m) not in MOVE_STEPS
    ] == []


@pytest.mark.parametrize("context_id", CONTEXTS)
def test_no_move_of_the_venues_frame_is_left_without_a_step(context_id):
    from logos_writing.bank.mapping import unplaced_moves

    profile = profile_from_frame(frame(context_id))
    assert unplaced_moves(profile, frame(context_id).blueprint) == []


def test_a_move_gets_the_rules_overclaims_and_frames_of_its_steps():
    from logos_writing.bank.mapping import move_plan

    f = frame("pt.eswa.empirical")
    plan = move_plan(Bank.from_frame(f), f.journal_id, "results", "hypotheses", f.blueprint)
    # a result is also commented where it is reported: its effect and a caveat the record names
    assert [p["step"] for p in plan] == [
        "results.m2.s1",
        "results.m2.s3",
        "results.m2.s4",
        "results.m3.s2",
        "results.m3.s3",
    ]
    for step in plan:
        assert 0 < len(step["frames"]) <= 3
        assert all(r["status"] in ("draft", "approved") for r in step["rules"])
    assert "oc.null-as-absence" in plan[1]["overclaims"]

"""The bank's rules in the writing: each once at its reach and by its status, conflicts kept with
their winner, frames capped per paragraph, the checks in the text, the two-way table, and the
convergence checks on a plan (logos spec 11, WB-303, WB-606 to WB-633, WB-701 to WB-704)."""

import copy
import json
import os
from pathlib import Path

import pytest

from logos_writing.bank.checkmap import MAP_FILE, check_map, enforced_by, parse_doc
from logos_writing.bank.checks import LAST_SENTENCES, lexical_findings, phrase_findings
from logos_writing.bank.claims import BankClaim, Part
from logos_writing.bank.data import Bank
from logos_writing.bank.guidance import (
    conflicts,
    ordered,
    paper_rules,
    reach_of,
    section_guidance,
    use_of,
)
from logos_writing.bank.mapping import MOVE_STEPS
from logos_writing.bank.wording import compute_wording
from logos_writing.journal import PROFILES

from .test_bank_frame import _read, _release

#: The check-map table as its authors keep it, outside this repository: set
#: WRITING_BANK_CHECK_MAP_DOC to its file to compare the shipped map with it.
DOC = Path(os.environ.get("WRITING_BANK_CHECK_MAP_DOC", "/nonexistent"))
RESULTS = ["overview", "hypotheses", "robustness", "exploratory"]


def _bank() -> Bank:
    return Bank.from_release(copy.deepcopy(_release()))


def _blueprint(context_id: str) -> dict:
    return _read("blueprints-2026.11.13.json.gz")[context_id]["blueprint"]


def _rule(bank: Bank, rule_id: str) -> dict:
    return bank.get("rules", rule_id)


# ---------- status (WB-613) ----------
def test_wb613_an_approved_rule_is_a_rule_a_checked_draft_a_suggestion_an_unverified_one_out():
    bank = _bank()
    assert use_of(_rule(bank, "rule.ws.cut-redundancy")) == "rule"
    assert use_of(_rule(bank, "rule.cr.section-plan")) == "suggestion"
    unverified = [
        r
        for r in bank.entries("rules")
        if r["status"] == "draft" and r["verification"] == "unverified"
    ]
    assert len(unverified) == 40 and all(use_of(r) is None for r in unverified)


def test_wb613_no_unverified_draft_reaches_a_prompt():
    bank = _bank()
    bp = _blueprint("pt.neurips.empirical")
    given = {r["id"] for r in paper_rules(bank, "jr.neurips", bp)}
    for section, moves in (("results", RESULTS), ("introduction", ["territory", "niche"])):
        g = section_guidance(bank, "jr.neurips", bp, section, moves, {})
        given |= {r["id"] for r in g["section_rules"]}
        given |= {r["id"] for m in g["moves"] for s in m["steps"] for r in s["rules"]}
    banned = {
        r["id"]
        for r in bank.entries("rules")
        if r["status"] == "draft" and r["verification"] == "unverified"
    }
    assert given and not given & banned


# ---------- reach (WB-611a) and order (WB-611b) ----------
def test_wb611a_each_rule_goes_once_to_its_own_reach():
    bank = _bank()
    found = compute_wording(bank, {"step": "results.m2.s1", "journal": "jr.neurips"})["rules"]
    reaches = {r["id"]: reach_of(bank, r, "results.m2.s1", "results") for r in found}
    assert reaches["rule.cr.interpret-evidence-first"] == "step"
    section_only = [
        r
        for r in found
        if not _rule(bank, r["id"])["steps"] and "results" in _rule(bank, r["id"])["sections"]
    ]
    assert section_only and all(reaches[r["id"]] == "section" for r in section_only)
    assert reaches["rule.ws.cut-redundancy"] == "paper"


def test_wb611a_a_step_takes_far_fewer_rules_than_the_wording_gives_it():
    bank = _bank()
    bp = _blueprint("pt.neurips.empirical")
    g = section_guidance(bank, "jr.neurips", bp, "results", RESULTS, {})
    per_step = [len(s["rules"]) for m in g["moves"] for s in m["steps"]]
    whole = [
        len(compute_wording(bank, {"step": s["step"], "journal": "jr.neurips"})["rules"])
        for m in g["moves"]
        for s in m["steps"]
    ]
    assert max(per_step) <= 13 and min(whole) >= 50


def test_wb611a_limitations_take_no_rule_of_the_whole_discussion():
    bank = _bank()
    g = section_guidance(
        bank,
        "jr.neurips",
        _blueprint("pt.neurips.empirical"),
        "limitations",
        ["data", "design"],
        {},
    )
    assert g["section_rules"] == []
    assert {s["step"] for m in g["moves"] for s in m["steps"]} <= {
        "discussion.m4.s1",
        "discussion.m4.s2",
    }


def test_wb611b_rules_logos_enforces_come_first_then_approved_then_drafts_by_level():
    bank = _bank()
    found = compute_wording(bank, {"step": "results.m2.s1", "journal": "jr.neurips"})["rules"]
    out = ordered(bank, found)
    ranks = [0 if r.get("enforced_by_logos") else 1 if r["use"] == "rule" else 2 for r in out]
    assert ranks == sorted(ranks)
    assert out[0]["enforced_by_logos"]


def test_wb617_a_rule_logos_enforces_names_the_logos_checks():
    bank = _bank()
    (entry,) = ordered(bank, [{"id": "rule.cr.interpret-evidence-first", "statement": "x"}])
    assert entry["use"] == "rule" and "p-pointer-only" in entry["enforced_by_logos"]


def test_q_b10_an_unverified_rule_stays_out_of_prompts_even_when_logos_enforces_it():
    """Logos's own check still holds the text to it; the unchecked rule is not told."""
    bank = _bank()
    assert _rule(bank, "rule.gd.title-concise")["verification"] == "unverified"
    assert ordered(bank, [{"id": "rule.gd.title-concise", "statement": "x"}]) == []
    assert "rule.gd.title-concise" in enforced_by()


# ---------- conflicts (WB-615) ----------
def test_wb615_a_rule_logos_enforces_wins_its_conflict():
    """04 CR-722: old before new wins over characters as subjects."""
    bank = _bank()
    (pair,) = conflicts(
        bank, [{"id": "rule.cr.old-before-new"}, {"id": "rule.cr.characters-as-subjects"}]
    )
    assert pair["wins"] == "rule.cr.old-before-new" and pair["why"] == "a logos check enforces it"


def test_wb615_two_drafts_have_no_winner_and_both_stay():
    bank = _bank()
    (pair,) = conflicts(
        bank,
        [{"id": "rule.cr.acknowledge-open-questions"}, {"id": "rule.ws.resolution-take-home"}],
    )
    assert pair["wins"] is None and "reviewer" in pair["why"]


# ---------- frames (WB-303) ----------
def _claim(sid: str, final: str) -> BankClaim:
    return BankClaim(
        statement_id=sid,
        type="finding",
        role="sub",
        design=None,
        claim_type=Part(value="ct.comparative"),
        evidence=Part(value="evt.benchmark-experiment"),
        modifiers=[],
        missing=[],
        allowed=None,
        reasons=[],
        requires=[],
        bank_strength=final,
        logos_strength=final,
        final_strength=final,
        advisory=True,
    )


def test_wb303_each_paragraph_takes_frames_at_its_own_claims_level():
    bank = _bank()
    g = section_guidance(
        bank,
        "jr.nature",
        _blueprint("pt.nature.empirical"),
        "results",
        ["hypotheses"],
        {
            "results-2": (["hypotheses"], [_claim("F1", "suggest")]),
            "results-3": (["hypotheses"], [_claim("F3", "none")]),
        },
    )
    step = next(s for s in g["moves"][0]["steps"] if s["step"] == "results.m2.s3")
    caps = {p["paragraph_id"]: p for p in step["paragraphs"]}
    assert caps["results-2"]["strength"] == "suggest" and caps["results-3"]["strength"] == "none"
    rank = {"str.s0": 0, "str.s1": 1, "str.s2": 2, "str.s3": 3, "str.s4": 4}
    assert all(rank[f["strength"]] <= 0 for f in caps["results-3"]["frames"] if f["strength"])
    assert all(rank[f["strength"]] <= 1 for f in caps["results-2"]["frames"] if f["strength"])


# ---------- the checks in the text (WB-612, WB-622, WB-624) ----------
def test_wb624_an_approved_mechanical_rule_blocks_in_its_last_sentences_only():
    bank = _bank()
    rule = _rule(bank, "rule.ws.avoid-undermining-resolution")
    assert rule["check"]["mode"] == "mechanical" and "last two sentences" in rule["check"]["signal"]
    assert LAST_SENTENCES == {"rule.ws.avoid-undermining-resolution": 2}
    said = "More research is needed on later cohorts."
    early = [("conclusion-1.s1", said, set()), ("c.s2", "A.", set()), ("c.s3", "B.", set())]
    late = [("c.s1", "A.", set()), ("c.s2", "B.", set()), ("conclusion-1.s3", said, set())]
    assert not [f for f in phrase_findings(bank, "conclusion", early) if f["verdict"] == "block"]
    (hit,) = [f for f in phrase_findings(bank, "conclusion", late) if f["verdict"] == "block"]
    assert hit["locator"] == "conclusion-1.s3"


def test_wb612_an_approved_heuristic_rule_is_a_signal_for_the_reviewer():
    bank = _bank()
    found = phrase_findings(
        bank,
        "results",
        [("results-1.s1", "There was no significant difference between them.", {"results.m2.s3"})],
    )
    assert [(f["rule"], f["verdict"]) for f in found] == [
        ("rule.ws.report-p-value-not-verdict", "review")
    ]


def test_wb613_an_unverified_draft_phrase_is_never_checked():
    bank = _bank()
    text = [("i.s1", "Little is known about this setting.", {"introduction.m2.s1"})]
    assert phrase_findings(bank, "introduction", text)
    rule = _rule(bank, "rule.ws.define-gap-concretely")
    rule["status"], rule["verification"] = "draft", "unverified"
    assert not phrase_findings(bank, "introduction", text)


def test_a_rule_with_steps_is_checked_only_at_its_steps():
    bank = _bank()
    rule = _rule(bank, "rule.cr.evidence-over-warrant")
    text = "It is clear that the model ranks better."
    elsewhere = phrase_findings(bank, "results", [("r.s1", text, {"results.m1.s1"})])
    assert rule["id"] not in {f["rule"] for f in elsewhere}
    at = phrase_findings(bank, "results", [("r.s1", text, set(rule["steps"]))])
    assert rule["id"] in {f["rule"] for f in at}


def test_wb622_a_word_stronger_than_its_claim_warns_once_and_a_negated_verb_never():
    bank = _bank()
    found = lexical_findings(
        bank,
        [
            ("d.s1", "The results establish that the gain holds.", "suggest"),
            ("d.s2", "This finding does not establish performance in later years.", "suggest"),
            ("d.s3", "The results establish that the gain holds.", None),
            ("d.s4", "It holds for these splits, but not as evidence of later periods.", "none"),
        ],
    )
    assert [(f["locator"], f["word"], f["verdict"]) for f in found] == [
        ("d.s1", "establish", "warn")
    ]


def test_wb622_a_reporting_verb_is_read_only_in_a_sentence_that_cites():
    """By the bank's own words a reporting verb presents a cited result: "point out" is only in
    the reporting set, so a sentence that cites nothing reports no one with it."""
    bank = _bank()
    found = lexical_findings(
        bank,
        [
            ("d.s1", "We point out that the gain holds for these splits.", "suggest"),
            ("d.s2", "Earlier work [@smith2020] point out that the gain holds.", "suggest"),
        ],
    )
    assert [(f["locator"], f["word"], f["set"]) for f in found] == [
        ("d.s2", "point out", "lex.reporting-factive")
    ]


def test_q_b21_a_word_counts_only_where_it_claims():
    """Read as logos's own strength check reads its words: "support" as a use, a noun that is a
    subject or is denied, advice with "should" and a modal "not" follows claim nothing; "evidence
    that" and the results' "support the" do."""
    bank = _bank()
    found = lexical_findings(
        bank,
        [
            ("d.s1", "Use the ranking as human decision support within this setting.", "none"),
            ("d.s2", "The evidence does not resolve whether the gain varies.", "none"),
            ("d.s3", "It holds for these splits, without evidence on later cohorts.", "none"),
            ("d.s4", "Evidence from matched settings remains absent.", "none"),
            ("d.s5", "The team should assess performance on later data.", "none"),
            ("d.s6", "It is possible that the finding would not hold in their setting.", "none"),
            ("d.s7", "This study adds evidence that the gain holds.", "none"),
            ("d.s8", "The results support the use of first-semester results.", "none"),
        ],
    )
    assert [(f["locator"], f["word"]) for f in found] == [
        ("d.s7", "evidence"),
        ("d.s8", "support"),
    ]


# ---------- the two-way table (WB-631) ----------
def test_wb631_the_table_names_only_entries_the_release_holds():
    bank = _bank()
    known = {
        e["id"]
        for c in ("rules", "lexical-sets", "overclaims", "vocabulary", "styles")
        for e in bank.entries(c)
    }
    named = {e for row in check_map()["style"] for e in row["bank"]}
    assert named and named <= known | {e for e in named if e.startswith(("std.", "dt.", "pf."))}
    assert len(check_map()["style"]) == 231 and len(check_map()["correctness"]) == 192


@pytest.mark.skipif(not DOC.exists(), reason="the check-map table is outside this repository")
def test_wb631_the_table_is_table_11a_as_written():
    built = parse_doc(DOC.read_text(encoding="utf-8"), check_map()["source"])
    assert built == json.loads(MAP_FILE.read_text(encoding="utf-8"))


def test_wb631_ninety_six_bank_entries_rest_on_a_logos_check_that_blocks():
    """Checks built from the bank itself (spec 11) do not count: the bank's rules never win
    their conflicts on their own checks."""
    assert len(enforced_by()) == 96
    assert "rule.cr.characters-as-subjects" not in enforced_by()


# ---------- the move table (WB-304) ----------
def test_wb304_every_move_a_logos_plan_makes_draws_on_a_bank_step():
    moves = {(s.section_id, m) for p in PROFILES.values() for s in p.sections for m in s.moves}
    # The planner's own paragraph of deferred hypotheses, which no profile lists.
    moves.add(("limitations", "deferred"))
    assert {m for m in moves if m not in MOVE_STEPS} == set()


# ---------- convergence on a plan (WB-606 to WB-608) ----------
def _plan(limitation_in: str):
    from logos_writing.argument import Statement
    from logos_writing.bank.profile import profile_from_frame
    from logos_writing.paper import ParagraphContract, SentencePlan
    from logos_writing.steps.bank_writing import convergence_of

    from .test_bank_claims import _pkg, _read_claims, _statements
    from .test_bank_frame import frame

    fr = frame("pt.neurips.empirical")
    read, _ = _read_claims()
    statements = {
        **_statements(),
        "LIM-1": Statement(
            statement_id="LIM-1", type="limitation", status="bounded", text="One site."
        ),
    }

    def contract(pid: str, moves: list[str], carried: list[str]) -> ParagraphContract:
        return ParagraphContract(
            paragraph_id=pid,
            job="x",
            moves=moves,
            sentences=[SentencePlan(role="evidence", statements=carried)],
        )

    contracts = [
        contract("introduction-1", ["territory", "niche", "occupy"], []),
        contract("introduction-2", ["approach", "contributions"], ["C1"]),
        contract("results-1", ["overview"], []),
        contract(
            "results-2",
            ["hypotheses"],
            ["F1", "F3", *(["LIM-1"] if limitation_in == "results" else [])],
        ),
        contract(
            "discussion-1",
            ["answer"],
            ["C1", *(["LIM-1"] if limitation_in == "discussion" else [])],
        ),
        contract("discussion-2", ["implications"], ["IMP1"]),
        contract("limitations-1", ["data"], ["LIM-1"] if limitation_in == "limitations" else []),
        contract("conclusion-1", ["summary", "next_step"], []),
    ]
    out = convergence_of(_bank(), fr, read, statements, _pkg(), profile_from_frame(fr), contracts)
    return {c["check"]: c for c in out["checks"]}


def test_wb608_a_limitation_not_discussed_in_the_discussion_blocks():
    checks = _plan("results")
    lim = checks["limitations-discussed"]
    assert (lim["state"], lim["verdict"]) == ("found", "block")


def test_q_b18_a_limitation_logos_reads_beside_its_claim_in_the_discussion_is_told():
    checks = _plan("discussion")
    lim = checks["limitations-discussed"]
    assert lim["verdict"] == "warn" and "Q-B18" in next(iter(lim["settled"].values()))
    assert _plan("limitations")["limitations-discussed"]["state"] == "passed"


def test_q_b16_a_venue_related_work_the_plan_lacks_is_told_not_blocked():
    obligatory = _plan("limitations")["obligatory-moves"]
    assert obligatory["verdict"] == "warn"
    assert all("Q-B16" in why for why in obligatory["settled"].values())


def test_wb607_an_input_logos_lacks_is_reported_missing_never_passed():
    checks = _plan("limitations")
    for kind in (
        "objectives-covered",
        "gap-contribution-fit",
        "reporting-standards",
        "declarations",
    ):
        assert checks[kind]["state"] == "missing input" and checks[kind]["verdict"] == "warn"


def test_wb608_a_check_on_draft_entries_warns_with_why():
    q = _plan("limitations")["qualifier-within-cap"]
    assert q["verdict"] == "warn" and "evidence-types" in q.get("why_not_blocking", "")


def test_wb613_a_reviewer_confirms_only_the_signals_of_approved_rules():
    from logos_writing.steps.bank_writing import review_signals

    checks = {
        "phrases": [
            {"locator": "results-1.s1", "rule": "a", "verdict": "review"},
            {"locator": "results-1.s2", "rule": "b", "verdict": "warn"},
            {"locator": "discussion-1.s1", "rule": "c", "verdict": "review"},
        ]
    }
    assert [f["rule"] for f in review_signals(checks, ("results",))] == ["a"]

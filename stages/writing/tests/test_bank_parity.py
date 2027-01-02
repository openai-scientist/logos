"""The writing stage recomputes the bank's answers from a release snapshot (logos spec 11, option
B), so it must give the answers the bank's own code gives. The bank exports them for one release and
one commit (``npm run export:parity``); every case here has to match, not most of them (WB-903)."""

import gzip
import json
from functools import cache
from pathlib import Path

import pytest

from logos_writing.bank.converge import RUN_CHECKS, Placement, check_convergence
from logos_writing.bank.data import Bank
from logos_writing.bank.strength import allowed_from_matrix, with_rule_caps
from logos_writing.bank.wording import compute_wording, pick_frames

FIXTURES = Path(__file__).parent / "fixtures" / "writing_bank"
#: The releases whose parity cases the stage passes, oldest first (``PARITY_PASSED``).
RELEASES = ("2026.11.12", "2026.11.13")


@pytest.fixture(params=RELEASES)
def release(request) -> str:
    return request.param


def _read(name: str):
    with gzip.open(FIXTURES / name) as f:
        return json.load(f)


@cache
def bank(release: str) -> Bank:
    return Bank.from_release(_read(f"release-{release}.json.gz"))


@cache
def parity(release: str) -> dict:
    return _read(f"parity-{release}.json.gz")


@cache
def blueprints(release: str) -> dict:
    """Each context's blueprint as the bank's logos route builds it, at the parity commit."""
    return _read(f"blueprints-{release}.json.gz")


def test_the_cases_belong_to_the_release_the_stage_reads(release):
    cases = parity(release)
    assert cases["format"] == "writing-bank-parity-cases"
    assert (cases["release"], cases["contentHash"]) == (
        bank(release).release,
        bank(release).content_hash,
    )
    assert len(cases["bankCommit"]) == 40
    assert set(cases["checkKinds"]) == set(RUN_CHECKS)


def test_every_allowed_strength_matches_the_bank(release):
    b, wrong = bank(release), []
    for case in parity(release)["strength"]:
        given, reasons = case["input"], []
        query = {
            k: given[k]
            for k in ("claimType", "evidenceLevel", "evidenceType", "modifiers", "style")
            if k in given
        }
        allowed = allowed_from_matrix(
            b,
            query,
            discipline=given["discipline"],
            journal_styles=given["journalStyles"],
            reasons=reasons,
        )
        if given["rules"]:
            caps = [
                {"id": r, "maxStrength": b.get("rules", r)["spec"].get("maxStrength")}
                for r in given["rules"]
            ]
            allowed = with_rule_caps(allowed, caps, reasons)
        if (allowed, reasons) != (case["expected"], case["reasons"]):
            wrong.append(case["id"])
    assert len(parity(release)["strength"]) > 7000
    assert wrong == []


def test_every_step_gets_the_banks_rules_overclaims_and_frames(release):
    b, wrong = bank(release), []
    for case in parity(release)["steps"]:

        def ask(query: dict, case=case) -> dict:
            return compute_wording(b, {"step": case["step"], "journal": case["journal"], **query})

        plain = ask({})
        rules = [
            {"id": r["id"], "from": [f"{s['kind']}:{s['ref']}" for s in r["from"]]}
            for r in plain["rules"]
        ]
        frames = []
        for cap in case["frames"]:
            answer = ask({"strength": cap["strength"]}) if cap["strength"] else plain
            frames.append(
                {
                    "strength": cap["strength"],
                    "frameCap": answer["frameCap"],
                    "frames": [f["id"] for f in pick_frames(answer["frames"], answer["frameCap"])],
                }
            )
        claims = []
        for claim in case["claims"]:
            answer = ask(claim["query"])
            claims.append(
                {
                    "query": claim["query"],
                    "allowedStrength": (answer["allowed"] or {}).get("allowedStrength"),
                    "frameCap": answer["frameCap"],
                    "frames": [f["id"] for f in pick_frames(answer["frames"], answer["frameCap"])],
                    "reasons": answer["reasons"],
                }
            )
        got = (rules, [o["id"] for o in plain["overclaims"]], frames, claims)
        if got != (case["rules"], case["overclaims"], case["frames"], case["claims"]):
            wrong.append(f"{case['context']}/{case['step']}")
    assert len(parity(release)["steps"]) > 400
    assert wrong == []


def test_the_snapshot_blueprints_list_the_rules_and_steps_the_bank_lists(release):
    for case in parity(release)["contexts"]:
        blueprint = blueprints(release)[case["context"]]["blueprint"]
        assert [r["id"] for r in blueprint["wholePaper"]] == case["wholePaper"]
        assert [
            {
                "id": s["id"],
                "rules": [r["id"] for r in s["rules"]],
                "steps": [t["id"] for t in s["steps"]],
            }
            for s in blueprint["sections"]
        ] == case["sections"]


def test_every_convergence_check_finds_what_the_bank_finds(release):
    b, wrong = bank(release), []
    for case in parity(release)["checks"]:
        spec = case["placement"]
        placement = Placement(set(spec["filled"]), spec["claims"], spec["limitations"])
        found = check_convergence(
            b, blueprints(release)[case["context"]]["blueprint"], case["inputs"], placement
        )
        if sorted(map(json.dumps, found)) != sorted(map(json.dumps, case["findings"])):
            wrong.append(case["id"])
    assert len(parity(release)["checks"]) > 150
    assert wrong == []


@pytest.mark.parametrize("category", RUN_CHECKS)
def test_each_check_logos_runs_is_found_in_some_case_and_clear_in_another(category, release):
    found = [
        any(f["id"].split("/")[0] == category for f in case["findings"])
        for case in parity(release)["checks"]
    ]
    assert any(found) and not all(found)


def test_wb106_the_platform_takes_a_snapshot_only_from_the_release_these_cases_pass(release):
    """The contract's list of passed releases names this fixture's release, commit and count."""
    from logos_contract.artifacts.writing_bank import parity_for

    cases = parity(release)
    found = parity_for(cases["release"], cases["bankCommit"])
    assert found is not None
    assert found.cases == sum(
        cases["counts"][k] for k in ("strength", "steps", "contexts", "checks")
    )


def test_a_declaration_only_the_authors_can_give_says_what_to_give_in_the_guides_words(release):
    import json

    from logos_contract.artifacts import ExperimentResultPackage

    from logos_writing.bank.wording import declaration_purposes
    from logos_writing.steps.signoff import AUTHORS_DECLARE, back_matter

    from .support import data

    asked = declaration_purposes(bank(release))
    assert all(kind in asked for _, _, kind in AUTHORS_DECLARE)
    pkg = ExperimentResultPackage.model_validate(json.loads(data.erp_bytes()))

    def declared(given):
        sections, names = back_matter(pkg, "AI was used.", given)
        texts = next(s for s in sections if s.section_id == "declarations").paragraphs
        return [p.text for p in texts], names

    guided, names = declared(asked)
    bare, same = declared(None)
    # The list of what is left to the authors names each declaration as before.
    assert names == same and names[:3] == [name for _, name, _ in AUTHORS_DECLARE]
    assert bare[0] == "Funding: [[To be completed by the authors: funding]]"
    assert guided[0].startswith("Funding: [[To be completed by the authors: funding (names the ")
    assert all(a != b for a, b in zip(guided[:3], bare[:3], strict=True))

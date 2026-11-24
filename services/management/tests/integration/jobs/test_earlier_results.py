"""A hypothesis stage run is told what the owner's earlier unsealed runs on the same data tested and
found: each claim with its verdict, estimate, interval, headline and next step. Runs of other
owners, runs never unsealed and runs on other data are never told here."""

import json
from uuid import uuid4

from logos_contract.artifacts import DATASET_DATA_CARD
from logos_contract.handoff import HANDOFF_SCHEMAS, EvidenceBundle
from sqlalchemy import select

from management.infra.file_store import put_json
from management.research.jobs.earlier_results import earlier_results
from management.research.jobs.envelope_models import EnvelopeUnseal
from management.research.models import RunArtifact, StageRun
from tests.integration.jobs.test_prior_unseals import (
    MARKER,
    new_stranger,
    plan_on_columns,
    unsealed_run,
)
from tests.integration.jobs.test_prior_unseals import world as world  # noqa: F401
from tests.integration.research.test_seal import CARD_JSON

SPLIT = "5" * 64


def program_plan(claim: str, exposure: str) -> dict:
    plan = plan_on_columns(claim, exposure)
    plan["hypotheses"][0]["program"] |= {
        "experiment_id": "H1-main",
        "population": [{"variable": "Emp", "levels": ["Employed"], "min": None, "max": None}],
    }
    return plan


async def give_bundle(
    harness, db, run, *, ended_blind: bool = False, assessment: dict | None = None
) -> None:
    """Give a run an accepted execution stage whose report found H1 supported with MARKER."""
    stage = StageRun(
        research_run_id=run.id, stage_key="execution", engine_key="execution", status="ACCEPTED"
    )
    db.add(stage)
    await db.flush()
    estimate = {"metric": "mean_difference", "value": MARKER, "ci_low": 0.1, "ci_high": 0.2}
    body = EvidenceBundle(
        id="evidence-bundle",
        version=1,
        ended_blind=ended_blind,
        confirmatory_results=[{"experiment_id": "H1-main", "kind": "main", "estimate": estimate}],
        verdicts=[
            {
                "hypothesis_id": "H1",
                "experiment_id": "H1-main",
                "verdict": "supported",
                "statement": "H1 holds",
                "next_step": "replicate",
                "assessment": assessment or {"value": "supported", "codes": []},
                "headline": {"size": "clear", "limit": "association", "text": "Seen. Limit."},
            }
        ],
    ).model_dump(mode="json")
    key = f"runs/{run.id}/{uuid4()}.json"
    stored = await put_json(harness.app.state.file_store, key, body)
    db.add(
        RunArtifact(
            run_id=run.id,
            stage_run_id=stage.id,
            schema_id=HANDOFF_SCHEMAS[EvidenceBundle],
            version=1,
            kind="other",
            filename="evidence_bundle.json",
            content_type="application/json",
            storage_key=key,
            size_bytes=stored.size_bytes,
            sha256=stored.sha256,
        )
    )
    await db.flush()


async def test_a_withheld_claim_carries_its_assessment_codes_and_main_design(world):
    harness, db, first, second, _ = world
    plan = program_plan("e|h|>0", "Education")
    plan["hypotheses"][0]["program"]["covariates"] = ["age", "sex"]
    earlier = await unsealed_run(harness, db, first, plan=plan)
    withheld = {"value": "invalid", "codes": ["timing"], "reason": "the order is not confirmed"}
    await give_bundle(harness, db, earlier, assessment=withheld)

    (found,) = [
        r
        for r in await earlier_results(db, harness.app.state, second)
        if r.run_id == str(earlier.id)
    ]
    assert found.assessment == "invalid" and found.assessment_codes == ["timing"]
    assert found.assessment_reason == "the order is not confirmed"
    assert found.covariates == ["age", "sex"] and found.next_step == "replicate"


async def test_a_blind_end_lists_the_claim_without_a_result(world):
    harness, db, first, second, _ = world
    earlier = await unsealed_run(harness, db, first, plan=program_plan("e|h|>0", "Education"))
    await give_bundle(harness, db, earlier, ended_blind=True)

    (found,) = [
        r
        for r in await earlier_results(db, harness.app.state, second)
        if r.run_id == str(earlier.id)
    ]
    assert found.verdict is None and found.estimate is None and found.headline is None


async def test_runs_of_other_owners_sealed_runs_and_other_data_are_never_told(world):
    harness, db, first, second, _ = world
    stranger = await new_stranger(db)
    theirs = await unsealed_run(
        harness, db, first, plan=program_plan("x|y|>0", "Other"), owner=stranger.id
    )
    await give_bundle(harness, db, theirs)
    elsewhere = await unsealed_run(
        harness, db, first, plan=program_plan("o|p|>0", "Else"), sha="e" * 64
    )
    await give_bundle(harness, db, elsewhere)
    sealed = await unsealed_run(harness, db, first, plan=program_plan("u|v|>0", "Sealed"))
    await give_bundle(harness, db, sealed)
    for unseal in await db.scalars(
        select(EnvelopeUnseal).where(EnvelopeUnseal.research_run_id == sealed.id)
    ):
        await db.delete(unseal)
    mine = await unsealed_run(harness, db, first, plan=program_plan("m|n|>0", "Mine"))
    await give_bundle(harness, db, mine)
    await db.flush()

    told = {r.run_id for r in await earlier_results(db, harness.app.state, second)}

    # positive control: the owner's own unsealed run on the same file is told
    assert str(mine.id) in told
    assert not told & {str(theirs.id), str(elsewhere.id), str(sealed.id)}


async def give_card(harness, db, run, mask: str) -> None:
    """Give a run an accepted data card whose split holds ``mask``, and bind its case to it."""
    stage = StageRun(
        research_run_id=run.id, stage_key="dataset", engine_key="dataset", status="ACCEPTED"
    )
    db.add(stage)
    await db.flush()
    card = CARD_JSON | {"split": CARD_JSON["split"] | {"mask_sha256": mask}}
    key = f"runs/{run.id}/{uuid4()}.json"
    stored = await put_json(harness.app.state.file_store, key, card)
    db.add(
        RunArtifact(
            run_id=run.id,
            stage_run_id=stage.id,
            schema_id=DATASET_DATA_CARD,
            version=1,
            kind="other",
            filename="card.json",
            content_type="application/json",
            storage_key=key,
            size_bytes=stored.size_bytes,
            sha256=stored.sha256,
        )
    )
    run.research_case = {
        **run.research_case,
        "dataset": {
            "dataset_version_id": str(run.dataset_version_id),
            "snapshot_sha256": "a" * 64,
            "card_sha256": stored.sha256,
            "storage": "platform",
        },
    }
    await db.flush()


async def test_a_rerun_on_the_same_split_is_told_its_confirmation_rows_were_seen(world):
    harness, db, first, second, _ = world
    same = await unsealed_run(harness, db, first, plan=program_plan("e|h|>0", "Education"))
    other = await unsealed_run(harness, db, first, plan=program_plan("m|n|>0", "Other"))
    await give_bundle(harness, db, same)
    await give_bundle(harness, db, other)
    await give_card(harness, db, same, SPLIT)
    await give_card(harness, db, other, "6" * 64)
    await give_card(harness, db, second, SPLIT)

    told = {r.run_id: r.same_rows for r in await earlier_results(db, harness.app.state, second)}

    # no seal exists yet at the hypothesis stage: the data card's split decides. Control: a run
    # whose split differs is told so, and a run with no card is unknown, never "same"
    assert told[str(same.id)] is True
    assert told[str(other.id)] is False
    assert json.dumps(told).count("true") == 1

"""A hypothesis stage run is told what the owner's earlier unsealed runs on the same data tested and
found: each claim with its verdict, estimate, interval, headline and next step. Runs of other
owners, runs never unsealed and runs on other data are never told here."""

from uuid import uuid4

from logos_contract import Inputs
from logos_contract.artifacts import claim_scope
from logos_contract.handoff import HANDOFF_SCHEMAS, EvidenceBundle
from sqlalchemy import select

from management.infra.file_store import put_json
from management.research.jobs.earlier_results import earlier_results
from management.research.jobs.envelope_models import EnvelopeUnseal
from management.research.jobs.models import ResearchSeal
from management.research.models import RunArtifact, StageRun
from management.research.orchestrator import start_stage
from tests.integration.jobs.test_prior_unseals import (
    MARKER,
    new_stranger,
    plan_on_columns,
    unsealed_run,
    version_of,
)
from tests.integration.jobs.test_prior_unseals import world as world  # noqa: F401

HYPOTHESIS = "hypothesis"
SPLIT = "5" * 64


def program_plan(claim: str, exposure: str) -> dict:
    plan = plan_on_columns(claim, exposure)
    plan["hypotheses"][0]["program"] |= {
        "experiment_id": "H1-main",
        "population": [{"variable": "Emp", "levels": ["Employed"], "min": None, "max": None}],
    }
    return plan


async def give_bundle(harness, db, run, *, ended_blind: bool = False) -> None:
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
                "assessment": {"value": "supported", "codes": []},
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


async def give_seal(db, run, split: str | None) -> None:
    db.add(
        ResearchSeal(
            research_run_id=run.id,
            stage_key="dataset",
            plan_sha256="a" * 64,
            spec_sha256="b" * 64,
            case_version=1,
            dataset_version_id=(await version_of(db, run)).id,
            snapshot_sha256="s" * 64,
            card_sha256="c" * 64,
            split_mask_sha256=split,
            confirmatory=True,
        )
    )
    await db.flush()


async def start_hypothesis(harness, db, run):
    config = harness.app.state.settings.pipelines["default"][0]
    assert config.engine == HYPOTHESIS
    return await start_stage(db, harness.app.state, run, config, inputs=Inputs())


async def test_the_hypothesis_stage_is_told_what_the_owners_earlier_run_found(world):
    harness, db, first, second, fakes = world
    earlier = await unsealed_run(harness, db, first, plan=program_plan("e|h|>0", "Education"))
    await give_bundle(harness, db, earlier)
    await give_seal(db, earlier, SPLIT)
    await give_seal(db, second, SPLIT)

    await start_hypothesis(harness, db, second)

    told = fakes[HYPOTHESIS].requests[-1].inputs
    (found,) = [r for r in told.earlier_results if r.run_id == str(earlier.id)]
    assert (found.exposure, found.outcome, found.hypothesis_id) == (["Education"], ["JobSat"], "H1")
    assert found.population[0]["variable"] == "Emp"
    assert found.claim_scope == claim_scope("mean_difference", "mean", found.population)
    assert found.claim_scope != claim_scope("mean_difference", "mean", [])
    assert (found.verdict, found.assessment, found.estimate) == ("supported", "supported", MARKER)
    assert (found.ci_low, found.ci_high, found.metric) == (0.1, 0.2, "mean_difference")
    assert found.headline == "Seen. Limit." and found.next_step == "replicate"
    assert found.same_rows is True and found.unsealed_at is not None
    # the first run of the fixture has a plan and no report: its claims are listed with no result
    without = [r for r in told.earlier_results if r.run_id == str(first.id)]
    assert without and all(r.verdict is None and r.estimate is None for r in without)
    # the counts of every look, other owners' too, come with it
    assert {p.claim_key for p in told.prior_unseals} >= {"e|h|>0"}


async def test_another_split_is_not_the_same_rows_and_an_unknown_split_is_unknown(world):
    harness, db, first, second, _ = world
    earlier = await unsealed_run(harness, db, first, plan=program_plan("e|h|>0", "Education"))
    await give_bundle(harness, db, earlier)
    await give_seal(db, earlier, "6" * 64)

    unknown = await earlier_results(db, harness.app.state, second)
    assert {r.same_rows for r in unknown if r.run_id == str(earlier.id)} == {None}
    await give_seal(db, second, SPLIT)
    other = await earlier_results(db, harness.app.state, second)
    assert {r.same_rows for r in other if r.run_id == str(earlier.id)} == {False}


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


async def test_a_first_run_and_a_run_without_data_are_told_nothing(world):
    harness, db, first, second, _ = world
    assert await earlier_results(db, harness.app.state, first) == []
    second.dataset_version_id = None
    assert await earlier_results(db, harness.app.state, second) == []

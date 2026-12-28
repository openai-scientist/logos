"""The state of a data Workspace is computed once per new record, not again at every call: its
core record is kept between operations (``store.Projections``) and grows by the lines written
after it, the ``Cleaning`` is made once while what it is made of stays, the facts of a table are
computed once per hash (``logos_dataset.facts``), and a read opens no write and writes nothing."""

from contextlib import asynccontextmanager
from uuid import UUID

import pytest
from logos_data.objects import Limitation
from logos_data.record import _line
from logos_dataset import seal as seal_core
from logos_dataset import suite as suite_core
from logos_dataset.facts import FACTS

from management.workspace.data import jobs as jobs_module
from management.workspace.data import service
from management.workspace.data.jobs import jobs_of
from management.workspace.data.store import projections_of
from management.workspace.record import CORE, Actor, append_record, object_id, study_writes
from tests.helpers.harness import Harness
from tests.integration.workspace.helpers import add_step, approve_step, phases_url, records, study
from tests.integration.workspace.test_workspace_data import _checked

READS = (
    service.findings,
    lambda r: service.findings_of(r, "library"),
    service.dictionary,
    lambda r: service.coverage_card(service.cleaning(r), keep=False),
    service.steps,
    service.versions,
    service.params,
    service.timing_questions,
    service.features,
    service.data_context,
)


def _counting(monkeypatch, owner, name: str) -> list[int]:
    calls: list[int] = []
    real = getattr(owner, name)

    def counted(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(owner, name, counted)
    return calls


@pytest.fixture
def made(monkeypatch) -> dict[str, list[int]]:
    """How many times the costly work ran: a ``Cleaning`` made, the rows of a table hashed, the
    checks that read no outcome, and a write opened by an operation."""
    FACTS.clear()
    built: list[int] = []

    class Counted(service.Cleaning):
        def __init__(self, *args, **kwargs):
            built.append(1)
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(service, "Cleaning", Counted)
    writes: list[int] = []
    real_writes = jobs_module.study_writes

    @asynccontextmanager
    async def counted_writes(*args, **kwargs):
        writes.append(1)
        async with real_writes(*args, **kwargs) as db:
            yield db

    monkeypatch.setattr(jobs_module, "study_writes", counted_writes)
    return {
        "cleaning": built,
        "rows_sha256": _counting(monkeypatch, seal_core, "rows_sha256"),
        "table_checks": _counting(monkeypatch, suite_core, "_table_checks"),
        "writes": writes,
    }


def _actor(s) -> Actor:
    return Actor("user", UUID(s.session["user"]["id"]), "test")


async def test_reads_and_progress_build_the_cleaning_once_and_write_nothing(harness: Harness, made):
    async with harness.client() as client:
        s = await study(harness, client)
        harness.app.state.workspace_toolkits = None
        ws, base = await _checked(harness, client, s)
        jobs, workspace_id = jobs_of(harness.app.state), UUID(ws["id"])
        # the seal runs the suite again on the same table: its checks without the outcome are
        # the ones already computed
        await jobs.run(
            harness.app.state, workspace_id, lambda r: service.seal(r, "random", 0.2, []),
            _actor(s),
        )  # fmt: skip
        projections = projections_of(harness.app.state)
        built, applied = projections.built, projections.applied
        before = [r.id for r in await records(harness, ws["id"])]
        made["cleaning"].clear()
        made["writes"].clear()
        for i in range(20):
            await jobs.run(harness.app.state, workspace_id, READS[i % len(READS)], _actor(s))
            answer = await client.get(f"{base}/progress")
            assert answer.status_code == 200, answer.text
        after = [r.id for r in await records(harness, ws["id"])]

    assert len(made["cleaning"]) <= 1  # the cards after the seal may have built it already
    assert (projections.built, projections.applied) == (built, applied)
    # a read opens no write and writes nothing
    assert made["writes"] == [] and after == before
    # one table: its rows hashed once, its checks without the outcome computed once
    assert len(made["rows_sha256"]) == 1
    assert len(made["table_checks"]) == 1


async def _scenario(harness, client, s) -> tuple[dict, str]:
    """A step proposed and approved, the content sealed, the next phase entered."""
    ws, base = await _checked(harness, client, s)
    proposed = await add_step(
        harness, client, s, ws,
        kind="to_missing", columns=["pdays"],
        params={"values": [999], "reason": "not_applicable"},
        reason="999 is no number of days",
    )  # fmt: skip
    assert proposed.status_code == 201, proposed.text
    step_id = proposed.json()["data"]["steps"][-1]["id"]
    approved = await approve_step(harness, client, s, ws, step_id, reason="right")
    assert approved.status_code in (200, 201), approved.text
    jobs, workspace_id = jobs_of(harness.app.state), UUID(ws["id"])
    await jobs.run(
        harness.app.state, workspace_id, lambda r: service.seal(r, "random", 0.2, []), _actor(s)
    )
    rows = (await client.get(phases_url(base))).json()["data"]["phases"]
    (now,) = [p for p in rows if p["current"]]
    to = rows[now["phase"] + 1]["key"]
    moved = await client.post(
        phases_url(base), json={"to": to, "summary": "the data are chosen"}, headers=s.headers
    )
    assert moved.status_code == 201, moved.text
    return ws, base


def _state(r) -> dict:
    return {
        "progress": service.progress(r),
        "phases": service.phase_rows(r),
        "handoff": service.handoff(r),
    }


async def test_the_kept_record_gives_what_a_record_read_from_the_start_gives(
    harness: Harness, made
):
    async with harness.client() as client:
        s = await study(harness, client)
        harness.app.state.workspace_toolkits = None
        ws, _ = await _scenario(harness, client, s)
        jobs, workspace_id = jobs_of(harness.app.state), UUID(ws["id"])
        projections = projections_of(harness.app.state)
        built = projections.built
        kept = await jobs.run(harness.app.state, workspace_id, _state, _actor(s))
        assert projections.built == built  # the kept record answered
        projections.drop(workspace_id)
        fresh = await jobs.run(harness.app.state, workspace_id, _state, _actor(s))
        assert projections.built == built + 1  # read from the start
    assert kept["progress"]["clean_version"] is not None
    assert kept == fresh


async def test_a_record_written_elsewhere_shows_at_the_next_call(harness: Harness, made):
    async with harness.client() as client:
        s = await study(harness, client)
        harness.app.state.workspace_toolkits = None
        ws, _ = await _checked(harness, client, s)
        jobs, workspace_id = jobs_of(harness.app.state), UUID(ws["id"])

        def texts(r) -> list[str]:
            return [x.text for x in service.cleaning(r).limitations()]

        assert "written by another process" not in await jobs.run(
            harness.app.state, workspace_id, texts, _actor(s)
        )
        version = await jobs.run(
            harness.app.state, workspace_id, lambda r: service.cleaning(r).version.id, _actor(s)
        )
        projections = projections_of(harness.app.state)
        built, applied = projections.built, projections.applied
        # as another process would: a core line written to the Study Record, past the kept one
        item = Limitation(kind="elsewhere", text="written by another process", based_on=[version])
        async with study_writes(harness.app.state, workspace_id) as db:
            await append_record(
                db,
                workspace_id,
                kind="object.committed",
                payload={"summary": "Limitation.", CORE: _line(item)},
                object_id=object_id(item.id, workspace_id),
                object_kind="data.limitation",
                version=1,
                status="committed",
                actor_kind="user",
                actor_user_id=None,
            )
        seen = await jobs.run(harness.app.state, workspace_id, texts, _actor(s))
    assert "written by another process" in seen
    # the kept record grew by that one line; nothing was read again from the start
    assert (projections.built, projections.applied) == (built, applied + 1)


async def test_a_failed_operation_leaves_the_kept_record_as_the_study_record_holds_it(
    harness: Harness, made
):
    async with harness.client() as client:
        s = await study(harness, client)
        harness.app.state.workspace_toolkits = None
        ws, _ = await _checked(harness, client, s)
        jobs, workspace_id = jobs_of(harness.app.state), UUID(ws["id"])

        def append_then_fail(r):
            service.cleaning(r).add_limitation("never", "never written")
            raise service.CleaningError("refused after appending")

        with pytest.raises(service.CleaningError):
            await jobs.run(harness.app.state, workspace_id, append_then_fail, _actor(s))
        seen = await jobs.run(
            harness.app.state,
            workspace_id,
            lambda r: [x.text for x in service.cleaning(r).limitations()],
            _actor(s),
        )
    assert "never written" not in seen


async def test_a_seal_that_mixes_the_periods_needs_why_and_says_so_on_the_label(
    harness: Harness, monkeypatch
):
    monkeypatch.setattr(service, "drifting", lambda cleaning: ["rate"])
    async with harness.client() as client:
        s = await study(harness, client)
        harness.app.state.workspace_toolkits = None
        ws, _ = await _checked(harness, client, s)
        jobs, workspace_id = jobs_of(harness.app.state), UUID(ws["id"])

        def sealed(why: str):
            return jobs.run(
                harness.app.state,
                workspace_id,
                lambda r: service.seal_knowing(r, "random", 0.2, [], why),
                _actor(s),
            )

        with pytest.raises(service.CleaningError, match="change along the file"):
            await sealed(" ")
        # the refusal decided nothing: the seal can still be made
        await sealed("the rows were shuffled at export")
        said = await jobs.run(
            harness.app.state,
            workspace_id,
            lambda r: [x for x in r.items(Limitation) if x.kind == service.SEAL_MIXES_PERIODS],
            _actor(s),
        )
    assert len(said) == 1 and "shuffled at export" in said[0].text

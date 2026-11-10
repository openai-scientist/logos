import asyncio
import json

import httpx
from logos_contract import OversightSettings

from logos_oversight.api.app import create_app
from logos_oversight.jobs import Jobs
from logos_oversight.settings import Settings
from tests.helpers import (
    HYPOTHESES,
    KEY,
    FakePlatform,
    FakeWeb,
    ScriptedLLM,
    blob,
    call,
    decision,
    ref,
    request,
    tmp_store,
)


def _setup(tmp_path, artifacts, lead_replies):
    platform = FakePlatform(artifacts)
    replies = {"lead": list(lead_replies)}

    def factory(cfg, *, role, meter, timeout):
        return ScriptedLLM(replies[role], role=role, meter=meter)

    settings = Settings(service_key=KEY, store_dir=tmp_path / "store")
    jobs = Jobs(
        settings,
        tmp_store(tmp_path),
        llm_factory=factory,
        transport=platform.transport,
        web_transport=FakeWeb().transport,
    )
    app = create_app(settings, jobs=jobs)
    client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://pi")
    return platform, jobs, client


async def _drain(jobs):
    await asyncio.gather(*jobs.tasks.values())


async def test_consultation_runs_in_background_and_calls_back(tmp_path):
    content = blob(HYPOTHESES)
    req = request(artifacts=[ref("a1", content, schema="hypothesis.hypotheses/v1", role="primary")])
    accept = decision("accept", selection={"hypothesis_ids": ["H1", "H3"]})
    platform, jobs, client = _setup(tmp_path, {"a1": content}, [call("decide", **accept)])
    body = json.loads(req.model_dump_json(by_alias=True))
    body["models"]["lead"]["api_key"] = "secret-key-value"

    async with client:
        assert (await client.post("/consultations", json=body)).status_code == 401
        headers = {"X-Service-Key": KEY}
        first = await client.post("/consultations", json=body, headers=headers)
        assert first.status_code == 202 and first.json()["created"] is True
        again = await client.post("/consultations", json=body, headers=headers)
        assert again.status_code == 200 and again.json()["created"] is False
        await _drain(jobs)
        state = await client.get("/consultations/c-0001", headers=headers)

    assert state.json()["status"] == "decided"
    assert platform.results[0]["decision"]["selection"] == {"hypothesis_ids": ["H1", "H3"]}
    assert [t["tool"] for t in platform.results[0]["trace"]] == ["decide"]
    assert set(platform.seen_keys) == {KEY}
    stored = (tmp_path / "store" / "c-0001.json").read_text(encoding="utf-8")
    assert "secret-key-value" not in stored


async def test_capabilities_list_the_kinds_the_pi_decides(tmp_path):
    _, _, client = _setup(tmp_path, {}, [])
    async with client:
        capabilities = await client.get("/capabilities", headers={"X-Service-Key": KEY})
    assert capabilities.json()["kinds"] == [
        "charter",
        "stage_outcome",
        "failure",
        "close",
    ]


async def test_agent_failure_is_reported_with_its_trace(tmp_path):
    req = request()
    platform, jobs, client = _setup(tmp_path, {}, [call("list_artifacts")] * 24)
    async with client:
        jobs.submit(req)
        await _drain(jobs)
    result = platform.results[0]
    assert result["status"] == "failed" and result["failure"]["code"] == "step_limit"
    # The loop stops a model that only repeats itself, long before the turn limit.
    assert len(result["trace"]) < 24
    assert "only repeated earlier calls" in result["failure"]["message"]


async def test_restart_marks_running_consultations_failed(tmp_path):
    store = tmp_store(tmp_path)
    store.create("c-9", {"callback_url": "http://platform.test/cb/c-9"})
    delivered = []

    def handler(request):
        delivered.append(json.loads(request.content))
        return httpx.Response(200)

    jobs = Jobs(
        Settings(service_key=KEY, store_dir=tmp_path / "store"),
        store,
        transport=httpx.MockTransport(handler),
    )
    jobs.fail_interrupted()
    assert store.read("c-9")["result"]["failure"]["code"] == "pi_restarted"
    await _drain(jobs)
    assert delivered[0]["failure"]["code"] == "pi_restarted"


async def test_health_is_public(tmp_path):
    _, _, client = _setup(tmp_path, {}, [])
    async with client:
        response = await client.get("/health")
    assert response.json()["status"] == "ok"


async def test_llm_timeout_comes_from_the_request_settings(tmp_path):
    content = blob(HYPOTHESES)
    req = request(artifacts=[ref("a1", content, schema="hypothesis.hypotheses/v1", role="primary")])
    req = req.model_copy(update={"settings": OversightSettings(llm_timeout_seconds=42)})
    accept = decision("accept", selection={"hypothesis_ids": ["H1", "H3"]})
    platform = FakePlatform({"a1": content})
    timeouts = []

    def factory(cfg, *, role, meter, timeout):
        timeouts.append(timeout)
        return ScriptedLLM([call("decide", **accept)], role=role, meter=meter)

    settings = Settings(service_key=KEY, store_dir=tmp_path / "store")
    jobs = Jobs(
        settings,
        tmp_store(tmp_path),
        llm_factory=factory,
        transport=platform.transport,
        web_transport=FakeWeb().transport,
    )
    assert jobs.submit(req)
    await _drain(jobs)
    assert timeouts == [42]


async def test_job_stops_at_its_token_budget(tmp_path):
    # Each scripted call uses 110 tokens; the request allows 300 in all, so the lead stops at the
    # budget (not at its own 600,000 cap) and the Platform hears token_limit.
    content = blob(HYPOTHESES)
    req = request(
        artifacts=[ref("a1", content, schema="hypothesis.hypotheses/v1", role="primary")],
        token_budget=300,
    )
    reads = [call("list_artifacts") for _ in range(10)]
    platform, jobs, _ = _setup(tmp_path, {"a1": content}, reads)
    assert jobs.submit(req)
    await _drain(jobs)

    result = platform.results[0]
    assert result["status"] == "failed" and result["failure"]["code"] == "token_limit"
    assert sum(u["input_tokens"] + u["output_tokens"] for u in result["usage"].values()) <= 330


async def test_delete_removes_the_record_and_the_folder_of_a_consultation(tmp_path):
    content = blob(HYPOTHESES)
    req = request(artifacts=[ref("a1", content, schema="hypothesis.hypotheses/v1", role="primary")])
    accept = decision("accept", selection={"hypothesis_ids": ["H1", "H3"]})
    _, jobs, client = _setup(tmp_path, {"a1": content}, [call("decide", **accept)])
    body = json.loads(req.model_dump_json(by_alias=True))
    body["models"]["lead"]["api_key"] = "secret-key-value"
    headers = {"X-Service-Key": KEY}
    record = tmp_path / "store" / "c-0001.json"
    folder = tmp_path / "store" / "c-0001"

    async with client:
        await client.post("/consultations", json=body, headers=headers)
        await _drain(jobs)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "journal.jsonl").write_text("one line of the consultation")
        assert record.is_file() and (folder / "journal.jsonl").is_file()  # positive control

        assert (await client.delete("/consultations/c-0001")).status_code == 401
        assert record.is_file()
        deleted = await client.delete("/consultations/c-0001", headers=headers)
        assert deleted.status_code == 200 and deleted.json()["status"] == "decided"
        assert not record.exists() and not folder.exists()
        assert (await client.get("/consultations/c-0001", headers=headers)).status_code == 404
        again = await client.delete("/consultations/c-0001", headers=headers)
        assert again.status_code == 404
        invalid = await client.delete("/consultations/..%2Fx", headers=headers)
        assert invalid.status_code == 404

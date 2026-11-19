import httpx
import pytest
from logos_contract import CONTRACT_VERSION

from management.core.engine_settings import EngineSettings
from management.core.responses import request_id_context
from management.research.engines.client import (
    EngineClient,
    EngineContractMismatch,
    EngineUnavailable,
)
from tests.fakes.engines import make_request
from tests.fakes.fake_engine import FakeEngine


def client(fake):
    return EngineClient(
        "fake",
        EngineSettings(base_url="http://fake.test", service_key=fake.service_key),
        transport=httpx.ASGITransport(app=fake.app),
    )


async def test_create_run_sends_service_key_request_id_and_real_api_key():
    fake = FakeEngine()
    token = request_id_context.set("request-from-platform")
    try:
        response = await client(fake).create_run(make_request())
    finally:
        request_id_context.reset(token)
    assert response.created
    assert fake.request_headers[0]["x-request-id"] == "request-from-platform"
    assert fake.request_headers[0]["x-service-key"] == fake.service_key
    assert len(fake.request_headers[0]["traceparent"]) == 55
    assert fake.requests[0].models.stage.api_key.get_secret_value() == "test-secret"
    assert "test-secret" not in repr(fake.requests[0])


async def test_server_error_keeps_its_status_for_run_recovery():
    engine = EngineClient(
        "fake",
        EngineSettings(base_url="http://fake.test", service_key="test"),
        transport=httpx.MockTransport(lambda _: httpx.Response(500)),
    )
    with pytest.raises(EngineUnavailable) as info:
        await engine.get_run("run-1")
    assert info.value.status_code == 500


async def test_contract_major_mismatch_rejected():
    fake = FakeEngine()
    fake.capabilities.contract_version = f"{int(CONTRACT_VERSION.split('.')[0]) + 1}.0.0"
    with pytest.raises(EngineContractMismatch):
        await client(fake).capabilities()

"""The PI service speaks the shared `logos_contract` wire models."""

from pathlib import Path

import httpx
from logos_contract import CONTRACT_VERSION, PICapabilities, PIHealth

import logos_oversight
from logos_oversight.api.app import create_app
from logos_oversight.settings import Settings
from tests.helpers import KEY


async def test_health_and_capabilities_validate_against_the_shared_models(tmp_path):
    app = create_app(Settings(service_key=KEY, store_dir=tmp_path / "store"))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://pi") as c:
        health = PIHealth.model_validate((await c.get("/health")).json())
        caps = PICapabilities.model_validate(
            (await c.get("/capabilities", headers={"X-Service-Key": KEY})).json()
        )
    assert health.contract_version == caps.contract_version == CONTRACT_VERSION


def test_service_has_no_private_contract_module():
    assert not (Path(logos_oversight.__file__).parent / "contract.py").exists()

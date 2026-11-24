from uuid import UUID

import httpx
from logos_contract import CONTRACT_VERSION, RunCreateRequest

from management.core.engine_settings import EngineSettings
from management.research.engines.registry import EngineRegistry
from tests.fakes.fake_engine import FakeEngine


async def seed_models(harness, user_id):
    from management.research.models import CredentialVersion, ModelProfile

    async with harness.factory() as db:
        for role in ("stage", "review"):
            db.add(
                ModelProfile(
                    role=role,
                    scope="global",
                    provider="openai_compatible",
                    model=role,
                    extra={},
                    updated_by_user_id=UUID(str(user_id)),
                )
            )
            db.add(
                CredentialVersion(
                    role=role,
                    version=1,
                    ciphertext=harness.app.state.secret_box.seal({"api_key": "model-test-secret"}),
                    state="active",
                )
            )
        await db.commit()


def engine_overrides():
    return dict(
        default_pipeline="default",
        dataset_pipeline="default",
        engines={
            key: {"base_url": f"http://{key}.test", "service_key": "test-service-key"}
            for key in ("hypothesis", "experiment_design")
        },
        pipelines={
            "default": [
                {"stage_key": "hypothesis", "engine": "hypothesis"},
                {
                    "stage_key": "experiment_design",
                    "engine": "experiment_design",
                    "loop_back_to": ["hypothesis"],
                },
            ]
        },
    )


def make_request(**kwargs):
    return RunCreateRequest.model_validate(
        dict(
            contract_version=CONTRACT_VERSION,
            platform_run_id="p",
            stage_run_id="s",
            stage_key="hypothesis",
            interaction_mode="light",
            token_budget=1_000_000,
            callback_url="http://platform.test/callback",
            models={
                "stage": {
                    "provider": "openai_compatible",
                    "model": "draft",
                    "api_key": "test-secret",
                },
                "review": {
                    "provider": "openai_compatible",
                    "model": "review",
                    "api_key": "test-secret",
                },
            },
        )
        | kwargs
    )


def install_fake_engines(harness):
    from management.research.engines.client import EngineClient

    fakes = {
        "hypothesis": FakeEngine(
            engine_key="hypothesis",
            output_schema="hypothesis.hypotheses/v2",
            auto_revision=False,
            callback_transport=harness.transport,
        ),
        "experiment_design": FakeEngine(
            engine_key="experiment_design",
            stage_keys=["experiment_design"],
            input_schemas=["hypothesis.hypotheses/v2"],
            output_schema="experiment_design.exp_plan/v1",
            callback_transport=harness.transport,
        ),
    }
    registry = EngineRegistry(
        {
            key: EngineClient(
                key,
                EngineSettings(**engine_overrides()["engines"][key]),
                transport=httpx.ASGITransport(app=fake.app),
            )
            for key, fake in fakes.items()
        }
    )
    harness.app.state.engines = registry
    harness.engines = registry
    return fakes

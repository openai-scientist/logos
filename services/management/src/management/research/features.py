import asyncio

from logos_contract import EVIDENCE_RECORDS

from management.core.errors import APIError
from management.research.orchestrator import engine_capabilities
from management.research.schemas.system import (
    Feature,
    PipelineItem,
    PipelineStageItem,
    SystemFeatures,
)


def _on(key: str) -> Feature:
    return Feature(key=key, state="on")


def _not_on(key: str, reason: str, fix: str, state="off") -> Feature:
    return Feature(key=key, state=state, reason=reason, fix=fix)


#: How long the feature report waits for one engine; a slow engine is reported unreachable.
PROBE_SECONDS = 5


def _set(secret) -> bool:
    return bool(secret is not None and secret.get_secret_value())


def config_features(settings) -> list[Feature]:
    """The features that configuration alone decides. No network."""
    engines_fix = "Set ENGINES and PIPELINES."
    return [
        _on("research_engines")
        if settings.engines
        else _not_on("research_engines", "No research engine is configured.", engines_fix),
        _on("ai_pi")
        if settings.pi_service is not None
        else _not_on(
            "ai_pi",
            "The AI PI is not configured: stage outcomes wait for the researcher, "
            "and auto mode has nobody to decide.",
            "Set PI_SERVICE.",
        ),
        _on("analysis_runner")
        if _set(settings.runner_service_key)
        else _not_on(
            "analysis_runner",
            "The analysis runner has no service key: analysis jobs cannot run.",
            "Set RUNNER_SERVICE_KEY, the same value as the runner's own.",
        ),
        _on("data_connections")
        if _set(settings.connection_secret_key)
        else _not_on(
            "data_connections",
            "No connection secret key is set: database and file connections cannot be stored.",
            "Set CONNECTION_SECRET_KEY to a Fernet key.",
        ),
    ]


def _evidence_loop(settings, capabilities) -> Feature:
    """`capabilities` maps an engine key to its Capabilities, or None when unreachable."""
    fix = "Add a stage that produces evidence records, with loop_back_to, to the pipeline."
    stage_lists = [
        settings.pipelines.get(name, [])
        for name in dict.fromkeys((settings.dataset_pipeline, settings.default_pipeline))
    ]
    looped = False
    unlooped: list[str] = []
    unreachable: list[str] = []
    for stages in stage_lists:
        for stage in stages:
            caps = capabilities.get(stage.engine)
            if caps is None:
                unreachable.append(stage.engine)
            elif any(out.schema_id == EVIDENCE_RECORDS for out in caps.output_schemas):
                if stage.loop_back_to:
                    looped = True
                else:
                    unlooped.append(stage.stage_key)
    if unlooped:
        return _not_on(
            "evidence_loop",
            f"Results cannot send the run back for another round: stage {unlooped[0]} "
            "has no loop_back_to.",
            "Set loop_back_to on the stage that produces evidence records.",
            state="degraded",
        )
    if unreachable:
        return _not_on(
            "evidence_loop",
            f"Engine {unreachable[0]} is unreachable, so the evidence loop cannot be checked.",
            "Start the engine and check its address and service key.",
            state="degraded",
        )
    if looped:
        return _on("evidence_loop")
    return _not_on("evidence_loop", "No stage turns the plan into evidence.", fix)


async def _probe(app_state, key):
    """The engine's capabilities, or the code of why there are none."""
    try:
        return await asyncio.wait_for(engine_capabilities(app_state, key), PROBE_SECONDS)
    except APIError as exc:
        return exc.code
    except Exception:  # noqa: BLE001 - any other failure means the engine did not answer
        return "ENGINE_UNAVAILABLE"


async def system_features(app_state) -> SystemFeatures:
    settings = app_state.settings
    keys = list(settings.engines)
    results = await asyncio.gather(*(_probe(app_state, key) for key in keys))
    capabilities = {
        key: None if isinstance(result, str) else result
        for key, result in zip(keys, results, strict=True)
    }
    config = {feature.key: feature for feature in config_features(settings)}
    engines = config["research_engines"]
    mismatched = [k for k, r in zip(keys, results, strict=True) if r == "ENGINE_CONTRACT_MISMATCH"]
    down = [key for key in keys if capabilities[key] is None and key not in mismatched]
    if engines.state == "on" and mismatched:
        engines = _not_on(
            "research_engines",
            f"Engine {', '.join(mismatched)} speaks another contract version than the Platform.",
            "Deploy the engine and the Platform from the same release.",
            state="degraded",
        )
    elif engines.state == "on" and down:
        engines = _not_on(
            "research_engines",
            f"Engine {', '.join(down)} could not be reached.",
            "Start the engine and check its address and service key in ENGINES.",
            state="degraded",
        )
    features = [
        engines,
        config["ai_pi"],
        _evidence_loop(settings, capabilities),
        config["analysis_runner"],
        config["data_connections"],
    ]
    pipelines = [
        PipelineItem(
            key=name,
            stages=[
                PipelineStageItem(
                    stage_key=stage.stage_key,
                    engine=stage.engine,
                    loop_back_to=list(stage.loop_back_to),
                    reachable=capabilities.get(stage.engine) is not None,
                )
                for stage in stages
            ],
        )
        for name, stages in settings.pipelines.items()
    ]
    return SystemFeatures(
        features=features,
        pipelines=pipelines,
        default_pipeline=settings.default_pipeline,
        dataset_pipeline=settings.dataset_pipeline,
    )

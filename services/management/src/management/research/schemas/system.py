from typing import Literal

from pydantic import BaseModel

FeatureState = Literal["on", "off", "degraded"]


class Feature(BaseModel):
    key: str
    state: FeatureState
    reason: str | None = None
    fix: str | None = None


class PipelineStageItem(BaseModel):
    stage_key: str
    engine: str
    loop_back_to: list[str]
    reachable: bool


class PipelineItem(BaseModel):
    key: str
    stages: list[PipelineStageItem]


class SystemFeatures(BaseModel):
    features: list[Feature]
    pipelines: list[PipelineItem]
    default_pipeline: str
    dataset_pipeline: str

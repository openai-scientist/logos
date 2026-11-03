"""The production stack runs the writing engine and offers it as the last stage of the pipeline."""

import json
import re
from pathlib import Path

import yaml

from management.core.engine_settings import EngineSettings, PipelineStage, validate_pipelines

ROOT = Path(__file__).resolve().parents[4]
PROD = yaml.safe_load((ROOT / "deploy" / "docker-compose.prod.yml").read_text(encoding="utf-8"))
DEPLOY = yaml.safe_load((ROOT / ".github" / "workflows" / "deploy.yml").read_text(encoding="utf-8"))


def _default_json(name: str) -> dict:
    """The JSON a variable of the Platform's environment holds when the operator sets none."""
    raw = PROD["x-platform-environment"][name]
    body = re.fullmatch(r"\$\{" + name + r":-(.*)\}", raw, flags=re.S).group(1)
    return json.loads(re.sub(r"\$\{(\w+):\?[^}]*\}", r"key-of-\1", body))


def test_the_writing_service_is_in_the_production_stack():
    service = PROD["services"]["writing"]
    assert service["image"].endswith("/capstone-writing:${IMAGE_TAG:-latest}")
    assert service["environment"]["WRITING_SERVICE_KEY"].startswith("${WRITING_SERVICE_KEY:?")
    assert service["volumes"] == ["writing_runs:/app/project/runs"]
    assert "writing_runs" in PROD["volumes"]
    assert service["healthcheck"] == PROD["x-engine-health"]


def test_the_platform_default_has_the_writing_engine_and_stage():
    engines = _default_json("ENGINES")
    assert engines["writing"]["base_url"] == "http://writing:8000"
    pipelines = _default_json("PIPELINES")
    assert [s["stage_key"] for s in pipelines["dataset_first"]] == [
        "dataset",
        "hypothesis",
        "experiment_design",
        "execution",
        "writing",
    ]


def test_the_platform_accepts_the_default_engines_and_pipelines():
    engines = {k: EngineSettings(**v) for k, v in _default_json("ENGINES").items()}
    pipelines = {
        name: [PipelineStage(**s) for s in stages]
        for name, stages in _default_json("PIPELINES").items()
    }
    validate_pipelines(engines, pipelines, "dataset_first", "dataset_first", "http://api:8080")


def test_the_deploy_workflow_builds_the_writing_image():
    matrix = DEPLOY["jobs"]["images"]["strategy"]["matrix"]["include"]
    assert {"image": "capstone-writing", "dockerfile": "stages/writing/Dockerfile"} in matrix
    assert (ROOT / "stages" / "writing" / "Dockerfile").is_file()


def test_the_example_environment_asks_for_the_writing_key():
    lines = (ROOT / "deploy" / ".env.example").read_text(encoding="utf-8").splitlines()
    assert "WRITING_SERVICE_KEY=" in lines

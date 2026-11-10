import pytest
from pydantic import ValidationError

from management.core.config import Settings

ENGINE = {"base_url": "http://hypothesis:8000", "service_key": "k" * 40}
PIPELINES = {"default": [{"stage_key": "hypothesis", "engine": "hypothesis"}]}


def build(**overrides):
    return Settings(
        _env_file=None,
        engines={"hypothesis": ENGINE},
        pipelines=PIPELINES,
        default_pipeline="default",
        **overrides,
    )


def test_an_unknown_dataset_pipeline_is_refused():
    with pytest.raises(ValidationError, match="dataset_pipeline must name a nonempty pipeline"):
        build(dataset_pipeline="missing")


def test_a_known_dataset_pipeline_is_accepted():
    assert build(dataset_pipeline="default").dataset_pipeline == "default"


def test_no_engines_skips_the_check():
    assert Settings(_env_file=None, dataset_pipeline="missing").engines == {}

import pytest

from management.core.engine_settings import PipelineStage, stage_index
from management.core.errors import APIError


def test_a_stage_no_pipeline_names_is_refused_not_a_crash():
    pipeline = [PipelineStage(stage_key="hypothesis", engine="hypothesis")]
    assert stage_index(pipeline, "hypothesis") == 0
    with pytest.raises(APIError) as refused:
        stage_index(pipeline, "experiment_design")
    assert refused.value.status_code == 409 and refused.value.code == "STAGE_RETIRED"

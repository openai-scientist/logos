from pydantic import BaseModel, ConfigDict


class ContractModel(BaseModel):
    model_config = ConfigDict(extra="ignore", populate_by_name=True)


EXPERIMENT_DESIGN_EXPERIMENT_INDEX = "experiment_design.experiment_index/v2"

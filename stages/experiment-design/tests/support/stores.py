"""A small run workspace for unit tests of the science."""

from logos_experiment_design.config import RunConfig
from logos_experiment_design.persistence.store import RunStore


def store_for(tmp_path):
    source = tmp_path / "hypothesis.md"
    source.write_text("Exact hypothesis: compare two measurements.\n", encoding="utf-8")
    return RunStore.create(tmp_path / "runs", [source], {"run": RunConfig().model_dump()}, {})

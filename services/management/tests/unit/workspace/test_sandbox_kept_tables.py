"""A turn that goes on after the researcher's answer still knows what its container holds."""

from management.workspace.data.sandbox import EXPLORATION, DataSandbox


class Container:
    """A live session: only which one it is matters."""


def _sandbox() -> DataSandbox:
    return DataSandbox(context=None, found=None, version=None, min_cell=5, columns=[],
                       files={"features.parquet": b"x"})  # fmt: skip


def test_the_outcome_loaded_before_a_question_is_still_loaded_after_it():
    container = Container()
    before, after, other = _sandbox(), _sandbox(), _sandbox()
    before.bind(container)
    before.tables[EXPLORATION] = "sha"
    after.bind(container)
    other.bind(Container())
    assert EXPLORATION in after.tables and EXPLORATION not in other.tables

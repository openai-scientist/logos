from types import SimpleNamespace

import pytest


@pytest.fixture
def options():
    return SimpleNamespace(
        min_cell=5,
        high_missing=0.5,
        max_levels=30,
        text_codes_max=5,
        numeric_share=0.98,
        ordinal_max_levels=11,
        exploration_fraction=0.3,
        max_unpacked_bytes=1_500_000_000,
    )

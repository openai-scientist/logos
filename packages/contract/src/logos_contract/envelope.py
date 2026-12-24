"""Values as JSON carries them, so a digest is the same before sending and after receiving."""

import math
from typing import Any


def as_sent(value: Any) -> Any:
    """``value`` as JSON carries it: a number that is not finite (NaN, infinity) becomes null,
    as pydantic writes it, so a digest taken before sending is the one taken after receiving."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: as_sent(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [as_sent(item) for item in value]
    return value

"""Every analysis family the runner can estimate; importing this package registers them."""

from logos_runner.registry import means, regression, tables
from logos_runner.registry.core import (
    CI_LEVEL,
    REGISTRY,
    Analysis,
    NotComputedError,
    diagnose,
    estimate,
    family,
)

__all__ = [
    "CI_LEVEL",
    "REGISTRY",
    "Analysis",
    "NotComputedError",
    "diagnose",
    "estimate",
    "family",
    "means",
    "regression",
    "tables",
]

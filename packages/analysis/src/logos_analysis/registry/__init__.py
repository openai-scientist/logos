"""Every analysis family a registered program can name; importing this package registers them."""

from logos_analysis.registry import means, regression, tables
from logos_analysis.registry.core import (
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

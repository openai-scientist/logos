"""Every analysis family the runner can estimate; importing this package registers them."""

from logos_analysis.registry import means, regression, survey, tables
from logos_analysis.registry.core import (
    CI_LEVEL,
    REGISTRY,
    SURVEY_REGISTRY,
    Analysis,
    Design,
    NotComputedError,
    diagnose,
    estimate,
    family,
)

__all__ = [
    "CI_LEVEL",
    "REGISTRY",
    "SURVEY_REGISTRY",
    "Analysis",
    "Design",
    "NotComputedError",
    "diagnose",
    "estimate",
    "family",
    "means",
    "regression",
    "survey",
    "tables",
]

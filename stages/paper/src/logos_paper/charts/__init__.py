"""The registry of charts and the rendering of figures."""

from logos_paper.charts.model import objects_of
from logos_paper.charts.registry import (
    REGISTRY,
    ChartEntry,
    Rendered,
    RenderInput,
    figure_problems,
    render_slot,
)

__all__ = [
    "REGISTRY",
    "ChartEntry",
    "RenderInput",
    "Rendered",
    "figure_problems",
    "objects_of",
    "render_slot",
]

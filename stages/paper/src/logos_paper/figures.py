"""The figures of the pack: every plan slot drawn through the chart registry, with the drawn
numbers checked against their records."""

from __future__ import annotations

import hashlib
import json
import threading
from dataclasses import dataclass, field

from logos_contract.handoff import AnalysisPlan, EvidenceBundle

from logos_paper.charts import REGISTRY, figure_problems, objects_of, render_slot
from logos_paper.document import FigureFile, FigureMeta


@dataclass
class Drawn:
    figures: list[FigureMeta] = field(default_factory=list)
    files: dict[str, bytes] = field(default_factory=dict)  # pack path -> bytes
    #: Slot id -> why it is not drawn, or what its drawing gets wrong.
    problems: dict[str, list[str]] = field(default_factory=dict)


_KEPT = 4  # drawn sets held in memory at once
_drawn: dict[str, Drawn] = {}
_lock = threading.Lock()  # runs draw from their tool threads


def pack_paths(slot_id: str) -> FigureFile:
    return FigureFile(png=f"figures/{slot_id}.png", pdf=f"figures/{slot_id}.pdf")


def draw_figures(
    bundle: EvidenceBundle, plan: AnalysisPlan, variants: dict[str, int] | None = None
) -> Drawn:
    """``variants`` gives a slot a wider layout with larger fonts (after a visual finding). The
    same inputs are drawn once per process: every render of a changed manuscript reuses them."""
    key = hashlib.sha256(
        json.dumps(
            [bundle.model_dump(mode="json"), plan.model_dump(mode="json"), variants or {}],
            sort_keys=True,
        ).encode()
    ).hexdigest()
    with _lock:
        kept = _drawn.get(key)
    if kept is not None:
        return kept
    drawn = _draw(bundle, plan, variants or {})
    with _lock:
        while len(_drawn) >= _KEPT:
            _drawn.pop(next(iter(_drawn)))
        _drawn[key] = drawn
    return drawn


def _draw(bundle: EvidenceBundle, plan: AnalysisPlan, variants: dict[str, int]) -> Drawn:
    drawn = Drawn()
    objects = objects_of(bundle, plan)
    for slot in plan.figure_slots:
        rendered = render_slot(slot, bundle, plan, variants.get(slot["id"], 0))
        if isinstance(rendered, str):
            drawn.problems[slot["id"]] = [rendered]
            continue
        files = pack_paths(slot["id"])
        drawn.files[files.png] = rendered.png
        drawn.files[files.pdf] = rendered.pdf
        entry = REGISTRY[slot["chart_key"]]
        drawn.figures.append(
            FigureMeta(
                slot_id=slot["id"],
                chart_key=slot["chart_key"],
                placement=slot.get("placement", "main"),
                caption=rendered.caption,
                standard=f"{entry.standard} (doi:{entry.standard_doi})",
                files=files,
                drawn=rendered.drawn,
                elements=rendered.elements,
                hypothesis_id=slot.get("hypothesis_id"),
            )
        )
        problems = figure_problems(
            rendered.drawn, rendered.elements, objects, entry.required_elements
        )
        if problems:
            drawn.problems[slot["id"]] = problems
    return drawn

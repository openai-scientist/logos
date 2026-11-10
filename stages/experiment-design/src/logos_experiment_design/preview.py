"""The preview of the plan on fake data: what the plan gives on the twin when the effect equals the
smallest effect that matters and when there is no effect, as a text table printed by code.

Both rows come from the design diagnosis, which runs the program on the twin. The twin is built
only from released aggregates, so the preview reads no outcome of the real rows."""

from __future__ import annotations

from typing import Any

from logos_engine.harness import Workspace

from logos_experiment_design.plan import current_diagnosis
from logos_experiment_design.workspace import hypotheses_of, mapping

#: The direction that predicts an effect inside the band around zero.
EQUIVALENCE = "≈ 0"
HEADER = (
    "Preview on fake data. The table shows what this plan gives on a stand-in built only from "
    "released summaries, so it reads none of your real outcomes."
)
COLUMNS = ("Case", "Typical estimate", "Test result", "Verdicts")


def _verdicts(found: dict[str, Any]) -> str:
    shares = found.get("shares") or {}
    if not shares:
        return "not computed"
    return ", ".join(f"{verdict} {share:.0%}" for verdict, share in shares.items() if share > 0)


def _rows(entry: dict[str, Any]) -> list[tuple[str, str, str, str]]:
    """The two rows of one diagnosis: the effect at the margin, then no effect."""
    sesoi, alpha = entry["sesoi"], entry["alpha"]
    planted = entry["planted"]
    at_margin_rate, at_null_rate = entry["power"]["value"], entry["null"]["false_positive_rate"]
    if entry["direction"] == EQUIVALENCE:
        # the diagnosis counts, for an equivalence claim, an interval inside the band
        at_margin_rate, at_null_rate = at_null_rate, at_margin_rate
        meaning = "interval inside the band"
    else:
        meaning = f"rejects no effect at level {alpha:g}"
    outcomes = entry.get("outcomes") or {}
    return [
        (
            f"Effect equal to the margin ({sesoi:g})",
            f"{planted['mean_estimate']:.3g}",
            f"{meaning} in {at_margin_rate:.0%} of runs",
            _verdicts(outcomes.get("at_sesoi") or {}),
        ),
        (
            "No effect",
            "about 0",
            f"{meaning} in {at_null_rate:.1%} of runs",
            _verdicts(outcomes.get("at_null") or {}),
        ),
    ]


def preview_words(ws: Workspace) -> str:
    """The preview of every hypothesis that has a current diagnosis, as one text table each; empty
    when none has."""
    blocks = []
    for h in hypotheses_of(ws):
        entry = current_diagnosis(ws, h["id"])
        if entry is None:
            continue
        exposure = (mapping(ws, "estimands").get(h["id"]) or {}).get("exposure") or {}
        title = (
            f"{h['id']}: {exposure.get('variable') or ', '.join(h['exposure'])} -> "
            + ", ".join(h["outcome"])
        )
        rows = _rows(entry)
        lines = [
            title,
            "| " + " | ".join(COLUMNS) + " |",
            "|" + "|".join("---" for _ in COLUMNS) + "|",
            *["| " + " | ".join(row) + " |" for row in rows],
        ]
        blocks.append("\n".join(lines))
    return "\n".join([HEADER, *blocks]) if blocks else ""

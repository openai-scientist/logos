"""Where the stage stands, counted from the workspace, for the agent of a task that starts after
others ended. The agents of the stage do not share a conversation; this and the notes of the earlier
tasks are what they hand on, so a later agent does not read the protocol, the snapshot, the map and
the hypotheses again to learn what exists. Code counts it; no model words any line. A count that
the workspace does not hold yet is left out."""

from __future__ import annotations

from typing import Any

from logos_engine.harness import Workspace

from logos_hypothesis.evidence import background

#: Characters of a hypothesis statement shown in its line; the object holds the whole.
_STATEMENT = 160


def _labels(concepts: list[dict[str, Any]]) -> str:
    return ", ".join(str(c.get("label") or c.get("key")) for c in concepts) or "none"


def _protocol_line(ws: Workspace) -> str | None:
    protocol = ws.get("protocol")
    if not protocol:
        return None
    state = "locked" if protocol.get("locked") else "written, not locked"
    return (
        f"- protocol: {state}; exposures: {_labels(protocol.get('exposures') or [])}; "
        f"outcomes: {_labels(protocol.get('outcomes') or [])}"
    )


def _search_line(ws: Workspace) -> str | None:
    log = ws.get("search_log") or []
    if not log:
        return None
    records = ws.get("records") or []
    included = sum(1 for s in ws.get("screening") or [] if s.get("include"))
    return (
        f"- review: {max(e.get('round', 0) for e in log)} search round(s); {len(records)} records, "
        f"{included} included; {len(ws.get('cards') or [])} cards read, "
        f"{len(ws.get('appraisals') or [])} appraised"
    )


def _map_line(ws: Workspace) -> str | None:
    cells = (ws.get("evidence_map") or {}).get("cells") or []
    if not cells:
        return None
    shown = "; ".join(
        f"{c.get('exposure')} x {c.get('outcome')}: {c.get('study_count', 0)} studies"
        for c in cells
    )
    return f"- evidence map: {shown}" + ("; brief written" if ws.get("brief") else "")


def _gaps_line(ws: Workspace) -> str | None:
    chosen = ws.get("selected_gaps")
    if not chosen:
        return None
    ids = ", ".join(str(i) for i in chosen.get("ids") or []) or "none"
    by = "the researcher's" if chosen.get("confirmed") else "not yet confirmed"
    return f"- gaps chosen: {ids} ({by}); {len(ws.get('gap_anatomy') or [])} explained"


def _hypothesis_lines(ws: Workspace) -> list[str]:
    found = ws.get("hypotheses") or []
    if not found:
        return []
    rivals = ws.get("rivals") or {}
    judged = ws.get("prior_support") or {}
    lines = [f"- {len(found)} hypotheses stored:"]
    for h in found:
        hid = h.get("id")
        art = (h.get("prior_art") or {}).get("title")
        text = " ".join(str(h.get("statement") or "").split())
        parts = [
            f"origin {h.get('origin')}",
            "prior art " + (f"found ({art[:60]})" if art else "none stored"),
            f"{len((rivals.get(hid) or {}).get('rivals') or [])} rival(s)",
            "prior support judged" if hid in judged else "prior support not judged",
        ]
        lines.append(f"  - {hid}: {text[:_STATEMENT]} [{'; '.join(parts)}]")
    return lines


def _set_line(ws: Workspace) -> str | None:
    chosen = ws.get("selected_set")
    if not chosen:
        return None
    return f"- set selected: {', '.join(chosen.get('ids') or [])}; primary {chosen.get('primary')}"


def stage_digest(ws: Workspace) -> str:
    """The lines of the count; empty before the stage holds any of it."""
    held = ws.get("pinned_question") or {}
    lines = [
        f"- question pinned: {held['text']}" if held.get("text") else None,
        _protocol_line(ws),
        _search_line(ws),
        _map_line(ws),
        _gaps_line(ws),
        *_hypothesis_lines(ws),
        _set_line(ws),
        background.stage_line(ws),
    ]
    return "\n".join(line for line in lines if line)

"""The threats to validity the Writing Bank holds for one paper: those of the design the
researcher chose, those the research context ties to the paper's steps, and those whose signals
hold for the study (``threat_signals``). The writing stage's
critics read them as knowledge of where a claim of this design can be wrong; whether one applies
to this study is theirs to argue from the record, and the judge's to rule (logos spec 15, 2.4).
A draft entry is a suggestion: it never decides anything by itself."""

from __future__ import annotations

from typing import Any

from logos_writing.threat_signals import holding

#: What a critic is given of each threat.
FIELDS = (
    "id",
    "name",
    "type",
    "mechanism",
    "mitigation",
    "reportingFrame",
    "status",
    "verification",
    "signals",
)


def frame_threats(
    frame: Any, record_design: str | None = None, facts: dict[str, int] | None = None
) -> list[dict[str, Any]]:
    """The threats of the run's bank frame (``WritingBankFrame``), each once, with where the bank
    ties it: the design (``design:<id>``) or a step of the blueprint (``step:<id>``), or the fact
    of the study one of its signals holds on (``signal:<fact>``; ``facts``: the study's facts).
    The design is the one the researcher chose at the frame, else the one the plan chose before
    the lock (``record_design``, from the result package), when the frame was chosen before the
    design. Empty for a run without a frame."""
    if frame is None:
        return []
    entries = {e["id"]: e for e in frame.collections.get("threats") or [] if "id" in e}
    designs = {e["id"]: e for e in frame.collections.get("designs") or [] if "id" in e}
    chosen = [c.design for c in (frame.designs or {}).values()] or (
        [record_design] if record_design else []
    )
    tied: dict[str, list[str]] = {}
    for design_id in chosen:
        design = designs.get(design_id) or {}
        for tid in design.get("threats") or []:
            tied.setdefault(tid, []).append(f"design:{design_id}")
    for section in (frame.blueprint or {}).get("sections") or []:
        for step in section.get("steps") or []:
            for t in step.get("threats") or []:
                tid = t.get("id") if isinstance(t, dict) else t
                if tid:
                    tied.setdefault(tid, []).append(f"step:{step.get('id')}")
    for tid, entry in entries.items():
        for s in holding(entry, facts or {}):
            tied.setdefault(tid, []).append(f"signal:{s['fact']}")
    out = []
    for tid, where in tied.items():
        entry = entries.get(tid)
        if entry is None:
            continue
        out.append({**{k: entry.get(k) for k in FIELDS}, "tied_to": sorted(set(where))})
    return out


#: What a reader of the threats is given of the study's design.
DESIGN_FIELDS = ("id", "name", "assignment", "supports", "cannotSupport", "causalLicence")


def design_entries(frame: Any, record_design: str | None = None) -> list[dict[str, Any]]:
    """The bank's entries of the study's design (the frame's, else the plan's), as a reader of
    its threats reads them: how the exposure was assigned and what the design can support."""
    if frame is None:
        return []
    designs = {e["id"]: e for e in frame.collections.get("designs") or [] if "id" in e}
    chosen = [c.design for c in (frame.designs or {}).values()] or (
        [record_design] if record_design else []
    )
    return [
        {k: designs[d].get(k) for k in DESIGN_FIELDS} for d in dict.fromkeys(chosen) if d in designs
    ]


def record_design(pkg: Any) -> str | None:
    """The bank design the plan chose before the lock, as the result package carries it."""
    return getattr(pkg.protocol.specification.classification, "design", None)

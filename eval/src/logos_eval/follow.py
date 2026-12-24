"""Follow a number or a claim of a run back to where it came from: the key of
``score.json`` that holds it, the events that hold it, and for each event its chain of parents up
to the run, with the model call that asked for a tool, the blobs that keep the contents, and the
commit the run ran on."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from logos_eval import scores

Json = dict[str, Any]
SHOWN = 6  # events shown for a needle found in many


def _paths(value: Any, needle: str, at: str = "") -> list[tuple[str, Any]]:
    """The keys of a JSON value whose name or text holds the needle."""
    out: list[tuple[str, Any]] = []
    if isinstance(value, dict):
        for k, v in value.items():
            here = f"{at}/{k}"
            if needle in str(k):
                out.append((here, v))
            else:
                out += _paths(v, needle, here)
    elif isinstance(value, list):
        for i, v in enumerate(value):
            out += _paths(v, needle, f"{at}/{i}")
    elif needle in json.dumps(value, ensure_ascii=False):
        out.append((at, value))
    return out


def _brief(e: Json) -> Json:
    keep = ("id", "kind", "layer", "workspace", "actor", "phase", "start", "end", "status",
            "duration_ms", "link")  # fmt: skip
    out = {k: e[k] for k in keep if e.get(k) is not None}
    blobs = [v["blob"] for v in e.values() if isinstance(v, dict) and "blob" in v]
    for v in e.values():  # a call's input and a tool's result keep their contents by hash
        if isinstance(v, dict) and v.get("sha256"):
            blobs.append(v["sha256"])
    return out | ({"blobs": blobs} if blobs else {})


def chain(by_id: dict[str, Json], event: Json, tree: list[Json]) -> list[Json]:
    """The event and its parents up to the run; a tool call names the model call that asked it."""
    out, at = [], event
    while at is not None:
        step = _brief(at)
        if at["layer"] == "tool":
            call = at["id"].rsplit(":", 1)[-1]
            asked = next((m for m in tree if m["layer"] == "model" and m["parent"] == at["parent"]
                          and any(a.get("call_id") == call for a in m.get("asked") or [])),
                         None)  # fmt: skip
            if asked:
                step["asked_by"] = _brief(asked)
        out.append(step)
        at = by_id.get(at.get("parent") or "")
    return out


def follow(folder: Path, needle: str) -> Json:
    """Where the needle is in ``score.json`` and ``run.json``, and the events that hold it."""
    run = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    found: Json = {"run": folder.name, "needle": needle,
                   "commit": run.get("commit"), "uncommitted_sha256": run.get("uncommitted_sha256"),
                   "prompt_sha256": sorted(set(run.get("prompt_sha256") or []))}  # fmt: skip
    newest = scores.latest_path(folder)
    for name, path in (("score.json", newest), ("run.json", folder / "run.json")):
        if path is not None and path.is_file():
            hits = _paths(json.loads(path.read_text(encoding="utf-8")), needle)
            found[name] = [{"key": k, "value": v if len(json.dumps(v)) < 400 else "(long)"}
                           for k, v in hits[:SHOWN]]  # fmt: skip
    tree = [json.loads(t) for t in (folder / "events.jsonl").read_text(encoding="utf-8")
            .splitlines() if t]  # fmt: skip
    by_id = {e["id"]: e for e in tree}
    exact = [by_id[needle]] if needle in by_id else []
    held = exact or [e for e in tree if needle in json.dumps(e, ensure_ascii=False)]
    found["events_holding_it"] = len(held)
    found["chains"] = [chain(by_id, e, tree) for e in held[:SHOWN]]
    return found

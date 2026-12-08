"""Live view snapshots for the Dataset Run Studio scenes.

After key workspace objects are written, emits a compact, disclosure-scrubbed ``dataset.live.view``
patch matching the exact structure of the published ``data_card``, ``snapshot``, and ``story``
artifacts. Every emit uses ``check=False`` and never raises into stage logic.
"""

from __future__ import annotations

import hashlib
import json
import weakref
from typing import Any

from logos_dataset.names import ENGINE_KEY

LIVE_VIEW = f"{ENGINE_KEY}.live.view"

_SCREEN_BY_KEY: dict[str, str] = {
    "sources": "sources",
    "documents": "sources",
    "source_attributes": "sources",
    "public_data": "sources",
    "data_card": "profile",
    "profile": "profile",
    "split": "split",
    "dictionary": "card",
    "label_groups": "labels",
    "order_encodings": "labels",
    "harmonisation": "labels",
    "anomalies": "screening",
    "data_checks": "screening",
    "findings": "screening",
    "cleaning_recipe": "repairs",
    "question_map": "roles",
    "questions": "roles",
    "outcome": "roles",
    "research_leads": "roles",
    "fitness": "review",
}

_SUMMARIES: dict[str, str] = {
    "sources": "Updated dataset sources and file summary.",
    "profile": "Updated column profile and missingness statistics.",
    "split": "Updated exploration, confirmation, and reserve row split.",
    "card": "Updated Data Card meanings and column dictionary.",
    "labels": "Updated column labels and provenance.",
    "screening": "Updated data quality checks and screening findings.",
    "repairs": "Updated cleaning recipe and repair outcomes.",
    "roles": "Updated question-to-column role mapping and pair fitness.",
    "review": "Updated dataset fitness verdict and review summary.",
}

_SEEN: weakref.WeakKeyDictionary[Any, dict[str, str]] = weakref.WeakKeyDictionary()


def _pick(mapping: dict[str, Any], keys: tuple[str, ...]) -> dict[str, Any]:
    return {k: mapping[k] for k in keys if k in mapping and mapping[k] is not None}


def _figures_of(story_doc: dict[str, Any], kinds: tuple[str, ...]) -> list[dict[str, Any]]:
    figures = story_doc.get("figures")
    if not isinstance(figures, list):
        return []
    return [f for f in figures if isinstance(f, dict) and f.get("kind") in kinds]


def _build_patch(ws: Any, screen: str) -> dict[str, Any]:
    # imported here: these modules import this one at load
    from logos_dataset import handoff, sensitive, story  # noqa: PLC0415

    with sensitive.showing():
        return _patch_of(ws, screen, handoff, story)


def _patch_of(ws: Any, screen: str, handoff: Any, story: Any) -> dict[str, Any]:
    patch: dict[str, Any] = {}
    snapshot: dict[str, Any] = {}
    card: dict[str, Any] = {}
    story_doc: dict[str, Any] = {}

    try:
        snapshot = handoff.build_snapshot(ws).model_dump(mode="json")
    except Exception:  # noqa: BLE001
        snapshot = {}

    if ws.get("data_card") is not None:
        try:
            card = handoff.build_data_card(ws)
        except Exception:  # noqa: BLE001
            card = {}
        if screen in ("profile", "split", "card", "labels", "repairs"):
            try:
                story_doc = story.build_story(ws).model_dump(mode="json")
            except Exception:  # noqa: BLE001
                story_doc = {}

    if screen == "sources":
        if s := _pick(snapshot, ("sources", "origin", "public_search", "source_roles")):
            patch["snapshot"] = s
        if c := _pick(card, ("title", "description", "n_rows", "n_columns", "source", "min_cell")):
            patch["card"] = c
    elif screen == "profile":
        if s := _pick(snapshot, ("table_profile", "sources", "dictionary")):
            patch["snapshot"] = s
        if c := _pick(
            card,
            (
                "title",
                "description",
                "n_rows",
                "n_columns",
                "min_cell",
                "source",
                "variables",
                "caveats",
                "gaps",
            ),
        ):
            patch["card"] = c
        if figs := _figures_of(story_doc, ("missing_map", "row_flow")):
            patch["story"] = {"figures": figs}
    elif screen == "split":
        if s := _pick(snapshot, ("split",)):
            patch["snapshot"] = s
        if c := _pick(card, ("split", "n_rows", "n_columns")):
            patch["card"] = c
        if figs := _figures_of(story_doc, ("row_flow",)):
            patch["story"] = {"figures": figs}
    elif screen in ("card", "labels"):
        if s := _pick(
            snapshot,
            (
                "dictionary",
                "sources",
                "origin",
                "sensitive_columns",
                "sensitive_assumed",
                "confirmations",
            ),
        ):
            patch["snapshot"] = s
        if c := _pick(
            card,
            (
                "title",
                "description",
                "n_rows",
                "n_columns",
                "min_cell",
                "source",
                "variables",
                "unit_of_observation",
                "unit_source",
                "caveats",
                "gaps",
                "sensitive",
            ),
        ):
            patch["card"] = c
        if figs := _figures_of(story_doc, ("label_provenance", "missing_map")):
            patch["story"] = {"figures": figs}
    elif screen == "screening":
        if s := _pick(snapshot, ("data_checks", "ida_summary", "findings")):
            patch["snapshot"] = s
    elif screen == "repairs":
        if s := _pick(snapshot, ("cleaning_recipe", "data_checks", "findings")):
            patch["snapshot"] = s
        if figs := _figures_of(story_doc, ("row_flow",)):
            patch["story"] = {"figures": figs}
    elif screen == "roles":
        if s := _pick(
            snapshot,
            (
                "question_map",
                "question_reading",
                "pair_fitness",
                "fitness_verdict",
                "working_outcome",
                "timeline",
                "leads",
                "dictionary",
            ),
        ):
            patch["snapshot"] = s
    elif screen == "review":
        if s := _pick(
            snapshot,
            (
                "fitness_verdict",
                "table_limits",
                "limit_records",
                "review_points",
                "dataset_review",
                "findings",
                "decisions",
            ),
        ):
            patch["snapshot"] = s

    return patch


def after_put(ws: Any, name: str) -> None:
    """Emit a ``dataset.live.view`` update when ``name`` changes a live scene's evidence."""
    screen = _SCREEN_BY_KEY.get(name)
    if screen is None:
        return
    show(ws, screen, name)


def show(ws: Any, screen: str, name: str) -> None:
    """Emit the ``dataset.live.view`` of ``screen`` now, when it differs from the last one shown:
    the stage review reads a verdict that no single write publishes, as it is computed."""
    ctx = getattr(ws, "ctx", None)
    if ctx is None or not hasattr(ctx, "emit"):
        return
    try:
        patch = _build_patch(ws, screen)
        if not patch:
            return
        digest = hashlib.sha256(
            json.dumps(patch, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
        ).hexdigest()[:16]
        seen = _SEEN.setdefault(ws, {})
        if seen.get(screen) == digest:
            return
        seen[screen] = digest
        ctx.emit(
            LIVE_VIEW,
            {"screen": screen, "key": name, "patch": patch},
            summary=_SUMMARIES.get(screen),
            check=False,
        )
    except Exception:  # noqa: BLE001 - live UI telemetry must never break the dataset stage
        return

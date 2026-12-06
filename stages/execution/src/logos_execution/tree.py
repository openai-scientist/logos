"""The experiment tree of an explore round as data: the nodes the run kept in the workspace, the
statuses and adjusted p-values code derives from them, the contract's ``ResearchTree`` and the
readable file.

A node is stored with what the runner computed (estimate, held-out diagnostics, error type and
phase) and nothing a model wrote but a digit-free note. Status, ``p_bh`` and the one-line sentence
of a node are derived from the stored nodes each time they are read, so they always agree with the
whole tree: ``p_bh`` is Benjamini-Hochberg over every test tried. A node with a higher held-out
loss than another of its hypothesis keeps its status and says so in its reason: the held-out loss
measures prediction, so it hides no node from the researcher."""

from __future__ import annotations

import json
import math
import re
from typing import Any

from logos_analysis.verdict import direction_of, sign_fact
from logos_engine.harness import Workspace
from logos_engine.narrate import add as add_sentences
from logos_engine.narrate import narrate
from logos_tables.fdr import benjamini_hochberg

from logos_execution import names, quantity, search
from logos_execution.workspace import (
    hypothesis_ids,
    hypothesis_of,
    limits_of,
    mapping,
    plan_of,
    put,
)

KEY = "tree"
INITIAL, TUNE, EXPLORE, ROBUST = "initial", "tune", "explore", "robust"
STAGES = (INITIAL, TUNE, EXPLORE, ROBUST)
DRAFT, DEBUG, IMPROVE, DIRECTION, ROBUSTNESS = (
    "draft",
    "debug",
    "improve",
    "direction",
    "robustness",
)
GOOD, BUGGY, DROPPED, OPEN, CHOSEN = "good", "buggy", "dropped", "open", "chosen"
#: How a node computes: the plan's program through the registry, the model's code, or a standard
#: model code wrote when no model answered.
REGISTRY, CODE, TEMPLATE = "registry", "code", "template"
NO_CODE = "the model gave no code"
#: The reason code of a node the runner did not compute for a cause that is no fault of its code
#: (a disclosure or split boundary, too few rows, an unavailable sandbox ...): the cause follows.
NOT_COMPUTED = "not_computed:"
Z95 = 1.959963984540054

_WORDS = {
    "en": {
        "header": "Tried {tried} directions, {tests} tests; kept {good}; dropped {dropped}; "
        "{buggy} failed; {not_computed} not computed; {open} still open. Estimates come from the "
        "exploration rows only and are exploratory, adjusted for {tests} tests "
        "(Benjamini-Hochberg).",
        "rows_all": "all rows",
        "rows_part": "exploration rows",
        "registry": "the planned analysis (baseline)",
        "code": "own code",
        "template": "a standard linear model",
        "robustness": "sensitivity check",
        "estimate": "estimate {v} (95% interval {lo} to {hi}, {n} rows)",
        "p": "adjusted p {p}",
        "p_from": "p from {basis}",
        "quantity": "quantity: {what}",
        "failed": "failed: {error}",
        "not_computed": "not computed ({why}): the runner did not compute it, so this is not an "
        "error of the code and the same code is not repaired",
        "idea": "idea not run (the node cap was reached)",
        "outranked": "higher held-out error than {by}",
        "no_fit": "no held-out fit was computed for it",
        "outside_bounds": "held-out fit computed but held back by the locked bound on "
        "{measure}: {value} against {limit}",
        "above": "does not pass the false discovery level",
        "status": {
            GOOD: "kept",
            BUGGY: "failed",
            DROPPED: "dropped",
            OPEN: "open",
            CHOSEN: "chosen",
        },
        "stage": {
            INITIAL: "first approaches",
            TUNE: "tuning",
            EXPLORE: "directions",
            ROBUST: "sensitivity",
        },
    },
    "vi": {
        "header": "Đã thử {tried} hướng, {tests} phép kiểm định; giữ {good}; bỏ {dropped}; "
        "{buggy} lỗi; {not_computed} chưa tính được; {open} còn mở. Ước lượng chỉ tính trên hàng "
        "khám phá, mang tính thăm dò, "
        "đã hiệu chỉnh cho {tests} phép kiểm định (Benjamini-Hochberg).",
        "rows_all": "toàn bộ hàng",
        "rows_part": "hàng khám phá",
        "registry": "phân tích theo kế hoạch (mốc so sánh)",
        "code": "mã tự viết",
        "template": "mô hình tuyến tính chuẩn",
        "robustness": "kiểm tra độ nhạy",
        "estimate": "ước lượng {v} (khoảng 95% từ {lo} đến {hi}, {n} hàng)",
        "p": "p hiệu chỉnh {p}",
        "p_from": "p từ {basis}",
        "quantity": "đại lượng: {what}",
        "failed": "lỗi: {error}",
        "not_computed": "chưa tính được ({why}): bộ chạy không tính nó, nên đây không phải lỗi của "
        "mã và không sửa lại cùng mã đó",
        "idea": "ý tưởng chưa chạy (đã hết số nút cho phép)",
        "outranked": "sai số trên hàng giữ lại cao hơn {by}",
        "no_fit": "chưa tính được độ khớp trên hàng giữ lại cho nút này",
        "outside_bounds": "đã tính độ khớp trên hàng giữ lại nhưng bị giữ lại bởi ngưỡng đã khóa "
        "của {measure}: {value} so với {limit}",
        "above": "không qua mức kiểm soát khám phá sai",
        "status": {
            GOOD: "giữ",
            BUGGY: "lỗi",
            DROPPED: "bỏ",
            OPEN: "còn mở",
            CHOSEN: "chọn",
        },
        "stage": {
            INITIAL: "hướng đầu tiên",
            TUNE: "tinh chỉnh",
            EXPLORE: "hướng khám phá",
            ROBUST: "độ nhạy",
        },
    },
}


#: What the researcher reads when a node is added: the head names the try and its hypothesis, the
#: rest says whether it ran and how its held-out fit compares with the earlier tries.
add_sentences(
    {
        "en": {
            "execution.node.draft": "Draft {n} for {hid}: {how}",
            "execution.node.debug": "Repair {n} for {hid}: {how}",
            "execution.node.improve": "Improvement {n} for {hid}: {how}",
            "execution.node.direction": "New direction for {hid}: {how}",
            "execution.node.robustness": "Sensitivity check for {hid}: {how}",
            "execution.node.ran": "it ran",
            "execution.node.failed": "it did not run ({error})",
            "execution.node.not_computed": "not computed ({error}); not an error of the code",
            "execution.node.open": "not run, the cap on tries was reached",
            "execution.node.fit_better": "it fits the held-out rows better than the earlier tries",
            "execution.node.fit_worse": "it fits the held-out rows worse than the best earlier try",
            "execution.node.outranked": "another try of this hypothesis has a lower held-out error",
            "execution.node.above_fdr": "it does not pass the false discovery level",
        },
        "vi": {
            "execution.node.draft": "Nháp {n} cho {hid}: {how}",
            "execution.node.debug": "Bản sửa lỗi {n} cho {hid}: {how}",
            "execution.node.improve": "Bản cải tiến {n} cho {hid}: {how}",
            "execution.node.direction": "Hướng mới cho {hid}: {how}",
            "execution.node.robustness": "Kiểm tra độ nhạy cho {hid}: {how}",
            "execution.node.ran": "chạy được",
            "execution.node.failed": "chưa chạy được ({error})",
            "execution.node.not_computed": "chưa tính được ({error}); không phải lỗi của mã",
            "execution.node.open": "chưa chạy vì đã hết số lần thử cho phép",
            "execution.node.fit_better": "độ khớp trên hàng giữ lại tốt hơn các bản trước",
            "execution.node.fit_worse": "độ khớp trên hàng giữ lại kém hơn bản tốt nhất trước đó",
            "execution.node.outranked": "đã có bản khác của giả thuyết này có sai số thấp hơn "
            "trên hàng giữ lại",
            "execution.node.above_fdr": "không qua mức kiểm soát khám phá sai",
        },
    }
)


def words(language: str) -> dict[str, Any]:
    return _WORDS["vi" if language == "vi" else "en"]


# -- the stored state ----------------------------------------------------------------------------


def explore_round(ws: Workspace) -> bool:
    """Whether the plan says this round explores: the experiment tree runs on the exploration rows
    and nothing is posted to the envelope or unsealed."""
    return ws.get("row_mode") == "explore"


def state(ws: Workspace) -> dict[str, Any]:
    found = mapping(ws, KEY)
    return {
        "nodes": list(found.get("nodes") or []),
        "stages": dict(found.get("stages") or {}),
        "rows": dict(found.get("rows") or {}),
        "language": found.get("language") or "en",
        "chosen": list(found.get("chosen") or []),
        "ended": found.get("ended"),
        "limits": list(found.get("limits") or []),
        # what the Engineer said it learned, kept only when it said any
        **({"learning": list(found["learning"])} if found.get("learning") else {}),
        **({"forks": dict(found["forks"])} if found.get("forks") else {}),
    }


def save(ws: Workspace, found: dict[str, Any]) -> None:
    put(ws, KEY, found)


def started(ws: Workspace) -> bool:
    return bool(mapping(ws, KEY))


def ended(ws: Workspace) -> bool:
    return state(ws)["ended"] is not None


def node_of(found: dict[str, Any], node_id: str) -> dict[str, Any] | None:
    return next((n for n in found["nodes"] if n["node_id"] == node_id), None)


def new_node(found: dict[str, Any], **fields: Any) -> dict[str, Any]:
    """A node of the stored state with the fields every node has; the caller adds it."""
    index = len(found["nodes"]) + 1
    return {
        "node_id": f"n{index:02d}",
        "index": index,
        "stage": fields.pop("stage"),
        "kind": fields.pop("kind"),
        "hypothesis_id": fields.pop("hypothesis_id", None),
        "parent_id": fields.pop("parent_id", None),
        "approach": fields.pop("approach", CODE),
        "ran": False,
        "ok": False,
        "error": None,
        "reason": None,
        "cause": None,
        "estimate": None,
        "p_raw": None,
        "diagnostics": {},
        "quantity": None,
        "fit": None,
        "code": None,
        "code_sha256": None,
        "program": None,
        "extra_columns": [],
        "direction": None,
        "note": "",
        **fields,
    }


# -- derived: p-values, statuses ----------------------------------------------------------------


def wald_p(estimate: dict[str, Any]) -> float | None:
    """The two-sided p of an estimate from its 95% interval (normal approximation), or None when
    the interval has no width. The runner returns no p-value for code, so code derives it."""
    try:
        se = (float(estimate["ci_high"]) - float(estimate["ci_low"])) / (2 * Z95)
        value = float(estimate["value"])
    except (KeyError, TypeError, ValueError):
        return None
    if not se > 0 or not math.isfinite(se) or not math.isfinite(value):
        return None
    return float(min(1.0, math.erfc(abs(value / se) / math.sqrt(2))))


#: The rule that ranks the nodes of a hypothesis: the lowest held-out loss among the nodes whose
#: held-out fit was computed inside the locked bounds (``held_out_fit``). Nothing else ranks: with
#: no such node the hypothesis has no best node (``no_held_out_fit``), and the search builds on the
#: planned analysis (``planned_analysis``) or else the earliest node whose held-out folds did not
#: all fail (``partial_fit``), as an anchor and not as a winner.
HELD_OUT_FIT, PLANNED_ANALYSIS, PARTIAL_FIT = "held_out_fit", "planned_analysis", "partial_fit"
NO_FIT = "no_held_out_fit"
#: The reason of a node whose held-out fit was computed but exceeds a locked bound; the measure
#: follows the colon.
OUTSIDE_BOUNDS = "outside_bounds"


def _fit_diagnostics(node: dict[str, Any]) -> dict[str, Any]:
    return (node.get("fit") or {}).get("diagnostics") or {}


def has_fit(node: dict[str, Any], settings: Any) -> bool:
    """Whether the node has a held-out fit inside the locked bounds: it scored, every fold fitted
    and the outcome loss is a number."""
    fit = node.get("fit") or {}
    return search.eligible(
        {"status": fit.get("status"), "diagnostics": fit.get("diagnostics")}, settings
    )


def _bounds(settings: Any) -> dict[str, float]:
    """The locked bounds a held-out fit must stay inside, by the measure they limit."""
    return {
        "overlap_outside_share": settings.search_max_overlap_outside,
        "smd_max": settings.search_max_smd,
    }


def _held_back_by(node: dict[str, Any], settings: Any) -> str | None:
    """The first locked bound a computed held-out fit exceeds: the node scored, every fold fitted,
    the loss is a number and a balance measure was computed above its bound. None when the fit is
    inside the bounds or was not computed."""
    fit = node.get("fit") or {}
    diag = _fit_diagnostics(node)
    if (
        fit.get("status") != "scored"
        or not diag.get("converged")
        or diag.get("fold_failures")
        or diag.get("outcome_cv_loss") is None
    ):
        return None
    for measure, limit in _bounds(settings).items():
        value = diag.get(measure)
        computed = search._measure_state(diag, measure) == "computed"
        if computed and value is not None and value > limit:
            return measure
    return None


def _folds_all_failed(node: dict[str, Any]) -> bool:
    """Whether every held-out fold of the node failed, so its fit says nothing."""
    diag = _fit_diagnostics(node)
    return bool(diag.get("folds")) and diag.get("fold_failures") == diag.get("folds")


def best_choice(
    found: dict[str, Any], hid: str, settings: Any
) -> tuple[dict[str, Any], str] | None:
    """The node the search builds on for a hypothesis, among the first approaches and their
    improvements, with the rule that chose it. Only ``held_out_fit`` ranks, from the held-out fit
    alone (no estimate, no p-value): among the nodes whose held-out fit was computed inside the
    locked bounds, the lowest outcome loss, and that node is the best. When none has one, the
    node is an anchor for the next tries, not a best: the planned analysis if it ran
    (``planned_analysis``), else the earliest node whose folds did not all fail
    (``partial_fit``). A node whose folds all failed is never an anchor."""
    pool = [
        n
        for n in found["nodes"]
        if n["hypothesis_id"] == hid and n["ok"] and n["stage"] in (INITIAL, TUNE)
    ]
    if fitted := [n for n in pool if has_fit(n, settings)]:
        top = search.first_within_tolerance(
            fitted, lambda n: _fit_diagnostics(n)["outcome_cv_loss"], settings
        )
        return top, HELD_OUT_FIT
    if planned := [n for n in pool if n["approach"] == REGISTRY and not _folds_all_failed(n)]:
        return min(planned, key=lambda n: n["index"]), PLANNED_ANALYSIS
    if rest := [n for n in pool if not _folds_all_failed(n)]:
        return min(rest, key=lambda n: n["index"]), PARTIAL_FIT
    return None


def best_of(found: dict[str, Any], hid: str, settings: Any) -> dict[str, Any] | None:
    """The node the search builds on for a hypothesis (see ``best_choice``), or None when none
    qualifies. It is the best node only when ``best_choice`` ranked it by ``held_out_fit``."""
    chosen = best_choice(found, hid, settings)
    return chosen[0] if chosen else None


def robust_anchor(found: dict[str, Any], hid: str, settings: Any) -> dict[str, Any] | None:
    """The node a sensitivity check of a hypothesis forks: the planned analysis when it ran, since
    the confirmation round runs that program and a check around any other node would never be
    confirmed; else the node ``best_of`` gives."""
    planned = [
        n
        for n in found["nodes"]
        if n["hypothesis_id"] == hid and n["ok"] and n["approach"] == REGISTRY
        if n["stage"] == INITIAL and not _folds_all_failed(n)
    ]
    return min(planned, key=lambda n: n["index"]) if planned else best_of(found, hid, settings)


def best_nodes(ws: Workspace) -> list[dict[str, Any]]:
    """Held-out rankings for prediction hypotheses, with the rule that ranked each node."""
    found, settings = state(ws), limits_of(ws)
    out = []
    for hid in sorted(_predictions(ws).intersection(n["hypothesis_id"] for n in found["nodes"])):
        chosen = best_choice(found, hid, settings)
        if chosen is not None and chosen[1] == HELD_OUT_FIT:
            out.append({"hypothesis_id": hid, "node_id": chosen[0]["node_id"], "rule": chosen[1]})
        else:
            out.append({"hypothesis_id": hid, "node_id": None, "rule": NO_FIT})
    return out


def _predictions(ws: Workspace) -> set[str]:
    return {h["id"] for h in plan_of(ws).hypotheses if h.get("claim_type") == "prediction"}


def _debug_children(found: dict[str, Any], node: dict[str, Any]) -> list[dict[str, Any]]:
    return [n for n in found["nodes"] if n["parent_id"] == node["node_id"] and n["kind"] == DEBUG]


def _fixed_by(found: dict[str, Any], node: dict[str, Any]) -> str | None:
    for child in _debug_children(found, node):
        if child["ok"]:
            return child["node_id"]
        if (deeper := _fixed_by(found, child)) is not None:
            return deeper
    return None


def resolved(ws: Workspace) -> list[dict[str, Any]]:
    """The nodes as the contract's ``TreeNode`` dicts, with the status, the reason and the adjusted
    p of the whole tree as it stands now."""
    found, settings = state(ws), limits_of(ws)
    nodes = found["nodes"]
    tested = [n for n in nodes if n["ok"] and n["p_raw"] is not None]
    adjusted = dict(
        zip(
            (n["node_id"] for n in tested),
            benjamini_hochberg([n["p_raw"] for n in tested]),
            strict=True,
        )
    )
    best = {
        hid: (b[0]["node_id"], b[1])
        for hid in _predictions(ws)
        if (b := best_choice(found, hid, settings)) is not None
    }
    out = []
    for node in nodes:
        status, reason = BUGGY, node["reason"]
        if not node["ran"]:
            status, reason = OPEN, "cap_reached"
        elif not node["ok"]:
            if str(node["reason"]).startswith(NOT_COMPUTED):
                status = DROPPED
            elif node["reason"] is None:
                fixed = _fixed_by(found, node)
                reason = f"fixed_by:{fixed}" if fixed else "not_fixed"
        else:
            status, reason = GOOD, None
            p_bh = adjusted.get(node["node_id"])
            if node["stage"] in (INITIAL, TUNE):
                top = best.get(node["hypothesis_id"])
                ranked = top is not None and top[1] == HELD_OUT_FIT
                if ranked and top[0] == node["node_id"]:
                    reason = f"best:{top[1]}"
                elif node["approach"] == REGISTRY:
                    reason = "baseline"
                elif ranked:  # a held-out loss ranks prediction, not the estimand: it stays kept
                    reason = f"outranked:{top[0]}"
                elif not has_fit(node, settings):
                    held = _held_back_by(node, settings)
                    reason = f"{OUTSIDE_BOUNDS}:{held}" if held else NO_FIT
            elif node["stage"] == ROBUST:
                reason = f"sensitivity_of:{node['parent_id']}" if node["parent_id"] else None
            elif node["approach"] == REGISTRY:
                reason = "baseline"
            elif node["stage"] == EXPLORE:
                if p_bh is None or p_bh > settings.tree_keep_fdr:
                    status, reason = DROPPED, "above_fdr"
            else:
                reason = f"sensitivity_of:{node['parent_id']}" if node["parent_id"] else None
        if node["node_id"] in found["chosen"] and status == GOOD:
            status = CHOSEN
        out.append(
            {
                "node_id": node["node_id"],
                "parent_id": node["parent_id"],
                "stage": node["stage"],
                "kind": node["kind"],
                "hypothesis_id": node["hypothesis_id"],
                "status": status,
                "reason_code": reason,
                "estimate": node["estimate"],
                "p_raw": node["p_raw"],
                "p_bh": adjusted.get(node["node_id"]),
                "diagnostics": node["diagnostics"],
                "quantity": node.get("quantity"),
                "error": node["error"],
                "cause": node.get("cause"),
                "line": "",
            }
        )
    for public, node in zip(out, nodes, strict=True):
        public["line"] = line_of(public, node, found["language"], _bounds(settings))
    return out


def _number(value: Any) -> str:
    return f"{value:.3g}" if isinstance(value, float) else str(value)


_REF_MARK = re.compile(r"\{\{ref:([^}]*)\}\}")


def _ref_value(node: dict[str, Any], field: str) -> str | None:
    """The computed value a reference names on one resolved node, as the researcher reads it."""
    estimate = node.get("estimate") or {}
    found = {
        "estimate": estimate.get("value"),
        "p_bh": node.get("p_bh"),
        "p": node.get("p_bh"),
        "p_raw": node.get("p_raw"),
        "p_value": node.get("p_raw"),
        "n": estimate.get("n_used"),
        "n_used": estimate.get("n_used"),
    }
    if field in ("interval", "ci"):
        low, high = estimate.get("ci_low"), estimate.get("ci_high")
        return None if low is None or high is None else f"{_number(low)} to {_number(high)}"
    value = found.get(field)
    return None if value is None else _number(value)


def fill_refs(ws: Workspace, text: str) -> str:
    """``text`` with each ``{{ref:<id>.<field>}}`` replaced by the value the tree computed: the id
    is a node, or a hypothesis read on its planned (baseline) node. A mark that names no computed
    value keeps only what it names, so no brace reaches the researcher. S1: every number written
    is one the tree holds."""
    if "{{ref:" not in text:
        return text
    nodes = resolved(ws)
    by_id = {n["node_id"]: n for n in nodes}
    for n in nodes:
        if n["reason_code"] == "baseline" and n.get("hypothesis_id"):
            by_id.setdefault(n["hypothesis_id"], n)

    def replace(match: re.Match[str]) -> str:
        owner, _, field = match.group(1).strip().partition(".")
        node = by_id.get(owner)
        filled = _ref_value(node, field or "estimate") if node else None
        return filled if filled is not None else match.group(1).strip()

    return _REF_MARK.sub(replace, text)


def _how(node: dict[str, Any], w: dict[str, Any]) -> str:
    """How a node computes, in words; a comparison the plan names (``fork``) adds its name."""
    if node.get("direction"):
        return node["direction"]["title"]
    how = w[ROBUSTNESS if node["kind"] == ROBUSTNESS else node["approach"]]
    return f"{how} {node['fork']}" if node.get("fork") else how


def line_of(
    public: dict[str, Any],
    node: dict[str, Any],
    language: str,
    bounds: dict[str, float] | None = None,
    full: bool = True,
) -> str:
    """The one plain sentence of a node: its hypothesis, how it computes and what it found. Every
    number in it is a computed value; the model's note joins it only when it holds no digit."""
    w = words(language)
    how = _how(node, w)
    head = f"{public['hypothesis_id'] or '-'} · {how}"
    if public["status"] == OPEN:
        return f"{head}: {w['idea']}"
    if str(public["reason_code"]).startswith(NOT_COMPUTED):
        why = public["reason_code"][len(NOT_COMPUTED) :]
        return f"{head}: {w['not_computed'].format(why=why)}"
    if public["status"] == BUGGY:
        return f"{head}: {w['failed'].format(error=public['error'] or NO_CODE)}"
    estimate = public["estimate"] or {}
    text = w["estimate"].format(
        v=_number(estimate.get("value")),
        lo=_number(estimate.get("ci_low")),
        hi=_number(estimate.get("ci_high")),
        n=estimate.get("n_used"),
    )
    if full and public["p_bh"] is not None:
        text += f", {w['p'].format(p=_number(public['p_bh']))}"
        if basis := quantity.p_basis_words(public.get("quantity"), language):
            text += f" ({w['p_from'].format(basis=basis)})"
    reason = public["reason_code"] or ""
    if reason.startswith("outranked:"):
        text += f"; {w['outranked'].format(by=reason.split(':', 1)[1])}"
    elif reason == "above_fdr":
        text += f"; {w['above']}"
    elif reason == NO_FIT:
        text += f"; {w['no_fit']}"
    elif reason.startswith(f"{OUTSIDE_BOUNDS}:"):
        measure = reason.split(":", 1)[1]
        value = _fit_diagnostics(node).get(measure)
        text += "; " + w["outside_bounds"].format(
            measure=measure, value=_number(value), limit=_number((bounds or {}).get(measure))
        )
    # a card keeps the estimate and a few words of the quantity; the test of the p-value, the
    # Engineer's note and the full clause are in the tree and the background
    what = (quantity.short if full else quantity.brief)(public.get("quantity"), language)
    if what:
        text += f"; {w['quantity'].format(what=what)}"
    note = (node.get("note") or "").strip()
    if full and note and not any(c.isdigit() for c in note):
        text += f" ({note[:120]})"
    return f"{head}: {text}"


def _cv_loss(node: dict[str, Any]) -> float | None:
    loss = ((node.get("fit") or {}).get("diagnostics") or {}).get("outcome_cv_loss")
    return float(loss) if isinstance(loss, int | float) and math.isfinite(loss) else None


def _ordinal(found: dict[str, Any], node: dict[str, Any]) -> int:
    """The place of a draft, a repair or an improvement among the tries of its kind: a repair
    counts the repairs in a row above it, the others the tries of the same hypothesis so far."""
    if node["kind"] == DEBUG:
        depth, parent = 1, node_of(found, node["parent_id"]) if node["parent_id"] else None
        while parent is not None and parent["kind"] == DEBUG:
            depth += 1
            parent = node_of(found, parent["parent_id"]) if parent["parent_id"] else None
        return depth
    return sum(
        n["kind"] == node["kind"]
        and n["hypothesis_id"] == node["hypothesis_id"]
        and n["index"] <= node["index"]
        for n in found["nodes"]
    )


def narration_of(public: dict[str, Any], node: dict[str, Any], found: dict[str, Any]) -> str:
    """The sentence the researcher reads when ``node`` is added, in the run language: which try it
    is, how it computes, whether it ran and whether its held-out fit beat the earlier tries. A
    comparison is made only when both fits were computed; no estimate or p-value is in it."""
    language = found["language"]
    how = _how(node, words(language))
    head = narrate(
        language,
        f"execution.node.{node['kind']}",
        public["line"],
        n=_ordinal(found, node),
        hid=public["hypothesis_id"] or "-",
        how=how,
    )
    status, reason = public["status"], public["reason_code"] or ""
    if status == OPEN:
        tail = ["open"]
    elif reason.startswith(NOT_COMPUTED):
        tail = ["not_computed"]
    elif status == BUGGY:
        tail = ["failed"]
    else:
        tail = ["ran"]
        loss = _cv_loss(node)
        earlier = [
            v
            for n in found["nodes"]
            if n["hypothesis_id"] == node["hypothesis_id"] and n["index"] < node["index"]
            if (v := _cv_loss(n)) is not None
        ]
        if loss is not None and earlier:
            tail.append("fit_better" if loss < min(earlier) else "fit_worse")
        if reason.startswith("outranked:"):
            tail.append("outranked")
        elif reason == "above_fdr":
            tail.append("above_fdr")
    error = public["error"] or ("mô hình không đưa ra mã" if language == "vi" else NO_CODE)
    phrases = [narrate(language, f"execution.node.{t}", "", error=error) for t in tail]
    return ", ".join([head, *(p for p in phrases if p)])


# -- the contract shape --------------------------------------------------------------------------


def counts_of(nodes: list[dict[str, Any]]) -> dict[str, int]:
    unrun = sum(str(n["reason_code"]).startswith(NOT_COMPUTED) for n in nodes)
    by = {s: sum(n["status"] == s for n in nodes) for s in (GOOD, BUGGY, DROPPED, OPEN, CHOSEN)}
    by[DROPPED] -= unrun  # a node the runner did not compute is counted apart, not as dropped
    return {"tried": len(nodes) - by[OPEN], **by, "not_computed": unrun}


def contrasts_of(ws: Workspace, nodes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Per hypothesis and metric, how the estimate moves across its computed nodes, as numbers only:
    the range, the nodes whose sign is not the planned one, and for each node the covariates it
    keeps, drops and adds against the main program (a node of code lists the columns it reads
    beyond the program's). Estimates of different metrics are never put on one range: the first
    computed node sets the metric the plan's null value and direction apply to, and a group of
    another metric states its range with no sign check. A node that used other rows than the
    group's first is listed apart (``sample_changing``), outside the range. Every figure is an
    estimate already in the tree, computed on the exploration rows."""
    out = []
    found = state(ws)
    stored, language = found["nodes"], found["language"]
    for hid in hypothesis_ids(plan_of(ws)):
        hypothesis = hypothesis_of(plan_of(ws), hid) or {}
        main = hypothesis.get("program") or {}
        base = list(main.get("covariates") or [])
        rule = hypothesis.get("decision_rule") or {}
        planned = direction_of(rule)
        null = rule.get("null_value")
        null = float(null) if isinstance(null, int | float) else 0.0
        rows = []
        for public, node in zip(nodes, stored, strict=True):
            estimate = public["estimate"]
            if public["hypothesis_id"] != hid or public["status"] not in (GOOD, CHOSEN):
                continue
            if not isinstance(estimate, dict) or not isinstance(estimate.get("value"), int | float):
                continue
            value = float(estimate["value"])
            row: dict[str, Any] = {
                "node_id": public["node_id"],
                "fork": node.get("fork"),
                "estimate": value,
                "ci_low": estimate.get("ci_low"),
                "ci_high": estimate.get("ci_high"),
                # a registry node reports its family's metric; code returns whatever its analyze
                # returns, so its metric is that expression: two quantities never share a range
                "metric": (node.get("quantity") or {}).get("metric") or estimate.get("metric"),
                "n_used": estimate.get("n_used"),
                "quantity": quantity.short(node.get("quantity"), language),
                "p_basis": (node.get("quantity") or {}).get("p_basis"),
            }
            if formula := (node.get("quantity") or {}).get("formula"):
                row["formula"] = formula  # the same expression over another model is another number
            if node["approach"] == REGISTRY:
                own = list((node["program"] or main).get("covariates") or [])
                row["covariates_kept"] = [c for c in own if c in base]
                row["covariates_dropped"] = [c for c in base if c not in own]
                row["covariates_added"] = [c for c in own if c not in base]
            else:
                row["reads_beyond_program"] = list(node.get("extra_columns") or [])
            rows.append(row)
        for metric, formula in dict.fromkeys((r["metric"], r.get("formula")) for r in rows):
            group = [r for r in rows if (r["metric"], r.get("formula")) == (metric, formula)]
            same = [r for r in group if r["n_used"] == group[0]["n_used"]]
            apart = [r for r in group if r not in same]
            comparable = metric == rows[0]["metric"]
            for r in group:
                r["sign"] = (r["estimate"] > null) - (r["estimate"] < null) if comparable else None
                r["differs_in_sign"] = (
                    sign_fact(r["estimate"] - null, planned) == "opposite" if comparable else None
                )
            values = [r["estimate"] for r in same]
            out.append(
                {
                    "hypothesis_id": hid,
                    "metric": metric,
                    **({"formula": formula} if formula else {}),
                    "null_value": null if comparable else None,
                    "planned_direction": (planned or None) if comparable else None,
                    "main_covariates": base,
                    "range": {"min": min(values), "max": max(values), "nodes": len(values)},
                    "opposite_to_planned": [r["node_id"] for r in same if r["differs_in_sign"]],
                    "nodes": same,
                    "sample_changing": apart,
                }
            )
    return out


def research_tree(ws: Workspace) -> dict[str, Any]:
    """The whole tree as the contract's ``ResearchTree`` dump (by alias), or the same keys as a
    plain dict when the contract's model refuses it."""
    found, nodes = state(ws), resolved(ws)
    tests = sum(n["ok"] and n["p_raw"] is not None for n in found["nodes"])
    body = {
        "schema": "logos.research_tree/v1",
        "rows": found["rows"],
        "round": ws.ctx.request.round,
        "nodes": nodes,
        "counts": counts_of(nodes),
        "multiplicity": {"method": "BH", "tests": tests},
        "contrasts": contrasts_of(ws, nodes),
    }
    try:
        from logos_contract.tree import ResearchTree
        from pydantic import ValidationError

        try:
            return ResearchTree.model_validate(body).model_dump(mode="json", by_alias=True)
        except ValidationError:
            return body
    except ImportError:
        return body


def explored_tree(ws: Workspace) -> dict[str, Any] | None:
    """The tree of the explore round the Platform handed to this confirm round, as the contract's
    ``ResearchTree`` dump; None when none came or the file is not a tree."""
    file = ws.ctx.input(names.TREE) if hasattr(ws.ctx, "input") else None
    if file is None:
        return None
    try:
        from logos_contract.tree import ResearchTree

        found = json.loads(file.path.read_bytes())
        return ResearchTree.model_validate(found).model_dump(mode="json", by_alias=True)
    except (OSError, ValueError):  # pydantic's ValidationError is a ValueError
        return None


def tree_summary(ws: Workspace) -> dict[str, Any]:
    """What the end-of-tree gate reads: the kept candidate nodes (kept, with an estimate, not a
    sensitivity check), the best node of each hypothesis with the rule that chose it, the counts,
    the number of tests and the header sentence."""
    tree = research_tree(ws)
    language = state(ws)["language"]
    stored = {n["node_id"]: n for n in state(ws)["nodes"]}
    baseline = {i for i, n in stored.items() if n["approach"] == REGISTRY}
    settings = limits_of(ws)
    # a node whose held-out fit is outside the locked bounds stays in the tree with its state but
    # is not offered for confirmation
    kept = [
        n
        for n in tree["nodes"]
        if n["status"] in (GOOD, CHOSEN)
        and n["stage"] != ROBUST
        and n["estimate"] is not None
        and (not stored[n["node_id"]].get("fit") or has_fit(stored[n["node_id"]], settings))
    ]
    kept.sort(key=lambda n: n["node_id"] not in baseline)  # the baselines first, tree order kept
    return {
        "kept": kept,
        "best": best_nodes(ws),
        "counts": tree["counts"],
        "tests": tree["multiplicity"]["tests"],
        "rows": tree["rows"],
        "header": header_of(tree, language),
        "limits": gaps(ws),
    }


def explanatory(ws: Workspace, offered: list[str]) -> list[dict[str, Any]]:
    """The nodes that computed an estimate and are not offered for confirmation (a sensitivity
    check, a crude or partly adjusted contrast): they explain or check the offered findings, so the
    researcher reads them beside the choice and they stay in the tree and the package."""
    return [
        n
        for n in research_tree(ws)["nodes"]
        if n["status"] in (GOOD, CHOSEN)
        and n["estimate"] is not None
        and n["node_id"] not in offered
    ]


def split_same_estimate(
    kept: list[dict[str, Any]], found: dict[str, Any]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split the kept nodes into distinct inquiries and same-estimate checks. A draft or tune node
    of a hypothesis that has a kept registry baseline estimates the plan's own estimand again by
    other code: it checks the baseline and is no other finding. A direction
    (subgroup, modifier, other outcome) is a different question and stays."""
    stored = {n["node_id"]: n for n in found["nodes"]}
    based = {
        n["hypothesis_id"]
        for n in kept
        if stored[n["node_id"]]["approach"] == REGISTRY and n["hypothesis_id"]
    }
    distinct, seconds = [], []
    for n in kept:
        again = (
            stored[n["node_id"]]["approach"] != REGISTRY
            and n["stage"] in (INITIAL, TUNE)
            and n["hypothesis_id"] in based
        )
        (seconds if again else distinct).append(n)
    return distinct, seconds


def inquiries(ws: Workspace) -> list[dict[str, Any]]:
    """Each node of the tree as an inquiry: its objective, the spec it ran, its result or failure,
    its role and what the Engineer said it learned. The numbers are the computed ones."""
    found = state(ws)
    learned: dict[str, str] = {}
    for item in found.get("learning") or []:
        for node_id in item.get("nodes") or []:
            learned[node_id] = item.get("text") or ""
    stored = {n["node_id"]: n for n in found["nodes"]}
    out = []
    for n in resolved(ws):
        raw = stored[n["node_id"]]
        direction = raw.get("direction") or {}
        out.append(
            {
                "node_id": n["node_id"],
                "hypothesis_id": n["hypothesis_id"],
                "objective": direction.get("purpose") or direction.get("title") or n["line"],
                "would_change_reading": direction.get("would_change") or "",
                "spec": {
                    "stage": n["stage"],
                    "kind": n["kind"],
                    "approach": raw["approach"],
                    "columns": list(raw.get("extra_columns") or []),
                    "code_sha256": raw.get("code_sha256"),
                    "direction": direction.get("title"),
                },
                "role": "baseline"
                if raw["approach"] == REGISTRY and not raw.get("fork")
                else n["stage"],
                "status": n["status"],
                "result": n["estimate"],
                "p_bh": n["p_bh"],
                "failure": n["error"],
                "learning": learned.get(n["node_id"], ""),
                "fork_assessment": (found.get("forks") or {}).get(n["node_id"]),
            }
        )
    return out


def mark_chosen(ws: Workspace, node_ids: list[str]) -> None:
    """Record the nodes the researcher chose; only a kept node of the tree can be chosen."""
    found = state(ws)
    kept = {n["node_id"] for n in tree_summary(ws)["kept"]}
    found["chosen"] = [i for i in node_ids if i in kept]
    save(ws, found)


# -- the readable file ---------------------------------------------------------------------------


def header_of(tree: dict[str, Any], language: str) -> str:
    c = tree["counts"]
    return words(language)["header"].format(
        tried=c["tried"],
        tests=tree["multiplicity"]["tests"],
        good=c["good"] + c["chosen"],
        dropped=c["dropped"],
        buggy=c["buggy"],
        not_computed=c.get("not_computed", 0),
        open=c["open"],
    )


def render_md(ws: Workspace) -> str:
    """The tree as a file: the header, then the nodes indented under their parent, one line each.
    Vietnamese unless the run language is English."""
    found = state(ws)
    language = "en" if found["language"] == "en" else "vi"
    w = words(language)
    tree = research_tree(ws)
    rows = tree["rows"]
    where = w["rows_all"] if rows.get("part") == "all" else w["rows_part"]
    out = [f"# {header_of(tree, language)}", "", f"{where}: {rows.get('n')}", ""]
    children: dict[str | None, list[dict[str, Any]]] = {}
    for node in tree["nodes"]:
        children.setdefault(node["parent_id"], []).append(node)

    def walk(parent: str | None, depth: int) -> None:
        for node in children.get(parent, []):
            status = w["status"][node["status"]]
            out.append(
                f"{'  ' * depth}- {node['node_id']} [{w['stage'][node['stage']]}, {status}] "
                f"{node['line']}"
            )
            walk(node["node_id"], depth + 1)

    walk(None, 0)
    if limits := gaps(ws):
        out += ["", *[f"- {g}" for g in limits]]
    return "\n".join(out) + "\n"


def gaps(ws: Workspace) -> list[str]:
    """The limits of the tree the package states: a stage that ended on its cap or for a reason,
    ideas never run, a hypothesis with no good node."""
    found = state(ws)
    if not found["nodes"] and not found["limits"]:
        return []
    out = list(found["limits"])
    for stage in STAGES:
        why = (found["stages"].get(stage) or {}).get("reason")
        if why:
            out.append(f"tree stage {stage}: {why}")
    nodes = resolved(ws)
    if opened := [n["node_id"] for n in nodes if n["status"] == OPEN]:
        out.append("tree ideas never run, node cap reached: " + ", ".join(opened))
    hypotheses = {n["hypothesis_id"] for n in found["nodes"] if n["hypothesis_id"]}
    for hid in sorted(hypotheses):
        if not any(n["hypothesis_id"] == hid and n["status"] in (GOOD, CHOSEN) for n in nodes):
            out.append(f"tree: {hid} has no node that computed an estimate")
    return out

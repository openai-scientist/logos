"""The findings the researcher chose after the experiment tree, as analyses of the confirmation
plan. Each chosen finding is its own confirmatory analysis of its hypothesis with the method its
node ran: a registry node is the hypothesis's main program when the plan's program is that same
method (computed twice, so S5 can reach a confirmed result); an own-code node runs its stored code
once on the confirmation rows through the runner, so its result is computed once and its claim
stays below confirmed. The hypothesis keeps one claim key: the verdict reads the main program, and
an own-code analysis is reported beside it and never raises the claim.

Every sentence here is written from the stored method and the plan's program, never from a
model's words, in the run language."""

from __future__ import annotations

from hashlib import sha256
from typing import Any

from logos_analysis.code_reading import read_code
from logos_contract.handoff_decisions import CHOSEN_EXPLORATION_ONLY
from logos_engine.decisions import of_workspace, researcher_answer
from logos_engine.harness import Workspace

from logos_experiment_design.workspace import chosen_of, exploring, hypotheses_of, hypothesis_of

REGISTRY, CODE = "registry", "code"
#: The program fields that make the method: two programs equal on them compute the same estimate.
METHOD_FIELDS = (
    "family",
    "method_version",
    "exposure",
    "outcome",
    "covariates",
    "transforms",
    "drop_rows",
    "missing_codes",
    "population",
    "missing_data",
    "reference_level",
    "event_level",
)
INTENT_GAP = "intent_before_choice"

_WORDS = {
    "en": {
        "head": "Chosen findings of {hid}, each its own confirmatory analysis:",
        "tag": "on the exploration rows, not a confirmation",
        "same": "- {nid} ({line}): {family}, adjusting for {covs}. It is the confirmatory test "
        "of {hid} ({aid}), computed twice independently.",
        "differs": "- {nid} ({line}): it ran {family}, adjusting for {covs}. This plan's test "
        "of {hid} differs in {fields}, so the plan's own analysis is tested, not the exact "
        "method of the finding.",
        "code": "- {nid} ({line}): its own analysis code (SHA-256 {sha}, imports {mods}) runs "
        "once on the confirmation rows ({aid}). With one computation its result is reported as "
        "computed once and cannot confirm the claim.",
        "returns": " It returns: {expr}{formula}.",
        "from": " from {formula}",
        "returns_nothing": " The quantity it returns could not be read from the code.",
        "exploration": " To keep it exploratory, write 'exploration {aid}: <reason>'.",
        "keep_hypothesis": "- When none of these tests the claim of {hid} as you mean it, keep "
        "{hid} exploratory in this round: write 'exploration {hid}: <reason>'. It still runs, and "
        "its result confirms nothing.",
        "quantity": "{aid} returns {expression}.",
        "plan_too": "- The verdict of {hid} reads the plan's own analysis, computed twice: "
        "{family}, adjusting for {covs}. It is not the own code of a finding below, so its "
        "confirmation is not a confirmation of that code.",
        "nothing": "no column",
        "no_module": "no module",
        "intent": "{hid}: in the first round you said this analysis is {intent}. This round "
        "tests a finding chosen then, on confirmation rows no try touched, with the plan locked "
        "first, so it is a confirmatory analysis; your earlier answer stays a limit.",
    },
    "vi": {
        "head": "Các phát hiện đã chọn của {hid}, mỗi phát hiện là một phân tích xác nhận riêng:",
        "tag": "trên các hàng khám phá, chưa phải xác nhận",
        "same": "- {nid} ({line}): {family}, hiệu chỉnh cho {covs}. Đây là phép kiểm định xác "
        "nhận của {hid} ({aid}), được tính hai lần độc lập.",
        "differs": "- {nid} ({line}): nút này đã chạy {family}, hiệu chỉnh cho {covs}. Phép kiểm "
        "định của {hid} trong kế hoạch này khác ở {fields}, nên phép thử là phân tích của kế "
        "hoạch, không đúng y phương pháp của phát hiện.",
        "code": "- {nid} ({line}): mã phân tích tự viết của nút (SHA-256 {sha}, dùng {mods}) chạy "
        "một lần trên các hàng xác nhận ({aid}). Chỉ có một lần tính nên kết quả được báo là "
        "chỉ tính một lần và không thể xác nhận nhận định.",
        "returns": " Mã trả về: {expr}{formula}.",
        "from": " từ {formula}",
        "returns_nothing": " Không đọc được đại lượng mà mã trả về từ chính mã.",
        "exploration": " Để giữ ở mức thăm dò, ghi 'exploration {aid}: <lý do>'.",
        "keep_hypothesis": "- Nếu không phép thử nào ở trên kiểm định nhận định của {hid} đúng ý "
        "bạn, hãy giữ {hid} ở mức thăm dò trong vòng này: ghi 'exploration {hid}: <lý do>'. Nó "
        "vẫn chạy, và kết quả không xác nhận điều gì.",
        "quantity": "{aid} trả về {expression}.",
        "plan_too": "- Kết luận của {hid} dựa trên phân tích của kế hoạch, được tính hai lần: "
        "{family}, hiệu chỉnh cho {covs}. Đó không phải mã tự viết của một phát hiện bên dưới, "
        "nên xác nhận của nó không phải là xác nhận mã đó.",
        "nothing": "không cột nào",
        "no_module": "không mô-đun nào",
        "intent": "{hid}: ở vòng đầu bạn nói phân tích này là {intent}. Vòng này kiểm định một "
        "phát hiện chọn từ vòng đó, trên các hàng xác nhận chưa lần thử nào chạm tới, với kế "
        "hoạch đã khóa trước, nên đây là phân tích xác nhận; câu trả lời trước của bạn vẫn được "
        "ghi là một giới hạn.",
    },
}


def _words(ws: Workspace) -> dict[str, str]:
    return _WORDS["vi" if ws.ctx.language == "vi" else "en"]


def method_differs(method_program: dict[str, Any], program: dict[str, Any]) -> list[str]:
    """The method fields on which the node's program and the plan's program differ; the order of
    the covariates is no difference."""
    out = []
    for field in METHOD_FIELDS:
        a, b = method_program.get(field), program.get(field)
        if field == "covariates":
            a, b = sorted(a or []), sorted(b or [])
        if (a or None) != (b or None):
            out.append(field)
    return out


def analysis_id(hid: str, node_id: str) -> str:
    return f"{hid}-{node_id}"


def code_digest(code: str | None) -> str | None:
    return sha256(code.encode()).hexdigest() if code else None


def exploratory_findings(ws: Workspace) -> dict[str, str]:
    """The researcher's decisions for the exact code still selected in this round."""
    held = of_workspace(ws)
    found = {}
    for node in chosen_of(ws):
        method = node.get("method") or {}
        code = code_digest(method.get("code"))
        if method.get("approach") != CODE or not code:
            continue
        aid = analysis_id(node["hypothesis_id"], node["node_id"])
        record = researcher_answer(held, CHOSEN_EXPLORATION_ONLY, aid)
        if record and record.value == code:
            found[aid] = record.reason
    return found


def findings_for(
    ws: Workspace, hid: str, *, include_exploratory: bool = False
) -> list[dict[str, Any]]:
    """The chosen findings of ``hid`` in a confirmation round; none in the first round."""
    if exploring(ws):
        return []
    left = {} if include_exploratory else exploratory_findings(ws)
    return [
        c
        for c in chosen_of(ws)
        if c.get("hypothesis_id") == hid and analysis_id(hid, c["node_id"]) not in left
    ]


def method_of(found: dict[str, Any]) -> dict[str, Any] | None:
    """The method of a chosen finding as the confirmation plan takes it. The node ran on the
    exploration rows; the rows of the confirmatory analysis are the plan's own."""
    method = found.get("method")
    if not method or not method.get("program"):
        return method
    kept = {k: v for k, v in method["program"].items() if k != "rows"}
    return {**method, "program": kept}


def analyses_of(ws: Workspace, hid: str, program: dict[str, Any]) -> list[dict[str, Any]]:
    """One analysis per chosen finding of ``hid``, for the plan: the node, its line, the method it
    ran and the analysis that tests it. A registry node is the main program when the method is the
    same (``differs`` empty); an own-code node is its own analysis ``<hid>-<node>``. A finding
    sent without a method is tested by the main program and says so (``method`` None)."""
    main_id = program.get("experiment_id") or f"{hid}-main"
    out = []
    for found in findings_for(ws, hid):
        method = method_of(found)
        entry: dict[str, Any] = {
            "node_id": found["node_id"],
            "line": found.get("line") or found["node_id"],
            "method": method,
        }
        if method and method.get("approach") == CODE:
            # the plan's program is a registry family and the node ran its own code: they are not
            # the same method, and no field comparison could make them one
            entry |= {
                "approach": CODE,
                "analysis_id": analysis_id(hid, found["node_id"]),
                "differs": [CODE],
            }
        else:
            differs = method_differs((method or {}).get("program") or {}, program) if method else []
            entry |= {"approach": REGISTRY, "analysis_id": main_id, "differs": differs}
        out.append(entry)
    return out


def _returns_words(w: dict[str, str], code: str | None) -> str:
    """What the own code returns, read from its source by ``logos_analysis.code_reading``: the
    expression and the formula it comes from, which the researcher locks without running it."""
    read = read_code(code)
    if not read or not read.get("expression"):
        return w["returns_nothing"]
    formula = w["from"].format(formula=read["formula"]) if read.get("formula") else ""
    return w["returns"].format(expr=read["expression"], formula=formula)


def code_gate_lines(ws: Workspace) -> list[str]:
    """Keep the returned quantity and the scope choice near the front of the capped gate."""
    langs = _words(ws)
    shown = []
    for h in hypotheses_of(ws):
        hid = h["id"]
        for node in findings_for(ws, hid):
            method = node.get("method") or {}
            if method.get("approach") != CODE:
                continue
            aid = analysis_id(hid, node["node_id"])
            reading = read_code(method.get("code")) or {}
            expr = reading.get("expression")
            if expr and len(expr) > 96:
                expr = expr[:93] + "..."
            line = (
                langs["quantity"].format(aid=aid, expression=expr)
                if expr
                else f"{aid}:{langs['returns_nothing']}"
            )
            shown.append((aid, line))
    if not shown:
        return []
    return [*(line for _, line in shown), langs["exploration"].format(aid=shown[0][0]).strip()]


def lock_lines(ws: Workspace, hid: str, program: dict[str, Any]) -> list[str]:
    """What the lock question says of each chosen analysis of ``hid`` and its method, in the run
    language; empty when none was chosen for it."""
    found = analyses_of(ws, hid, program)
    if not found:
        return []
    w = _words(ws)
    lines = [w["head"].format(hid=hid)]
    if not any(a["approach"] == REGISTRY for a in found):
        # the analysis the verdict reads comes first, the own code of a finding beside it
        lines.append(
            w["plan_too"].format(
                hid=hid,
                family=str(program.get("family") or "").replace("_", " "),
                covs=", ".join(program.get("covariates") or []) or w["nothing"],
            )
        )
    for a in found:
        method = a["method"] or {"program": program}
        if a["approach"] == CODE:
            lines.append(
                w["code"].format(
                    nid=a["node_id"],
                    line=f"{w['tag']}: {a['line']}",
                    sha=(method.get("code_sha256") or "")[:12],
                    mods=", ".join(method.get("imports") or []) or w["no_module"],
                    aid=a["analysis_id"],
                )
                + _returns_words(w, method.get("code"))
                + w["exploration"].format(aid=a["analysis_id"])
            )
            continue
        ran = method.get("program") or program
        lines.append(
            w["differs" if a["differs"] else "same"].format(
                nid=a["node_id"],
                line=f"{w['tag']}: {a['line']}",
                family=str(ran.get("family") or "").replace("_", " "),
                covs=", ".join(ran.get("covariates") or []) or w["nothing"],
                hid=hid,
                aid=a["analysis_id"],
                fields=", ".join(a["differs"]),
            )
        )
    if any(a["approach"] == CODE or a["differs"] for a in found):
        lines.append(w["keep_hypothesis"].format(hid=hid))
    return lines


def intent_lifted(ws: Workspace, hid: str) -> bool:
    """Whether the stated intent of ``hid`` no longer caps the label: a confirmation round tests a
    chosen finding of it, on untouched rows with the plan locked first."""
    return bool(findings_for(ws, hid))


def intent_limit(ws: Workspace, hid: str) -> str | None:
    """The limit that keeps the student's first-round answer when a chosen finding lifts it; None
    when they stated no exploratory or descriptive intent or nothing was chosen for ``hid``."""
    intent = (hypothesis_of(ws, hid) or {}).get("intent")
    if intent not in ("exploratory", "descriptive") or not intent_lifted(ws, hid):
        return None
    return _words(ws)["intent"].format(hid=hid, intent=intent)

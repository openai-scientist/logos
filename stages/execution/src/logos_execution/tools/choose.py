"""choose_findings: at the end of the exploration round the Engineer proposes the findings of
the research tree to confirm on the sealed rows, with its reasons, and the researcher approves the
proposal or changes it. The tool puts one short question with the proposal as its first option and
records the researcher's reply in light mode and the Engineer's choice in auto. A
choice of one or more findings is the stage's request to go back to the design stage with them
(``chosen_findings``: node id, hypothesis id, line and the method the node ran, as the contract's
``ChosenFinding``); the
design stage locks them with the researcher and the next round tests them on rows no try has
touched. The numbers of each finding come from the tree, never from the proposal's words."""

from __future__ import annotations

import ast
import asyncio
import re
from collections import Counter
from typing import Any

from logos_contract.base import Severity
from logos_engine import AskOption, Tool, observe
from logos_engine.answering import OptionSets
from logos_engine.ask_text import with_background
from logos_engine.context import Answer, RunContext
from logos_engine.harness import (
    Actor,
    Ask,
    HarnessFinding,
    Verification,
    Workspace,
    bound_workspace,
    object_guard,
)
from logos_engine.harness.spec import REVIEW
from pydantic import BaseModel, Field

from logos_execution import explore, tree
from logos_execution.report_words import say
from logos_execution.tools.common import refuse, words_refusal
from logos_execution.workspace import hypothesis_of, mapping, now, plan_of, put

KEY = "finding_choice"
TOOL = "choose_findings"
#: The most findings the question lists; the proposed ones are listed first.
MAX_LISTED = 6
NONE, PROPOSAL, TYPE = "none", "proposal", "type"
_LINE_MAX = 150
#: The most characters of the Engineer's reasons on the card; the rest is in the background.
_CARD_REASONS = 170
#: How long the reasons should be, in words, as the field asks; the schema's cap is far above it,
#: because a provider that honours the cap cuts the text where it falls, mid-sentence.
_REASONS_WORDS = 70
_REASONS_MAX = 1_500


#: The object the exploration reviewer reads and the most characters of it.
OBJECT, REVIEW_CHARS = "exploration", 60_000
#: The most risks the question names.
MAX_RISKS = 3
#: The most characters of one node's code the reader is given.
CODE_CHARS = 2_500
REVIEW_DUTY = (
    "Read the exploration round before the researcher chooses findings: the nodes of the tree with "
    "their estimates, the contrasts (the range of estimates of each hypothesis, the nodes whose "
    "sign is not the planned one, and the covariates each node keeps, drops or adds), and the "
    "Engineer's proposal with its reasons. Each node carries its quantity: the metric or the "
    "expression its code returns and its formula, the reference group, the rows and the basis of "
    "its p value; the code of each offered node follows. Look "
    "for: a proposal or a reason that names a different quantity than the node returns (a "
    "difference between groups where the code returns the slope of one group, or a population the "
    "node did not read); an estimate that changes sign or size between "
    "nodes while the reasons treat the direction as settled or call it unstable without saying "
    "which covariate moves it; a covariate that moves the estimate and was never examined on "
    "its own; reasons that claim more than the nodes support; a finding offered that rests on "
    "one node or one adjustment. Say what the researcher should weigh; do not say what to choose."
)
_REVIEW_TAXONOMY = {
    "unexplained_change",
    "unexamined_covariate",
    "overclaim",
    "thin_support",
    "quantity_mismatch",
}


def _exploration(args: ChooseArgs) -> Any:
    def render(ws: Workspace) -> dict[str, Any] | None:
        shown = tree.research_tree(ws)
        stored = {n["node_id"]: n for n in tree.state(ws)["nodes"]}
        return {
            # the code of each offered node, bounded: the quantity it returns is read from it
            "code_of_offered": {
                n["node_id"]: stored[n["node_id"]]["code"][:CODE_CHARS]
                for n in kept_nodes(ws, args.findings)
                if (stored.get(n["node_id"]) or {}).get("code")
            },
            "nodes": [
                {
                    "node_id": n["node_id"],
                    "hypothesis_id": n.get("hypothesis_id"),
                    "status": n["status"],
                    "line": n.get("line"),
                    "estimate": n.get("estimate"),
                    "p_bh": n.get("p_bh"),
                    "quantity": n.get("quantity"),
                }
                for n in shown["nodes"]
            ],
            "contrasts": shown.get("contrasts") or [],
            "proposal": {
                "findings": list(args.findings),
                "reasons": args.reasons,
                "next_step": args.next_step,
            },
        }

    return render


async def _review(ctx: RunContext, ws: Workspace, args: ChooseArgs) -> list[dict[str, Any]]:
    """The findings of an independent reader of the exploration, each confirmed by its quote of the
    tree, at most ``major``. They are stored in the stage's review object as known risks, named in
    the question and returned to the agent; they block nothing. A reader that fails leaves a note
    and no risk."""
    reviewer = object_guard(
        "the Exploration Reader",
        _REVIEW_TAXONOMY,
        REVIEW_DUTY,
        _exploration(args),
        object_name=OBJECT,
        max_chars=REVIEW_CHARS,
    )
    found: list[HarnessFinding] = []
    failed = ""
    try:
        with bound_workspace(ws):
            for raw in await reviewer.review(ctx, None):
                if raw.category not in _REVIEW_TAXONOMY or not raw.evidence.strip():
                    continue
                severity = Severity.major if raw.severity is Severity.blocking else raw.severity
                capped = raw.model_copy(update={"severity": severity})
                verdict = await reviewer.verify(ctx, capped)
                found.append(capped.model_copy(update={"verification": verdict}))
    except Exception as exc:  # noqa: BLE001 - a reader that fails, a spent budget too, is a note
        failed = f"{type(exc).__name__}: {str(exc)[:200]}"
    confirmed = [f for f in found if f.verification is Verification.confirmed]
    dumped = [f.model_dump(mode="json") for f in confirmed]
    put(
        ws,
        REVIEW,
        {
            "findings": [f.model_dump(mode="json") for f in found],
            "known_risks": dumped,
            **({"failed": failed} if failed else {}),
        },
    )
    return dumped


def kept_nodes(ws: Workspace, preferred: list[str] | None = None) -> list[dict[str, Any]]:
    """The kept candidate nodes of the research tree, as the search lists them (``tree_summary``);
    only a node with a hypothesis can be confirmed."""
    nodes = [n for n in tree.tree_summary(ws)["kept"] if n.get("hypothesis_id")]
    ids = set(preferred or [])
    nodes.sort(key=lambda n: n["node_id"] not in ids)
    return nodes[:MAX_LISTED]


def _short(value: Any) -> str:
    if value is None:
        return "-"
    return str(value) if isinstance(value, int) else f"{value:.3g}"


def _cut(text: str) -> str:
    """The text kept to whole sentences within the limit; the first sentence stays whole even when
    it alone is longer, so no sentence is ever cut."""
    line = " ".join(str(text).split())
    if len(line) <= _LINE_MAX:
        return line
    kept = ""
    for sentence in re.split(r"(?<=[.!?])\s+", line):
        joined = f"{kept} {sentence}".strip()
        if kept and len(joined) > _LINE_MAX:
            break
        kept = joined
    return kept


def _card_reasons(reasons: str) -> str:
    """The reasons on the card: the whole text when it fits, else the words that fit."""
    text = " ".join(str(reasons).split())
    if len(text) <= _CARD_REASONS:
        return text
    return text[: _CARD_REASONS - 3].rsplit(" ", 1)[0].rstrip(",;:") + "..."


def card_line(ws: Workspace, node: dict[str, Any], lang: str) -> str:
    """The node's line for the card the researcher reads: the quantity in a few words and no test
    of the p-value; both are whole in the background."""
    stored = tree.node_of(tree.state(ws), node["node_id"])
    if stored is None:
        return node.get("line") or node["node_id"]
    return tree.line_of(node, stored, lang, full=False)


def node_line(i: int, node: dict[str, Any], lang: str, line: str | None = None) -> str:
    """One option of the question: the node's line, which already carries its estimate, interval,
    rows and the p adjusted over the whole tree as the tree computed them (``tree.line_of``). A
    line with an estimate is not cut, so no number is lost; one without is."""
    line = line or node.get("line") or node["node_id"]
    return say("choose_node_bare", lang, i=i, line=line if node.get("estimate") else _cut(line))


def _fit_line(ws: Workspace, best: dict[str, Any], lang: str) -> str:
    """The sentence on the held-out fit for a prediction hypothesis."""
    key = best["rule"]
    text = say(f"choose_best_{key}", lang, hid=best["hypothesis_id"], node=best["node_id"])
    if key == tree.NO_FIT:
        text += " " + _fit_gap(ws, best["hypothesis_id"], lang)
    return text


def _fit_gap(ws: Workspace, hid: str, lang: str) -> str:
    """Why the nodes of ``hid`` have no held-out fit, counted from their reasons: those the runner
    did not compute, those whose code failed, and those that computed an estimate without a fit
    (a registry baseline has none by design)."""
    nodes = [n for n in tree.resolved(ws) if n["hypothesis_id"] == hid]
    failed = [n for n in nodes if n["status"] == tree.BUGGY]
    by_runner = [
        n
        for n in failed
        if n["reason_code"] == explore.NO_RUNNER_REASON
        or str(n["reason_code"] or "").startswith(tree.NOT_COMPUTED)
        or str(n.get("error") or "").startswith("not computed")
    ]
    return say(
        "choose_fit_gap",
        lang,
        total=len(nodes),
        runner=len(by_runner),
        code=len(failed) - len(by_runner),
        computed=sum(1 for n in nodes if n["status"] not in (tree.BUGGY, tree.OPEN)),
        baseline=sum(1 for n in nodes if n["reason_code"] == "baseline"),
    )


def _background(
    ws: Workspace,
    nodes: list[dict[str, Any]],
    risks: list[dict[str, Any]],
    proposed: list[int],
    reasons: str,
) -> str:
    """What stays with the record beside the card: the reader's risks and the proposal's reasons in
    full, each offered node's whole line (its quantity, the test of its p-value and the Engineer's
    note) and the computed nodes that are not offered."""
    lang = ws.ctx.language
    lines = []
    if shown_risks := [_cut(r["failure_scenario"] or r["evidence"]) for r in risks[:MAX_RISKS]]:
        lines.append(say("choose_risks", lang, risks=" | ".join(shown_risks)))
    lines += [say("choose_node_bare", lang, i=i, line=n["line"]) for i, n in enumerate(nodes, 1)]
    if _card_reasons(reasons) != " ".join(str(reasons).split()):
        lines.append(
            say(
                "choose_proposal" if proposed else "choose_proposal_none",
                lang,
                picks=", ".join(str(i) for i in proposed),
                reasons=reasons,
            )
        )
    if also := tree.explanatory(ws, [n["node_id"] for n in nodes]):
        lines.append(say("choose_also", lang))
        lines += [say("choose_also_node", lang, line=n["line"]) for n in also]
    lines += [_fit_line(ws, b, lang) for b in tree.best_nodes(ws)]
    return "\n".join(lines)


def _text(
    ws: Workspace,
    nodes: list[dict[str, Any]],
    proposed: list[int],
    reasons: str,
    risks: list[dict[str, Any]],
) -> str:
    lang = ws.ctx.language
    shown = tree.research_tree(ws)
    counts = shown["counts"]
    tests = shown["multiplicity"]["tests"]
    lines = []
    if risks:
        kinds = Counter(r["category"] for r in risks[:MAX_RISKS])
        lines.append(
            say(
                "choose_risks_card",
                lang,
                n=sum(kinds.values()),
                categories=", ".join(f"{k} {v}" if v > 1 else k for k, v in kinds.items()),
            )
        )
    lines.append(say("choose_decision", lang))
    if counts.get("tried") is not None and tests is not None:
        lines.append(say("choose_counts", lang, tried=counts["tried"], tests=tests))
    lines += [node_line(i, n, lang, card_line(ws, n, lang)) for i, n in enumerate(nodes, start=1)]
    lines.append(
        say(
            "choose_proposal" if proposed else "choose_proposal_none",
            lang,
            picks=", ".join(str(i) for i in proposed),
            reasons=_card_reasons(reasons),
        )
    )
    lines.append(say("choose_type_hint", lang))
    # a blank line between the parts, so each finding and the proposal read as their own line
    return with_background("\n\n".join(lines), _background(ws, nodes, risks, proposed, reasons))


def _ask(
    ws: Workspace,
    nodes: list[dict[str, Any]],
    proposed: list[int],
    reasons: str,
    risks: list[dict[str, Any]] | None = None,
) -> Ask | None:
    if not nodes:
        return None
    lang = ws.ctx.language
    none = AskOption(
        id=NONE,
        label=say("choose_none_label", lang),
        description=say("choose_none_does", lang),
        sets=[OptionSets(kind=KEY)],
    )
    options = [none]
    if proposed:
        options.insert(
            0,
            AskOption(
                id=PROPOSAL,
                label=say("choose_proposal_label", lang),
                description=say("choose_all_does", lang),
                sets=[OptionSets(kind=KEY)],
            ),
        )
    options.append(
        AskOption(
            id=TYPE,
            label=say("choose_type_label", lang),
            description=say("choose_type_does", lang),
            sets=[OptionSets(kind=KEY)],
        )
    )
    return Ask(
        header="Phát hiện" if lang == "vi" else "Findings",
        text=_text(ws, nodes, proposed, reasons, risks or []),
        options=tuple(options),
        recommended=PROPOSAL if proposed else NONE,
        why=say("choose_why", lang),
    )


def finding_choice_data(risks: list[dict[str, Any]], reasons: str) -> dict[str, Any]:
    """What the question of the findings carries beside its words (``Gate.data``): the reader's
    risks and the proposal's reasons in full, which the card names but cannot hold."""
    return {
        "finding_choice": {
            "risks": [
                {"category": r["category"], "text": _cut(r["failure_scenario"] or r["evidence"])}
                for r in risks[:MAX_RISKS]
            ],
            "reasons": " ".join(reasons.split()),
        }
    }


def parse_numbers(text: str, size: int) -> list[int] | None:
    """The 1-based numbers typed, in order and without repeats; None when the text names none
    or one outside the list."""
    found = [int(x) for x in re.findall(r"\d+", text)]
    picked = list(dict.fromkeys(found))
    if not picked or any(not 1 <= i <= size for i in picked):
        return None
    return picked


def chosen_ids(ws: Workspace) -> list[str]:
    """The node ids the researcher chose to confirm; empty when none was chosen."""
    return [c["node_id"] for c in chosen_of(ws)]


def chosen_of(ws: Workspace) -> list[dict[str, Any]]:
    """The chosen findings as ``ChosenFinding`` dicts (node id, hypothesis id, line, method)."""
    return list(mapping(ws, KEY).get("chosen") or [])


def imports_of(code: str) -> list[str]:
    """The top-level modules the code imports, in the order they first appear."""
    try:
        parsed = ast.parse(code)
    except (SyntaxError, ValueError):
        return []
    found: list[str] = []
    for node in ast.walk(parsed):
        if isinstance(node, ast.Import):
            found += [a.name.split(".")[0] for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            found.append(node.module.split(".")[0])
    return list(dict.fromkeys(found))


def method_of(stored: dict[str, Any], plan_program: dict[str, Any] | None) -> dict[str, Any]:
    """How a node of the tree computed, as the contract's ``ChosenMethod``: the registry program it
    ran (its own, else the plan's program of its hypothesis), or the code the sandbox ran with
    its hash, the extra columns it read and the modules it imports. Read from the stored node,
    never from a model's words."""
    if stored["approach"] == tree.REGISTRY:
        program = dict(stored.get("program") or plan_program or {})
        return {
            "approach": "registry",
            "family": program.get("family"),
            "family_version": program.get("method_version"),
            "covariates": list(program.get("covariates") or []),
            "program": program,
        }
    code = stored.get("code") or ""
    return {
        "approach": "code",
        "code": code,
        "code_sha256": stored.get("code_sha256"),
        "columns": list(stored.get("extra_columns") or []),
        "input_version": stored.get("input_version"),
        "imports": imports_of(code),
        # the frame the code ran in on the exploration rows: it is given the same one to confirm
        "program": dict(plan_program or {}),
    }


def _method(ws: Workspace, node_id: str, hid: str) -> dict[str, Any] | None:
    stored = tree.node_of(tree.state(ws), node_id)
    if stored is None:
        return None
    hypothesis = hypothesis_of(plan_of(ws), hid) or {}
    return method_of(stored, hypothesis.get("program"))


def _put(
    ws: Workspace,
    nodes: list[dict[str, Any]],
    picked: list[int],
    by: str,
    why: str,
    proposal: dict[str, Any] | None = None,
    answer: Answer | None = None,
) -> None:
    chosen = []
    for i in picked:
        node = nodes[i - 1]
        method = _method(ws, node["node_id"], node["hypothesis_id"])
        chosen.append(
            {
                "node_id": node["node_id"],
                "hypothesis_id": node["hypothesis_id"],
                "line": node.get("line") or node["node_id"],
                **({"method": method} if method is not None else {}),
            }
        )
    put(
        ws,
        KEY,
        {
            "by": by,
            "at": now(),
            "offered": [n["node_id"] for n in nodes],
            "chosen": chosen,
            "reason": why,
            # the Engineer's proposal and whether the researcher's choice is the same set: the
            # proposal is a recommendation and never the record
            **({"proposal": proposal} if proposal is not None else {}),
        },
        Actor.user if by == "researcher" else Actor(by),
        **({"answer": answer} if by == "researcher" else {}),
    )


class ChooseArgs(BaseModel):
    findings: list[str] = Field(
        default_factory=list,
        description="The node ids of the kept findings you propose to confirm on the "
        "sealed rows; empty when no finding is worth confirming.",
    )
    reasons: str = Field(
        min_length=1,
        max_length=_REASONS_MAX,
        description=f"In the run language and in plain words, at most {_REASONS_WORDS} words "
        "in whole sentences. Open with what the exploration found about the researcher's "
        "question, then how far that holds (what each finding rests on, what the tree tried "
        "against it and what it could not tell), then why these findings or none. A number "
        "appears only as a {{ref:...}} mark; the researcher reads each finding's computed "
        "numbers beside it.",
    )
    next_step: str = Field(
        default="",
        max_length=_REASONS_MAX,
        description="What is still missing to answer the question and how the researcher can "
        "get it (a fact only they know, a column to record, data to collect, an analysis to "
        "run). Same language, length and number rule as reasons.",
    )


def _precheck(ws: Workspace, args: ChooseArgs) -> str | None:
    if ws.get(KEY) is not None:
        return "the findings to confirm are chosen already"
    for text in (args.reasons, args.next_step):
        if text and (reason := words_refusal(ws, text)):
            return reason
    offered = [n["node_id"] for n in kept_nodes(ws, args.findings)]
    if len(set(args.findings)) != len(args.findings):
        return "a finding is named twice"
    if unknown := [i for i in args.findings if i not in offered]:
        return (
            f"{', '.join(unknown)} is not a kept finding of the tree; the kept findings are "
            f"{', '.join(offered) or 'none'}"
        )
    return None


def _risks(risks: list[dict[str, Any]]) -> dict[str, Any]:
    """The reader's confirmed findings as the tool's answer, so the Engineer sees what was named."""
    return (
        {"reader_risks": [r["failure_scenario"] or r["evidence"] for r in risks]} if risks else {}
    )


def _choose(
    ctx: RunContext, ws: Workspace, args: ChooseArgs, risks: list[dict[str, Any]]
) -> dict[str, Any]:
    if not tree.explore_round(ws):
        return refuse("findings are chosen in an explore round; this round confirms")
    if reason := _precheck(ws, args):
        return refuse(reason)
    if not tree.ended(ws):
        # choosing is the agent's own word that the exploration is done
        explore.end_tree(ws, "")
    nodes = kept_nodes(ws, args.findings)
    proposal = {
        "findings": list(args.findings),
        "reasons": args.reasons,
        **({"next_step": args.next_step} if args.next_step else {}),
    }
    if not nodes:
        _put(ws, [], [], "code", "the tree kept no finding to confirm", proposal)
        return {"ok": True, "chosen": [], **_risks(risks)}
    ids = [n["node_id"] for n in nodes]
    proposed = [ids.index(i) + 1 for i in args.findings]
    reasons = tree.fill_refs(ws, args.reasons)  # the researcher reads the values, not the marks
    ask = _ask(ws, nodes, proposed, reasons, risks)
    assert ask is not None  # nodes is not empty
    answer = ctx.ask(
        ask.text,
        list(ask.options),
        ask.recommended,
        ask.why,
        header=ask.header,
        data=finding_choice_data(risks, reasons),
        action="execution.choose_findings",
        counted=False,  # code asks, not the agent: it spends none of the agent's questions
    )
    if answer.by != "researcher":
        if ctx.request.interaction_mode == "auto":
            _put(ws, nodes, proposed, "agent", args.reasons, proposal)
            tree.mark_chosen(ws, chosen_ids(ws))
            return {"ok": True, "chosen": chosen_of(ws), "by": "agent", **_risks(risks)}
        _put(ws, nodes, [], "code", "no researcher answered the question", proposal)
        return {"ok": True, "chosen": [], **_risks(risks)}
    typed = answer.text.strip()
    said = {"researcher_words": typed} if typed else {}
    if answer.option_id == NONE:
        _put(
            ws,
            nodes,
            [],
            "researcher",
            "the researcher chose no finding to confirm",
            proposal,
            answer,
        )
        return {"ok": True, "chosen": [], **said, **_risks(risks)}
    if answer.option_id == PROPOSAL:
        picked = proposed
        why = "the researcher approved the proposed findings"
    else:
        picked = parse_numbers(typed, len(nodes)) or []
        why = "the researcher chose these findings to confirm"
    if not picked and typed:
        # words, not a choice: nothing is recorded, so the Engineer reads them and chooses again
        return {
            "ok": True,
            "chosen": [],
            **said,
            "next": "the researcher answered in words and chose nothing yet: weigh their words, "
            "then call choose_findings again",
            **_risks(risks),
        }
    if not picked:
        _put(ws, nodes, [], "researcher", "no finding was chosen", proposal, answer)
        return {"ok": True, "chosen": [], **said, **_risks(risks)}
    _put(ws, nodes, picked, "researcher", why, proposal, answer)
    tree.mark_chosen(ws, chosen_ids(ws))
    return {
        "ok": True,
        "chosen": chosen_of(ws),
        "next": "send_back_to_experiment_design",
        **said,
        **_risks(risks),
    }


def choose_findings_tool(ws: Workspace) -> Tool[Any]:
    async def run(ctx: RunContext, args: ChooseArgs) -> dict[str, Any]:
        if not tree.explore_round(ws) or _precheck(ws, args):
            risks: list[dict[str, Any]] = []  # _choose refuses with its reason
        else:
            risks = await _review(ctx, ws, args)
        found = await asyncio.to_thread(_choose, ctx, ws, args, risks)
        if found.get("ok") and ws.get(KEY) is not None:
            observe("decision", [KEY])
        return found

    return Tool(
        TOOL,
        "At the end of the exploration round, propose the findings of the research "
        "tree to confirm on the sealed rows, with your reasons; the researcher approves "
        "the proposal or changes it in light mode. In auto the Engineer's choice is recorded "
        "with its reason, and a confirmation still needs their lock. Read the tree "
        "first. Weigh whether each finding answers the question and what the adjustment, "
        "actual rows, measurement and uncertainty allow it to say. Use held-out error for "
        "prediction, and design and timing evidence for comparisons of effects. Show the "
        "p adjusted over the tests tried. Do not propose a finding for the size of its effect or "
        "the smallness of its p: the search tried many directions, and the winner of many "
        "tries is optimistic. none chosen ends the run with the exploration package; one or "
        "more send the run back to the design stage to lock and confirm them. An estimate near "
        "zero, or one that moves with a choice of adjustment, still answers part of the "
        "question: propose none only when confirming would tell the researcher nothing "
        "about it, and then say in reasons what they did learn and in next_step what would "
        "settle the rest. Call it once, when the search is done: it ends the tree.",
        ChooseArgs,
        run,
        mutates=True,
    )

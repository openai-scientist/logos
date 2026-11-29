"""choose_findings: at the end of the exploration round the Engineer proposes 0 to 2 findings of
the research tree to confirm on the sealed rows, with its reasons, and the researcher approves the
proposal or changes it. The tool puts one short question with the proposal as its first option and
records the researcher's own reply: only that reply is the choice. With no researcher the answer
is none, so the run ends with the exploration package; the proposal alone confirms nothing. A
choice of 1 or 2 findings is the stage's request to go back to the design stage with them
(``chosen_findings``: node id, hypothesis id, line and the method the node ran, as the contract's
``ChosenFinding``); the
design stage locks them with the researcher and the next round tests them on rows no try has
touched. The numbers of each finding come from the tree, never from the proposal's words."""

from __future__ import annotations

import ast
import re
from typing import Any

from logos_contract.actions import ActionGroup, ActionType
from logos_engine import AskOption, Tool
from logos_engine.answering import OptionSets
from logos_engine.context import Answer, RunContext
from logos_engine.harness import (
    Actor,
    Ask,
    HarnessTool,
    Question,
    QuestionRefused,
    Workspace,
    ask_question,
    current_workspace,
)
from pydantic import BaseModel, Field

from logos_execution import tree
from logos_execution.report_words import say
from logos_execution.tools.common import refuse, words_refusal
from logos_execution.workspace import hypothesis_of, limits_of, mapping, now, plan_of, put

#: The tool puts the question itself and records only a researcher's reply, so the action passes
#: the pipeline without a question of its own.
CHOOSE_FINDINGS = ActionType(name="execution.choose_findings", group=ActionGroup.read_compute)
ACTIONS = {CHOOSE_FINDINGS.name: CHOOSE_FINDINGS}
KEY = "finding_choice"
TOOL = "choose_findings"
#: The most findings one round confirms, and the most the question lists.
MAX_CHOSEN, MAX_LISTED = 2, 6
NONE, PROPOSAL, TYPE = "none", "proposal", "type"
_LINE_MAX = 150
_REASONS_MAX = 400


def kept_nodes(ws: Workspace) -> list[dict[str, Any]]:
    """The kept candidate nodes of the research tree, as the search lists them (``tree_summary``);
    only a node with a hypothesis can be confirmed."""
    nodes = tree.tree_summary(ws)["kept"]
    if limits_of(ws).outcome_tasks:
        nodes, _ = tree.split_same_estimate(nodes, tree.state(ws))
    return [dict(n) for n in nodes if n.get("hypothesis_id")][:MAX_LISTED]


def same_estimate_checks(ws: Workspace) -> list[dict[str, Any]]:
    """The kept nodes that compute a baseline's estimand again by other code: evidence for the
    baseline (not the independent recompute), not findings to confirm. Empty unless the
    investigation flag is on."""
    if not limits_of(ws).outcome_tasks:
        return []
    kept = tree.tree_summary(ws)["kept"]
    return [dict(n) for n in tree.split_same_estimate(kept, tree.state(ws))[1]]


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


def node_line(i: int, node: dict[str, Any], lang: str) -> str:
    """One option of the question: the node's line, which already carries its estimate, interval,
    rows and the p adjusted over the whole tree as the tree computed them (``tree.line_of``). A
    line with an estimate is not cut, so no number is lost; one without is."""
    line = node.get("line") or node["node_id"]
    return say("choose_node_bare", lang, i=i, line=line if node.get("estimate") else _cut(line))


def _fit_line(ws: Workspace, best: dict[str, Any], lang: str) -> str:
    """The sentence on the node with the lowest held-out loss of a hypothesis. It is the best node
    only for a prediction; for any other claim the loss ranks prediction, not the estimand."""
    hypothesis = hypothesis_of(plan_of(ws), best["hypothesis_id"]) or {}
    key = best["rule"]
    if key == tree.HELD_OUT_FIT and hypothesis.get("claim_type") != "prediction":
        key = "lowest_error"
    text = say(f"choose_best_{key}", lang, hid=best["hypothesis_id"], node=best["node_id"])
    if key == tree.NO_FIT:
        text += " " + _fit_gap(ws, best["hypothesis_id"], lang)
    return text


def _fit_gap(ws: Workspace, hid: str, lang: str) -> str:
    """Why the nodes of ``hid`` have no held-out fit, counted from their reasons: those the runner
    did not compute, those whose code failed, and those that computed an estimate without a fit
    (a registry baseline has none by design)."""
    from logos_execution.explore import NO_RUNNER_REASON  # noqa: PLC0415

    nodes = [n for n in tree.resolved(ws) if n["hypothesis_id"] == hid]
    failed = [n for n in nodes if n["status"] == tree.BUGGY]
    by_runner = [
        n
        for n in failed
        if n["reason_code"] == NO_RUNNER_REASON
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


def _text(
    ws: Workspace, nodes: list[dict[str, Any]], proposed: list[int], reasons: str, retry: bool
) -> str:
    lang = ws.ctx.language
    shown = tree.research_tree(ws)
    counts = shown["counts"]
    tests = shown["multiplicity"]["tests"]
    lines = [say("choose_decision", lang)]
    if counts.get("tried") is not None and tests is not None:
        lines.append(say("choose_counts", lang, tried=counts["tried"], tests=tests))
    lines += [node_line(i, n, lang) for i, n in enumerate(nodes, start=1)]
    for n in same_estimate_checks(ws):
        e = n["estimate"]
        lines.append(
            say(
                "choose_same_estimate",
                lang,
                hid=n["hypothesis_id"],
                value=_short(e.get("value")),
                low=_short(e.get("ci_low")),
                high=_short(e.get("ci_high")),
            )
        )
    lines += [_fit_line(ws, b, lang) for b in tree.best_nodes(ws)]
    lines.append(
        say(
            "choose_proposal" if proposed else "choose_proposal_none",
            lang,
            picks=", ".join(str(i) for i in proposed),
            reasons=_cut(reasons),
        )
    )
    lines.append(say("choose_retry" if retry else "choose_type_hint", lang))
    return "\n".join(lines)


def _ask(
    ws: Workspace,
    nodes: list[dict[str, Any]],
    proposed: list[int],
    reasons: str,
    retry: bool = False,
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
        text=_text(ws, nodes, proposed, reasons, retry),
        options=tuple(options),
        recommended=PROPOSAL if proposed else NONE,
        why=say("choose_why", lang),
    )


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


def _kept(ws: Workspace, answer: Answer) -> None:
    """The tool reads the answer it gets back and writes it itself."""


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
        "imports": imports_of(code),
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
            **(
                {"same_estimate_checks": [n["node_id"] for n in same_estimate_checks(ws)]}
                if same_estimate_checks(ws)
                else {}
            ),
            # the Engineer's proposal and whether the researcher's choice is the same set: the
            # proposal is a recommendation and never the record
            **({"proposal": proposal} if proposal is not None else {}),
        },
        Actor.user if by == "researcher" else Actor.code,
        **({"answer": answer} if by == "researcher" else {}),
    )


class ChooseArgs(BaseModel):
    findings: list[str] = Field(
        default_factory=list,
        max_length=MAX_CHOSEN,
        description="The node ids of the 0 to 2 kept findings you propose to confirm on the "
        "sealed rows; empty when no finding is worth confirming.",
    )
    reasons: str = Field(
        min_length=1,
        max_length=_REASONS_MAX,
        description="Why these findings, or why none, in the run language and in plain words: "
        "what each rests on, what the tree tried against it (a rival, a negative control, a "
        "signal) and what it could not tell. A number appears only as a {{ref:...}} mark; the "
        "researcher reads each finding's computed numbers beside it.",
    )


def _precheck(args: ChooseArgs) -> str | None:
    ws = current_workspace()
    if ws.get(KEY) is not None:
        return "the findings to confirm are chosen already"
    if not tree.ended(ws):
        return "the experiment tree has not ended: grow it with grow_tree, then end it"
    if reason := words_refusal(ws, args.reasons):
        return reason
    offered = [n["node_id"] for n in kept_nodes(ws)]
    if len(set(args.findings)) != len(args.findings):
        return "a finding is named twice"
    if unknown := [i for i in args.findings if i not in offered]:
        return (
            f"{', '.join(unknown)} is not a kept finding of the tree; the kept findings are "
            f"{', '.join(offered) or 'none'}"
        )
    return None


def _choose(ctx: RunContext, args: ChooseArgs) -> dict[str, Any]:
    ws = current_workspace()
    if ws.get(KEY) is not None:
        return refuse("the findings to confirm are chosen already")
    nodes = kept_nodes(ws)
    if not nodes:
        _put(ws, [], [], "code", "the tree kept no finding to confirm")
        return {"ok": True, "chosen": []}
    ids = [n["node_id"] for n in nodes]
    proposed = [ids.index(i) + 1 for i in args.findings]
    proposal = {"findings": list(args.findings), "reasons": args.reasons}
    answer = None
    for attempt in range(2):
        try:
            answer = ask_question(
                ctx,
                Question(
                    f"{KEY}:{attempt}",
                    lambda w, retry=bool(attempt): _ask(w, nodes, proposed, args.reasons, retry),
                    _kept,
                ),
            )
        except QuestionRefused as exc:
            return refuse(str(exc))
        if answer.by != "researcher" or answer.option_id in (NONE, PROPOSAL):
            break
        if parse_numbers(answer.text, len(nodes)) is not None and answer.text.strip():
            break
    if answer is None or answer.by != "researcher":
        _put(ws, nodes, [], "code", "no researcher answered the question", proposal)
        return {"ok": True, "chosen": []}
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
        return {"ok": True, "chosen": []}
    if answer.option_id == PROPOSAL:
        picked = proposed
        why = "the researcher approved the proposed findings"
    else:
        picked = parse_numbers(answer.text, len(nodes)) or []
        why = "the researcher chose these findings to confirm"
    if not picked or len(picked) > MAX_CHOSEN:
        _put(
            ws,
            nodes,
            [],
            "researcher",
            "no valid choice of 1 or 2 findings was typed",
            proposal,
            answer,
        )
        return {"ok": True, "chosen": []}
    _put(ws, nodes, picked, "researcher", why, proposal, answer)
    tree.mark_chosen(ws, chosen_ids(ws))
    return {"ok": True, "chosen": chosen_of(ws), "next": "send_back_to_experiment_design"}


def choose_tools() -> list[HarnessTool]:
    return [
        HarnessTool(
            Tool(
                TOOL,
                "At the end of the exploration round, propose 0 to 2 findings of the research "
                "tree to confirm on the sealed rows, with your reasons; the researcher approves "
                "the proposal or changes it, and only their reply is the choice. Read the tree "
                "first. Weigh what each finding rests on: the held-out fit of its approach, the "
                "p adjusted over every direction tried, and whether it answers the question the "
                "plan asked. Do not propose a finding for the size of its effect or the "
                "smallness of its p: the search tried many directions, and the winner of many "
                "tries is optimistic. Propose none when no finding is worth the sealed rows. 0 "
                "chosen ends the run with the exploration package; 1 or 2 send the run back to "
                "the design stage to lock and confirm them. Call it once, when the search is "
                "done.",
                ChooseArgs,
                _choose,
                mutates=True,
            ),
            CHOOSE_FINDINGS.name,
            precheck=_precheck,
            writes=(KEY, tree.KEY),
        )
    ]

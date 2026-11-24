"""The finding of each hypothesis as one page a researcher reads in two minutes, built by code from
the evidence bundle alone.

Every number on the page is copied from a computed result of the bundle (S1), or computed here by
a closed form from one (how strong an unrecorded cause would have to be). The page says the
question, the answer in plain words with its number and interval, what the answer does not show
(the causes of both left open, named as the decision records name them), what was assumed and who
decided it, what would change the conclusion and what to do next. A model's reading of the result
is placed under its own heading as a reading; it decides nothing.

A rival the decision records settle (``settled_order``) is not listed as open: the page says on
what ground it is settled. A part of the plan that code built from the researcher's answers is
credited to them. The page claims no more than the claim assessment allows: an association stays
an association, whatever its verdict.

Every sentence the page words itself comes from ``report_words.say(key, language)``, so a run in
Vietnamese reads Vietnamese; names, levels, ids, numbers and text another part of the code gave
stay as written. When the bundle carries the research tree, a last section counts the tries, says
what the correction across them was, and lists what was kept and what was dropped."""

from __future__ import annotations

import ast
import re
from collections.abc import Mapping, Sequence
from typing import Any

from logos_analysis.verdict import margin_place, place_words
from logos_contract.handoff_decisions import (
    ADJUSTMENT_SET,
    COLUMN_TIME,
    MARGIN,
    QUESTION_COLUMN,
    Decision,
    ground_words,
    in_force,
    settled_order,
    unmeasured_causes,
)
from logos_contract.handoff_finding import ResearchFinding
from logos_contract.words import CLAIM_KIND_WORDS, RIVAL_WORDS

from logos_execution.report_words import TEMPLATES, say

#: A line of ``ResearchFinding.decided_by``: a rival, closed or open, by kind and columns.
_DECIDED_RIVAL = re.compile(r"^(open|closed) ([a-z_]+)(?: on (.+?))?(?:: (.*))?$")
_OPEN = "open: "
_TEMPLATE = re.compile(r"\{\{\s*([\w.\-]+)\s*\}\}")
#: The sentence of the data stage about a zero read as missing, in both languages, with the outcome
#: as its one slot; the page rewrites it when the plan leaves those rows out of the main result.
_ZERO_EN = re.compile(
    r"the table keeps them, so the main result about (.+?) still counts those rows and a second "
    r"analysis leaves them out\."
)
_ZERO_VI = re.compile(
    r"bảng vẫn giữ chúng, nên kết quả chính về (.+?) vẫn tính những dòng đó và một phân tích "
    r"thứ hai bỏ chúng ra\."
)
#: How many nodes of the tree the page lists under each heading.
_LISTED = 8


def _t(key: str, lang: str, **slots: object) -> str:
    return say(key, lang, **slots)


def _kind(prefix: str, raw: str, lang: str, table: Mapping[str, str]) -> str:
    """A closed word of the contract (a claim kind, a rival) in the run language: the page's own
    form when it has one, else the contract's English."""
    key = f"{prefix}{raw}"
    return say(key, lang) if key in TEMPLATES else table.get(raw, raw.replace("_", " "))


def _n(value: Any, lang: str = "en") -> str:
    if value is None:
        return _t("f_not_computed", lang)
    if isinstance(value, int):
        return str(value)
    return f"{float(value):.3g}" if abs(float(value)) < 1000 else f"{float(value):,.0f}"


def _records(bundle: Mapping[str, Any]) -> list[Decision]:
    return [Decision.model_validate(r) for r in bundle.get("decisions") or []]


def _pair(records: Sequence[Decision], finding: ResearchFinding) -> tuple[str, str]:
    """The exposure and the outcome of this finding's hypothesis: from the unit of its answer
    ("<outcome> units per one unit of <exposure>"), else the column whose levels its rows keep,
    else the columns the run's question maps to (one pair for the whole run)."""
    unit = finding.answers[0].unit if finding.answers else ""
    outcome = unit.split(" units", 1)[0] if " units" in unit else ""
    exposure = unit.rsplit(" of ", 1)[1] if " per one unit of " in unit else ""
    if not exposure:
        kept = next((p.value for p in finding.premises if p.kind == "rows_kept"), None)
        groups = (kept or {}).get("population") or [] if isinstance(kept, dict) else []
        exposure = str(groups[0].get("variable") or "") if len(groups) == 1 else ""
    for r in records:
        if r.kind == QUESTION_COLUMN and r.status != "overruled" and isinstance(r.value, dict):
            side, column = r.subject.split(":", 1)[0], str(r.value.get("column") or "")
            if side == "exposure" and not exposure:
                exposure = column
            if side == "outcome" and not outcome:
                outcome = column
    return exposure, outcome


def _verdict(bundle: Mapping[str, Any], hid: str) -> Mapping[str, Any]:
    return next(
        (
            v
            for v in bundle.get("verdicts") or []
            if v.get("hypothesis_id") == hid and v.get("assessment")
        ),
        {},
    )


def _program_margin(bundle: Mapping[str, Any], experiment_id: Any) -> float | None:
    """The margin of the locked program ``experiment_id`` on the scale of its estimate, as the
    replication package holds it; None when the package does not hold it."""
    for entry in (bundle.get("replication_package") or {}).get("programs") or []:
        program = entry.get("program") or {}
        if experiment_id is not None and program.get("experiment_id") == experiment_id:
            value = program.get("sesoi")
            return float(value) if isinstance(value, int | float) else None
    return None


def _open_rivals(verdict: Mapping[str, Any]) -> list[str]:
    """The rivals the claim assessment names as open, in its own words."""
    reason = str((verdict.get("assessment") or {}).get("reason") or "")
    if _OPEN not in reason:
        return []
    return [p.strip() for p in reason.split(_OPEN, 1)[1].split("; ") if p.strip()]


def _bias_line(answer: Any, lang: str) -> str:
    """How strong an unrecorded cause of both would have to be to explain the difference away,
    for a difference between two groups, by the closed form of a binary unmeasured cause with no
    interaction (VanderWeele and Arah, 2011): its effect on the outcome times how much more
    common it is among the exposed equals the estimate."""
    if answer.estimate is None or "between the two groups" not in answer.unit:
        return ""
    estimate, low = abs(answer.estimate), answer.ci_low
    unit = answer.unit.split(" units", 1)[0]
    joiner = _t("f_bias_or", lang)
    examples = joiner.join(
        _t(
            "f_bias_example",
            lang,
            unit=unit,
            effect=_n(effect, lang),
            share=_n(100 * estimate / effect, lang),
        )
        for effect in (estimate * 1.5, estimate * 2.5)
    )
    to_zero = ""
    if low is not None and answer.ci_high is not None and low > 0:
        to_zero = _t("f_bias_to_zero", lang, low=_n(low, lang))
    return _t(
        "f_bias",
        lang,
        unit=unit,
        estimate=_n(estimate, lang),
        examples=examples,
        to_zero=to_zero,
    )


def _credit(records: Sequence[Decision], premise: Any, lang: str) -> str:
    """Who made a premise, crediting the researcher when every column of a set code built is one
    they placed before the exposure."""
    if premise.kind == ADJUSTMENT_SET and premise.by == "code" and premise.value:
        said = [in_force(records, COLUMN_TIME, c) for c in premise.value]
        if all(
            r is not None and (r.by, r.status, r.value) == ("researcher", "confirmed", "before")
            for r in said
        ):
            return _t("f_credit_built", lang)
    who = f"f_who_{premise.by}"
    stand = f"f_stand_{premise.state}"
    return (
        f"{_t(who, lang) if who in TEMPLATES else _t('f_who_none', lang)}, "
        f"{_t(stand, lang) if stand in TEMPLATES else premise.state}"
    )


def _value(value: Any, lang: str) -> str:
    if isinstance(value, list):
        return ", ".join(map(str, value)) or _t("f_none", lang)
    if isinstance(value, dict):
        groups = [
            _t(
                "f_rows_with",
                lang,
                variable=p.get("variable"),
                levels=_t("f_or", lang).join(map(str, p.get("levels") or [])),
            )
            for p in value.get("population") or []
            if p.get("levels")
        ]
        return "; ".join(groups) or _t("f_all_confirmation_rows", lang)
    return str(value).replace("_", " ")


def _data_fork(bundle: Mapping[str, Any], hid: str) -> Mapping[str, Any] | None:
    """The data doubt fork of a hypothesis that reads left-out rows back in, when there is one."""
    return next(
        (
            e
            for e in bundle.get("robustness") or []
            if e.get("kind") == "data_doubt_fork"
            and e.get("hypothesis_id") == hid
            and "rows_added" in e
        ),
        None,
    )


def _limit(text: str, lang: str, bundle: Mapping[str, Any], hid: str) -> str:
    """A limit in words; a requirement kept as its fields reads as a sentence. The data stage
    words a zero read as missing as a row the main result still counts; when the plan leaves
    those rows out (a fork reads them back in), the sentence says that instead."""
    fork = _data_fork(bundle, hid)
    if fork is not None:
        for pattern in (_ZERO_EN, _ZERO_VI):
            text = pattern.sub(
                lambda m: _t("f_zero_left_out", lang, outcome=m.group(1), added=fork["rows_added"]),
                text,
            )
    try:
        fields = ast.literal_eval(text) if text.startswith("{") else None
    except (ValueError, SyntaxError):
        fields = None
    if not isinstance(fields, dict) or "requirement" not in fields:
        return text
    why = str(fields.get("why") or "").replace("_", " ")
    return _t(
        "f_requirement",
        lang,
        requirement=fields["requirement"],
        column=fields.get("column"),
        why=why,
    )


def _coded(text: str) -> str:
    """``text`` with the step and requirement codes of the table in words."""
    return re.sub(r"\b[a-z]+(?:_[a-z]+)+\b", lambda m: m.group(0).replace("_", " "), text)


def _filled(text: str, facts: Mapping[str, Any], lang: str) -> str:
    """A model's text with each mark replaced by the computed fact it names."""
    return _TEMPLATE.sub(
        lambda m: _n(facts[m.group(1)], lang) if m.group(1) in facts else "?", text
    )


def _reading(finding: ResearchFinding, facts: Mapping[str, Any], lang: str) -> list[str]:
    reading = finding.reading or {}
    lines = []
    if size := (reading.get("size") or {}).get("text"):
        lines.append(f"- {_filled(size, facts, lang)}")
    for item in reading.get("explanations") or []:
        if item.get("statement"):
            lines.append(f"- {item['statement']}")
    if change := (reading.get("would_change") or {}).get("text"):
        lines.append(_t("f_would_change", lang, text=_filled(change, facts, lang)))
    return lines


def _ground(record: Decision, lang: str) -> str:
    """The ground of a record in one line, in the run language."""
    if lang != "vi":
        return ground_words(record)
    if record.by == "researcher":
        said = f': "{record.reason}"' if record.reason else ""
        return f"bạn đã nói vậy{said}"
    reading = record.time_reading
    if reading is not None and reading.sentence:
        return f'một tài liệu của lần chạy này nói "{reading.sentence}"; một lần đọc độc lập đồng ý'
    who = "trợ lý" if record.by == "agent" else "một kiểm tra tự động"
    said = f", dựa trên: {record.reason}" if record.reason else ""
    return f"{who} nói vậy{said}"


def _decided_words(line: str, lang: str) -> str:
    """One line of ``decided_by`` in plain words: the finding keeps the kinds as data, the report
    words them."""
    if line.startswith("question kind "):
        kind, _, ground = line.removeprefix("question kind ").partition(": ")
        words = _kind("f_claim_kind_", kind, lang, CLAIM_KIND_WORDS)
        return _t("f_decided_kind", lang, words=words, ground=ground).rstrip(": ")
    if line.startswith("assignment at random: "):
        return _t("f_decided_random", lang, ground=line.removeprefix("assignment at random: "))
    found = _DECIDED_RIVAL.match(line)
    if found is None:
        return line
    state, kind, columns, ground = found.groups()
    words = _kind("f_rival_", kind, lang, RIVAL_WORDS)
    named = f" ({columns})" if columns else ""
    return f"{_t(f'f_state_{state}', lang)}: {words}{named}" + (f": {ground}" if ground else "")


def _place(answer: Any, sesoi: float | None, lang: str) -> str:
    """Where the 95% interval lies against the margin; in English the analysis package's words,
    in Vietnamese the same reading in the page's own."""
    estimate = {"value": answer.estimate, "ci_low": answer.ci_low, "ci_high": answer.ci_high}
    if lang != "vi":
        return place_words(estimate, sesoi)
    if answer.ci_low is None or answer.ci_high is None:
        return ""
    reached = margin_place(estimate, sesoi)
    if not sesoi:
        if reached == {"below"} or reached == {"above"}:
            return _t(f"f_zero_{next(iter(reached))}", lang)
        return _t("f_zero_reaches", lang)
    parts = [_t(f"f_part_{p}", lang) for p in ("below", "inside", "above") if p in reached]
    if len(parts) == 1:
        return _t("f_wholly", lang, part=parts[0])
    return _t("f_reaches", lang, parts=_t("f_and", lang).join(parts))


def _section(
    bundle: Mapping[str, Any], records: Sequence[Decision], finding: ResearchFinding, lang: str
) -> list[str]:
    hid = finding.hypothesis_id
    exposure, outcome = _pair(records, finding)
    verdict = _verdict(bundle, hid)
    answer = next((a for a in finding.answers if a.selected), finding.answers[0])
    margin = in_force(records, MARGIN, hid)
    sesoi = margin.value if margin is not None and isinstance(margin.value, int | float) else None
    # the interval is placed against the margin on the scale of its own estimate: the locked
    # program's, which the design converted from the researcher's words (a share in points is
    # not a log odds ratio)
    scaled = _program_margin(bundle, verdict.get("experiment_id"))
    lines = [f"## {hid}: {finding.question}", ""]

    # the answer, with its number
    rows = _t("f_from_rows", lang, rows=answer.rows) if answer.rows else ""
    place = _place(answer, scaled if scaled is not None else sesoi, lang)
    margin_words = (
        _t(
            "f_margin",
            lang,
            sesoi=_n(sesoi, lang),
            who=_t(f"f_who_{margin.by}", lang) if f"f_who_{margin.by}" in TEMPLATES else "",
        )
        if margin is not None and sesoi is not None
        else ""
    )
    if margin_words and scaled is not None and scaled != sesoi:
        margin_words = margin_words.rstrip(".") + _t(
            "f_margin_scaled", lang, scaled=_n(scaled, lang)
        )
    verdict_key = f"f_verdict_{answer.verdict}"
    claim_key = f"f_claim_{finding.claim}"
    said = (
        _t(verdict_key, lang)
        if verdict_key in TEMPLATES
        else _t(claim_key, lang)
        if claim_key in TEMPLATES
        else finding.claim
    )
    lines += [
        _t(
            "f_answer",
            lang,
            said=said,
            estimate=_n(answer.estimate, lang),
            unit=answer.unit,
            low=_n(answer.ci_low, lang),
            high=_n(answer.ci_high, lang),
            rows=rows,
            place=place or _t("f_no_interval", lang),
            margin=margin_words,
        ),
        "",
    ]

    # what it shows and does not show
    association = (finding.claim_kind or verdict.get("claim_ceiling")) in (
        "associates",
        "association",
        "compares",
    )
    named = list(dict.fromkeys(str(c.value) for c in unmeasured_causes(records, exposure, outcome)))
    settled = settled_order(records, exposure, outcome) if exposure and outcome else None
    shown_open = []
    for rival in _open_rivals(verdict):
        if settled is not None and "reverse order" in rival:
            continue
        if "no column of the table measures" in rival and named:
            rival = _t("f_cause_unmeasured", lang, named=", ".join(named))
        shown_open.append(rival.split(": to explain", 1)[0])
    lines.append(_t("f_shows_head", lang))
    if association and exposure:
        lines.append(
            _t(
                "f_shows_association",
                lang,
                outcome=outcome or _t("f_the_outcome", lang),
                exposure=exposure,
            )
        )
    if finding.claim_kind and finding.decided_by:
        lines.append(
            _t(
                "f_claim_is",
                lang,
                kind=_kind("f_claim_kind_", finding.claim_kind, lang, CLAIM_KIND_WORDS),
                decided="; ".join(_decided_words(d, lang) for d in finding.decided_by),
            )
        )
    for rival in shown_open:
        lines.append(_t("f_left_open", lang, rival=rival))
    if settled is not None:
        lines.append(
            _t(
                "f_not_open_order",
                lang,
                subject=settled.subject,
                exposure=exposure,
                ground=_ground(settled, lang),
            )
        )
    if bias := _bias_line(answer, lang):
        lines.append(f"- {bias}")
    for limit in finding.limits:
        if limit.changes_claim:
            continue
        lines.append(_t("f_limit", lang, text=_limit(limit.text, lang, bundle, hid)))
    lines.append("")

    # what was assumed and who decided it
    lines.append(_t("f_rests_head", lang))
    for premise in finding.premises:
        key = f"f_premise_{premise.kind}"
        if key in TEMPLATES:
            label = _t(key, lang)
        else:
            label = _t(
                "f_premise_other",
                lang,
                kind=premise.kind.replace("_", " "),
                subject=premise.subject.replace("->", " đến " if lang == "vi" else " to "),
            )
        lines.append(
            f"- {label}: {_value(premise.value, lang)} ({_credit(records, premise, lang)})."
        )
    lines.append("")

    # what the researcher said after the results
    taught = [
        c.get("teach_back")
        for c in bundle.get("claim_acceptances") or []
        if c.get("hypothesis_id") == hid and c.get("teach_back")
    ]
    if taught:
        lines.append(_t("f_said_head", lang))
        for words in taught:
            lines.append(_t("f_said_line", lang, words=words))
        lines.append("")

    # what would change the conclusion, and what to do next
    lines.append(_t("f_next_head", lang))
    if finding.settles is not None:
        lines.append(f"- {_coded(finding.settles.why or finding.settles.kind)}")
    if named and exposure:
        lines.append(_t("f_credit_named", lang, exposure=exposure, named=", ".join(named)))
    elif shown_open and exposure:
        lines.append(_t("f_credit_open", lang, exposure=exposure))
    if finding.claim == "unsupported":
        lines.append(_t("f_unsupported_next", lang))
    if not finding.settles and not shown_open and finding.claim == "supported":
        lines.append(_t("f_replicate", lang))
    lines.append("")

    facts = {f["key"]: f["value"] for f in (bundle.get("interpretation") or {}).get("facts") or []}
    if said := _reading(finding, facts, lang):
        lines.append(_t("f_model_reading", lang))
        lines += said
        lines.append("")
    return lines


def _node_entry(node: Mapping[str, Any], lang: str, reason: bool = False) -> str:
    line = str(node.get("line") or node.get("node_id"))
    if reason and node.get("reason_code"):
        line += f" ({str(node['reason_code']).replace('_', ' ')})"
    return f"- {line}"


def _tree_section(tree: Mapping[str, Any], lang: str) -> list[str]:
    """The research tree in words: how many tries, on which rows, the correction across them, and
    what was kept and what was dropped or failed, each as the node's own line."""
    nodes = list(tree.get("nodes") or [])
    counts = tree.get("counts") or {}
    rows = tree.get("rows") or {}
    part = _t("f_tree_rows_all" if rows.get("part") == "all" else "f_tree_rows_exploration", lang)
    lines = [
        _t("f_tree_head", lang),
        "",
        _t(
            "f_tree_counts",
            lang,
            tried=counts.get("tried", len(nodes)),
            part=part,
            n=rows.get("n", "?"),
            good=counts.get("good", 0),
            buggy=counts.get("buggy", 0),
            dropped=counts.get("dropped", 0),
            open=counts.get("open", 0),
            chosen=counts.get("chosen", 0),
        ),
    ]
    multiplicity = tree.get("multiplicity") or {}
    if multiplicity.get("tests") is not None:
        lines += ["", _t("f_tree_multiplicity", lang, tests=multiplicity["tests"])]
    kept = [n for n in nodes if n.get("status") in ("good", "open", "chosen")]
    lost = [n for n in nodes if n.get("status") in ("buggy", "dropped")]
    for key, group, reason in (("f_tree_kept", kept, False), ("f_tree_lost", lost, True)):
        if not group:
            continue
        lines += ["", _t(key, lang)]
        lines += [_node_entry(n, lang, reason) for n in group[:_LISTED]]
        if len(group) > _LISTED:
            lines.append(_t("f_tree_more", lang, more=len(group) - _LISTED))
    lines.append("")
    return lines


def finding_markdown(bundle: Mapping[str, Any], language: str = "en") -> str | None:
    """The page of every finding of ``bundle`` (an ``EvidenceBundle`` as JSON) in ``language``,
    then the research tree when the bundle carries one; None when the bundle holds neither."""
    findings = [ResearchFinding.model_validate(f) for f in bundle.get("findings") or []]
    tree = bundle.get("research_tree")
    if not findings and not tree:
        return None
    records = _records(bundle)
    lines = [_t("f_title", language), ""]
    for finding in findings:
        lines += _section(bundle, records, finding, language)
    if tree:
        lines += _tree_section(tree, language)
    return "\n".join(lines).rstrip() + "\n"

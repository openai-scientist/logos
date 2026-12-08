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
    if isinstance(value, str):
        try:
            float(value)
        except ValueError:  # a fact code states in words (a precision sentence) stays as written
            return value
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


def _limit(text: str, lang: str) -> str:
    """A limit in words; a requirement kept as its fields reads as a sentence."""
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
    if answer := (reading.get("answer") or {}).get("text"):
        lines.append(f"- {_filled(answer, facts, lang)}")
    for item in reading.get("explanations") or []:
        if item.get("statement"):
            lines.append(f"- {item['statement']}")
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


def _first_sentence(text: str) -> str:
    """The claim of a hypothesis statement: its first sentence, the rest being its commentary."""
    text = " ".join(str(text or "").split())
    found = re.match(r"^(.+?[.?!])(\s|$)", text)
    return (found.group(1) if found else text).rstrip(".")


def _result(bundle: Mapping[str, Any], experiment_id: Any) -> Mapping[str, Any]:
    return next(
        (
            r
            for r in bundle.get("confirmatory_results") or []
            if r.get("experiment_id") == experiment_id
        ),
        {},
    )


def _odds(contrast: Mapping[str, Any]) -> Mapping[str, Any] | None:
    found = contrast.get("odds_ratio")
    return found if isinstance(found, Mapping) and found.get("value") is not None else None


def _size_lines(result: Mapping[str, Any], lang: str) -> list[str]:
    """The answer on scales easier to read than one unit, as the bundle computed them: the
    estimate across the interquartile range (an odds ratio for a log odds ratio) and the average
    change in probability. Nothing is computed here."""
    lines = []
    scale = result.get("practical_scale") or {}
    for contrast in (scale.get("contrasts") or [])[:1]:
        odds = _odds(contrast)
        shown = odds or contrast
        lines.append(
            _t(
                "f_size_odds" if odds else "f_size_line",
                lang,
                label=contrast.get("label"),
                value=_n(shown.get("value"), lang),
                low=_n(shown.get("ci_low"), lang),
                high=_n(shown.get("ci_high"), lang),
            )
        )
    effect = result.get("marginal_effect") or {}
    if effect.get("value") is not None:
        lines.append(
            _t(
                "f_size_probability",
                lang,
                value=_n(effect.get("value"), lang),
                low=_n(effect.get("ci_low"), lang),
                high=_n(effect.get("ci_high"), lang),
            )
        )
    return lines


def _claim_ground(line: str) -> str:
    """The ground of a "question kind" line of ``decided_by``, without its kind and its who."""
    ground = line.partition(": ")[2]
    ground = ground.split("based on: ", 1)[-1]
    return ground.strip().rstrip(".")


def _limit_texts(finding: ResearchFinding, lang: str) -> list[str]:
    texts = [
        _limit(limit.text, lang).strip().rstrip(".")
        for limit in finding.limits
        if not limit.changes_claim
    ]
    return [t[:1].upper() + t[1:] for t in texts if t]


def _role(item: Mapping[str, Any], lang: str) -> str:
    return _t("f_role_primary", lang) if item.get("role") == "primary" else ""


def _key_line(
    bundle: Mapping[str, Any], finding: ResearchFinding, item: Mapping[str, Any], lang: str
) -> str:
    verdict = _verdict(bundle, finding.hypothesis_id)
    answer = next((a for a in finding.answers if a.selected), finding.answers[0])
    scaled = _program_margin(bundle, verdict.get("experiment_id"))
    claim_key = f"assess_{finding.claim}"
    size = ""
    result = _result(bundle, answer.experiment_id)
    for contrast in ((result.get("practical_scale") or {}).get("contrasts") or [])[:1]:
        if odds := _odds(contrast):
            size = _t(
                "f_key_size",
                lang,
                value=_n(odds.get("value"), lang),
                label=contrast.get("label"),
                low=_n(odds.get("ci_low"), lang),
                high=_n(odds.get("ci_high"), lang),
            )
    return _t(
        "f_key_line",
        lang,
        hid=finding.hypothesis_id,
        role=_role(item, lang),
        assessment=_t(claim_key, lang) if claim_key in TEMPLATES else finding.claim,
        place=_place(answer, scaled, lang) or _t("f_no_interval", lang),
        size=size,
    )


def _section(
    bundle: Mapping[str, Any],
    records: Sequence[Decision],
    finding: ResearchFinding,
    lang: str,
    item: Mapping[str, Any] | None = None,
    shared: frozenset[str] = frozenset(),
) -> list[str]:
    hid = finding.hypothesis_id
    item = item or {}
    exposure, outcome = _pair(records, finding)
    verdict = _verdict(bundle, hid)
    answer = next((a for a in finding.answers if a.selected), finding.answers[0])
    margin = in_force(records, MARGIN, hid)
    sesoi = margin.value if margin is not None and isinstance(margin.value, int | float) else None
    # the interval is placed against the margin on the scale of its own estimate: the locked
    # program's, which the design converted from the researcher's words (a share in points is
    # not a log odds ratio)
    scaled = _program_margin(bundle, verdict.get("experiment_id"))
    statement = _first_sentence(item.get("statement") or "") or finding.question
    lines = [
        _t("f_section_head", lang, hid=hid, role=_role(item, lang), statement=statement),
        "",
    ]

    # the answer, with its number, on the scale of the estimate and on easier ones
    rows = _t("f_from_rows", lang, rows=answer.rows) if answer.rows else ""
    claim_key = f"assess_{finding.claim}"
    lines += [
        _t("f_answer_head", lang),
        _t(
            "f_answer_line",
            lang,
            assessment=_t(claim_key, lang) if claim_key in TEMPLATES else finding.claim,
            place=_place(answer, scaled if scaled is not None else sesoi, lang)
            or _t("f_no_interval", lang),
            estimate=_n(answer.estimate, lang),
            unit=answer.unit,
            low=_n(answer.ci_low, lang),
            high=_n(answer.ci_high, lang),
            rows=rows,
        ),
        *_size_lines(_result(bundle, answer.experiment_id), lang),
    ]
    if margin is not None and (scaled is not None or sesoi is not None):
        who = f"f_who_{margin.by}"
        lines.append(
            _t(
                "f_margin_line",
                lang,
                scaled=_n(scaled if scaled is not None else sesoi, lang),
                who=_t(who, lang) if who in TEMPLATES else _t("f_who_none", lang),
            )
        )
    lines.append("")

    # how sure: the grade and the second computation
    grade = (bundle.get("grade") or {}).get(hid) or {}
    sure = []
    if f"f_grade_{grade.get('grade')}" in TEMPLATES:
        sure.append(_t(f"f_grade_{grade['grade']}", lang))
    provenance = finding.provenance
    compared = getattr(provenance, "fields_compared", None)
    matched = getattr(provenance, "fields_matched", None)
    if compared:
        sure.append(_t("f_fields_matched", lang, matched=matched, compared=compared))
    if sure:
        lines += [_t("f_sure_head", lang), *sure, ""]

    # what it shows and does not show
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
    if finding.claim_kind:
        kinds = [d for d in finding.decided_by if d.startswith("question kind ")]
        ground = _claim_ground(kinds[0]) if kinds else ""
        lines.append(
            _t(
                "f_claim_line",
                lang,
                kind=_kind("f_claim_kind_", finding.claim_kind, lang, CLAIM_KIND_WORDS),
                ground=_t("f_claim_ground", lang, ground=ground) if ground else "",
            ).rstrip()
        )
        for line in finding.decided_by:
            if not line.startswith("question kind "):
                lines.append(f"- {_decided_words(line, lang)}.")
    for rival in shown_open:
        lines.append(_t("f_left_open", lang, rival=rival.rstrip(".")))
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
    lines.append("")

    own = [t for t in dict.fromkeys(_limit_texts(finding, lang)) if t not in shared]
    if own:
        lines += [_t("f_own_limits_head", lang), *(_t("f_limit", lang, text=t) for t in own), ""]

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
        value = _value(premise.value, lang)
        if premise.kind == "margin" and scaled is not None:
            value = _n(scaled, lang)
        lines.append(f"- {label}: {value} ({_credit(records, premise, lang)}).")
    lines.append("")

    # what the researcher said after the results
    taught = [
        c
        for c in [
            *(bundle.get("claim_rejections") or []),
            *(bundle.get("claim_acceptances") or []),
        ]
        if c.get("hypothesis_id") == hid and c.get("teach_back")
    ]
    if taught:
        lines.append(_t("f_said_head", lang))
        for act in taught:
            key = "f_said_line" if act.get("accepted") else "f_rejected_line"
            lines.append(_t(key, lang, words=" ".join(act["teach_back"].split())))
        lines.append("")

    # what would change the conclusion, and what to do next: code's ground first, then the
    # model's reading, named as such
    facts = {f["key"]: f["value"] for f in (bundle.get("interpretation") or {}).get("facts") or []}
    reading = finding.reading or {}
    nexts = []
    if finding.settles is not None:
        nexts.append(f"- {_coded(finding.settles.why or finding.settles.kind)}")
    change = reading.get("would_change") or {}
    if change.get("text"):
        nexts.append(_t("f_next_change", lang, text=_filled(change["text"], facts, lang)))
    if change.get("next_study"):
        nexts.append(_t("f_next_study", lang, text=change["next_study"]))
    if nexts:
        lines += [_t("f_next_head", lang), *nexts, ""]

    if said := _reading(finding, facts, lang):
        lines.append(_t("f_model_reading", lang))
        lines += said
        lines.append("")
    return lines


def _node_entry(node: Mapping[str, Any], lang: str, reason: bool = False) -> str:
    line = str(node.get("line") or node.get("node_id"))
    code = str(node.get("reason_code") or "")
    if reason and code.startswith("fixed_by:"):
        line += _t("f_tree_fixed", lang, node=code.split(":", 1)[1])
    elif reason and code == "not_fixed":
        line += _t("f_tree_not_fixed", lang)
    elif reason and code:
        line += f" ({code.replace('_', ' ')})"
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
            not_computed=counts.get("not_computed", 0),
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


def finding_markdown(
    bundle: Mapping[str, Any], language: str = "en", plan: Any = None
) -> str | None:
    """The page of every finding of ``bundle`` (an ``EvidenceBundle`` as JSON) in ``language``,
    then the research tree when the bundle carries one; None when the bundle holds neither.

    The page follows a plain-language summary: key messages first, then one section per
    hypothesis in the order of the plan's family (the primary first), each with the answer and
    its interval on the estimate's scale and on easier ones, how sure it is, what it does not
    show, the limits that bear on it alone and what it rests on. A limit every finding shares is
    said once, at the end. ``plan`` (an ``AnalysisPlan`` or its JSON), when given, names each
    hypothesis by its statement and orders the sections."""
    findings = [ResearchFinding.model_validate(f) for f in bundle.get("findings") or []]
    tree = bundle.get("research_tree")
    if not findings and not tree:
        return None
    hypotheses = list(getattr(plan, "hypotheses", None) or (plan or {}).get("hypotheses") or [])
    family = getattr(plan, "family_structure", None) or (plan or {}).get("family_structure") or {}
    items = {str(h.get("id")): h for h in hypotheses if isinstance(h, Mapping)}
    order = [*(family.get("order") or []), *items]
    rank = {hid: i for i, hid in reversed(list(enumerate(order)))}
    findings.sort(key=lambda f: rank.get(f.hypothesis_id, len(rank)))
    records = _records(bundle)
    texts = [set(_limit_texts(f, language)) for f in findings]
    shared = frozenset(set.intersection(*texts)) if len(texts) > 1 else frozenset()
    lines = [_t("f_title", language), ""]
    if findings:
        # the confirmation rows "set aside before any result was seen" hold only for a finding
        # that is not exploratory: rows an earlier run opened, or every row, are not fresh
        fresh = not any(f.claim == "exploratory" for f in findings)
        intro = "f_intro" if fresh else "f_intro_exploratory"
        lines += [_t(intro, language), "", _t("f_key_head", language), ""]
        lines += [
            _key_line(bundle, f, items.get(f.hypothesis_id) or {}, language) for f in findings
        ]
        lines.append("")
    for finding in findings:
        lines += _section(
            bundle, records, finding, language, items.get(finding.hypothesis_id), shared
        )
    if shared:
        lines += [_t("f_shared_head", language), "", _t("f_shared_intro", language), ""]
        ordered = [t for t in _limit_texts(findings[0], language) if t in shared]
        lines += [_t("f_shared_line", language, text=t) for t in dict.fromkeys(ordered)]
        lines.append("")
    if tree:
        lines += _tree_section(tree, language)
    return "\n".join(lines).rstrip() + "\n"

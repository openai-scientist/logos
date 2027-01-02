"""The plan on one page, for the person who approves it: what it does, how its result will be read,
and its weak points; then, folded, what the assistant chose for them.

Written by code from the Protocol, in the blocks of ``export.document``, which stays the full plan.
The page holds at most ``WEAK_POINTS`` of them, those that change the question first. Nothing is
left out: the rest follow in their own sections, marked ``folded``."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from logos_design import own
from logos_design.critique import SHOWN
from logos_design.export import MOST_UNLIKE, _grid, _pairs, _plain, _section, balance_grid
from logos_design.model import PriorEffect, Protocol, RivalCheck
from logos_design.parts import drawn, not_in_main, same_unit
from logos_design.phases import PLAN
from logos_design.standard import standard_of

_LABELS = {
    "level": "How sure the answer can be",
    "primary_metric": "What is measured",
    "sesoi": "Smallest difference that matters",
    "sesoi_basis": "Where that size comes from",
    "groups": "The groups compared",
    "exposure": "The amount asked about",
    "variables": "What is known about the other columns",
    "features": "Columns the models read",
    "arms": "Methods compared",
    "forks_off": "Extra checks left out",
    "own_methods": "Method written for this study",
    "assignment": "How rows came to be in their group",
    "drawn_share": "The share the draw was to put in the first group",
    "intercurrent": "Events that change the outcome's meaning",
    "diagram": "What causes what",
    "prior_evidence": "Published sizes the result is read beside",
    "rival_checks": "How other explanations are checked",
    "population": "Who the result speaks for",
    "outcome": "What is looked at",
    "known_before": "What was known before this plan",
    "horizon": "How far ahead it looks",
    "target": "How precise the answer must be",
    "forecast": "How likely you think it is",
    "feature_sets": "Sets of columns compared",
    "full_against_baseline": "The largest set against a guess that uses no column",
    "missing_mechanism": "Why values are missing",
    "missing_reason": "The reason given for the missing values",
    "subgroups": "Parts of the rows read on their own",
    "analysis.test": "How the difference is tested",
    "analysis.multiplicity": "How several questions are allowed for",
    "matrix.baseline": "The simple method the others must beat",
    "validation.scheme": "How the methods are tried on rows they did not learn from",
}
WEAK_POINTS = 3
#: said with the size they belong to
_WITH_SIZE = ("sesoi_basis", "sesoi_source")
_PART = {
    "sealed_part": "{used} of {total} rows, kept unseen until the plan is locked and read once",
    "blind_all_rows": "all {total} rows, read once after the plan is locked",
    "exploration_rows": "{used} of {total} rows, already open to look at",
    "all_rows": "all {total} rows, already open to look at",
}
_LEVEL = {
    "confirmation": "Read on rows whose answer nobody has seen, by a plan fixed before",
    "exploration": "The best answer this file can give, not checked on data it has not seen",
}


#: the fields whose value is a code of the plan; any other is a column or a sentence, as written
_CODED = ("primary_metric", "matrix.baseline", "validation.scheme", "analysis.test",
          "analysis.multiplicity")  # fmt: skip
_WHY_MISSING = {
    "mcar": "by chance alone",
    "mar": "for a reason the other columns show",
    "mnar": "for a reason tied to the missing value itself",
}
_BASIS = {
    "literature": "earlier studies",
    "practical": "what would change a decision",
    "resource": "what these rows can show",
    "convention": "a common rule of thumb",
}
_SAID = {"level": _LEVEL, "missing_mechanism": _WHY_MISSING, "sesoi_basis": _BASIS,
         "full_against_baseline": {True: "yes", False: "no"}}  # fmt: skip


def label(field: str) -> str:
    """A field of the plan as a person reads it."""
    return _LABELS.get(field, _plain(field).capitalize())


def _rival(p: Protocol, c: RivalCheck) -> str:
    """How one other explanation is checked, in a sentence."""
    said = next((r.statement for r in p.rivals if r.id == c.rival), c.rival).rstrip(".")
    rows = c.filter and c.filter.said()
    does = {
        "adjust_for": f"compare again with {c.column} held equal",
        "restrict": f"compare again on the rows where {rows}",
        "negative_control_outcome": f"look at {c.column}, which should not differ",
        "model": f"compare with {c.arm and _arm(p, c.arm)}",
        "none": f"not tried: {(c.why_not or 'no reason given').rstrip('.')}",
    }
    return f"“{said}”: {does[c.kind]}"


def _arm(p: Protocol, name: str) -> str:
    found = own.arm(p.decisions, standard_of(p), name)
    return _plain(name) if found is None else found.label


def _published(e: PriorEffect) -> str:
    size = f"{e.low:g}" if e.low == e.high else f"{e.low:g} to {e.high:g}"
    return f"{size} ({e.source}){': ' + e.note if e.note else ''}"


def shown(p: Protocol, field: str, value: Any) -> str:
    """A decision in a few words; a column of the table and the researcher's words as written."""
    if value in (None, [], "", {}):
        return "none"
    if field == "groups":
        return f"{value.a_label} against {value.b_label}"
    if field == "prior_evidence":
        return "; ".join(_published(e) for e in value)
    if field == "exposure":
        return f"the change with {value.more()}"
    if field == "variables":
        return "; ".join(
            f"{v.column}: set before the groups {v.before}, changed by them {v.changed_by_exposure}"
            for v in value
        )
    if field == "rival_checks":
        return "; ".join(_rival(p, c) for c in value)
    if field == "forks_off":
        names = {f.id: f.name for f in p.forks}
        return "; ".join(f"{names.get(x.id, _plain(x.id))}: {x.reason}" for x in value)
    if field == "arms":
        return ", ".join(_arm(p, a) for a in value)
    if field in _SAID and value in _SAID[field]:
        return _SAID[field][value]
    if isinstance(value, float):
        return f"{value:g}"
    if isinstance(value, list):
        return ", ".join(
            str(getattr(v, "label", None) or getattr(v, "event", None)
                or getattr(v, "column", None) or v)
            for v in value
        )  # fmt: skip
    return _plain(value) if field in _CODED else str(value)


def _chosen(
    p: Protocol, alone: Sequence[str], accepted: Sequence[str], whys: Mapping[str, str]
) -> list[list[str]]:
    """What the researcher did not choose themselves: those nobody was asked about come first."""
    by_field = {c.field: c for c in p.choices}
    asked = {f: "no" for f in alone}
    asked |= {f: "yes, you agreed" for f in accepted if f not in asked}
    for c in p.choices:
        if c.set_by in ("agent", "platform"):
            asked[c.field] = "no"
        elif c.set_by == "agent_accepted":
            asked.setdefault(c.field, "yes, you agreed")
    rows = []
    for field, answer in sorted(asked.items(), key=lambda item: item[1] != "no"):
        if field in _WITH_SIZE and "sesoi" in asked:
            continue
        choice = by_field.get(field)
        value = getattr(p.decisions, field, choice.value if choice else None)
        why = whys.get(field) or (choice.why if choice else "")
        if field == "level" and value != p.level:  # what the plan does, as said above
            value, why = p.level, choice.why if choice else ""
        rows.append([label(field), shown(p, field, value), answer, why or "no reason recorded"])
    return rows


def _details(p: Protocol) -> list[tuple[str, str, str, list[str]]]:
    """The long lists: the id and title of each, the line that counts it, and its items."""
    items = p.critique.items if p.critique is not None else []
    rivals = [r.statement for r in p.rivals if not r.testable]
    limits = [f"{r.asked}: {r.plan}" if r.kind == "confounder" else r.asked
              for r in p.received if r.state == "limit" and r.kind != "rival"]  # fmt: skip
    told = {r.statement for r in p.rivals}  # a doubt about the data is among the explanations
    limits += [x for x in p.ceiling.conditions if x not in told]
    remarks = [
        i.text
        for i in items
        if i.verdict == "fix" and i.resolution is None and not i.closed
    ]
    limits += [
        x
        for x in p.limits
        if x.startswith(SHOWN)
        and not any(r in x for r in remarks)
    ]
    return [
        ("rivals", "Other explanations the result cannot rule out",
         "Other explanations this plan cannot rule out: {n}. The report names them.", rivals),
        ("limits", "Limits that go with the result",
         "Limits of the data or the plan that go with the result: {n}.", limits),
        ("remarks", "Remarks of the review with no answer",
         "Remarks of the independent review with no answer yet: {n}. Ask the assistant which could "
         "change the result.", remarks),
    ]  # fmt: skip


#: what the question asked for, by its kind (``parts.received``), as the start of a sentence
_ASKED_OF = {
    "size": "On the smallest difference that matters",
    "rows": "On which rows answer it",
    "outcome": "On what is looked at",
    "population": "On who it speaks for",
    "confounder": "On what to hold equal",
    "answered_when": "On when it is answered",
    "direction": "On the side it predicts",
}
_PLAIN = {
    "unseen rows": "rows nobody has looked at",
    "an exploration on the development rows": "a first look at the rows already open",
}


def _asked_of(kind: str) -> str:
    return _ASKED_OF.get(kind, f"On the {_plain(kind)}")


def _unsure(p: Protocol, alone: Sequence[str]) -> list[str]:
    """What the person should know before they approve, what changes the question first."""
    d = p.decisions
    found = [x for x in p.limits if x.startswith(own.MIXED_UP)]
    found += [
        f"{_asked_of(r.kind)}, the question asked for “{_PLAIN.get(r.asked, r.asked)}”; the plan "
        f"has “{_PLAIN.get(r.plan or '', r.plan) or 'nothing'}” instead."
        for r in p.received
        if r.state == "changed"
    ]
    open_ = [r for r in p.received if r.state == "undecided"]
    found += [
        f"{_asked_of(r.kind)}, the question asked for “{r.asked}”; the plan does not say yet."
        for r in open_
    ]
    for e in d.prior_evidence:
        below = d.sesoi is not None and max(abs(e.low), abs(e.high)) < d.sesoi
        found.append(
            f"A published study puts the size at about {_published(e).rstrip('.')}."
            + (f" That is less than the smallest difference that matters, {d.sesoi:g}."
               if below else "")
        )  # fmt: skip
    sized = any(r.kind == "size" for r in open_)
    if p.question_type in ("compare_groups", "compare_methods") and d.sesoi is None and not sized:
        found.append(
            "No smallest difference that matters is set: the result can say how large the "
            "difference is, not whether it is worth acting on."
        )
    if unknown := [c for c, role in p.roles.items() if role == "unclear"]:
        found.append(
            "Nobody could say whether the groups could have changed these columns, which are held "
            f"equal: {', '.join(unknown)}. If you know, say so before you lock."
        )
    power = p.diagnosis
    if power is not None and power.power_at_sesoi is not None:
        low = power.power_at_sesoi_low
        found.append(
            f"If the smallest difference that matters is there, the rows that answer it have "
            f"a chance of about {power.power_at_sesoi:.0%} of showing it"
            + (f" ({low:.0%} if their values vary more than expected)." if low is not None else ".")
        )
    if p.precision is not None and p.precision.half_width is not None:
        size = f"; the smallest difference that matters is {d.sesoi:g}" if d.sesoi else ""
        size = f"; the plan aims at {d.target:g}" if d.target else size
        found.append(
            f"The range around the answer is expected to reach about {p.precision.half_width:.2g} "
            f"to each side{size}."
        )
    found += [line.format(n=len(items)) for _, _, line, items in _details(p) if items]
    if power is not None and power.method == "pending":
        found.append("How likely these rows are to show a real difference is not worked out yet.")
    if d.known_before:
        by = "The assistant recorded" if "known_before" in alone else "Recorded"
        found.append(
            f"{by} as what you knew before this plan: “{d.known_before}” Correct it if it is "
            "not so."
        )
    return found


def final_check(p: Protocol) -> str | None:
    """What approving the plan also approves, in the words the lock keeps: the one check on rows
    kept unread until then. None when the plan has none."""
    s = p.strategy
    if s is None or s.part != "sealed_part":
        return None
    rows = "rows" if s.rows_used is None else f"{s.rows_used:,} rows"
    return (
        f"Approving it runs the plan, then checks the answer once more on {rows} it has not used. "
        "To stop at the first answer instead, tell the assistant in the chat of the Execution "
        "step: you can until that check starts, and those rows then stay unread."
    )


def brief(
    protocol: Protocol,
    *,
    alone: Sequence[str] = (),
    accepted: Sequence[str] = (),
    whys: Mapping[str, str] | None = None,
    size_from: str | None = None,
    locked: bool = False,
) -> dict[str, Any]:
    """The page. ``alone`` and ``accepted``: the fields the assistant set with nobody asked, and
    those it proposed and the researcher approved; ``whys``: its reason for each; ``size_from``:
    where the size that matters came from, when it is the question's own; ``locked``: nothing
    is left to try before a lock."""
    p, d = protocol, protocol.decisions
    asked = (p.question.hypothesis or {}).get("asked") or {}
    held, more = ", ".join(p.adjust_for[:6]), len(p.adjust_for) - 6
    held += f" and {more} more (named in the full plan)" if more > 0 else ""
    does = [("Question", p.question.text)]
    if d.groups is not None:
        does.append(("Compares", shown(p, "groups", d.groups)))
    elif d.exposure is not None:
        does.append(("Reads", shown(p, "exposure", d.exposure)))
    if d.outcome or p.data.outcome:
        does.append(("Looks at", str(d.outcome or p.data.outcome)))
    if d.sesoi is not None:
        source = "; ".join(x for x in (size_from, d.sesoi_source) if x)
        same = asked.get("sesoi") == d.sesoi and (
            same_unit(asked.get("sesoi_unit"), d.primary_metric) is not False
        )
        unit = asked.get("sesoi_unit") if same else None
        size = f"{d.sesoi:g}" + (f" {unit}" if unit else "") + (f" ({source})" if source else "")
        does.append(("Smallest difference that matters", size))
    if p.estimand is not None:
        # the full list is in the plan: a page that names forty columns is not read
        summary = p.estimand.summary
        if held:
            summary = summary.replace(", ".join(p.adjust_for), held)
        does += [("Works out", summary), ("Speaks for", p.estimand.population)]
    for r in p.received:  # both texts, for the person to compare
        if r.kind in ("population", "answered_when", "size") and r.state == "stated" and r.plan:
            what = _asked_of(r.kind)
            does += [(f"{what}: the question", r.asked), (f"{what}: the plan", r.plan)]
    rows = [(_LABELS["level"], _LEVEL[p.level])]
    if p.strategy is not None:
        s = p.strategy
        used = "some" if s.rows_used is None else f"{s.rows_used:,}"
        rows.append(("Reads", _PART[s.part].format(used=used, total=f"{s.rows_total:,}")))
    if p.question_type == "compare_groups":
        does.append(
            ("Other columns", f"held equal{' between the groups' if d.groups else ''}: {held}"
             if held else "none is held equal: other differences between the "
             f"{'groups' if d.groups else 'rows'} stay in the result")
        )  # fmt: skip
        if late := [c for c, role in p.roles.items() if role == "late"]:
            does.append(("Left out", f"{', '.join(late)}: set after the groups were formed, so not "
                         "a reason why a row is in its group"))  # fmt: skip
    if p.only_beside:
        does.append(("Not in the main number", str(not_in_main(d, p.only_beside))))
    if p.no_effect:
        does.append(("Chosen, but not used", f"{'; '.join(p.no_effect)}. The plan is the "
                     "same without it."))  # fmt: skip

    reads = [f"**{r.conclusion}**: {r.say}" for r in p.readings if r.hypothesis != "qualifies"]
    if p.question_type == "compare_groups" and p.estimand:
        reads.append(
            drawn(next((r.asked for r in p.received if r.kind == "claim"), ""))
            if p.estimand.claim == "causal"
            else "Whatever the result, it shows a difference, not what caused it."
        )
    lock = final_check(p) or (
        "Approving it runs the plan: the answer is read once, on all the rows."
        if p.level == "confirmation"
        else "Approving it runs the plan. It gives the best answer this file can give; that "
        "answer is not checked on data it has not seen."
    )
    chosen, unsure = _chosen(p, alone, accepted, whys or {}), _unsure(p, alone)
    unasked = sum(row[2] == "no" for row in chosen)
    told = (
        f"The assistant chose {unasked} thing{'s' if unasked > 1 else ''} without asking you: "
        "they are listed below with the reason. "
        if unasked
        else ""
    )
    unlike = p.balance.rows if p.balance is not None else []
    first, others = balance_grid(unlike[:MOST_UNLIKE]), balance_grid(unlike[MOST_UNLIKE:])
    sections = [
        _section("does", "What this plan does", _pairs(does)),
        _section("balance", "How unlike the two groups are",
                 *([{"type": "text", "text": p.balance.text}, *first] if first else [])),
        _section("earlier", "What earlier studies found",
                 {"type": "list", "items": asked.get("earlier_studies") or []}),
        _section("reads", "What would change the answer", {"type": "list", "items": reads}),
        _section("try", "Before you lock it",
                 *([] if locked else [{"type": "text", "text": PLAN.to_try("robustness")}])),
        _section("unsure", "Weak points", {"type": "list", "items": unsure[:WEAK_POINTS]}),
        _section(
            "lock",
            "If you lock it",
            {
                "type": "text",
                "text": f"{lock} {told}The result is read by this plan, and a later change is "
                "recorded as made after the lock. Until then you can change any line, or ask "
                "the assistant why.",
            },
        ),
        {
            **_section(
                "chosen",
                "What the assistant chose for you",
                _grid(["What", "Choice", "Were you asked?", "Why"], chosen, "lLlL"),
            ),
            "folded": True,
        },
        {**_section("balance_more", "How unlike they are on the other columns", *others),
         "folded": True},
        {**_section("rows", "Which rows it reads, and how sure that makes it", _pairs(rows)),
         "folded": True},
        {
            **_section(
                "unsure_more",
                "Other weak points",
                {"type": "list", "items": unsure[WEAK_POINTS:]},
            ),
            "folded": True,
        },
        *(
            {**_section(key, title, {"type": "list", "items": items}), "folded": True}
            for key, title, _, items in _details(p)
        ),
    ]
    kept = [s for s in sections if any(b.get("rows") or b.get("items") or b.get("text")
                                       for b in s["blocks"])]  # fmt: skip
    return {"title": "Your plan on one page", "sections": kept}

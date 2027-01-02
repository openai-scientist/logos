"""What a design hands on: the analysis plan as LaTeX (compiled to PDF by
tectonic, the engine the Writing stage uses), a notebook a learner runs again without the
platform, and the machine-readable Protocol with its hash and the manifest of runs for Execution.

Every value printed comes from the Protocol, its dry run and its critique: nothing here computes
a number of its own beyond counting the runs."""

from __future__ import annotations

import json
import re
from inspect import getsource
from typing import Any

from logos_data.cells import is_class

from logos_design.check import sandbox_files, splits_total
from logos_design.critique import points
from logos_design.model import BalanceRow, Protocol
from logos_design.runfn import tuned
from logos_design.standard import exact, standard_of

_TEX = {
    "\\": r"\textbackslash{}",
    "&": r"\&",
    "%": r"\%",
    "$": r"\$",
    "#": r"\#",
    "_": r"\_",
    "{": r"\{",
    "}": r"\}",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
}


def tex(text: Any) -> str:
    return "".join(_TEX.get(ch, ch) for ch in str(text if text is not None else ""))


def words(value: Any) -> str:
    return tex(str(value).replace("_", " ")) if value is not None else "--"


def manifest(protocol: Protocol) -> list[dict[str, Any]]:
    """Every run Execution makes for the main analysis: configuration, repeat, fold and seed.
    At confirmation the re-check with unseen seeds draws its seeds after the lock."""
    s = standard_of(protocol)
    base = int(s.execution["seed_base"])
    v = protocol.validation
    runs = []
    configs = [c for c in protocol.matrix if c.role != "estimate"] or protocol.matrix
    repeats = (v.repeats or 1) if v.scheme == "repeated_kfold" else 1
    per = splits_total(protocol) // repeats if repeats else 1
    for c in configs:
        for r in range(repeats):
            for f in range(per):
                runs.append({"config": c.id, "repeat": r, "fold": f, "seed": base + r})
    return runs


def machine(
    protocol: Protocol, *, lock_hash: str | None, run_source: str | None, admin: dict[str, Any]
) -> dict[str, Any]:
    return {
        "format": "logos-design-protocol",
        "format_version": "1.0",
        "lock_hash": lock_hash,
        "admin": admin,
        "protocol": protocol.model_dump(mode="json"),
        "run_function": run_source,
        "manifest": manifest(protocol),
        "unseen_seeds_recheck": bool(
            protocol.execution and protocol.execution.unseen_seeds_recheck
        ),
        "sealed_rows_open_when": "after the lock, once, by Execution, for this design only"
        if protocol.validation.sealed
        else None,
    }


def _step_sections(p: Protocol) -> list[dict[str, Any]]:
    """The outputs of the variables to robustness steps."""
    if p.estimand is None:
        return []
    out: list[dict[str, Any]] = []
    shown = [r for r in p.variables if r.use != "unused"]
    out.append(
        _section(
            "columns",
            "Columns: use, timing and reason",
            _grid(
                ["Column", "Use", "Timing", "Reason"],
                [
                    [
                        r.column,
                        _plain(r.use) + (f" ({r.role})" if r.role else ""),
                        r.timing or _DASH,
                        r.ground,
                    ]
                    for r in shown
                ],
                "lllL",
            ),
        )
    )
    st = p.strategy
    if st is not None:
        out.append(
            _section(
                "strategy",
                "Rows, split and what was known before",
                _pairs(
                    [
                        (
                            "Rows",
                            f"{st.rows_total} in the clean version; answered on: {_plain(st.part)}",
                        ),
                        ("Split", st.split),
                        (
                            "Looks at the outcome recorded",
                            "; ".join(dict.fromkeys(st.looks)) or "none",
                        ),
                        ("Known from elsewhere", st.known_before or "**not declared**"),
                        ("Limits of the data", "; ".join(x.text for x in st.limitations) or "none"),
                    ]
                ),
            )
        )
    if p.if_then:
        out.append(
            _section(
                "if_then",
                "When an analysis cannot run as planned",
                _grid(["If", "Then"], [[x.signal, x.action] for x in p.if_then], "LL"),
            )
        )
    d = p.decisions
    out.append(
        _section(
            "margin",
            "Smallest difference and forecast",
            _pairs(
                [
                    ("Smallest difference", f"{d.sesoi:g}" if d.sesoi is not None else "not known"),
                    (
                        "Where it comes from",
                        (_plain(d.sesoi_basis) + (f": {d.sesoi_source}" if d.sesoi_source else ""))
                        if d.sesoi_basis
                        else "not stated",
                    ),
                    (
                        "Researcher's forecast",
                        f"{d.forecast:.0%} that the rule says supported"
                        if d.forecast is not None
                        else "not given",
                    ),
                ]
            ),
        )
    )
    g = p.diagnosis
    if g is not None:
        blocks: list[Block] = [{"type": "text", "text": g.note}]
        if g.method not in ("pending", "not_applicable"):
            blocks.insert(
                0,
                _pairs(
                    [
                        ("Method", _plain(g.method)),
                        ("Standard error", exact(g.se) if g.se is not None else _DASH),
                        (
                            f"Smallest effect found {standard_of(p).power_target:.0%} of the time",
                            exact(g.detectable) if g.detectable is not None else _DASH,
                        ),
                        (
                            "Power at the smallest difference",
                            g.power_words or _DASH,
                        ),
                        ("Alpha per comparison", f"{g.alpha:g}"),
                        *_counts_of(g.inputs),
                    ]
                ),
            )
            if g.curve:
                blocks.append(
                    _grid(
                        ["True difference", "Excludes zero", "Meaningful", "Equivalent"],
                        [
                            [
                                exact(c.margin),
                                f"{c.power:.0%}",
                                f"{c.meaningful:.0%}" if c.meaningful is not None else _DASH,
                                f"{c.equivalent:.0%}" if c.equivalent is not None else _DASH,
                            ]
                            for c in g.curve
                        ],
                        "llll",
                    )
                )
        out.append(_section("diagnosis", "Design diagnosis", *blocks))
    secondary = [f for f in p.forks if f.source == "researcher" and f.kept]
    if secondary:
        out.append(
            _section(
                "secondary",
                "Secondary analyses locked with the plan",
                {
                    "type": "text",
                    "text": "Each is reported whatever it shows, and none decides the hypothesis.",
                },
                _grid(
                    ["Analysis", "What it computes", "Why"],
                    [[f.name, f.change, f.why] for f in secondary],
                    "lLL",
                ),
            )
        )
    checks = [f for f in p.forks if f.source != "researcher"]
    if checks or p.rivals:
        blocks = []
        if checks:
            blocks.append(
                _grid(
                    ["Check", "What changes", "Kept"],
                    [
                        [f.name, f.change, "yes" if f.kept else f"no: {f.reason_off}"]
                        for f in checks
                    ],
                    "lLl",
                )
            )
        if p.rivals:
            blocks.append({"type": "list", "items": [f"{r.statement} ({r.how})" for r in p.rivals]})
        out.append(_section("robustness", "Robustness and rival explanations", *blocks))
    out += _reading_sections(p)
    return out


_FIT_WORDS = {
    "fits": "fits the prediction",
    "fits_side": "is on the predicted side; the size that matters is not settled",
    "against": "against the prediction",
    "not_settled": "not settled",
    "no_test": "no test of a hypothesis",
    "qualifies": "qualifies the reading",
}


#: how many of the columns the groups are most unlike on are shown first
MOST_UNLIKE = 5
_TIMING = {"before": "before the groups", "after": "after the groups", "open": "not settled"}
_HELD = {
    "main": "yes",
    "beside": "only beside the main comparison",
    "none": "no",
    "out": "no: it came later, or the groups or the outcome change it",
}


def balance_grid(rows: list[BalanceRow]) -> list[Block]:
    """How unlike the two groups are, a row for each column; no table with no row."""
    if not rows:
        return []
    head = ["Column", "First group", "Second group", "Standardized difference", "Set",
            "Held equal"]  # fmt: skip
    said = [[r.column, r.a or _DASH, r.b or _DASH, f"{r.smd:+.2f}",
             _TIMING.get(r.timing or "", _DASH), _HELD[r.held or "main"]]
            for r in rows]  # fmt: skip
    return [_grid(head, said, "llllll")]


def _science_sections(p: Protocol) -> list[dict[str, Any]]:
    """Missing data, balance, unmeasured confounding, the rows a model needs, subgroups and the
    tables of the report."""
    out: list[dict[str, Any]] = []
    m = p.missing
    if m is not None:
        blocks: list[Block] = [{"type": "text", "text": m.primary_text}]
        if m.rows:
            blocks.append(
                _grid(
                    ["Column", "Use", "Missing"],
                    [[r.column, _plain(r.use), f"{r.share:.1%}"] for r in m.rows],
                    "lll",
                )
            )
        blocks.append(
            _pairs(
                [
                    (
                        "Why values are missing",
                        _plain(m.mechanism) if m.mechanism else "not stated",
                    ),
                    ("Reason", m.reason or _DASH),
                    ("Other ways run", "; ".join(m.sensitivity) or "none"),
                    ("Limit", m.limit or "none"),
                ]
            )
        )
        out.append(_section("missing", "Missing data", *blocks))
    b = p.balance
    if b is not None:
        blocks = [{"type": "text", "text": b.text}, *balance_grid(b.rows)]
        out.append(_section("balance", "Balance of the two groups", *blocks))
    e = p.e_value
    if e is not None:
        blocks = [{"type": "text", "text": e.text}, {"type": "text", "text": e.report}]
        if e.curve:
            blocks.append(
                _grid(
                    ["Difference", "Risk ratio", "E-value"],
                    [
                        [exact(c.effect), exact(c.risk_ratio), exact(c.e_value)]
                        for c in e.curve
                    ],
                    "lll",
                )
            )
        out.append(_section("e_value", "Unmeasured confounding", *blocks))
    z = p.sample_size
    if z is not None:
        out.append(
            _section(
                "sample_size",
                "Rows the models need",
                {"type": "text", "text": z.text},
                _grid(
                    ["Criterion", "Rows needed", "Source"],
                    [[c.name, str(c.required), c.source] for c in z.criteria],
                    "llL",
                ),
                {"type": "text", "text": z.r2_basis},
            )
        )
    g = p.subgroups
    if g is not None:
        blocks = [{"type": "text", "text": g.text}]
        if g.subgroups:
            blocks.append(
                _grid(
                    ["Subgroup", "Why", "Direction", "Test"],
                    [[x.column, x.reason, x.direction or _DASH, x.test] for x in g.subgroups],
                    "lLLL",
                )
            )
        out.append(_section("subgroups", "Subgroups", *blocks))
    est = p.estimator
    if est is not None:
        out.append(
            _section(
                "estimator",
                "How the estimate is computed",
                _pairs(
                    [
                        ("Method", est.name),
                        ("Model", est.model),
                        ("Estimate", est.contrast),
                        ("Interval", est.interval),
                        ("Executed as", est.executed_as or _DASH),
                        ("Source", est.source),
                    ]
                ),
            )
        )
    if p.tables:
        out.append(
            _section(
                "tables",
                "Tables the report will show",
                _grid(
                    ["Table", "Rows", "Columns", "Note"],
                    [
                        [
                            f"{t.id}. {t.title}",
                            ", ".join(t.rows) or _DASH,
                            ", ".join(t.columns),
                            t.note,
                        ]
                        for t in p.tables
                    ],
                    "lLlL",
                ),
            )
        )
    return out


def _reading_sections(p: Protocol) -> list[dict[str, Any]]:
    """How each result will be read, the figures the report will show, and the family of
    hypotheses: fixed before any result."""
    out: list[dict[str, Any]] = []
    if p.readings:
        out.append(
            _section(
                "readings",
                "How each result will be read",
                _grid(
                    ["If", "Conclusion", "Hypothesis", "The report says"],
                    [
                        [r.when, r.conclusion, _FIT_WORDS.get(r.hypothesis, r.hypothesis), r.say]
                        for r in p.readings
                    ],
                    "LllL",
                ),
            )
        )
    if p.figures:
        out.append(
            _section(
                "figures",
                "Figures the report will show",
                _grid(
                    ["Figure", "Shows", "From", "Lets a reader check"],
                    [[f"{f.id}. {f.title}", f.shows, f.data, f.answers] for f in p.figures],
                    "lLlL",
                ),
            )
        )
    out += _science_sections(p)
    fam = p.family
    if fam is not None:
        out.append(
            _section(
                "family",
                "The hypotheses read together",
                _grid(
                    ["Hypothesis", "Statement", "Primary"],
                    [
                        [
                            m.id + (" (this plan)" if m.id == fam.this else ""),
                            m.statement,
                            "yes" if m.primary else "no",
                        ]
                        for m in fam.members
                    ],
                    "lLl",
                ),
                _pairs(
                    [
                        ("How they combine", fam.text),
                        (
                            "Set by",
                            "the researcher"
                            if fam.combine_set_by == "researcher"
                            else "the platform's default",
                        ),
                        ("Reason", fam.reason or _DASH),
                        ("Level of this test", f"{fam.alpha:g}"),
                    ]
                ),
            )
        )
    return out


# --- the analysis plan as one document ------------------------------------------------------------
# ``document`` is the plan itself: sections of plain-text blocks. The LaTeX (and so the PDF) and the
# page the platform shows are both printed from it, so the two never say different things. Inline
# marks: **bold** and `code`; everything else is plain text.

Block = dict[str, Any]

_DASH = "–"


def _plain(value: Any) -> str:
    return str(value).replace("_", " ") if value is not None else _DASH


def _set_by(who: str) -> str:
    """Who set a value: the platform's own defaults are no published standard."""
    return "platform default" if who == "standard" else _plain(who)


def _value(value: Any) -> str:
    if isinstance(value, list):
        return ", ".join(_value(v) for v in value) or _DASH
    if isinstance(value, dict):
        return json.dumps(value, ensure_ascii=False)
    return _plain(value)


def _pairs(rows: list[tuple[str, str]]) -> Block:
    return {"type": "pairs", "rows": [[k, v] for k, v in rows]}


def _grid(head: list[str], rows: list[list[str]], spec: str) -> Block:
    return {"type": "table", "head": head, "rows": rows, "spec": spec}


def _section(key: str, title: str, *blocks: Block) -> dict[str, Any]:
    return {"id": key, "title": title, "blocks": [b for b in blocks if b]}


def document(protocol: Protocol, admin: dict[str, Any]) -> dict[str, Any]:
    """The analysis plan: SAP items adapted to tabular data with REFORMS modules 5 to 7, in the
    order of the specification."""
    p = protocol
    d = p.decisions
    title = str(admin.get("title", "Design"))
    version = admin.get("version", 1)
    status = str(admin.get("status", "draft"))
    lock = admin.get("lock_hash")
    sections: list[dict[str, Any]] = []

    history = "; ".join(
        f"v{h['version']} {h['status']}" + (f" (“{h['reason']}”)" if h.get("reason") else "")
        for h in admin.get("history", [])
    )
    env = (p.dry_run.environment if p.dry_run else {}) or {}
    libs = ", ".join(f"{k} {v}" for k, v in (env.get("libraries") or {}).items() if v)
    sections.append(
        _section(
            "admin",
            "Administrative information",
            _pairs(
                [
                    ("Designer", str(admin.get("designer") or _DASH)),
                    (
                        "Approved and locked by",
                        str(admin.get("approver") or "not yet")
                        + (
                            " (who also did the work: not an independent check)"
                            if admin.get("self_approved")
                            else ""
                        ),
                    ),
                    (
                        "Inputs",
                        (
                            "The hypothesis from a design input, not yet checked by the question "
                            "stage"
                            if p.question.hypothesis is not None
                            else "The question typed in by hand, not yet checked"
                            if p.question.external
                            else f"The {p.question.status} question, version {p.question.version}"
                        )
                        + f"; the clean data the Data stage published ({p.data.rows} rows"
                        + (f", {p.data.sealed.rows} sealed" if p.data.sealed else "")
                        + "). The exact versions are in the machine-readable plan.",
                    ),
                    ("Level", f"**{p.level.capitalize()}**: " + " ".join(p.ceiling.reasons)),
                    (
                        "Platform defaults",
                        f"{p.standard} (ours, not a published standard) • changed: "
                        + (f"**{len(p.deviations)}**" if p.deviations else "**none**"),
                    ),
                    ("Revision history", history or _DASH),
                    (
                        "Software",
                        f"Python {env.get('python', _DASH)}; {libs}"
                        if env
                        else "fixed by the dry run",
                    ),
                ]
            ),
        )
    )

    outcome = d.outcome or p.data.outcome
    estimand = [
        ("Question type", _plain(p.question_type)),
        (
            "Outcome",
            (outcome or _DASH)
            + (f" (positive class: {p.data.positive_class})" if p.data.positive_class else ""),
        ),
        ("Primary metric", _plain(p.analysis.primary_metric)),
        (
            "Smallest difference that matters",
            f"{d.sesoi:g}" if d.sesoi is not None else "not known: intervals only",
        ),
        ("Rows without the outcome", "left out of the analysis"),
        (
            "Kind of claim",
            _plain((p.estimand and p.estimand.claim) or p.question.max_claim or "not stated"),
        ),
    ]
    if d.groups is not None:
        estimand.insert(1, ("Compared", f"{d.groups.a_label} vs {d.groups.b_label}"))
    elif d.exposure is not None:
        estimand.insert(1, ("Exposure", d.exposure.more()))
    if p.adjust_for:
        estimand.append(("Adjusted for", ", ".join(p.adjust_for)))
    e = p.estimand
    if e is not None:  # the estimand of the estimand step (ICH E9 Revision 1)
        estimand[:0] = [
            ("Population", e.population),
            ("Unit", e.unit),
            ("What is compared", e.exposure),
            ("Contrast", e.contrast),
            ("Population-level summary", e.summary),
            ("Claim", f"**{e.claim}**"),
        ]
        estimand.append(
            (
                "Intercurrent events",
                "; ".join(f"{x.event}: {_plain(x.strategy)}" for x in e.intercurrent) or _DASH,
            )
        )
    sections.append(_section("question", "Question and estimand", _pairs(estimand)))

    rules = [
        f"{_plain(c.kind)}, on the column{'s' if len(c.columns) > 1 else ''} {', '.join(c.columns)}"
        for c in p.data.constraints
        if c.columns
    ]
    data_blocks: list[Block] = [
        {
            "type": "text",
            "text": f"{p.data.rows} rows; readiness **{p.data.readiness}**"
            + (
                f"; {p.data.sealed.rows} rows sealed ({_plain(p.data.sealed.method)})"
                if p.data.sealed
                else "; no sealed part"
            )
            + ".",
        },
        {"type": "list", "items": rules or ["no constraint handed on"]},
    ]
    if p.features:
        data_blocks.append(
            {
                "type": "text",
                "text": f"Variables the models read ({len(p.features)}): {', '.join(p.features)}.",
            }
        )
    sections.append(
        _section("data", "Data and constraints carried from the Data stage", *data_blocks)
    )

    matrix_rows = [
        [
            c.id,
            _plain(c.model),
            _plain(c.role),
            _plain(c.arm.split(":", 1)[-1]) if c.arm else _DASH,
            ", ".join(s.replace("_", " ") for s in c.steps) or _DASH,
            "yes" if tuned(p, c) else "no",
        ]
        for c in p.matrix
    ]
    sections.append(
        _section(
            "matrix",
            "Experiment matrix",
            _grid(
                ["ID", "Model", "Role", "Arm", "Steps (inside folds)", "Tuned"],
                matrix_rows,
                "llllLl",
            ),
            {
                "type": "text",
                "text": f"{len(manifest(p))} runs in the main analysis "
                f"({len(p.matrix)} configurations × {splits_total(p)} splits).",
            },
        )
    )

    v = p.validation
    locked = "; ".join(f"{a.value}: {a.why_not}" for a in v.locked_out)
    sections.append(
        _section(
            "validation",
            "Validation",
            _pairs(
                [
                    ("Scheme", _plain(v.scheme)),
                    (
                        "Folds / repeats / origins",
                        f"{v.folds or _DASH} / {v.repeats or _DASH} / {v.origins or _DASH}",
                    ),
                    ("Split by time", ", ".join(v.time_by) or _DASH),
                    ("Units kept whole", ", ".join(v.group_by) or _DASH),
                    (
                        "Sealed part",
                        "used once, after the lock"
                        if v.sealed
                        else ("blind analysis of all rows" if v.blind else "not used"),
                    ),
                    ("Tuning", _tuning_said(p)),
                    (
                        "Learned inside the folds",
                        ", ".join(x.replace("_", " ") for x in v.learned_in_fold) or _DASH,
                    ),
                    ("Not allowed", locked or _DASH),
                ]
            ),
        )
    )

    a = p.analysis
    sections += [
        _section(
            "metrics",
            "Metrics and comparison",
            {
                "type": "text",
                "text": f"Primary: **{_plain(a.primary_metric)}**. "
                "Secondary (reported, never deciding): "
                f"{', '.join(m.replace('_', ' ') for m in a.secondary_metrics) or 'none'}. "
                f"Test: {_plain(a.test)}. Comparisons: {a.comparisons}; "
                f"correction: {_plain(a.multiplicity)}.",
            },
        ),
        _section(
            "rule",
            "Decision rule (fixed before any result)",
            {"type": "text", "text": a.rule.said()},
        ),
        _section(
            "sensitivity",
            "Sensitivity analyses",
            {"type": "list", "items": [_plain(x) for x in a.sensitivity] or ["none"]},
        ),
        _section(
            "precision",
            "Sample size and precision",
            {
                "type": "text",
                "text": p.precision.justification + ". " + p.precision.note
                if p.precision
                else "The data are fixed; precision is read from the reported intervals.",
            },
        ),
    ]

    dry = p.dry_run
    sections.append(
        _section(
            "leakage",
            "Leakage checks on the fitted pipelines",
            _grid(
                ["Item", "Check", "Result"],
                [[i.code, f"{i.text} {i.detail}".strip(), _plain(i.status)] for i in dry.leakage],
                "lLl",
            )
            if dry and dry.leakage
            else {"type": "text", "text": "Not run yet."},
        )
    )
    sections.append(
        _section(
            "dry_run",
            "Dry run and budget",
            {
                "type": "text",
                "text": f"Status: **{_plain(dry.status)}**, attempt {dry.attempt}. {dry.note} "
                f"Estimated Execution time: {dry.estimate_seconds / 60:.1f} minutes "
                f"(budget {dry.budget_seconds / 60:.0f} minutes"
                + (", over budget" if dry.over_budget else "")
                + "). Scored by the platform's read-only scorer"
                + (", its code checked" if dry.scorer_verified else "")
                + ".",
            }
            if dry
            else {"type": "text", "text": "Not run yet."},
        )
    )

    choice_blocks: list[Block] = [
        _grid(
            ["Field", "Value", "Set by", "Why"],
            [[_plain(c.field), _value(c.value), _set_by(c.set_by), c.why] for c in p.choices],
            ">{\\raggedright\\arraybackslash}p{3cm}>{\\raggedright\\arraybackslash}p{3.2cm}"
            ">{\\raggedright\\arraybackslash}p{1.9cm}L",
        )
    ]
    if p.deviations:
        choice_blocks += [
            {"type": "subhead", "text": "Changes from the platform's defaults"},
            {
                "type": "list",
                "items": [
                    f"{_plain(x.field)}: {x.standard_value} → {x.value}. {x.reason}"
                    for x in p.deviations
                ],
            },
        ]
    sections += _step_sections(p)
    sections.append(_section("choices", "Record of choices", *choice_blocks))

    critique = p.critique
    critique_blocks: list[Block] = []
    if critique:
        found = {x.id: x for x in points(critique)}
        critique_blocks += [
            {
                "type": "text",
                "text": (
                    "Reviewed by an independent model"
                    + (f" ({critique.model})" if critique.model else "")
                    + "."
                )
                if critique.independent
                else "Not reviewed by an independent model.",
            },
            _grid(
                ["Source", "Item", "Weight", "How it stands"],
                [
                    [
                        i.ref,
                        f"{i.text} {i.harm}".rstrip(),
                        found[i.id].level if i.id in found else "pass",
                        found[i.id].stands if i.id in found else _DASH,
                    ]
                    for i in critique.items
                ],
                "p{3cm}Lll",
            ),
        ]
    critique_blocks += [
        {"type": "subhead", "text": "Limitations"},
        {"type": "list", "items": p.limits or ["none stated"]},
    ]
    sections.append(_section("critique", "Critique and limitations", *critique_blocks))

    e = p.execution
    sections.append(
        _section(
            "contract",
            "Execution contract",
            {
                "type": "text",
                "text": f"The run function returns {_plain(e.run_returns)} only; "
                "the platform scores them with its own read-only code. "
                "The code is checked against this plan before it runs; "
                "every run records the fingerprint of its environment"
                + (
                    "; the conclusion is checked again with seeds never used in development"
                    if e.unseen_seeds_recheck
                    else ""
                )
                + ". Bounded refinement: "
                + ", ".join(f"{k.replace('_', ' ')} {n}" for k, n in e.budgets.items())
                + ".",
            }
            if e
            else {},
        )
    )
    sections.append(
        _section(
            "statement",
            "Researcher's statement",
            {"type": "quote", "text": p.statement or "Not written yet."},
        )
    )
    return {
        "title": "Statistical Analysis Plan",
        "question": p.question.text,
        "design": title,
        "version": version,
        "status": status,
        "lock_hash": lock,
        "project": admin.get("project") or "",
        "locked": status == "committed",
        "sections": sections,
    }


_INLINE = re.compile(r"(\*\*.+?\*\*|`[^`]+`)")
_SYMBOLS = {"→": r"$\to$", "×": r"$\times$", "…": r"\dots{}", "•": r"\textbullet{}"}


def _tex_inline(text: str) -> str:
    """Plain text with **bold** and `code` marks, escaped for LaTeX."""
    out = []
    for part in _INLINE.split(text):
        if part.startswith("**") and part.endswith("**") and len(part) > 4:
            out.append(f"\\textbf{{{_tex_plain(part[2:-2])}}}")
        elif part.startswith("`") and part.endswith("`") and len(part) > 2:
            out.append(f"\\texttt{{{_tex_plain(part[1:-1])}}}")
        else:
            out.append(_tex_plain(part))
    return "".join(out)


def _tex_plain(text: str) -> str:
    return "".join(_SYMBOLS.get(ch) or _TEX.get(ch, ch) for ch in text)


def _tex_block(block: Block) -> list[str]:
    kind = block["type"]
    if kind == "pairs":
        return [
            "\\begin{tabularx}{\\linewidth}{@{}p{4.2cm}L@{}}",
            "\\toprule",
            *[f"{_tex_inline(k)} & {_tex_inline(v)} \\\\" for k, v in block["rows"]],
            "\\bottomrule",
            "\\end{tabularx}",
        ]
    if kind == "table":
        out = [f"\\begin{{tabularx}}{{\\linewidth}}{{@{{}}{block['spec']}@{{}}}}", "\\toprule"]
        out.append(" & ".join(f"\\textbf{{{_tex_plain(h)}}}" for h in block["head"]) + " \\\\")
        out.append("\\midrule")
        out += [" & ".join(_tex_inline(c) for c in r) + " \\\\" for r in block["rows"]]
        return [*out, "\\bottomrule", "\\end{tabularx}", "\\par\\smallskip"]
    if kind == "list":
        return [
            "\\begin{itemize}",
            *[f"\\item {_tex_inline(x)}" for x in block["items"]],
            "\\end{itemize}",
        ]
    if kind == "quote":
        return [f"\\begin{{quote}}{_tex_inline(block['text'])}\\end{{quote}}"]
    if kind == "subhead":
        return [f"\\par\\smallskip\\textbf{{{_tex_plain(block['text'])}}}"]
    return [_tex_inline(block["text"]), ""]


def latex(protocol: Protocol, admin: dict[str, Any]) -> str:
    """The analysis plan as LaTeX, printed from ``document``; tectonic compiles it to the PDF."""
    doc = document(protocol, admin)
    title = tex(doc["design"])
    lock = doc["lock_hash"]
    lock_text = "locked" if lock else "not locked"
    out: list[str] = [
        "% The analysis plan of one Protocol, built by the platform from the design and compiled",
        "% by tectonic. Every value comes from the Protocol, its dry run and its critique.",
        "\\documentclass[10pt,a4paper]{article}",
        "\\usepackage{fontspec}",
        "\\usepackage[margin=2.2cm]{geometry}",
        "\\usepackage{booktabs,tabularx,array}",
        "\\usepackage[table]{xcolor}",
        "\\usepackage{enumitem}",
        "\\usepackage{titlesec}",
        "\\usepackage{fancyhdr}",
        "\\usepackage[hidelinks]{hyperref}",
        "\\definecolor{ink}{HTML}{1F2328}\\definecolor{muted}{HTML}{5B6470}",
        "\\definecolor{accent}{HTML}{2F5D8A}\\definecolor{soft}{HTML}{EEF3F8}",
        "\\color{ink}",
        "\\titleformat{\\section}{\\large\\bfseries\\color{accent}}{\\thesection}{0.6em}{}",
        "\\setlist{nosep,leftmargin=1.3em}",
        "\\renewcommand{\\arraystretch}{1.25}",
        "\\newcolumntype{L}{>{\\raggedright\\arraybackslash}X}",
        "\\pagestyle{fancy}\\fancyhf{}",
        f"\\lhead{{\\small\\color{{muted}} Analysis plan \\textbullet{{}} {title} "
        f"\\textbullet{{}} v{doc['version']} ({tex(doc['status'])})}}",
        f"\\rhead{{\\small\\color{{muted}} {tex(doc['project'])}}}",
        "\\cfoot{\\small\\color{muted}\\thepage}",
        "\\begin{document}",
        "\\begin{center}",
        f"{{\\LARGE\\bfseries {tex(doc['title'])}}}\\\\[4pt]",
        f"{{\\large {tex(doc['question'])}}}\\\\[6pt]",
        f"{{\\small\\color{{muted}} {title} \\textbullet{{}} version {doc['version']} "
        f"\\textbullet{{}} {tex(doc['status'])} \\textbullet{{}} {lock_text}}}",
        "\\end{center}",
    ]
    if not doc["locked"]:
        out.append(
            "\\noindent\\colorbox{soft}{\\parbox{\\dimexpr\\linewidth-2\\fboxsep}{\\small "
            "\\textbf{Not locked.} This plan may still change; Execution runs only a locked plan.}}"
        )
    for section in doc["sections"]:
        out.append(f"\\section{{{tex(section['title'])}}}")
        for block in section["blocks"]:
            out += _tex_block(block)
    out.append("\\end{document}")
    return "\n".join(out) + "\n"


def notebook(protocol: Protocol, run_source: str, plan: dict[str, Any]) -> dict[str, Any]:
    """A notebook (nbformat 4) a learner runs again without the platform: the plan, the run
    function, and one split fitted and scored the way the platform does it."""

    def markdown_cell(text: str) -> dict[str, Any]:
        return {"cell_type": "markdown", "metadata": {}, "source": text}

    def code(text: str) -> dict[str, Any]:
        return {
            "cell_type": "code",
            "metadata": {},
            "execution_count": None,
            "outputs": [],
            "source": text,
        }

    p = protocol
    outcome = plan.get("outcome")
    cells = [
        markdown_cell(
            f"# Analysis plan: {p.question.text}\n\n"
            f"Level **{p.level}**, primary metric **{p.analysis.primary_metric}**, "
            f"validation **{p.validation.scheme.replace('_', ' ')}**.\n\n"
            f"Decision rule: {p.analysis.rule.said()}\n\n"
            "This notebook runs one split the way the platform does: the run function builds an "
            "unfitted model, the model is fitted on the training rows only, and the predictions "
            "are scored by separate code. Put your table next to this notebook as `table.csv`."
        ),
        code("PLAN = " + json.dumps(plan, indent=2, ensure_ascii=False)),
        markdown_cell(
            "## The run function\nIt only builds; it never reads the data and never scores."
        ),
        code(run_source),
        markdown_cell("## One split, fitted on the training rows only"),
        code(
            "import numpy as np\nimport pandas as pd\n\n"
            "table = pd.read_csv('table.csv')\n"
            + (
                f"{getsource(is_class)}\n\n"
                f"table = table[table[{outcome!r}].notna()].reset_index(drop=True)\n"
                f"y = is_class(table[{outcome!r}], {str(p.data.positive_class)!r}).astype(int)\n"
                if plan.get("kind") == "binary"
                else (
                    f"y = pd.to_numeric(table[{outcome!r}], errors='coerce').to_numpy()\n"
                    if outcome
                    else "y = None\n"
                )
            )
            + "X = table[PLAN['features']]\n"
            "n = len(table)\n"
            "order = np.arange(n)\n"
            "cut = int(n * 0.8)\n"
            "train, test = order[:cut], order[cut:]\n"
            "config = PLAN['configs'][0]['id'] if PLAN['configs'] else None\n"
            "model = build(config, PLAN['seed_base'])\n"
            "model.fit(X.iloc[train], y[train])\n"
            "if PLAN['kind'] == 'binary':\n"
            "    pred = model.predict_proba(X.iloc[test])[:, 1]\n"
            "else:\n"
            "    pred = model.predict(X.iloc[test])"
        ),
        markdown_cell("## Scored by separate code"),
        code(
            "from sklearn import metrics\n\n"
            + _scorer_function("average_precision")
            + "\n\nif PLAN['kind'] == 'binary':\n"
            "    print('average precision', average_precision(y[test], pred))\n"
            "else:\n"
            "    print('MAE', metrics.mean_absolute_error(y[test], pred))"
        ),
        markdown_cell(
            "The platform runs every split of the plan, not one. Note: this notebook splits by "
            "row order for simplicity; the plan's own splits are made by the platform's harness."
        ),
    ]
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}
        },
        "cells": cells,
    }


def _counts_of(inputs: dict) -> list[tuple[str, str]]:
    """The counts an analytic diagnosis came from, so a reader can redo it."""
    found: list[tuple[str, str]] = []
    if "n_a" in inputs and "n_b" in inputs:
        found.append(("Rows in the two groups", f"{inputs['n_a']} and {inputs['n_b']}"))
    if "sd" in inputs:
        found.append(("Spread of the outcome (SD)", exact(inputs['sd'])))
    if "pooled_share" in inputs:
        share = inputs["pooled_share"]
        found.append(("Share with the outcome, both groups pooled", f"{share:.1%}"))
    if "design_effect" in inputs:
        found.append(("Design effect", exact(inputs['design_effect'])))
    return found


def _scorer_function(name: str) -> str:
    """The source of one function of the platform's scorer, so a notebook scores as it does
    (average precision reads tied scores in every order on average, unlike scikit-learn's)."""
    import ast

    text = sandbox_files()["score.py"].decode("utf-8")
    found = next(
        n for n in ast.parse(text).body if isinstance(n, ast.FunctionDef) and n.name == name
    )
    return ast.get_source_segment(text, found) or ""


def _tuning_said(p: Protocol) -> str:
    """The tuning as the run's code will do it: the plan's word, then the budget of settings, the
    inner folds and each tuned model's grid from the standard the run function is built from
    (``runfn``). A plan that said "small random search" only left the critic of C01 unable to
    reproduce the locked models, and its paper to call two tuned models "fixed"."""
    s = standard_of(p)
    grids = [
        (c.model, s.search_space(c.model))
        for c in p.matrix
        if tuned(p, c) and s.search_space(c.model)
    ]
    if not grids:
        return _plain(p.validation.tuning)
    spaces = "; ".join(
        f"{_plain(model)}: "
        + ", ".join(
            f"{k.replace('_', ' ')} in {{{', '.join(map(str, vs))}}}" for k, vs in g.items()
        )
        for model, g in dict(grids).items()
    )
    return (
        f"{_plain(p.validation.tuning)}: at most {s.defaults['tuning_budget']} settings of each "
        f"grid, each scored over {s.execution['inner_folds']} inner folds of the training rows "
        f"({spaces})"
    )

"""The report of the package, in the order of a Registered Report (Chambers & Tzavella 2022): the
question and the plan as they stood before any result, then the results read by the rules written
before them, then every deviation beside the plan it departs from, the limitations, the
researcher's own conclusions, and how to check each number.

It is written from what the Workspaces recorded; nothing in it is new: a sentence is either a
recorded product, a computed result, or the researcher's own words, marked as such."""

from __future__ import annotations

from collections.abc import Iterable

from logos_design.model import Protocol

from logos_execution_core.family import Reading
from logos_execution_core.label import Deviation
from logos_execution_core.package import Product

#: The reporting guideline a reader checks the report against, by kind of question.
GUIDELINES: dict[str, list[str]] = {
    "predict": [
        "TRIPOD+AI (Collins et al. 2024): a prediction model, developed and validated",
        "REFORMS (Kapoor et al. 2024): a study that uses machine learning",
    ],
    "forecast": ["REFORMS (Kapoor et al. 2024): a study that uses machine learning"],
    "compare_methods": ["REFORMS (Kapoor et al. 2024): a study that uses machine learning"],
    "ablation": ["REFORMS (Kapoor et al. 2024): a study that uses machine learning"],
    "cluster": ["REFORMS (Kapoor et al. 2024): a study that uses machine learning"],
    "compare_groups": ["STROBE (von Elm et al. 2007): an observational study"],
    "describe": ["STROBE (von Elm et al. 2007): an observational study"],
    "explore": ["STROBE (von Elm et al. 2007): an observational study, its analyses exploratory"],
}

LEVEL_TEXT = {
    "confirmation": "confirmation",
    "exploration": "exploration (a lead)",
    "not_usable": "not usable",
}


def _number(x: float) -> str:
    return f"{x:.4g}"


def _table(head: list[str], rows: Iterable[list[str]]) -> str:
    def cell(text: str) -> str:
        return text.replace("|", "\\|").replace("\n", " ")

    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    lines += ["| " + " | ".join(cell(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def render(
    *,
    title: str,
    products: list[Product],
    protocols: dict[str, Protocol],
    readings: list[Reading],
    deviations: list[Deviation],
    conclusions: dict[str, str],
    limitations: list[str],
    not_computed: list[str],
) -> str:
    """The report as Markdown. ``protocols``: each design's locked Protocol by design id;
    ``conclusions``: the researcher's own conclusion by hypothesis id."""
    out = [f"# {title}", ""]
    stale = [p for p in products if p.stale]
    if stale:
        out += [
            "> **Stale.** "
            + "; ".join(f"{p.title} ({p.stage}) changed since it was handed on" for p in stale)
            + ". The results below read the versions named by their hashes.",
            "",
        ]
    out += ["## 1. What each stage handed on", ""]
    out.append(
        _table(
            ["Stage", "Product", "Kind", "sha256"],
            ([p.stage, p.title, p.kind, f"`{p.sha256[:16]}…`"] for p in products),
        )
    )
    out += ["", "## 2. The plan, locked before any result", ""]
    for design, p in protocols.items():
        member = (p.question.hypothesis or {}).get("id") or p.question.object_id
        out += [f"### {member}: {p.question.text}", ""]
        if p.estimand is not None:
            e = p.estimand
            out += [
                f"- Population: {e.population}",
                f"- Compared: {e.contrast}",
                f"- Summary: {e.summary}",
            ]
            if e.prediction:
                out.append(f"- Prediction: {e.prediction}")
            if e.falsification:
                out.append(f"- Refuted if: {e.falsification}")
            if e.answered_when:
                out.append(f"- Answered when: {e.answered_when}")
        out += [
            f"- Level locked: {p.level}; rows of the confirmation: {p.ceiling.basis or 'none'}",
            f"- Validation: {p.validation.scheme}; test: {p.analysis.test}; "
            f"multiplicity: {p.analysis.multiplicity}",
            f"- Rule: {p.analysis.rule.said()}",
            f"- Design: `{design}`",
            "",
        ]
    out += ["## 3. Results, read by the rules", ""]
    out.append(
        _table(
            [
                "Hypothesis",
                "Result",
                "Rows",
                "Level",
                "Estimate",
                "95% interval",
                "Conclusion",
                "Adjusted",
            ],
            (
                [
                    r.member,
                    r.item,
                    r.part,
                    LEVEL_TEXT.get(r.level, r.level),
                    _number(r.decision.estimate) if r.decision else "—",
                    f"[{_number(r.decision.interval[0])}, {_number(r.decision.interval[1])}]"
                    if r.decision
                    else "—",
                    (r.decision.text if r.decision else (r.why_no_conclusion or "—")),
                    (
                        f"{r.decision.adjusted_by} with {len(r.decision.read_with)} other(s)"
                        if r.decision and r.decision.adjusted_by != "none"
                        else "none"
                    ),
                ]
                for r in readings
            ),
        )  # fmt: skip
    )
    out += [
        "",
        "A confirmation is a claim the plan allowed; an exploration is a lead for a later "
        "study. The interval is shown; the conclusion follows the adjusted tests.",
        "",
    ]
    sensed = [r for r in readings if r.sensitivity is not None]
    if sensed:
        out += [
            "What each design could have seen if the true difference were the smallest that "
            "matters (Gelman & Carlin 2014), before any adjustment: a low power and a large "
            "exaggeration say that a significant estimate of this design overstates the effect.",
            "",
            _table(
                ["Hypothesis", "Result", "Rows", "Margin", "Power", "Wrong sign", "Exaggeration"],
                (
                    [
                        r.member,
                        r.item,
                        r.part,
                        _number(r.sensitivity.true_difference),
                        f"{r.sensitivity.power:.0%}",
                        f"{r.sensitivity.type_s:.1%}",
                        "—"
                        if r.sensitivity.exaggeration is None
                        else f"×{r.sensitivity.exaggeration:.2f}",
                    ]
                    for r in sensed
                    if r.sensitivity is not None
                ),
            ),  # fmt: skip
            "",
        ]
    if not_computed:
        out += ["What could not be computed:", ""] + [f"- {m}" for m in not_computed] + [""]
    out += ["## 4. Deviations from the plan", ""]
    if deviations:
        out.append(
            _table(
                ["Design", "What changed", "Why", "After a result", "Changes a test", "By", "When"],
                (
                    [
                        d.design,
                        d.what,
                        d.why,
                        "yes" if d.after_results else "no",
                        "yes" if d.changes_test else "no",
                        d.by,
                        d.at,
                    ]
                    for d in deviations
                ),
            )  # fmt: skip
        )
    else:
        out.append("None: every design ran as it was locked.")
    out += ["", "## 5. Limitations", ""]
    out += [f"- {x}" for x in dict.fromkeys(limitations)] or ["- None recorded."]
    out += ["", "## 6. The researcher's conclusions", ""]
    if conclusions:
        for member, text in conclusions.items():
            out += [f"**{member}** (the researcher's own words): {text}", ""]
    else:
        out += ["Not written yet.", ""]
    kinds = sorted({p.question_type for p in protocols.values()})
    out += ["## 7. Reporting guidelines to check this report against", ""]
    out += [f"- {g}" for k in kinds for g in GUIDELINES.get(k, [])]
    out += [
        "",
        "## 8. How to check it",
        "",
        "Every file of this folder is listed with its sha256 in `SHA256SUMS` "
        "(`sha256sum -c SHA256SUMS`) and in `ro-crate-metadata.json`, with each run's inputs, "
        "code and outputs. The data are named by their hash, not included.",
        "",
        "`python verify.py` checks the package without LOGOS (Python with SciPy): the hashes, "
        "then each tested result's p-values from its frozen evidence under its locked rule, "
        "their adjustment within the set it was read with, and its conclusion.",
        "",
    ]
    return "\n".join(out)

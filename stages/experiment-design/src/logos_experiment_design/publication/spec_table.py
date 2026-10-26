"""The analysis specification that code writes into the plan before review.

The indexer types every analysis row; this module renders those rows as a Markdown table, so the
reviewers read exactly what will run and the plan's hash names the same bytes.
"""

import re

from logos_contract.artifacts import ExperimentIndex, IndexedExperiment, Transform

HEADING = "## Analysis specification"
VERDICT_RULE = (
    "Verdict rule: Holm-adjusted p over the primary analyses, with the direction of the "
    "estimate and the smallest effect of interest (SESOI). Supported: the adjusted test rejects "
    "in the predicted direction and the estimate reaches the SESOI. Trivial: the 95% interval "
    "lies within plus or minus the SESOI. An estimate in the hypothesis's falsification zone is "
    "not supported. Without a SESOI the rule uses p and direction only. A prediction of no "
    "effect is tested by two one-sided tests against its equivalence margin. Unadjusted 95% "
    "intervals are for display."
)
_COLUMNS = (
    "Analysis",
    "Hypothesis",
    "Role",
    "Family",
    "Outcome",
    "Exposure",
    "Reference level",
    "Event level",
    "Covariates",
    "Rows",
    "Alpha",
    "SESOI",
    "Missing data",
    "Transforms",
    "Fallbacks",
)
_ANY_SECTION = re.compile(r"^## ", re.M)


def _cell(value: object) -> str:
    text = " ".join(str(value).split()).replace("|", r"\|")
    return text or "-"


def _list(values: list[str]) -> str:
    return _cell(", ".join(values))


def _transform(t: Transform) -> str:
    text = f"{t.kind}({', '.join(t.variables)}"
    text += f"; levels {', '.join(t.levels)}" if t.levels else ""
    text += ")"
    return text + (f" as {t.into}" if t.into else "")


def _family(e: IndexedExperiment) -> str:
    if e.family:
        return e.family.value
    if e.method:
        return f"agent: {e.method} (metric: {e.metric or 'none'})"
    return "-"


def _row(e: IndexedExperiment) -> str:
    cells = (
        e.experiment_id,
        _list(e.hypothesis_ids),
        e.role or "-",
        _family(e),
        _list(e.outcome),
        _list(e.exposure),
        e.reference_level or "-",
        e.event_level or "-",
        _list(e.covariates),
        e.rows or "-",
        f"{e.alpha:g}",
        f"{e.sesoi:g} ({e.sesoi_source or 'no source'})" if e.sesoi is not None else "-",
        e.missing_data,
        _cell("; ".join(_transform(t) for t in e.transforms)),
        _cell("; ".join(f"{f.when} -> {f.use.value}" for f in e.fallbacks)),
    )
    return "| " + " | ".join(_cell(c) for c in cells) + " |"


def _section(index: ExperimentIndex) -> str:
    rows = [e for e in index.experiments if e.type == "analysis"]
    lines = [
        HEADING,
        "",
        "| " + " | ".join(_COLUMNS) + " |",
        "| " + " | ".join("---" for _ in _COLUMNS) + " |",
        *(_row(e) for e in rows),
        "",
        VERDICT_RULE,
    ]
    return "\n".join(lines) + "\n"


def with_spec_table(plan_md: str, index: ExperimentIndex) -> str:
    """The plan with exactly one analysis specification section.

    An existing section (its heading to the next ``## `` heading or the end) is replaced, so
    indexing a plan again never duplicates it. Without analysis rows the plan is unchanged.
    """
    if not any(e.type == "analysis" for e in index.experiments):
        return plan_md
    section = _section(index)
    lines = plan_md.splitlines(keepends=True)
    start = next((i for i, line in enumerate(lines) if line.rstrip() == HEADING), None)
    if start is None:
        return plan_md.rstrip("\n") + "\n\n" + section
    end = next(
        (i for i in range(start + 1, len(lines)) if _ANY_SECTION.match(lines[i])), len(lines)
    )
    before = "".join(lines[:start])
    after = "".join(lines[end:])
    return before + section + ("\n" + after if after else "")

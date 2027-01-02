"""The tables of a paper on several studies (``studies.several``): the studies side by side, the
comparisons that decide a hypothesis by shared hypothesis and study, and each model's scores on
the rows its study kept aside. The comparisons that decide nothing are in the supplement."""

from __future__ import annotations

from logos_writing import studies as st
from logos_writing.evidence import Evidence, fits_models, margins_of, shared_places, verdict_cell
from logos_writing.exhibits import (
    ROLE_ORDER,
    Table,
    _lowered,
    _num,
    abbreviations_note,
    beside_quantities,
    p_cell,
    p_scale,
    suffixed,
)
from logos_writing.verbalize import _day


def tables(evidence: Evidence) -> list[Table]:
    return [studies_table(evidence), deciding_table(evidence), scores_table(evidence)]


def studies_table(evidence: Evidence) -> Table:
    """What tells the studies apart: the size of each, how common its positive class is, how its
    rows were divided and when its plan was locked."""
    pkg = evidence.pkg
    rows, keys = [], set()
    shares = all(f"{s.data_id}.positive_rate" in evidence.ledger for s in pkg.studies)
    inputs = {g.group_id: g.columns for g in pkg.protocol.specification.inputs if g.used}
    for s in pkg.studies:
        data, split = st.data_of(pkg, s), st.split_of(pkg, s)
        keys |= {f"{s.data_id}.rows", f"{s.data_id}.positive_rate", f"{s.data_id}.positive_rows"}
        if split is not None:
            keys.add(f"{split.split_id}.n_test")
        folds = (
            f"{s.split.folds}" + (f" × {s.split.repeats}" if s.split.repeats > 1 else "")
            if s.split and s.split.folds
            else ""
        )
        rows.append(
            [
                s.name,
                f"{data.rows:,}" if data.rows else "",
                str(sum(inputs.get(g, 0) for g in s.input_ids)),
                *([f"{100 * data.facts['positive_rate']:.1f}%"] if shares else []),
                folds,
                f"{split.n_test:,}" if split is not None else "",
                _day(s.lock.frozen_at) if s.lock else "not locked",
                ", ".join(sorted(s.hypothesis_ids)),
            ]
        )
    repeated = any(s.split and s.split.repeats > 1 for s in pkg.studies)
    return Table(
        "tab:studies",
        "The studies of this paper, in the order their plans were locked. Each was planned, "
        "locked and run on its own data."
        + (" Folds are of the development rows" if any(r[-4] for r in rows) else "")
        + (", with the number of times they were repeated." if repeated else ".")
        + " Sealed rows were kept aside and scored once.",
        [
            "Study",
            "Rows",
            "Predictors",
            *(["Positive class"] if shares else []),
            "Folds",
            "Sealed rows",
            "Plan locked",
            "Hypotheses",
        ],
        rows,
        "lrr" + ("r" if shares else "") + "rrll",
        {k for k in keys if k in evidence.ledger},
    )


def deciding_table(evidence: Evidence) -> Table:
    """The comparisons that decide a hypothesis: the same hypothesis in each study, one row under
    the other, each with the margin and the verdict of its own plan."""
    pkg = evidence.pkg
    comparisons = st.deciding(pkg)
    judged = {c: j for j in evidence.judgements for c in j.comparison_ids}
    family = st.family_of(pkg)
    named = {m.metric_id: m for m in pkg.protocol.specification.metrics}
    metrics = [named[k] for k in dict.fromkeys(c.metric_id for c in comparisons) if k in named]
    held = {d.descriptive_id: d for d in pkg.results.descriptives}
    adjusted = {
        c.comparison_id: held[f"{c.comparison_id}-p"].value
        for c in comparisons
        if f"{c.comparison_id}-p" in held
    }
    places = shared_places(pkg.results.comparisons, margins_of(pkg))
    rows, parts, last = [], [], None
    for c in comparisons:
        j = judged[c.comparison_id]
        ends = places[c.comparison_id]
        margin = st.margin_of(pkg, c)
        shared = family[j.hypothesis_id].family_id
        if last is not None and shared != last:
            parts.append(len(rows))
        last = shared
        pair = f"{c.target_treatment_id} − {c.control_treatment_id}"
        rows.append(
            [
                j.hypothesis_id,
                st.name_of(pkg, st.study_of(c) or ""),
                pair + (f" ({named[c.metric_id].name})" if len(metrics) > 1 else ""),
                _num(c.estimate, ends, signed=True),
                f"[{_num(c.ci_low, ends)}, {_num(c.ci_high, ends)}]"
                if c.ci_low is not None
                else "",
                f"{margin:g}" if margin is not None else "",
                verdict_cell(j.verdict),
                *([p_cell(adjusted.get(c.comparison_id))] if adjusted else []),
            ]
        )
    better = (
        "; " + "; ".join(f"{m.direction} {_lowered(m.name)} is better" for m in metrics)
        if fits_models(pkg.protocol.specification)
        else ""
    )
    methods = {a.interval for a in pkg.analyses() if a.analysis_class == "confirmatory"}
    level = next(iter(methods)) if len(methods) == 1 and None not in methods else "interval"
    return Table(
        "tab:main",
        "The comparisons that decide each hypothesis, study by study, on the sealed rows of each "
        f"study. Estimates are the first minus the second{better}. The margin is the "
        "smallest difference that matters, as each plan locked it. Verdicts follow the decision "
        "rule each plan locked, and no row combines studies."
        + (
            " Adjusted p is the p-value of the test the verdict is read by, adjusted across the "
            f"confirmatory hypotheses of its study{p_scale(pkg, adjusted)}."
            if adjusted
            else ""
        )
        + " The other comparisons are in Supplementary Table S2."
        + abbreviations_note(rows, pkg),
        [
            "Hypothesis",
            "Study",
            "Comparison",
            "Estimate",
            level[:1].upper() + level[1:],
            "Margin",
            "Verdict",
            *(["Adjusted p"] if adjusted else []),
        ],
        rows,
        "lllrcrl" + ("r" if adjusted else ""),
        {
            *[k for c in comparisons for k in (c.comparison_id, *suffixed(c.comparison_id))],
            *[f"{c}-p" for c in adjusted],
            *[f"{j.hypothesis_id}.verdict" for j in judged.values()],
        },
        parts,
    )


def scores_table(evidence: Evidence) -> Table:
    """Each model's scores on the rows its study kept aside, beside the constant prediction's:
    the values a reader needs to see how far the models are from predicting nothing."""
    pkg = evidence.pkg
    spec = pkg.protocol.specification
    scores = st.sealed_scores(pkg)
    metrics = sorted(spec.metrics, key=lambda m: not m.primary)
    primary = metrics[0]
    skill = {(a, t): st.SKILL.format(t, a) for a, t, *_ in st.skills(pkg)}
    beside = {s.study_id: beside_quantities(pkg, True, s.study_id) for s in pkg.studies}
    quantities = list(dict.fromkeys((q, best) for held in beside.values() for q, best, _ in held))
    ordered = sorted(
        spec.treatments,
        key=lambda t: ROLE_ORDER.index(t.role) if t.role in ROLE_ORDER else len(ROLE_ORDER),
    )
    rows, parts, keys = [], [], set(skill.values())
    for s in pkg.studies:
        if rows:
            parts.append(len(rows))
        for t in ordered:
            held = scores.get((s.study_id, t.treatment_id, primary.metric_id))
            if held is None:
                continue
            cells = [s.name, t.treatment_id]
            for n, m in enumerate(metrics):
                o = scores.get((s.study_id, t.treatment_id, m.metric_id))
                keys |= {o.observation_id} if o is not None else set()
                cells.append(_num(o.value) if o is not None else "")
                if n == 0 and skill:
                    key = skill.get((s.study_id, t.treatment_id))
                    # the constant prediction is its own reference: its skill is 0
                    own = not t.inputs and any(a == s.study_id for a, _ in skill)
                    cells.append(_num(evidence.ledger[key].value) if key else "0" if own else "")
            for q in quantities:
                by = next((b for a, best, b in beside[s.study_id] if (a, best) == q), {})
                cells.append(_num(by[t.treatment_id]) if t.treatment_id in by else "")
                keys |= {by.keys_of[t.treatment_id]} if t.treatment_id in by else set()
            rows.append(cells)
    # the summaries of the record that hold the same scores
    for d in pkg.results.descriptives:
        if d.analysis_id is None and any(
            d.value == o.value and d.metric_id == o.metric_id and st.study_of(d) == st.study_of(o)
            for o in scores.values()
        ):
            keys.add(d.descriptive_id)
    constant = next((t for t in spec.treatments if not t.inputs), None)
    blank = any(c == "" for r in rows for c in r)
    return Table(
        "tab:models",
        "Scores of each model on the sealed rows of each study. "
        + "; ".join(f"{m.name}: {m.direction} is better" for m in metrics)
        + "".join(f"; {_lowered(q)}: best at {best:g}" for q, best in quantities)
        + "."
        + (
            f" Skill is 1 minus the {_lowered(primary.name)} of the model over that of the "
            f"constant prediction ({constant.treatment_id}): 0 is no better than the constant, 1 "
            "is perfect; it was computed after the results were known and decides nothing."
            if skill and constant is not None
            else ""
        )
        + (" An empty cell is a value the record does not hold." if blank else "")
        + abbreviations_note(rows, pkg),
        [
            "Study",
            "Model",
            primary.name,
            *(["Skill"] if skill else []),
            *[m.name for m in metrics[1:]],
            *[q[:1].upper() + q[1:] for q, _ in quantities],
        ],
        rows,
        "ll" + "r" * (len(metrics) + bool(skill) + len(quantities)),
        {k for k in keys if k in evidence.ledger},
        parts,
    )

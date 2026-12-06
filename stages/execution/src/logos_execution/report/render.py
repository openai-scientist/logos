"""The researcher-facing report of a run. It reads the bundle and the plan and computes nothing:
every number it prints is a number of the bundle."""

from __future__ import annotations

import re
from collections import Counter
from typing import Any

from logos_analysis.planned_power import planned_power_words
from logos_analysis.registry.core import CI_LEVEL
from logos_contract.handoff import AnalysisPlan, ConfirmationTier, EvidenceBundle, Lock
from logos_engine.ask_text import show_marks

from logos_execution.data.missingness import SHIFTED_WHO
from logos_execution.data.screen import order_words
from logos_execution.report.claims import declared_prior, held_claim
from logos_execution.report.evidence import evidence_of
from logos_execution.report.finding_md import _tree_section
from logos_execution.report.flags import words_of
from logos_execution.report.forecast import COIN_FLIP_SCORE, NOT_RUN, mean_score, score_forecasts
from logos_execution.report.judge import (
    P_FLOOR,
    REPORTED_ONLY,
    bad_diagnostics,
    same_margin_claim,
)
from logos_execution.report.rivals import finding, name_of
from logos_execution.report_words import say
from logos_execution.table_one import OUTCOME as T1_OUTCOME
from logos_execution.table_one import PLANNED as T1_PLANNED

_SIGNIFICANT_DIGITS = 4
_TIER_WORDS = {
    ConfirmationTier.replicated.value: "replicated: the association held again on the reserve "
    "rows and on the validation source. Chance is unlikely to explain it; this tier tests "
    "neither confounding nor which column came first.",
    ConfirmationTier.reserve.value: "reserve: the association held again on rows held back from "
    "the start. Chance is unlikely to explain it; this tier tests neither confounding nor which "
    "column came first.",
    ConfirmationTier.unsealed_untouched.value: "unsealed, untouched: checked only on rows that "
    "were already unsealed, with no earlier release about it. This tier is weaker than a "
    "reserve or replicated candidate.",
    ConfirmationTier.unsealed_touched.value: "unsealed, touched: checked only on rows that were "
    "already unsealed, after earlier releases about its variables. This tier is weaker than a "
    "reserve or replicated candidate.",
}
#: Hex digits of a digest the replicator table shows; the bundle keeps the whole digest.
_HASH_DIGITS = 12
#: The level of every confidence interval of the registry, as the headers print it.
_LEVEL = f"{CI_LEVEL:.0%}"
#: The level of the second interval an estimate carries (``ci90_low``, ``ci90_high``).
_LEVEL_90 = 0.90


def verdict_level_note(verdict: dict[str, Any]) -> str | None:
    """The level a verdict was decided at, when it is not the level of the intervals: the plan's
    alpha differs from one minus the interval level, or the family adjustment moved the p value the
    verdict reads. None when the verdict reads the plain p at the level of the intervals."""
    alpha, p, adjusted = verdict.get("alpha"), verdict.get("p"), verdict.get("p_adjusted")
    if alpha is None or p is None or adjusted is None:
        return None
    same_level = abs(alpha - (1 - CI_LEVEL)) < 1e-9
    if same_level and abs(adjusted - p) < 1e-12:
        return None
    return (
        f"The verdict is decided at alpha {fmt(alpha)} on the p value adjusted for the family "
        f"({fmt_p(adjusted)}; the p value before the adjustment is {fmt_p(p)}); the {_LEVEL} "
        "intervals are not adjusted."
    )


def fmt(value: Any) -> str:
    """Fixed formatting of a value: floats with four significant digits."""
    if value is None:
        return "none"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        if abs(value) >= 10**_SIGNIFICANT_DIGITS:
            return str(round(value))
        return format(value, f".{_SIGNIFICANT_DIGITS}g")
    if isinstance(value, list):
        return ", ".join(fmt(item) for item in value) if value else "none"
    return str(value)


def fmt_p(value: Any) -> str:
    """A p value as a person reads it: ``< 0.001`` below the floor, else as ``fmt`` prints it."""
    if isinstance(value, int | float) and not isinstance(value, bool) and value < P_FLOOR:
        return f"< {P_FLOOR}"
    return fmt(value)


def _margin_lines(bundle: EvidenceBundle, hid: str) -> list[str]:
    """The locked range of smallest effects of interest against the confirmatory interval: for each
    point the bound of the interval on the predicted side and whether it clears the point. The
    verdict is read against the plan's one margin; this table changes none."""
    found = next(
        (
            e
            for e in bundle.robustness
            if e.get("kind") == "margin_sensitivity" and e["hypothesis_id"] == hid
        ),
        None,
    )
    if found is None:
        return []
    rows = [
        [p["id"], p["value"], p["kind"], p["source"], p["bound"], p["clears"]]
        for p in found["points"]
    ]
    return [
        "",
        f"Smallest effects of interest locked in the plan, against the {_LEVEL} interval "
        f"(direction {fmt(found.get('direction'))}):",
        "",
        *_table(["Point", "Value", "Kind", "Source", "Interval bound", "Clears"], rows),
    ]


def _computed_lines(bundle: EvidenceBundle, plan: AnalysisPlan) -> list[str]:
    """Facts the run already holds, in one place and with no reading: the balance of each
    covariate between the exposure groups, the detectable effect and the power at the locked
    points, the falsification the plan wrote, the independence checks and the contrasts of the
    exploration tree."""
    lines = ["## What was computed", ""]
    start = len(lines)
    for figure in bundle.tables_and_figures:
        if figure.get("kind") != "balance":
            continue
        rows = sorted(figure.get("rows") or [], key=lambda r: -abs(r["smd"]))
        limit = figure.get("reference")
        lines.append(
            f"- Balance, {figure['figure_id']} (standardised difference, flagged above "
            f"{fmt(limit)}):"
        )
        lines += [
            f"  - {r['covariate']}: {fmt(r['smd'])}"
            + (" (above)" if limit is not None and abs(r["smd"]) > limit else "")
            for r in rows
        ]
    for hypothesis in plan.hypotheses:
        rule = hypothesis.get("decision_rule") or {}
        hid = hypothesis["id"]
        if rule.get("mde") is not None:
            lines.append(
                f"- {hid}: detectable effect {fmt(rule['mde'])} at power "
                f"{fmt(rule.get('mde_power'))}"
            )
        curve = rule.get("power_curve")
        if isinstance(curve, dict):
            curve = [{k: v} for k, v in curve.items()]
        for point in curve if isinstance(curve, list) else []:
            lines.append(
                f"- {hid}: power at the locked points: "
                + (_pairs(point) if isinstance(point, dict) else fmt(point))
            )
        if hypothesis.get("falsification"):
            lines.append(
                f"- {hid}: falsification written in the plan: {hypothesis['falsification']}"
            )
    for e in bundle.robustness:
        if e.get("kind") == "negative_control":
            state = "not computed" if e.get("estimate") is None else f"p value {fmt_p(e['p'])}"
            lines.append(f"- {e['hypothesis_id']}: negative control, {state}")
    for result in bundle.confirmatory_results:
        for d in result.get("diagnostics") or []:
            if d.get("check") == "few_clusters":
                lines.append(
                    f"- {result['experiment_id']}: independence check few_clusters, "
                    f"value {fmt(d.get('value'))}, bad: {fmt(d.get('bad'))}"
                )
    tree = bundle.research_tree
    for c in (tree.contrasts or []) if tree is not None else []:
        span = c["range"]
        lines.append(
            f"- {c['hypothesis_id']}: estimates ({c.get('metric')}) across {span['nodes']} "
            f"exploration nodes range {fmt(span['min'])} to {fmt(span['max'])}; "
            f"opposite to the planned direction: {fmt(c['opposite_to_planned'])}"
        )
        for n in c["nodes"]:
            change = (
                f"kept {fmt(n['covariates_kept'])}; dropped {fmt(n['covariates_dropped'])}; "
                f"added {fmt(n['covariates_added'])}"
                if "covariates_kept" in n
                else f"reads beyond the program {fmt(n.get('reads_beyond_program'))}"
            )
            lines.append(f"  - {n['node_id']}: {fmt(n['estimate'])}; {change}")
        for n in c.get("sample_changing") or []:
            lines.append(
                f"  - {n['node_id']} (other rows, n {fmt(n.get('n_used'))}, outside the range): "
                f"{fmt(n['estimate'])}"
            )
    return [*lines, ""] if len(lines) > start else []


def _cell(value: Any) -> str:
    return fmt(value).replace("|", "\\|").replace("\n", " ")


def _table(header: list[str], rows: list[list[Any]]) -> list[str]:
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join("---" for _ in header) + " |",
    ]
    lines += ["| " + " | ".join(_cell(item) for item in row) + " |" for row in rows]
    return lines


def _pairs(entry: dict[str, Any]) -> str:
    return "; ".join(f"{key}: {fmt(value)}" for key, value in entry.items())


def _estimate_row(label: str, estimate: dict[str, Any] | None, p_adjusted: Any = None) -> list[Any]:
    if estimate is None:
        return [label, "no estimate", "", "", "", "", ""]
    return [
        label,
        estimate["value"],
        f"[{fmt(estimate['ci_low'])}, {fmt(estimate['ci_high'])}]",
        f"[{fmt(estimate['ci90_low'])}, {fmt(estimate['ci90_high'])}]",
        fmt_p(estimate["p_value"]),
        fmt_p(p_adjusted),
        estimate["n_used"],
    ]


_ESTIMATE_HEADER = [
    "Program",
    "Estimate",
    f"{_LEVEL} interval",
    f"{_LEVEL_90:.0%} equivalence interval (1 - 2 alpha)",
    "p",
    "Adjusted p",
    "n",
]


def _sensitivity_lines(verdict: dict[str, Any], item: dict[str, Any]) -> list[str]:
    """The sentence that says the verdict depends on the SESOI, with the values and verdicts; none
    when the verdict holds at half and at double the SESOI (or none was computed)."""
    moved = verdict.get("sesoi_sensitivity")
    sesoi = (item.get("decision_rule") or {}).get("sesoi")
    if not moved or moved["stable"] or sesoi is None:
        return []
    return [
        "",
        f"Sensitivity analysis of the margin: the verdict depends on the threshold. It is "
        f"{verdict['verdict']} at the SESOI "
        f"{sesoi:.3g}, {moved['half']} at half of it ({moved['half_sesoi']:.3g}) and "
        f"{moved['double']} at double ({moved['double_sesoi']:.3g}).",
    ]


_CHANGE_WORDS = {
    "drop_covariate": "the covariate {column} was taken out of the adjustment",
    "trim_to_overlap": "the rows were kept where {column} lies inside the range of every "
    "exposure arm",
}


def _amendment_lines(verdict: dict[str, Any]) -> list[str]:
    """The sentence that says the main program was amended before the unseal and how the locked
    plan reads as a sensitivity analysis; none for a program run as locked."""
    amendment, locked = verdict.get("amendment"), verdict.get("locked_plan")
    if not amendment or not locked:
        return []
    change = _CHANGE_WORDS[amendment["change"]].format(column=amendment["column"])
    return [
        "",
        f"Amended before the unseal (finding {amendment['finding']}, approved by the "
        f"researcher): {change}. The first row follows the amended plan; the locked plan's "
        f"result is a sensitivity analysis, and its verdict is {locked['verdict']}.",
    ]


def _realised_power_lines(verdict: dict[str, Any]) -> list[str]:
    """The power the plan diagnosed beside the power of the standard error the run got, both at
    the SESOI; none when the verdict has no realised power."""
    found = verdict.get("realised_power")
    said = planned_power_words(verdict.get("planned_power"))
    if not found:
        return ["", f"Design power, {said}."] if said else []
    planned = (
        f"the plan diagnosed {found['planned']:.3g}"
        if found.get("planned") is not None
        else "the plan diagnosed no power"
    )
    return [
        "",
        f"Power at the SESOI {found['sesoi']:.3g}: {planned}; "
        f"the standard error of this run ({found['se']:.3g}) gives {found['realised']:.3g}.",
        *([f"Design power, {said}."] if said else []),
    ]


def _share(value: float) -> str:
    return f"{value:.1%}"


def _unmeasured_robustness_lines(found: dict[str, Any], association: bool) -> list[str]:
    if found["status"] != "computed":
        return [f"- Robustness value: not computed ({fmt(found.get('reason'))})."]
    rv_q, rv_qa = found["rv_q"], found["rv_qa"]
    subject = "the association after adjustment" if association else "the exposure coefficient"
    lines = [
        f"- Robustness value: {_share(rv_q)} of the remaining variance of both the exposure and "
        f"the outcome brings {subject} "
        + (
            f"to zero; {_share(rv_qa)} makes it insignificant at the 5% level."
            if rv_qa > 0
            else f"to zero. {subject[0].upper()}{subject[1:]} is already insignificant at the 5% "
            "level on this fit."
        ),
        f"  It is read on the classical least-squares fit ({fmt(found['estimate'])} per unit of "
        "the exposure, usual standard errors), not on the robust standard errors of the "
        "estimate above.",
    ]
    bounds = found["bounds"]
    if not bounds:
        return lines + ["- Benchmark: the program adjusts for no measured covariate."]
    rows = [
        [b["covariate"], f"not computed ({b['gap']})", "", ""]
        if "gap" in b
        else [
            b["covariate"],
            b["adjusted_estimate"],
            f"[{fmt(b['adjusted_lower'])}, {fmt(b['adjusted_upper'])}]",
            "crosses zero" if b["reaches_zero"] else "stays on the same side of zero",
        ]
        for b in bounds
    ]
    lines.append(
        "- Benchmark: the coefficient if an unmeasured confounder were as strong with the exposure "
        "and with the outcome as each measured covariate:"
    )
    lines += [
        "",
        *_table(["Covariate", "Coefficient", f"{_LEVEL} interval", "Against zero"], rows),
        "",
    ]
    if found.get("largest"):
        # the bound is ranked only among the covariates it could be computed for: one without a
        # bound may move the estimate more, so the sentence never ranks over it
        missing = [b["covariate"] for b in bounds if "gap" in b]
        lines.append(
            f"  Of the covariates with a computed bound, the one that moves it most is "
            f"{found['largest']}; {', '.join(missing)} has no bound, so this does not rank it."
            if missing
            else f"  The measured covariate that moves it most is {found['largest']}."
        )
    return lines


def _unmeasured_benchmark_lines(found: dict[str, Any]) -> list[str]:
    """The benchmark of the strongest measured covariate; nothing when none was computed, as the
    robustness line above and the confounding E-value state their own gaps."""
    if found["status"] != "computed":
        return []
    largest = found["largest"]
    return [
        f"- Strongest measured covariate: {largest['covariate']}; leaving it out moves the "
        f"estimate as much as a confounder of risk ratio {fmt(largest['evalue'])} with both the "
        "exposure and the outcome.",
    ]


def _confounding_sensitivity_lines(
    verdict: dict[str, Any], claim_type: str | None = None
) -> list[str]:
    """How strong an unmeasured confounder would have to be to change the conclusion, against the
    measured covariates. The verdict does not read it; the grade of a causal claim reads its
    identification line."""
    block = verdict.get("confounding_sensitivity")
    if not block:
        return []
    lines = [
        "",
        "Unmeasured confounding (the verdict does not use it; only the identification of a causal "
        "claim enters the grade):",
        "",
    ]
    found = verdict.get("identification")
    if found:
        lines.append(f"- Identification: {str(found['reason']).rstrip().rstrip('.')}.")
    if block["status"] != "computed":
        reasons = {fmt(block[k].get("reason")) for k in ("robustness", "benchmark_evalue")}
        return lines + [f"- Not computed: {'; '.join(sorted(reasons))}."]
    return (
        lines
        + _unmeasured_robustness_lines(block["robustness"], claim_type == "association")
        + _unmeasured_benchmark_lines(block["benchmark_evalue"])
    )


def _not_fresh_lines(verdict: dict[str, Any]) -> list[str]:
    """Earlier runs on this dataset file that unsealed the claim; nothing on a first run."""
    label = verdict.get("not_fresh")
    if not label:
        return []
    lines = [""]
    if label.get("earlier_runs"):
        lines.append(
            f"Not fresh: {fmt(label['earlier_runs'])} earlier run(s) on this dataset file already "
            "saw the result of this claim."
        )
    elif label.get("seen_runs"):
        lines.append(
            f"Second look: {fmt(label['seen_runs'])} earlier run(s) on this dataset file already "
            "saw these rows for another question."
        )
    if label.get("unreadable_run_ids"):
        lines.append(
            "Earlier run(s) on this dataset file unsealed results whose claims could not be read "
            f"({fmt(label['unreadable_run_ids'])})."
        )
    return lines


def _layer_lines(verdict: dict[str, Any]) -> list[str]:
    """The run status of the main program and the assessment of its claim, when code computed
    them: the verdict reads the estimate alone, the assessment reads the verdict with the
    validity conditions, the flags and the freshness of the rows."""
    lines = []
    if status := verdict.get("execution_status"):
        code = f":{status['code']}" if status.get("code") else ""
        lines.append(f"- Run status: {status['state']}{code}")
    if found := verdict.get("assessment"):
        codes = f" ({', '.join(found['codes'])})" if found.get("codes") else ""
        lines.append(f"- Claim assessment: {found['value']}{codes}. {found['reason']}")
    return lines


def _hypothesis_lines(
    verdict: dict[str, Any],
    result: dict[str, Any],
    grade: dict[str, Any],
    item: dict[str, Any],
    comparisons: list[str] | None = None,
) -> list[str]:
    hid = verdict["hypothesis_id"]
    flags = verdict.get("flags") or []
    stated = item.get("claim_type") or ""
    claim = held_claim(stated, verdict.get("claim_ceiling"))
    statement = " ".join(str(item.get("statement") or "").split())
    claim_words = re.match(r"^(.+?[.?!])(\s|$)", statement)
    claim_words = (claim_words.group(1) if claim_words else statement).rstrip(".")
    primary = " (primary)" if item.get("role") == "primary" else ""
    lines = [
        f"## {hid}{primary}" + (f": {claim_words}" if claim_words else ""),
        "",
        f"- Role: {fmt(item.get('role'))}; label: {fmt(item.get('label'))}; "
        f"claim type: {fmt(claim or None)}" + (f" (stated as {stated})" if claim != stated else ""),
        f"- Verdict: {verdict['verdict']}",
        f"- Statement: {verdict['statement']}",
        *([f"- Verdict level: {note}"] if (note := verdict_level_note(verdict)) else []),
        f"- Gate: {verdict['gate']}. {verdict['reason']}",
        f"- Grade: {grade['grade']} (computation: {fmt(grade.get('computation'))}; "
        f"limits that bear on the claim: {len(grade['reasons'])})",
        *_layer_lines(verdict),
        "",
    ]
    rows = [_estimate_row(verdict["experiment_id"], result.get("estimate"), verdict["p_adjusted"])]
    if locked := verdict.get("locked_plan"):
        label = f"{locked['experiment_id']} (locked plan, sensitivity)"
        rows.append(_estimate_row(label, locked.get("estimate"), locked.get("p_adjusted")))
    lines += _table(_ESTIMATE_HEADER, rows)
    lines += _amendment_lines(verdict)
    lines += comparisons or []
    lines += _sensitivity_lines(verdict, item)
    lines += _realised_power_lines(verdict)
    lines += _confounding_sensitivity_lines(verdict, claim)
    if verdict.get("claim_ceiling"):
        lines.append(f"- Claim ceiling: {verdict['claim_ceiling']}.")
    lines += _not_fresh_lines(verdict)
    if result.get("not_computed"):
        lines += ["", f"Not computed: {result['not_computed']}"]
    if result.get("fallback") is not None:
        lines += ["", f"Fallback used: {result['fallback']}"]
    lines += ["", "Flags:"]
    for flag in flags:
        words = words_of(flag)
        if flag == "bad_diagnostic":
            words += f" ({fmt(bad_diagnostics(result))})"
        lines.append(f"- {flag}: {words}")
    if not flags:
        lines.append("- none")
    allowed = [
        d
        for d in result.get("diagnostics") or []
        if d.get("bad") and d.get("check") in REPORTED_ONLY
    ]
    for d in allowed:
        p = "" if d.get("value") is None else f" (p={fmt(d['value'])})"
        used = _method_words(result) or "as the result states"
        lines.append(
            f"- reported, bears on no claim: unequal variance found{p}; the estimate's interval "
            f"uses standard errors {used}. The sensitivity block uses classical standard errors"
        )
    lines += ["", "Limits that bear on the claim:"]
    lines += [f"- {reason}" for reason in grade["reasons"]] or ["- none"]
    if verdict.get("unresolved"):
        lines += ["", f"Unresolved references in the statement: {fmt(verdict['unresolved'])}"]
    return [*lines, ""]


def _set_line(label: str, covariates: list[str], estimate: dict[str, Any] | None) -> str:
    size = f"{len(covariates)} covariate{'' if len(covariates) == 1 else 's'}"
    if estimate is None:
        return f"- {label} ({size}): not computed"
    return (
        f"- {label} ({size}): estimate {fmt(estimate['value'])}, {_LEVEL} interval "
        f"[{fmt(estimate['ci_low'])}, {fmt(estimate['ci_high'])}]"
    )


def _adjustment_lines(
    item: dict[str, Any], main: dict[str, Any], plan: AnalysisPlan, bundle: EvidenceBundle
) -> list[str]:
    """How the estimate moves under the adjustment sets code compared: one line for the planned set
    and one for each comparison fork. Empty when the hypothesis has no comparison fork."""
    forks = [
        f
        for f in (plan.robustness.get(item.get("id")) or {}).get("forks") or []
        if f.get("comparison")
    ]
    if not forks:
        return []
    found = {e["experiment_id"]: e for e in bundle.robustness if e.get("kind") == "fork"}
    lines = [
        "",
        "Adjustment sets (comparisons, never the verdict; a wide set may hold a mediator or a "
        "collider):",
        _set_line("Planned set", item["program"].get("covariates") or [], main.get("estimate")),
    ]
    for fork in forks:
        entry = found.get(fork["program"]["experiment_id"]) or {}
        lines.append(
            _set_line(fork["name"], fork["program"].get("covariates") or [], entry.get("estimate"))
        )
    verdict = next(
        (v for v in bundle.verdicts if v["experiment_id"] == main.get("experiment_id")), {}
    )
    if verdict.get("adjustment_note"):
        lines += ["", verdict["adjustment_note"]]
    return lines


def _by_name(variables: Any) -> list[tuple[str, dict[str, Any]]]:
    """Missing-data rows by variable name, from a mapping or a list of named rows."""
    if isinstance(variables, dict):
        return sorted(variables.items())
    return sorted((row["name"], row) for row in variables)


def _range_tried(e: dict[str, Any]) -> str:
    """The sentence for a sensitivity analysis with no tipping point: the shifts that were tried,
    how far the pooled estimate moved across them against the margin, and what the check cannot
    reach, so that no tip is not read as proof that the result is safe."""
    grid = e["grid"]
    shifts = [row["delta_sd"] for row in grid]
    values = [row["estimate"] for row in grid] + [e["complete_case"]["estimate"]]
    moved = max(values) - min(values)
    return (
        f"none; shifts of {fmt(min(shifts))} to {fmt(max(shifts))} standard deviations of the "
        f"outcome were tried, and across them the estimate stayed between {fmt(min(values))} and "
        f"{fmt(max(values))}, a spread of {fmt(moved / e['sesoi'])} of the margin "
        f"{fmt(e['sesoi'])}. "
        + (
            f"The shift moves {SHIFTED_WHO}; larger shifts and other mechanisms were not tried"
            if e.get("shift") == "by_exposure"
            else "Only the imputed outcome is shifted; other mechanisms were not tried"
        )
    )


def _data_doubt_lines(e: dict[str, Any], lang: str = "en") -> list[str]:
    """The fork that answers doubts of the dataset stage: what it left out and what it found, or
    why it has no result. It changes no verdict and no grade."""
    hid = e["hypothesis_id"]
    named = ", ".join(sorted({r["column"] for r in e["requests"]}))
    head = say("r_doubt_head", lang, hid=hid, named=named, eid=e["experiment_id"])
    if "shifted_column" in e:
        lines = [f"{head}:", *_sensitivity_entry_lines(e)]
        if e["not_shifted"]:
            lines.append(
                say(
                    "r_doubt_shift",
                    lang,
                    column=e["shifted_column"],
                    others=", ".join(e["not_shifted"]),
                )
            )
        return lines
    if e.get("status") == "not_needed":
        return [say("r_doubt_not_needed", lang, head=head, rule=e["rule"])]
    if e.get("status") != "done":
        return [say("r_doubt_gap", lang, head=head, gap=fmt(e.get("gap")))]
    estimate = e["estimate"]
    rows = "" if e.get("n_used") is None else say("r_doubt_rows", lang, n=fmt(e["n_used"]))
    ran = []
    if e.get("fallback"):
        ran.append(say("r_doubt_fallback", lang, family=e["fallback"]))
    if e.get("separation_merged"):
        ran.append(say("r_doubt_merged", lang, levels=fmt(e["separation_merged"])))
    how = f" ({'; '.join(ran)})" if ran else ""
    # a code the main program leaves out is read back in: the fork counts rows added, not left out
    if "rows_added" in e:
        read = say("r_doubt_added", lang, rule=e["rule"], n=fmt(e["rows_added"]))
    else:
        read = say("r_doubt_left_out", lang, rule=e["rule"], n=fmt(e["rows_left_out"]))
    return [
        say(
            "r_doubt_result",
            lang,
            head=head,
            read=read,
            value=fmt(estimate["value"]),
            level=_LEVEL,
            low=fmt(estimate["ci_low"]),
            high=fmt(estimate["ci_high"]),
            p=fmt_p(estimate["p_value"]),
            rows=rows,
            how=how,
        )
    ]


def _sensitivity_entry_lines(e: dict[str, Any]) -> list[str]:
    """The missing-data sensitivity analysis of one hypothesis: what ran, the pooled estimates
    beside the complete-case one, and the tipping point or why there is no analysis."""
    hid = e["hypothesis_id"]
    share = fmt(e.get("incomplete_share"))
    if e.get("status") == "not_needed":
        return [
            f"- Missing-data sensitivity for {hid}: not run; the share of incomplete rows "
            f"({share}) is not above the limit ({fmt(e.get('share_at'))})."
        ]
    if e.get("status") != "done":
        return [f"- Missing-data sensitivity for {hid}: not available, gap: {fmt(e.get('gap'))}."]
    case = e["complete_case"]
    who = SHIFTED_WHO if e.get("shift") == "by_exposure" else "the imputed outcome"
    lines = [
        f"- Missing-data sensitivity for {hid}: the share of incomplete rows is {share}. The "
        f"complete-case estimate {fmt(case['estimate'])} stays the result. Below, "
        f"{fmt(e['imputations'])} tables completed under missing at random, with {who} "
        "shifted by the given number of standard deviations of the outcome "
        f"({fmt(e['outcome_sd'])}), pooled with Rubin's rules:",
        "",
    ]
    lines += _table(
        ["Shift (sd)", "Estimate", f"CI low ({_LEVEL})", f"CI high ({_LEVEL})", "p"],
        [
            [
                row["delta_sd"],
                row["estimate"],
                row["ci_low"],
                row["ci_high"],
                fmt_p(row["p_value"]),
            ]
            for row in e["grid"]
        ],
    )
    lines.append("")
    if e.get("tipping_point_sd") is not None:
        lines.append(f"  Tipping point: {e['limitation']}.")
    elif e.get("sesoi") is not None:
        lines.append(f"  Tipping point: {_range_tried(e)}.")
    else:
        lines.append(f"  Tipping point: none; gap: {fmt(e.get('gap'))}.")
    return lines


def _limit_lines(bundle: EvidenceBundle, plan: AnalysisPlan, lang: str = "en") -> list[str]:
    """What the plan and the grade record as limits of each main result, said as they were
    recorded: the timing left unconfirmed, the empty adjustment set with its reason, a missing
    smallest effect that matters, the power and exploratory reason, the dag's limits, the rows a
    complete-case rule leaves out, and the notes of the grade (the data's own limits). A part with
    nothing recorded prints nothing."""
    mains = {v["hypothesis_id"] for v in bundle.verdicts}
    lines: list[str] = []
    for h in plan.hypotheses:
        hid = h["id"]
        if hid not in mains:
            continue
        entry = plan.robustness.get(hid) or {}
        found: list[str] = []
        if entry.get("timing_unconfirmed"):
            found.append(
                f"timing not confirmed for {fmt(entry['timing_unconfirmed'])}: the order of "
                "these columns with the exposure is the plan's default, not the researcher's"
            )
        if entry.get("timing_cannot_tell"):
            found.append(
                f"the researcher could not place {fmt(list(entry['timing_cannot_tell']))} in time"
            )
        program = h.get("program") or {}
        if not program.get("covariates"):
            why = "; ".join(h.get("covariate_notes") or []) or "the plan records no reason"
            found.append(f"the adjustment set is empty: {why}")
        rule = h.get("decision_rule") or {}
        if rule.get("sesoi") is None:
            found.append("no smallest effect that matters was set before the lock")
        if h.get("label") == "exploratory" and h.get("label_reason"):
            found.append(f"labelled exploratory: {h['label_reason']}")
        found += [
            str(limit.get("text") or limit)
            for limit in (h.get("dag") or {}).get("limitations") or []
        ]
        if str(program.get("missing_data") or "complete_case") == "complete_case":
            found.append(say("left_out_complete_case", lang))
        found += (bundle.grade.get(hid) or {}).get("notes") or []
        found = list(dict.fromkeys(found))
        if found:
            lines += [f"### {hid}", ""] + [f"- {text}" for text in found] + [""]
    return [say("r_limits", lang), "", *lines] if lines else []


def _attempted_sensitivity(bundle: EvidenceBundle, lang: str) -> str:
    """The sensitivity checks the search tried on the exploration rows and how they ended, so a
    check that failed or computed nothing is stated and never missing; empty when none was tried."""
    tree = bundle.research_tree
    nodes = [
        n
        for n in (tree.nodes if tree is not None else [])
        if n.stage == "robust" or n.kind == "robustness"
    ]
    if not nodes:
        return ""
    failed = [n for n in nodes if n.status == "buggy"]
    reasons = Counter(n.reason_code or n.error or "unknown" for n in failed)
    return say(
        "r_robust_attempted",
        lang,
        n=fmt(len(nodes)),
        failed=fmt(len(failed)),
        reasons="; ".join(f"{why} x{count}" for why, count in sorted(reasons.items())) or "-",
        empty=fmt(sum(1 for n in nodes if n.status != "buggy" and n.estimate is None)),
    )


def _robustness_lines(bundle: EvidenceBundle, lang: str = "en") -> list[str]:
    lines = [say("r_robustness", lang), ""]
    entries = bundle.robustness
    forks = [e for e in entries if e.get("kind") in ("fork", "validation")]
    if forks:
        lines += _table(
            ["Program", "Kind", "Verdict", "Estimate", "p"],
            [
                [
                    e["experiment_id"],
                    e["kind"],
                    e["verdict"],
                    (e.get("estimate") or {}).get("value"),
                    fmt_p(e.get("p")),
                ]
                for e in forks
            ],
        )
    else:
        lines.append("No robustness forks or replications ran.")
    if attempted := _attempted_sensitivity(bundle, lang):
        lines += ["", attempted]
    lines.append("")
    for e in (e for e in entries if e.get("kind") == "negative_control_gap" and not e["variable"]):
        lines.append(f"- Negative control for {e['hypothesis_id']}: none run; {fmt(e['reason'])}.")
    for e in (e for e in entries if e.get("kind") == "negative_control"):
        if e.get("estimate") is None:
            lines.append(
                f"- Negative control for {e['hypothesis_id']}: not computed "
                f"({fmt(e.get('not_computed'))})."
            )
        else:
            lines.append(
                f"- Negative control for {e['hypothesis_id']}: p value {fmt_p(e['p'])}; "
                f"{'associated with the exposure' if e['associated'] else 'not associated'}."
            )
    for e in (e for e in entries if e.get("kind") == "plan_gap"):
        lines.append(
            f"- The plan was locked with a gap ({e['gap_kind']}, {e['field']}): {e['text']}"
        )
    for e in (e for e in entries if e.get("kind") == "confounding_evalue"):
        scale = (
            f"the contrast is {fmt(e['d'])} standard deviations of the outcome"
            if e.get("d") is not None
            else fmt(e.get("conversion"))
        )
        lines.append(
            f"- Confounding E-value for {e['hypothesis_id']}: {fmt(e['point'])} for the estimate, "
            f"{fmt(e['interval'])} for the interval limit nearest zero. Contrast: "
            f"{fmt(e.get('contrast'))} ({scale}). The risk ratio is the one with both the "
            "exposure and the outcome, beyond the measured covariates."
        )
    lines += [
        f"- No confounding E-value for {e['hypothesis_id']}: {fmt(e['reason'])}."
        for e in entries
        if e.get("kind") == "confounding_evalue_gap"
    ]
    missing = [
        [e["experiment_id"], name, cell.get("kind"), cell.get("missing")]
        for e in entries
        if e.get("kind") == "missing_data"
        for name, cell in _by_name(e["variables"])
    ]
    if missing:
        lines += ["", "Missing cells among the rows each program kept after its filters:", ""]
        lines += _table(["Program", "Variable", "Kind", "Missing"], missing)
        lines.append("")
    for d in bundle.diagnostics:
        if d.get("kind") == "missingness_by_arm" and d.get("sentence"):
            lines.append(f"- Missing data by exposure arm: {d['sentence']}")
        if d.get("kind") == "missingness_by_arm" and d.get("covariate_sentence"):
            lines.append(f"- Complete rows against incomplete rows: {d['covariate_sentence']}")
    for e in (e for e in entries if e.get("kind") == "missing_data_sensitivity"):
        lines += _sensitivity_entry_lines(e)
    for e in (e for e in entries if e.get("kind") == "data_doubt_fork"):
        lines += _data_doubt_lines(e, lang)
    for e in (e for e in entries if e.get("kind") == "freedman_lane"):
        if e.get("status") == "computed":
            lines.append(
                f"- Freedman-Lane permutation test for {e['hypothesis_id']}: t {fmt(e['t'])}, "
                f"permutation p {fmt_p(e['p_value'])} from {fmt(e['permutations'])} permutations."
            )
        else:
            lines.append(
                f"- Freedman-Lane permutation test for {e['hypothesis_id']}: not available, "
                f"gap: {fmt(e.get('gap'))}."
            )
    for e in (e for e in entries if e.get("kind") == "post_hoc"):
        if e.get("analysis") == "rival":
            lines.append(
                f"- Rival test named in the locked plan: {e['hypothesis_id']}, rival "
                f"{name_of(e['rival'])}: {finding(e)}"
            )
            continue
        lines.append(f"- Post hoc (not part of the plan): {_pairs(e)}")
    return [*lines, ""]


def _best_cell(cell: dict[str, Any] | None) -> str:
    if not cell:
        return "none"
    return (
        f"{cell['modifier']} = {cell['level']} (n {fmt(cell['n'])}, interaction "
        f"{fmt(cell['interaction'])}, z {fmt(cell['z'])})"
    )


def _candidate_cell(entry: dict[str, Any]) -> str:
    if entry.get("set_aside"):
        return f"set aside: {entry['set_aside']}"
    if not entry.get("candidate"):
        return "none"
    outcome = entry.get("candidate_outcome") or "not confirmed yet"
    return f"{entry['candidate']}: {outcome}"


_ICEMAN_ITEMS = (
    ("timing", "When the modifier was measured"),
    ("direction", "Direction hypothesised beforehand"),
    ("prior_evidence", "Prior evidence"),
    ("chance", "Chance"),
    ("number_of_modifiers", "Number of modifiers"),
    ("cut_points", "Cut points"),
)


def _iceman_lines(record: dict[str, Any] | None) -> list[str]:
    """The credibility rating of a candidate in plain words, labelled as an adaptation."""
    if not record:
        return []
    overall = record.get("overall")
    lines = [
        "  - Credibility of the modification, highest rating the form allows: "
        f"{overall or 'not rated'}. {record['note']} {record['adaptation']}"
    ]
    lines += [
        f"    - {label}: {item['rating']} ({item['comment']})"
        for key, label in _ICEMAN_ITEMS
        if (item := (record.get("items") or {}).get(key))
    ]
    return lines


def _screen_lines(bundle: EvidenceBundle) -> list[str]:
    """The exposure screen: what code tested, what stayed under the false discovery level, and
    what became of it. The words are the exploration's: a candidate, never a verdict."""
    found = next((d for d in bundle.diagnostics if d.get("kind") == "exposure_screen"), None)
    if found is None:
        return []
    if not found.get("ran"):
        return [
            "Exposure screen: not run. " + "; ".join(found.get("gaps") or ["no reason recorded"]),
            "",
        ]
    adjusted = "; ".join(
        f"{outcome}: {', '.join(names) or 'nothing'}"
        for outcome, names in (found.get("adjusted_for") or {}).items()
    )
    lines = [
        "Exposure screen. After the unseal, code fitted each outcome of the plan on "
        f"{fmt(found.get('exposures'))} other columns of the {fmt(found.get('rows'))} "
        f"exploration rows with one fixed adjustment ({adjusted}). "
        f"{fmt(found.get('tests'))} tests ran and {fmt(found.get('skipped'))} were skipped"
        + "".join(f"; {gap}" for gap in found.get("gaps") or [])
        + ". The false discovery rate was held at "
        f"{fmt(found.get('level'))} (Benjamini-Hochberg), and a pair counted only with an effect "
        f"above {fmt(found.get('margin'))} standard deviations of the outcome. It is post hoc: "
        "no pair of the screen is a verdict.",
        "",
    ]
    if listed := found.get("in_plan"):
        lines.append(
            "Pairs the plan already tests (listed, not candidates): "
            + "; ".join(f"{p['exposure']} and {p['outcome']}" for p in listed)
            + "."
        )
    if copies := found.get("near_copy_pairs"):
        lines.append(
            "Pairs of an outcome and its near copy (listed, not candidates): "
            + "; ".join(f"{p['exposure']} and {p['outcome']}" for p in copies)
            + "."
        )
    if later := found.get("outcome_side"):
        lines.append(
            "Not tested, and never used to adjust a candidate: the dictionary or the "
            "timeline places them at or after the outcome: " + ", ".join(later) + "."
        )
    shown = found.get("candidates") or []
    lines += ["Screen candidates:" if shown else "Screen candidates: none."]
    for c in shown:
        result = c.get("result") or "no candidate card: the settings left no room"
        caution = order_words(c["exposure"], c["outcome"], c.get("order"))
        lines.append(
            f"- {c.get('card') or 'no card'}: {c['exposure']} and {c['outcome']} "
            f"(estimate {fmt(c.get('estimate'))}, adjusted p {fmt_p(c.get('q_value'))}, "
            f"n {fmt(c.get('n'))}): {result}." + (f" {caution}" if caution else "")
        )
        if weak := c.get("attenuated"):
            lines.append(
                f"  Adjusting also for {', '.join(weak['columns'])} took the estimate from "
                f"{fmt(weak['before'])} to {fmt(weak['after'])} on the same {fmt(weak['n'])} rows."
            )
    return [*lines, ""]


def _candidate_lines(bundle: EvidenceBundle) -> list[str]:
    lines = ["## Exploration", ""]
    lines += _screen_lines(bundle)
    ledger = bundle.tried_ledger
    if not ledger:
        screened = any(d.get("kind") == "exposure_screen" for d in bundle.diagnostics)
        tree = bundle.research_tree
        directions = (tree.counts.get("tried", 0) if tree is not None else 0) or 0
        if screened:
            none = "No subgroup procedure was tried."
        elif directions:
            none = (
                "No subgroup procedure was tried after the unseal; the "
                f"{directions} directions of the search are under the search section."
            )
        else:
            none = "Nothing was tried."
        lines += [none, ""]
    else:
        lines += [
            "Every procedure tried after the unseal, with its signal (the largest |z| of an "
            "exposure-by-level interaction) and its noise bar (the 95th percentile of that "
            "largest |z| when the outcome is permuted). Only a signal above its bar may become a "
            "candidate.",
            "",
        ]
        lines += _table(
            [
                "#",
                "Hypothesis",
                "Modifiers",
                "Rows",
                "Signal",
                "Noise bar",
                "Above",
                "Best cell",
                "Candidate",
            ],
            [
                [
                    e.get("index"),
                    (e.get("arguments") or {}).get("hypothesis_id"),
                    (e.get("arguments") or {}).get("modifiers"),
                    e.get("rows_used"),
                    e.get("signal"),
                    e.get("noise_bar"),
                    e.get("surprise"),
                    _best_cell(e.get("best_cell")),
                    _candidate_cell(e),
                ]
                for e in ledger
            ],
        )
        lines.append("")
    if any(str((e.get("best_cell") or {}).get("level", "")).startswith("<") for e in ledger):
        lines += [
            "A level written as <N levels below min_cell> is the group of the N levels that each "
            "have fewer rows than the smallest count the run may show; they are analysed together.",
            "",
        ]
    lines.append("Candidates:")
    for candidate in bundle.candidates:
        tier = candidate.confirmation_tier.value
        card = candidate.details.get("card") or {}
        test = (card.get("confirmation") or {}).get("test") or {}
        where = (
            f"{card['modifier']} = {card['level']}" if card.get("modifier") else candidate.claim_key
        )
        measure = {"screen": "association", "redesign": "estimate"}.get(
            card.get("kind") or "", "interaction"
        )
        if card.get("direction"):
            where += f", {card['direction']}"
        lines.append(
            f"- {card.get('id', candidate.claim_key)}: {where}. {card.get('statement', '')}"
        )
        if test.get("computed"):
            lines.append(
                f"  - Test on held-back rows: n {fmt(test.get('n'))}, {measure} "
                f"{fmt(test.get('estimate'))}, one-sided p {fmt_p(test.get('p_one_sided'))}, "
                f"adjusted p {fmt_p(test.get('p_adjusted'))}."
            )
        lines += _iceman_lines(card.get("iceman"))
        replication = (card.get("confirmation") or {}).get("replication") or {}
        if replication.get("reason"):
            lines.append(f"  - Not replicated: {replication['reason']}.")
        lines.append(f"  - Tier {_TIER_WORDS[tier]}")
    confirmed = {(c.details.get("card") or {}).get("id") for c in bundle.candidates}
    dropped = [e for e in ledger if e.get("candidate") and e["candidate"] not in confirmed]
    for e in dropped:
        lines.append(
            f"- {e['candidate']} (proposed from procedure {fmt(e.get('index'))}, "
            f"{_best_cell(e.get('best_cell'))}): {e.get('candidate_outcome') or 'not confirmed'}. "
            "It is not a finding."
        )
    if not bundle.candidates and not dropped:
        lines.append("- none")
    return [*lines, ""]


def _validations(bundle: EvidenceBundle) -> list[dict[str, Any]]:
    """The robustness entries of the external validation, one per validated hypothesis."""
    return [e for e in bundle.robustness or [] if e.get("kind") == "validation"]


def _replicator_absent(bundle: EvidenceBundle) -> bool:
    """Whether the replicator did not run: its report is empty or marked as not run."""
    report = bundle.replicator_report
    return not report or report.get("ran") is False


def _replicator_lines(bundle: EvidenceBundle) -> list[str]:
    report = bundle.replicator_report
    lines = ["## Replicator", ""]
    if _replicator_absent(bundle):
        return [*lines, "The replicator did not run.", ""]
    lines.append(
        "Every result reproduced exactly."
        if report.get("all_equal")
        else "At least one result did not reproduce exactly."
    )
    lines += [
        "",
        "The start of the digest of each result, as posted and as computed again; the bundle "
        "keeps the whole digests.",
        "",
    ]
    lines += _table(
        ["Entry", "Then", "Now", "Equal"],
        [
            [e["entry_id"], _short(e["then"]), _short(e["now"]), e["equal"]]
            for e in report.get("entries") or []
        ],
    )
    return [*lines, ""]


def _short(digest: str | None) -> str | None:
    return None if digest is None else digest[:_HASH_DIGITS]


def _method_words(result: dict[str, Any]) -> str | None:
    """How the standard errors of a main result were computed, in plain words; None for a saved
    result that does not state it."""
    units = result.get("permutation_units") or {}
    return {
        "cluster_cr1": f"clustered by {units.get('column')} ({units.get('n_units')} units)",
        "hc3": "robust to unequal variance (HC3)",
        "model": "the standard error or test of the family itself",
        "design": "linearised under the survey design of the card",
    }.get(result.get("se_method"))


def _method_lines(bundle: EvidenceBundle) -> list[str]:
    lines = []
    clustered = False
    for result in bundle.confirmatory_results:
        words = _method_words(result)
        if words is not None:
            lines.append(f"- {result['hypothesis_id']}: {words}")
            clustered = clustered or result.get("se_method") == "cluster_cr1"
    if clustered:
        lines += [
            "",
            "Clustered means the table holds several rows of one unit.",
        ]
    return ["## Standard errors", "", *lines, ""] if lines else []


def _prior_knowledge_step(plan: AnalysisPlan, records: Any = (), lang: str = "en") -> str:
    """The recorded answer to what the researcher had already seen of the data, in one line; a
    declaration made after the lock counts."""
    prior = (plan.hypotheses[0].get("prior_knowledge") if plan.hypotheses else None) or {}
    prior = declared_prior(prior, records)
    status = prior.get("status")
    asked_not = any(
        g.get("kind") == "question_not_asked" and g.get("field") == "prior_knowledge"
        for g in plan.open_gaps
    )
    if status == "recorded":
        what = say("r_prior_recorded", lang)
    elif status == "none_seen":
        what = say("r_prior_none_seen", lang)
    elif asked_not:
        what = say("r_prior_not_asked", lang)
    else:
        what = say("r_prior_not_recorded", lang)
    return say("r_prior_step", lang, what=what)


def _main_rows(bundle: EvidenceBundle) -> int | None:
    """The rows the main results used (``n_used`` of their estimates): the number the claim and
    the report state, not the rows of the part before the plan left any out. None when no main
    result has an estimate."""
    used = [
        (r.get("estimate") or {}).get("n_used")
        for r in bundle.confirmatory_results
        if (r.get("estimate") or {}).get("n_used") is not None
    ]
    return max(used) if used else None


def _split_step(
    split: dict[str, Any] | None,
    lang: str = "en",
    main_rows: int | None = None,
    computed: bool = True,
) -> str | None:
    """The split of the rows into the part used now and the rows kept back, with the counts the
    dataset stage recorded; none when the snapshot recorded no parts. ``main_rows`` is the rows
    the main analysis used: when the plan left rows of the part out, the line says so instead of
    counting them as used. When no planned result was computed (``computed`` false) no planned
    analysis used the confirmation rows, and the line says they are held."""
    parts = (split or {}).get("parts")
    if not split or not parts:
        return None
    unit = split.get("unit_column")
    by_unit = (
        say("r_split_by_unit", lang, unit=unit) if split.get("method") == "by_unit" and unit else ""
    )
    used, kept = parts.get("confirmation", 0), parts.get("reserve", 0)
    if not computed:
        return say(
            "r_split_held",
            lang,
            by_unit=by_unit,
            explored=fmt(parts.get("exploration", 0)),
            held=fmt(used),
        )
    left_out = main_rows is not None and main_rows < used
    if not kept:
        key = "r_split_all_left_out" if left_out else "r_split_all"
        if key == "r_split_all" and parts.get("exploration"):
            key = "r_split_all_explored"  # the table's other rows were not in the analyses
        explored = fmt(parts.get("exploration", 0))
        return say(key, lang, used=fmt(used), main=fmt(main_rows), explored=explored)
    key = "r_split_left_out" if left_out else "r_split"
    return say(key, lang, by_unit=by_unit, used=fmt(used), kept=fmt(kept), main=fmt(main_rows))


#: The correction names a plan can record, as printed.
_CORRECTIONS = {
    "holm": "Holm",
    "bonferroni": "Bonferroni",
    "bh": "Benjamini-Hochberg",
    "fdr_bh": "Benjamini-Hochberg",
    "benjamini-hochberg": "Benjamini-Hochberg",
}


def _family_line(plan: AnalysisPlan, family: int, lang: str) -> str:
    """The step line of the correction across a family: the correction the plan records."""
    recorded = str(plan.family_structure.get("secondary_correction") or "not recorded")
    return say(
        "r_road_family",
        lang,
        family=fmt(family),
        correction=_CORRECTIONS.get(recorded.lower(), recorded),
    )


def _road_lines(
    bundle: EvidenceBundle,
    plan: AnalysisPlan,
    split: dict[str, Any] | None,
    lang: str = "en",
) -> list[str]:
    """One line for each step that happened in this run: what was done with this run's facts, then
    the method and why. A step that did not happen is left out, or stated as not done when its
    absence changes how the result reads."""
    lines = [say("r_road_head", lang), ""]
    if "analysis-lock" in bundle.pinned:
        # a lock pin says when this run's plan was fixed, not that no earlier run saw the rows
        seen = any(v.get("not_fresh") for v in bundle.verdicts)
        lines.append(say("r_road_locked_seen" if seen else "r_road_locked", lang))
    lines.append(_prior_knowledge_step(plan, bundle.decisions, lang))
    if bundle.ended_blind:
        # nothing was computed, so no line may say a result was computed or a hypothesis tested
        lines.append(say("r_road_blind_end", lang))
    elif (
        plan.hypotheses
        and all(
            (h.get("split_choice") or {}).get("kind") == "exploratory_all" for h in plan.hypotheses
        )
        and (rows := _main_rows(bundle)) is not None
    ):
        # the rows are those the executed program used, not the rows the choice names
        lines.append(say("r_road_exploratory_all", lang, rows=fmt(rows)))
    elif not bundle.confirmatory_results:
        lines.append(say("r_road_no_confirmatory", lang))
    else:
        lines.append(say("r_road_blind", lang))
    computed = bool(bundle.confirmatory_results)
    if step := _split_step(split, lang, _main_rows(bundle), computed):
        lines.append(step)
    family = len(plan.family_structure.get("order") or [])
    if not computed:
        pass  # no planned hypothesis was tested, so no line on the correction across a family
    elif family > 1:
        lines.append(_family_line(plan, family, lang))
    else:
        lines.append(say("r_road_single", lang))
    if checked := _validations(bundle):
        mains = {h["program"]["experiment_id"] for h in plan.hypotheses}
        verdicts = {
            v["hypothesis_id"]: v["verdict"] for v in bundle.verdicts if v["experiment_id"] in mains
        }
        # trivial and equivalent agree: both place the effect inside the margin
        differ = [
            e["hypothesis_id"]
            for e in checked
            if not same_margin_claim(e["verdict"], verdicts.get(e["hypothesis_id"], ""))
        ]
        outcome = (
            say("r_road_differed", lang, ids=", ".join(differ))
            if differ
            else say("r_road_agreed", lang)
        )
        lines.append(say("r_road_validation", lang, outcome=outcome))
    else:
        lines.append(say("r_road_no_validation", lang))
    if any(e.get("kind") == "fork" for e in bundle.robustness or []):
        lines.append(say("r_road_forks", lang))
    if _replicator_absent(bundle):
        lines.append(say("r_road_no_replicator", lang))
    else:
        reproduced = say(
            "r_road_all_equal" if bundle.replicator_report.get("all_equal") else "r_road_not_equal",
            lang,
        )
        lines.append(say("r_road_replicated", lang, reproduced=reproduced))
    screened = any(d.get("kind") == "exposure_screen" and d.get("ran") for d in bundle.diagnostics)
    if bundle.tried_ledger or screened:
        lines.append(say("r_road_post_hoc", lang))
    return [*lines, ""]


def _tree_lines(bundle: EvidenceBundle, lang: str = "en") -> list[str]:
    """The research tree in the record: the tries and their rows, the correction across them and
    what was kept and dropped; empty when the run has no tree."""
    tree = bundle.research_tree
    if tree is None:
        return []
    return _tree_section(tree.model_dump(mode="json", by_alias=True), lang)


#: Why a forecast is not scored, by the verdict it met.
_NOT_SCORED = {
    "inconclusive": "the data cannot say either way",
    "not_computed": "the analysis gave no number",
    NOT_RUN: "the hypothesis was not run",
}


def _forecast_lines(bundle: EvidenceBundle, plan: AnalysisPlan, lock: Lock | None) -> list[str]:
    """The model forecasts of the lock, each scored against the verdict of its main program. The
    section is empty when the lock holds none. Nothing in it is an estimate."""
    if lock is None or not lock.forecasts:
        return []
    mains = {h["id"]: h["program"]["experiment_id"] for h in plan.hypotheses}
    verdicts = {
        v["hypothesis_id"]: v["verdict"]
        for v in bundle.verdicts
        if mains.get(v["hypothesis_id"]) == v["experiment_id"]
    }
    scores = score_forecasts(lock.forecasts, verdicts)
    lines = [
        "## Model forecasts",
        "",
        "Before the plan was locked, the model that helped write it guessed how likely each "
        "hypothesis was to be supported. These are model forecasts. They changed no verdict, "
        "grade or next step. Code scored each one after the results were opened: the score is the "
        "squared gap between the forecast and what happened (1 if the data support the "
        "hypothesis, 0 if they settle the question against it). A score of 0 is a perfect "
        "forecast and 1 is the worst. A forecast of 0.5 for every hypothesis would score "
        f"{fmt(COIN_FLIP_SCORE)}.",
        "",
        *_table(
            [
                "Hypothesis",
                "Model forecast of support",
                "Verdict",
                "Score",
                "Reason the model gave",
            ],
            [
                [
                    s.hypothesis_id,
                    s.probability,
                    s.verdict,
                    "not scored" if s.brier is None else s.brier,
                    s.reason,
                ]
                for s in scores
            ],
        ),
        "",
    ]
    if unscored := [s for s in scores if s.brier is None]:
        lines += [
            "Not scored: "
            + "; ".join(
                f"{s.hypothesis_id} ({_NOT_SCORED.get(s.verdict, s.verdict)})" for s in unscored
            )
            + ".",
            "",
        ]
    if (mean := mean_score(scores)) is not None:
        count = sum(1 for s in scores if s.brier is not None)
        lines += [
            f"Mean score over {count} scored forecast{'s' if count != 1 else ''}: {fmt(mean)}.",
            "",
        ]
    return lines


_NOT_STUDIED_SHOWN = 12


def _not_studied_lines(plan: AnalysisPlan) -> list[str]:
    """What the hypothesis stage left untested, with its reason: this run says nothing about it."""
    if not plan.not_studied:
        return []
    shown = plan.not_studied[:_NOT_STUDIED_SHOWN]
    more = len(plan.not_studied) - len(shown)
    return [
        "## Not studied",
        "",
        "This run tested only the hypotheses above. It says nothing about these, which the "
        "hypothesis stage left out:",
        "",
        *[f"- {item['target']}: {item['reason']}" for item in shown],
        *([f"- and {more} more, listed in the hypothesis set"] if more > 0 else []),
        "",
    ]


_MARK = re.compile(r"\{\{([A-Za-z0-9_.:-]+)\}\}")
_INTERPRETATION_NOTE = (
    "A model wrote this reading after the results were opened. Every number in it is a computed "
    "fact or a figure of a cited study, put in by code from its mark; every reference is a record "
    "of the run. It decides nothing: no verdict, grade, claim assessment or next step reads it."
)


def _resolved(text: str, facts: dict[str, dict[str, Any]]) -> str:
    """``text`` with each mark replaced by its value and unit; a mark with no value stays. A
    source or general-knowledge mark the agent wrote reads as the researcher sees it elsewhere."""

    shown = show_marks(text)

    def value(match: re.Match[str]) -> str:
        fact = facts.get(match.group(1))
        if fact is None:
            return match.group(0)
        # the sentence the number stands in, without its marks: a unit it already names is not
        # said again after each number
        start = max(shown.rfind(". ", 0, match.start()), 0)
        end = shown.find(". ", match.end())
        sentence = _MARK.sub(" ", shown[start : end if end >= 0 else len(shown)])
        return f"{fmt(fact.get('value'))}{_unit_after(fact, sentence)}"

    return _MARK.sub(value, shown)


#: Words of a unit that, said by the text just after a number, mean the unit is already there.
_UNIT_SAID = re.compile(r"odds|log|probabilit|marginal|percent|points?\b|units?\b|per\b", re.I)


def _unit_after(fact: dict[str, Any], after: str) -> str:
    """The unit of ``fact`` to print after its number: in words, cut before its gloss, and left
    out when the sentence ``after`` (the number's own, without marks) already names a unit."""
    unit = str(fact.get("unit") or "").strip()
    if not unit or _UNIT_SAID.search(after):
        return ""
    unit = re.split(r"\s*[,(]", unit.replace("_", " "), maxsplit=1)[0].strip()
    return f" {unit}" if unit else ""


def _case(text: str) -> str:
    """A case the agent wrote, without its own leading "If", which the line already says."""
    return re.sub(r"^\s*if\s+", "", text, flags=re.IGNORECASE)


def _interpretation_lines(interpretation: dict[str, Any] | None, hid: str) -> list[str]:
    """The model's reading of one main result, apart from the computed numbers above it."""
    reading = next(
        (r for r in (interpretation or {}).get("readings") or [] if r.get("hypothesis_id") == hid),
        None,
    )
    if reading is None:
        return []
    facts = {f["key"]: f for f in (interpretation or {}).get("facts") or []}

    def say(text: str) -> str:
        return _resolved(text, facts)

    def refs(entry: dict[str, Any]) -> str:
        return f" [{', '.join(entry.get('refs') or [])}]" if entry.get("refs") else ""

    out = [f"### How a model reads {hid}", "", f"_{_INTERPRETATION_NOTE}_", ""]
    if reading.get("rests_on"):
        out += ["**What the answer rests on**", ""]
        for a in reading["rests_on"]:
            made_by = str(a["made_by"]).replace("_", " ")
            out.append(f"- {say(a['assumption'])} (assumed by: {made_by}){refs(a)}")
            out += [
                f"  - If {_case(say(x['case']))}: {say(x['reading'])}{refs(x)}"
                for x in a["alternatives"]
            ]
            out.append(f"  - What would settle it: {say(a['settles'])}")
        out.append("")
    if reading.get("explanations"):
        out += ["**Live explanations, strongest first**", ""]
        for i, e in enumerate(reading["explanations"], 1):
            kind = e["kind"].replace("_", " ")
            tag = f" ({e['tag']})" if e.get("tag") else ""
            out.append(f"{i}. {kind}{tag}: {say(e['statement'])}{refs(e)}")
            if e.get("support"):
                out.append(f"   - For: {say(e['support'])}")
            if e.get("against"):
                out.append(f"   - Against: {say(e['against'])}")
            out.append(f"   - Test: {say(e['test'])}")
        out.append("")
    if reading.get("ruled_out"):
        out += ["Ruled out by the records: "]
        out += [
            f"- {r['kind'].replace('_', ' ')}: {say(r['why'])}{refs(r)}"
            for r in reading["ruled_out"]
        ]
        out.append("")
    for part, title in (("size", "How big it is"), ("against_known", "Against what was known")):
        if reading.get(part):
            out += [f"**{title}**: {say(reading[part]['text'])}{refs(reading[part])}", ""]
    if change := reading.get("would_change"):
        out += [
            f"**What would change the conclusion** (speculation): "
            f"{say(change['text'])}{refs(change)}",
            "",
            f"**Next study**: {say(change['next_study'])}",
            "",
        ]
    if reading.get("left_out"):
        out += [
            "Left out by the model: "
            + "; ".join(
                f"{part.replace('_', ' ')} ({why})" for part, why in reading["left_out"].items()
            ),
            "",
        ]
    for dropped in reading.get("not_published") or []:
        out += [
            f"Not published: {dropped['part']}, because it failed code's checks: "
            f"{dropped['reason']}",
            "",
        ]
    return out


def _no_reading_lines(interpretation: dict[str, Any] | None) -> list[str]:
    """Why no reading is published, when the call gave none."""
    if not interpretation:
        return []
    out: list[str] = []
    if not interpretation.get("readings") and interpretation.get("findings"):
        out += ["## Interpretation", "", "No reading is published: "]
        out += [f"- {f}" for f in interpretation["findings"]]
        out.append("")
    return out


def _evidence_lines(bundle: EvidenceBundle, plan: AnalysisPlan, language: str) -> list[str]:
    """The evidence state of every hypothesis of the plan as a fact label: the state, the cause
    code and the facts of the cause."""
    results = {r["experiment_id"]: r for r in bundle.confirmatory_results}
    verdicts = {v["experiment_id"]: v for v in bundle.verdicts}
    lines = [say("r_evidence", language), ""]
    for h in plan.hypotheses:
        eid = h["program"]["experiment_id"]
        found = evidence_of(verdicts.get(eid), results.get(eid), eid)
        cause = found["cause"]
        facts = "".join(f"; {key}: {fmt(value)}" for key, value in cause["facts"].items())
        lines.append(
            say(
                "r_evidence_line",
                language,
                hid=h["id"],
                state=say(f"evidence_{found['state']}", language),
                code=cause["code"],
                facts=facts,
            )
        )
    return [*lines, ""]


def _answer_lines(interpretation: dict[str, Any] | None, language: str) -> list[str]:
    """Each reading's short answer, at the top of the record: what was learned comes before how
    it was checked and what it lacks."""
    facts = {f["key"]: f for f in (interpretation or {}).get("facts") or []}
    out = [
        f"- {r['hypothesis_id']}: {_resolved(r['answer']['text'], facts)}"
        for r in (interpretation or {}).get("readings") or []
        if r.get("answer")
    ]
    return [say("r_answer", language), "", *out, ""] if out else []


def _claim_lines(bundle: EvidenceBundle, hid: str, language: str) -> list[str]:
    """The researcher's last act on the claim of ``hid``, beside the claim, with their words."""
    # an acceptance stands over any rejection made before it
    acts = [
        a for a in [*bundle.claim_rejections, *bundle.claim_acceptances] if a.hypothesis_id == hid
    ]
    if not acts:
        return []
    act = acts[-1]
    key = "r_claim_accepted" if act.accepted else "r_claim_not_accepted"
    words = " ".join(act.teach_back.split())
    said = say("r_claim_words", language, words=words) if words else ""
    return [say(key, language) + said, ""]


def _summary_lines(bundle: EvidenceBundle, plan: AnalysisPlan, language: str) -> list[str]:
    """The main results as one table: a row per planned hypothesis in the family's order, with
    the estimate, its 95% interval, the adjusted p, the rows, the verdict and the grade, every
    number as the bundle holds it (SAMPL; STROBE 16)."""
    items = {h["id"]: h for h in plan.hypotheses}
    mains = {h["program"]["experiment_id"]: h["id"] for h in plan.hypotheses}
    results = {r["experiment_id"]: r for r in bundle.confirmatory_results}
    rows = []
    for verdict in bundle.verdicts:
        hid = mains.get(verdict["experiment_id"])
        if hid is None:
            continue
        estimate = (results.get(verdict["experiment_id"]) or {}).get("estimate") or {}
        interval = (
            f"[{fmt(estimate['ci_low'])}, {fmt(estimate['ci_high'])}]"
            if estimate.get("ci_low") is not None
            else "not computed"
        )
        rows.append(
            [
                hid,
                fmt(items[hid].get("role")),
                str(estimate.get("metric") or "").replace("_", " ") or "not computed",
                fmt(estimate.get("value")) if estimate else "not computed",
                interval,
                fmt_p(verdict.get("p_adjusted")),
                fmt(estimate.get("n_used")) if estimate else "-",
                verdict["verdict"].replace("_", " "),
                (bundle.grade.get(hid) or {}).get("grade", "-"),
            ]
        )
    if not rows:
        return []
    header = say("r_summary_header", language).split("|")
    return [
        say("r_summary_head", language),
        "",
        say("r_summary_note", language),
        "",
        *_table(header, rows),
        "",
    ]


def _rows_lines(bundle: EvidenceBundle, language: str) -> list[str]:
    """The rows of each part of the split and, for each planned program, the rows it started from
    and used after its last step, with the cells that were missing (STROBE 13)."""
    flow = next(
        (
            t.get("data") or {}
            for t in bundle.tables_and_figures or []
            if t.get("chart_key") == "flow_diagram"
        ),
        None,
    )
    if not flow:
        return []
    parts = flow.get("rows_by_part") or {}
    lines = [say("r_rows_head", language), ""]
    if parts:
        said = ", ".join(
            say("r_rows_part", language, rows=fmt(n), part=part) for part, n in parts.items()
        )
        lines += [say("r_rows_parts", language, parts=said), ""]
    for eid, steps in (flow.get("programs") or {}).items():
        if not steps:
            continue
        last = steps[-1]
        missing = last.get("missing") or {}
        cells = ", ".join(f"{column} {count}" for column, count in missing.items())
        lines.append(
            say(
                "r_rows_program",
                language,
                eid=eid,
                start=fmt(steps[0].get("rows")),
                used=fmt(last.get("rows")),
                step=str(last.get("step") or ""),
                missing=say("r_rows_missing", language, cells=cells) if cells else "",
            )
        )
    return [*lines, ""]


def _signed(value: Any) -> float | None:
    """A number the table operation gives as a size and a sign (``{"abs", "negative"}``)."""
    if isinstance(value, dict) and isinstance(value.get("abs"), int | float):
        return -float(value["abs"]) if value.get("negative") else float(value["abs"])
    return float(value) if isinstance(value, int | float) else None


def _group_words(group: dict[str, Any], language: str) -> str:
    """The heading of one exposure group: its label and the cut points that bound it."""
    label = str(group.get("label") or "")
    if label in ("low", "middle", "high"):
        label = say(f"r_t1_{label}", language)
    above, up_to = _signed(group.get("above")), _signed(group.get("up_to"))
    if above is not None and up_to is not None:
        return say("r_t1_between", language, label=label, low=fmt(above), high=fmt(up_to))
    if up_to is not None:
        return say("r_t1_up_to", language, label=label, high=fmt(up_to))
    if above is not None:
        return say("r_t1_above", language, label=label, low=fmt(above))
    return label


def _table_one_body(groups: list[dict[str, Any]], language: str) -> list[str]:
    """The rows of one Table 1 under its header: the rows of each group, then each column the
    plan reads, a number as mean (SD) and a category as count (share) of each level."""
    body = [
        f"| {say('r_t1_rows', language)} | " + " | ".join(fmt(g.get("n")) for g in groups) + " |"
    ]
    names = list(
        dict.fromkeys(
            c.get("column")
            for g in groups
            for c in g.get("columns") or []
            if c.get("role") in (T1_OUTCOME, T1_PLANNED)
        )
    )
    for name in names:
        cells = [
            next((c for c in g.get("columns") or [] if c.get("column") == name), {}) for g in groups
        ]
        if next(c for c in cells if c).get("kind") == "numeric":
            shown = [
                f"{fmt(_signed(c.get('mean')))} ({fmt(c.get('sd'))})"
                if c.get("mean") is not None
                else "—"
                for c in cells
            ]
            body.append(f"| {say('r_t1_mean', language, name=name)} | " + " | ".join(shown) + " |")
            continue
        totals: Counter[str] = Counter()
        for c in cells:
            for level in c.get("levels") or []:
                totals[str(level.get("label"))] += int(level.get("count") or 0)
        for label, _ in totals.most_common():
            shown = []
            for c in cells:
                level = next(
                    (lv for lv in c.get("levels") or [] if str(lv.get("label")) == label), None
                )
                shown.append(
                    f"{fmt(level.get('count'))} ({format(level.get('share'), '.3g')})"
                    if level and isinstance(level.get("share"), int | float)
                    else "—"
                )
            body.append(
                f"| {say('r_t1_level', language, name=name, label=label)} | "
                + " | ".join(shown)
                + " |"
            )
    return body


def _table_one_lines(bundle: EvidenceBundle, language: str) -> list[str]:
    """Table 1 of each hypothesis (STROBE 14a): the rows of each group of its exposure and, for
    its outcome and the columns its plan adjusts for, the mean (SD) of a number or the count and
    share of each level of a category; a comparison's extra columns stay in the bundle. A group
    or a level too small to show is left out by the table operation, never here. A hypothesis
    whose table holds the same rows as an earlier one names that one instead of repeating it."""
    record = next(
        (
            t.get("data") or {}
            for t in bundle.tables_and_figures or []
            if t.get("chart_key") == "table_one"
        ),
        None,
    )
    hypotheses = (record or {}).get("hypotheses") or {}
    if not hypotheses:
        return []
    lines = [say("r_t1_head", language), "", say("r_t1_note", language), ""]
    seen: dict[tuple[str, ...], str] = {}
    for hid, table in hypotheses.items():
        groups = table.get("groups") or []
        if not groups:
            continue
        lines += [say("r_t1_hypothesis", language, hid=hid, exposure=table.get("exposure")), ""]
        header = "| | " + " | ".join(_group_words(g, language) for g in groups) + " |"
        body = _table_one_body(groups, language)
        key = (header, *sorted(body))
        if key in seen:
            lines += [say("r_t1_same", language, hid=seen[key]), ""]
            continue
        seen[key] = hid
        lines += [header, "|---|" + "---:|" * len(groups), *body, ""]
    if gaps := (record or {}).get("gaps"):
        lines += [say("r_t1_gaps", language, gaps="; ".join(map(str, gaps))), ""]
    return lines


def _deviation_lines(bundle: EvidenceBundle, language: str) -> list[str]:
    """Each change from the locked plan as one row: what was planned, what was done instead, why,
    when and what it did to the result (Willroth & Atherton, 2024)."""
    lines = [say("r_deviations", language), ""]
    if not bundle.deviation_log:
        return [*lines, say("r_deviation_none", language), ""]
    rows = [
        [
            str(e.get("original") or "-"),
            str(e.get("what") or "-"),
            str(e.get("why") or "-"),
            str(e.get("at") or "-"),
            str(e.get("impact") or "-"),
        ]
        for e in bundle.deviation_log
    ]
    return [*lines, *_table(say("r_deviation_header", language).split("|"), rows), ""]


def results_md(
    bundle: EvidenceBundle,
    plan: AnalysisPlan,
    split: dict[str, Any] | None = None,
    lock: Lock | None = None,
    language: str = "en",
) -> str:
    """The record of the run: how it was done, one section per hypothesis, then robustness,
    deviations, the tried ledger and candidates, the replicator report and the scored model
    forecasts of the ``lock``. The answer to each question is the bundle's finding, which the
    research package renders; this file words no summary of its own. The headings, the road of
    the study, the data doubt fork and the research tree are said in ``language``; the other
    sections keep their English."""
    plan_items = {h["id"]: h for h in plan.hypotheses}
    results = {r["experiment_id"]: r for r in bundle.confirmatory_results}
    main_ids = {h["program"]["experiment_id"] for h in plan.hypotheses}
    out = [
        say("r_title", language),
        "",
        say("r_bundle_line", language, id=bundle.id, version=bundle.version),
        "",
    ]
    out += _summary_lines(bundle, plan, language)
    out += _answer_lines(bundle.interpretation, language)
    out += _road_lines(bundle, plan, split, language)
    out += _rows_lines(bundle, language)
    out += _table_one_lines(bundle, language)
    out += _method_lines(bundle)
    for verdict in bundle.verdicts:
        if verdict["experiment_id"] not in main_ids:
            continue
        out += _hypothesis_lines(
            verdict,
            results.get(verdict["experiment_id"]) or {},
            bundle.grade[verdict["hypothesis_id"]],
            plan_items.get(verdict["hypothesis_id"]) or {},
            [
                *_adjustment_lines(
                    plan_items.get(verdict["hypothesis_id"]) or {},
                    results.get(verdict["experiment_id"]) or {},
                    plan,
                    bundle,
                ),
                *_margin_lines(bundle, verdict["hypothesis_id"]),
            ],
        )
        out += _claim_lines(bundle, verdict["hypothesis_id"], language)
        out += _interpretation_lines(bundle.interpretation, verdict["hypothesis_id"])
    out += _no_reading_lines(bundle.interpretation)
    out += _robustness_lines(bundle, language)
    out += _limit_lines(bundle, plan, language)
    out += _deviation_lines(bundle, language)
    # what the search found on the exploration rows comes after every confirmatory answer
    out += _tree_lines(bundle, language)
    out += _candidate_lines(bundle)
    out += _replicator_lines(bundle)
    out += _forecast_lines(bundle, plan, lock)
    out += _not_studied_lines(plan)
    # the plan's computed inputs and the state labels close the record, as its appendix
    out += _computed_lines(bundle, plan)
    out += _evidence_lines(bundle, plan, language)
    return "\n".join(out).rstrip("\n") + "\n"

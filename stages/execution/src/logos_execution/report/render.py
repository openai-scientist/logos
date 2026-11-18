"""The researcher-facing report of a run. It reads the bundle and the plan and computes nothing:
every number it prints is a number of the bundle."""

from __future__ import annotations

import re
from typing import Any

from logos_analysis.registry.core import CI_LEVEL
from logos_contract.handoff import AnalysisPlan, ConfirmationTier, EvidenceBundle, Lock

from logos_execution.data.missingness import SHIFTED_WHO
from logos_execution.data.screen import order_words
from logos_execution.report.claims import held_claim, held_claim_of
from logos_execution.report.dominance import dominance_text
from logos_execution.report.flags import plain_of, words_of
from logos_execution.report.forecast import COIN_FLIP_SCORE, NOT_RUN, mean_score, score_forecasts
from logos_execution.report.judge import (
    P_FLOOR,
    REPORTED_ONLY,
    bad_diagnostics,
    same_margin_claim,
)
from logos_execution.report.rivals import finding, name_of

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
_NEXT_STEP_WORDS = {
    "collect_more_data": "collect more data",
    "explore_signal": "explore the signal",
    "replicate": "replicate the result on new data",
    "write_paper": "write the paper",
    "revise_plan": "revise the plan",
}
#: The step a flag or a failed requirement changed, as the note of the verdict writes it:
#: the step of the table, the step now, and the reason.
_STEP_CHANGE = re.compile(r"gives (\w+); .*? changes it to (\w+): (.+)$")
#: How strongly the data back a candidate of the exploration, strongest first: the tiers that
#: share the words, and the words that follow "Held" or "checked" in a sentence.
_TIER_GROUPS = (
    ((ConfirmationTier.replicated,), "held on a second data file as well"),
    ((ConfirmationTier.reserve,), "held on rows kept back from the start"),
    (
        (ConfirmationTier.unsealed_untouched, ConfirmationTier.unsealed_touched),
        "checked only on rows already opened, so weaker",
    ),
)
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


#: What a verdict says about the hypothesis, for a reader who has not met the verdict names.
_PLAIN_VERDICT = {
    "supported": "The data support this.",
    "contradicted": "The data point the opposite way.",
    "trivial": "The estimate differs from zero, but the whole interval lies inside the margin, so "
    "the difference is too small to matter.",
    "equivalent": "The estimate lies within the margin the plan set; this is an association not "
    "adjusted for unmeasured causes, not proof of no effect.",
    "inconclusive": "The data cannot say either way.",
    "not_computed": "The analysis gave no number, so this stays open.",
}
CONVENTION_NOTE = (
    " The margin is a generic convention for a small effect, not a value from the field."
)
ASSOCIATION_NOTE = (
    "These are associations in existing data. They do not show that one thing causes the other."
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
        f"The verdict depends on the threshold: it is {verdict['verdict']} at the SESOI "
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
    if not found:
        return []
    planned = (
        f"the plan diagnosed {found['planned']:.3g}"
        if found.get("planned") is not None
        else "the plan diagnosed no power"
    )
    return [
        "",
        f"Power at the SESOI {found['sesoi']:.3g}: {planned}; "
        f"the standard error of this run ({found['se']:.3g}) gives {found['realised']:.3g}.",
    ]


def _share(value: float) -> str:
    return f"{value:.1%}"


def _unmeasured_robustness_lines(found: dict[str, Any], association: bool) -> list[str]:
    if found["status"] != "computed":
        return [f"- Robustness value: not computed ({fmt(found.get('reason'))})."]
    rv_q, rv_qa = found["rv_q"], found["rv_qa"]
    subject = "the association after adjustment" if association else "the exposure coefficient"
    lines = [
        f"- Robustness value: an unmeasured confounder that explains {_share(rv_q)} of the "
        f"remaining variance of both the exposure and the outcome would bring {subject} "
        + (
            f"to zero; {_share(rv_qa)} would make it insignificant at the 5% level."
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
        lines.append(f"  The measured covariate that moves it most is {found['largest']}.")
    return lines


def _unmeasured_benchmark_lines(found: dict[str, Any]) -> list[str]:
    if found["status"] != "computed":
        return [f"- Observed-covariate E-value: not computed ({fmt(found.get('reason'))})."]
    largest = found["largest"]
    each = ", ".join(
        f"{v['covariate']} {fmt(v['evalue'])}" for v in found["by_covariate"] if "gap" not in v
    )
    return [
        f"- Observed-covariate E-value: an unmeasured confounder would need a risk ratio of "
        f"{fmt(largest['evalue'])} with both the exposure and the outcome to move the estimate as "
        f"far as leaving out the measured covariate {largest['covariate']} does (the largest "
        f"such shift). By covariate: {each}.",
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
        lines.append(f"- Identification: {found['reason']}.")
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
            "saw the result of this claim, so this run is not an independent test of it."
        )
    if label.get("unreadable_run_ids"):
        lines.append(
            "Earlier run(s) on this dataset file unsealed results whose claims could not be read "
            f"({fmt(label['unreadable_run_ids'])}), so this claim may not be fresh."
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
    lines = [
        f"## {hid}",
        "",
        f"- Role: {fmt(item.get('role'))}; label: {fmt(item.get('label'))}; "
        f"claim type: {fmt(claim or None)}" + (f" (stated as {stated})" if claim != stated else ""),
        f"- Verdict: {verdict['verdict']}",
        f"- Statement: {verdict['statement']}",
        *([f"- Verdict level: {note}"] if (note := verdict_level_note(verdict)) else []),
        f"- Gate: {verdict['gate']}. {verdict['reason']}",
        f"- Grade: {grade['grade']} (points: {fmt(grade['points'])})",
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
        d["check"]
        for d in result.get("diagnostics") or []
        if d.get("bad") and d.get("check") in REPORTED_ONLY
    ]
    if allowed:
        lines.append(
            f"- reported, no point lost: {fmt(allowed)} (the interval uses robust standard "
            "errors, which allow for unequal variance)"
        )
    lines += ["", "Points lost:"]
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
            f"The shift moves {SHIFTED_WHO}, so it moves the contrast itself; it does not rule "
            "out a larger shift or other mechanisms"
            if e.get("shift") == "by_exposure"
            else "Only the imputed outcome is shifted, so this check moves a slope little unless "
            "missingness is linked to the exposure; it does not rule out other mechanisms"
        )
    )


def _data_doubt_lines(e: dict[str, Any]) -> list[str]:
    """The fork that answers doubts of the dataset stage: what it left out and what it found, or
    why it has no result. It changes no verdict and no grade."""
    hid = e["hypothesis_id"]
    named = ", ".join(sorted({r["column"] for r in e["requests"]}))
    head = f"- Data doubt fork for {hid} on {named} ({e['experiment_id']})"
    if "shifted_column" in e:
        lines = [f"{head}:", *_sensitivity_entry_lines(e)]
        if e["not_shifted"]:
            lines.append(
                f"- The shift moves only the imputed {e['shifted_column']}, so a value missing "
                f"because of itself in {', '.join(e['not_shifted'])} is read here under missing "
                "at random only."
            )
        return lines
    if e.get("status") == "not_needed":
        return [f"{head}: no row the main program uses has {e['rule']}, so it was not run."]
    if e.get("status") != "done":
        return [f"{head}: not available, gap: {fmt(e.get('gap'))}."]
    estimate = e["estimate"]
    rows = "" if e.get("n_used") is None else f", on {fmt(e['n_used'])} rows"
    ran = []
    if e.get("fallback"):
        ran.append(f"the fallback family {e['fallback']} answered")
    if e.get("separation_merged"):
        ran.append(f"rare levels of {fmt(e['separation_merged'])} merged")
    how = f" ({'; '.join(ran)})" if ran else ""
    return [
        f"{head}: without the rows with {e['rule']} ({fmt(e['rows_left_out'])} left out), the "
        f"estimate is {fmt(estimate['value'])}, {_LEVEL} CI [{fmt(estimate['ci_low'])}, "
        f"{fmt(estimate['ci_high'])}], p {fmt_p(estimate['p_value'])}{rows}{how}. The verdict "
        "stays that of the main program."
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


def _robustness_lines(bundle: EvidenceBundle) -> list[str]:
    lines = ["## Robustness", ""]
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
    lines.append("")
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
            f"{fmt(e.get('contrast'))} ({scale}). An unmeasured confounder would "
            "need a risk ratio at least this large with both the exposure and the outcome, "
            "beyond the measured covariates, to explain the estimate away."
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
        lines += _data_doubt_lines(e)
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
                f"- Post hoc (not part of the plan): {e['hypothesis_id']}, rival "
                f"{name_of(e['rival'])}: {finding(e)}"
            )
            continue
        if e.get("analysis") == "dominance" and (text := _dominance_line(e)):
            lines.append(f"- Post hoc (not part of the plan): {e['experiment_id']}. {text}")
            if e.get("proposal"):
                lines.append(f"  - Proposal for a later study: {e['proposal']}")
            continue
        lines.append(f"- Post hoc (not part of the plan): {_pairs(e)}")
    return [*lines, ""]


def _dominance_line(entry: dict[str, Any]) -> str | None:
    """The statement of a dominance entry, or None when the entry holds no weights (or a block
    name breaks the wording grid, so the entry is printed as plain pairs instead)."""
    result = entry.get("result") or {}
    if "blocks" not in result:
        return None
    try:
        return dominance_text(result)
    except ValueError:
        return None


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
            "Not tested, and never used to adjust a candidate, because the dictionary or the "
            "timeline places them at or after the outcome, so each may be a consequence of it: "
            + ", ".join(later)
            + "."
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
                f"{fmt(weak['before'])} to {fmt(weak['after'])} on the same {fmt(weak['n'])} rows. "
                "Such a column may be a common cause or a step on the way, so the tests of the "
                "tier adjusted for it too."
            )
    return [*lines, ""]


def _candidate_lines(bundle: EvidenceBundle) -> list[str]:
    lines = ["## Exploration", ""]
    lines += _screen_lines(bundle)
    ledger = bundle.tried_ledger
    if not ledger:
        screened = any(d.get("kind") == "exposure_screen" for d in bundle.diagnostics)
        lines += ["No subgroup procedure was tried." if screened else "Nothing was tried.", ""]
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


def _plain_claim(key: str) -> str:
    """A claim key in words: ``a|b|>0`` reads ``a and b (higher with higher)``."""
    parts = key.split("|")
    if len(parts) < 2:
        return key
    way = {">0": " (higher with higher)", "<0": " (higher with lower)"}
    return f"{parts[0]} and {parts[1]}{way.get(parts[2] if len(parts) > 2 else '', '')}"


def _order_note(card: dict[str, Any]) -> str:
    """Said after a screen candidate whose order before the outcome no confirmed claim holds."""
    if card.get("kind") != "screen" or card.get("order") == "confirmed":
        return ""
    return f" (order not confirmed: {card.get('outcome')} may have acted on {card.get('exposure')})"


def _tier_groups(bundle: EvidenceBundle) -> list[tuple[str, list[str]]]:
    """The candidates of the exploration by how strongly the data back them, strongest first, as
    words and plain names; a group with no candidate is left out."""
    groups = []
    for tiers, words in _TIER_GROUPS:
        names = [
            _plain_claim(c.claim_key) + _order_note(c.details.get("card") or {})
            for c in bundle.candidates
            if c.confirmation_tier in tiers
        ]
        if names:
            groups.append((words, names))
    return groups


def _margin_note(word: str, item: dict[str, Any]) -> str:
    """Said beside a verdict that rests on the margin when code, not the field, set the margin."""
    kind = (item.get("decision_rule") or {}).get("sesoi_source_kind")
    return CONVENTION_NOTE if kind == "convention" and word in ("equivalent", "trivial") else ""


_REPEATED_UNIT = re.compile(r"(\S+) \(\d+ units(?: in \d+ rows)?\)")


def _limit_words(note: str, bundle: EvidenceBundle) -> str:
    """A limit of the data as the results print it. The note on rows that repeat a unit describes
    the raw file. When the main results used no clustering although a regression ran with robust
    standard errors, the analysed rows hold each unit once, and the note says so instead."""
    columns = _REPEATED_UNIT.findall(note) if note.startswith("rows repeat one unit:") else []
    results = bundle.confirmatory_results
    once = (
        columns
        and not any(r.get("permutation_units") for r in results)
        and any(r.get("se_method") == "hc3" for r in results)
    )
    if not once:
        return note
    each = columns[0] if len(columns) == 1 else f"one of {', '.join(columns)}"
    return (
        f"after the cleaning recipe each {each} has one row, so standard errors do not need "
        "clustering"
    )


def _found_lines(bundle: EvidenceBundle, plan: AnalysisPlan) -> list[str]:
    """The answer in plain words, before any table: each hypothesis as the researcher wrote it,
    what the data say about it and what to read with care, then the limits they all share."""
    items = {h["id"]: h for h in plan.hypotheses}
    mains = {h["program"]["experiment_id"] for h in plan.hypotheses}
    lines = ["## What this study found", ""]
    for verdict in bundle.verdicts:
        if verdict["experiment_id"] not in mains:
            continue
        item = items.get(verdict["hypothesis_id"]) or {}
        word = verdict["verdict"]
        lines.append(
            f"- **{verdict['hypothesis_id']}.** {item.get('statement')} "
            f"**{_PLAIN_VERDICT.get(word, word)}**" + _margin_note(word, item)
        )
        if read := (verdict.get("headline") or {}).get("text"):
            lines.append(f"  {read}")
        if word in _MAY_WRITE:
            may, may_not = _MAY_WRITE[word]
            lines.append(f"  You may write: {may}. You may not write: {may_not}.")
        cautions = [plain_of(flag) for flag in verdict.get("flags") or []]
        if cautions:
            lines.append(f"  Read with care: {'; '.join(cautions)}.")
    lines.append("")
    if any(held_claim_of(plan, item) == "association" for item in items.values()):
        lines += [ASSOCIATION_NOTE, ""]
    if groups := _tier_groups(bundle):
        lines.append(
            "Seen while exploring, outside the plan, and worth a new study. Each pair below goes "
            "together in the data; none of them shows that one causes the other."
        )
        lines += [f"- {words.capitalize()}: {', '.join(names)}." for words, names in groups]
        lines.append("")
    musts = {
        (must["kind"], must["source"], must["reason"]): None
        for grade in bundle.grade.values()
        for must in grade.get("failed_musts") or []
    }
    limits = {
        _limit_words(note, bundle): None
        for grade in bundle.grade.values()
        for note in grade.get("notes") or []
    }
    if limits:
        lines.append(
            "Limits of the data, for every result below (they cost no point of the grade):"
        )
        lines += [f"- {note}" for note in limits]
        lines.append("")
    if musts:
        lines.append("Requirements of earlier stages not met:")
        lines += [f"- {kind} ({source}): {reason}" for kind, source, reason in musts]
        lines.append("")
    return lines


def _summary_lines(bundle: EvidenceBundle, plan: AnalysisPlan) -> list[str]:
    """One row per hypothesis, the candidates and the replicator, before the details."""
    items = {h["id"]: h for h in plan.hypotheses}
    results = {r["experiment_id"]: r for r in bundle.confirmatory_results}
    mains = {h["program"]["experiment_id"] for h in plan.hypotheses}
    validated = {e["hypothesis_id"]: e["verdict"] for e in _validations(bundle)}
    rows = []
    for verdict in bundle.verdicts:
        if verdict["experiment_id"] not in mains:
            continue
        hid = verdict["hypothesis_id"]
        again = validated.get(hid)
        estimate = (results.get(verdict["experiment_id"]) or {}).get("estimate")
        rows.append(
            [
                hid,
                (items.get(hid) or {}).get("role"),
                verdict["verdict"],
                "no estimate" if estimate is None else estimate["value"],
                ""
                if estimate is None
                else f"[{fmt(estimate['ci_low'])}, {fmt(estimate['ci_high'])}]",
                bundle.grade[hid]["grade"],
                verdict.get("flags") or [],
                "none"
                if again is None
                else f"{again} "
                f"({'agrees' if same_margin_claim(again, verdict['verdict']) else 'differs'})",
            ]
        )
    lines = ["## Summary", ""]
    lines += _table(
        [
            "Hypothesis",
            "Role",
            "Verdict",
            "Estimate",
            f"{_LEVEL} interval",
            "Grade",
            "Flags",
            "External validation",
        ],
        rows,
    )
    groups = _tier_groups(bundle)
    lines += [
        "",
        "- Candidates from the exploration: "
        + (
            "; ".join(f"{len(names)} {words}: {', '.join(names)}" for words, names in groups)
            if groups
            else "none"
        )
        + ".",
        "- Replicator: "
        + (
            "the replicator did not run."
            if _replicator_absent(bundle)
            else "every result reproduced exactly."
            if bundle.replicator_report.get("all_equal")
            else "at least one result did not reproduce exactly."
        ),
        f"- Next step: {_next_step_words(bundle)}",
        "",
    ]
    return lines


def _next_step_words(bundle: EvidenceBundle) -> str:
    if bundle.next_step is None:
        return "none; the primary hypothesis names no next step and the deviations list the reason."
    words = _NEXT_STEP_WORDS.get(bundle.next_step.value, bundle.next_step.value)
    advice = words[0].upper() + words[1:] + "."
    primary = next((v for v in bundle.verdicts if v.get("gate") == "primary"), {})
    note = primary.get("next_step_note")
    if not note:
        return f"{advice} The locked interpretation table gives this step for the primary result."
    if changed := _STEP_CHANGE.search(note):
        usual = _NEXT_STEP_WORDS.get(changed[1], changed[1])
        return f"{advice} The table alone would say to {usual}, but {changed[3]}."
    return f"{advice} {note[0].upper() + note[1:]}."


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
            "Clustered means the table holds several rows of one unit. Those rows are not "
            "independent, so treating them as independent would make the interval too narrow.",
        ]
    return ["## Standard errors", "", *lines, ""] if lines else []


def _prior_knowledge_step(plan: AnalysisPlan) -> str:
    """The recorded answer to what the researcher had already seen of the data, in one line."""
    prior = (plan.hypotheses[0].get("prior_knowledge") if plan.hypotheses else None) or {}
    status = prior.get("status")
    if status == "recorded":
        what = "you recorded what you had already seen of the data"
    elif status == "none_seen":
        what = "you stated that you had seen none of the data values"
    else:
        what = "no statement of what you had already seen of the data was recorded"
    return (
        f"- Before the plan was locked, {what}. Method: disclosure of prior knowledge, so a "
        "reader can judge whether the analysis followed what was already seen."
    )


def _split_step(split: dict[str, Any] | None) -> str | None:
    """The split of the rows into the part used now and the rows kept back, with the counts the
    dataset stage recorded; none when the snapshot recorded no parts."""
    parts = (split or {}).get("parts")
    if not split or not parts:
        return None
    unit = split.get("unit_column")
    by_unit = (
        f", drawn once for each {unit} so no {unit} has rows in two parts"
        if split.get("method") == "by_unit" and unit
        else ""
    )
    used, kept = parts.get("confirmation", 0), parts.get("reserve", 0)
    if not kept:
        return (
            f"- All {fmt(used)} rows went to the planned analyses and no rows were kept back, so "
            "a finding from exploring can be checked only on rows already opened."
        )
    return (
        f"- Before any result was seen, the rows were split{by_unit}: {fmt(used)} rows for the "
        f"planned analyses and {fmt(kept)} rows kept back to test anything found later. Method: "
        "hold-out split, so a finding is never tested on the rows that suggested it."
    )


def _road_lines(
    bundle: EvidenceBundle, plan: AnalysisPlan, split: dict[str, Any] | None
) -> list[str]:
    """One line for each step that happened in this run: what was done with this run's facts, then
    the method and why. A step that did not happen is left out, or stated as not done when its
    absence changes how the result reads."""
    lines = ["## How this study was done", ""]
    if "analysis-lock" in bundle.pinned:
        lines.append(
            "- The analysis plan was locked before any result was opened, with its hypotheses, "
            "programs and decision rules. Method: preregistration, so the plan cannot bend to "
            "fit a result."
        )
    lines.append(_prior_knowledge_step(plan))
    lines.append(
        "- Code computed every planned result from the locked plan and kept it sealed until you "
        "opened it. Method: blind analysis, so no choice followed a number."
    )
    if step := _split_step(split):
        lines.append(step)
    family = len(plan.family_structure.get("order") or [])
    if family > 1:
        lines.append(
            f"- The p values of the family of {fmt(family)} hypotheses were adjusted together. "
            "Method: the Holm correction, which keeps the chance of a false positive across the "
            "whole family at the chosen level."
        )
    else:
        lines.append(
            "- One hypothesis was tested, so no correction across a family was needed. Method: a "
            "single planned test."
        )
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
            f"the verdict differed for {', '.join(differ)}" if differ else "each verdict agreed"
        )
        lines.append(
            f"- The planned results were checked on a second data file; {outcome}. Method: "
            "external validation, which asks whether a result holds in other data."
        )
    else:
        lines.append(
            "- No check on a second data file ran, so nothing here shows that the results hold in "
            "other data."
        )
    if any(e.get("kind") == "fork" for e in bundle.robustness or []):
        lines.append(
            "- Each planned result was run again under other reasonable analyses, such as other "
            "sets of adjusted variables. Method: robustness analysis, which shows how much an "
            "answer depends on an analysis choice."
        )
    if _replicator_absent(bundle):
        lines.append(
            "- The replicator did not run, so no result was recomputed to check it. Method: "
            "computational reproducibility."
        )
    else:
        reproduced = (
            "every result matched exactly"
            if bundle.replicator_report.get("all_equal")
            else "at least one result did not match exactly"
        )
        lines.append(
            "- A separate program recomputed the results from the saved plan and data, and "
            f"{reproduced}. Method: computational reproducibility, which shows the numbers can "
            "be produced again."
        )
    screened = any(d.get("kind") == "exposure_screen" and d.get("ran") for d in bundle.diagnostics)
    if bundle.tried_ledger or screened:
        lines.append(
            "- After the results were opened, code looked for subgroups and other pairs of "
            "columns, and a lead counted only above a noise bar from permuted data. Method: post "
            "hoc exploration, labelled as such and never a verdict."
        )
    return [*lines, ""]


_VERDICT_MEANING = {
    "supported": "the estimate has the predicted sign and the adjusted p value is below the chosen "
    "level, and the interval does not lie wholly inside the margin. The interval may still hold "
    "differences smaller than the margin, so this does not say the effect is large",
    "contradicted": "the estimate has the opposite sign to the prediction and the adjusted p "
    "value is below the chosen level",
    "trivial": "the adjusted p value is below the chosen level, but the whole interval lies "
    "inside the margin, so the difference is too small to matter",
    "equivalent": "the equivalence interval lies inside the margin, so any difference is too "
    "small to matter. This is evidence of no difference that matters, not a failed test",
    "inconclusive": "the data cannot say either way, and none of the other verdicts holds",
    "not_computed": "the analysis gave no number, so the question stays open",
}
#: What the researcher may and may not write about a hypothesis, by its verdict.
_MAY_WRITE = {
    "supported": (
        "the estimate has the predicted sign and the adjusted p value is below the chosen level",
        "that the effect is large, or that one thing causes the other",
    ),
    "contradicted": (
        "the data point the opposite way to the prediction",
        "that the hypothesis is supported",
    ),
    "trivial": (
        "the estimate differs from zero by an amount too small to matter by the plan's margin",
        "that the effect matters, or that there is no difference",
    ),
    "equivalent": (
        "the estimate lies within the margin the plan set",
        "that there is no effect, or that nothing causes the difference",
    ),
    "inconclusive": (
        "the data cannot say either way",
        "that there is no effect, or that the hypothesis is supported",
    ),
    "not_computed": (
        "the analysis gave no number",
        "any result for this hypothesis",
    ),
}


def _example(bundle: EvidenceBundle, plan: AnalysisPlan) -> tuple[str, dict[str, Any], Any] | None:
    """The first main hypothesis with an estimate: its id, the estimate and its margin."""
    items = {h["id"]: h for h in plan.hypotheses}
    results = {r["experiment_id"]: r for r in bundle.confirmatory_results}
    for verdict in bundle.verdicts:
        item = items.get(verdict["hypothesis_id"])
        if item is None or verdict["experiment_id"] != item["program"]["experiment_id"]:
            continue
        estimate = (results.get(verdict["experiment_id"]) or {}).get("estimate")
        if estimate is not None:
            return verdict["hypothesis_id"], estimate, item["decision_rule"].get("sesoi")
    return None


def _read_lines(bundle: EvidenceBundle, plan: AnalysisPlan) -> list[str]:
    """Plain definitions of the verdict words this report uses, of the interval and of the margin,
    with a number of this report as the example."""
    mains = {h["program"]["experiment_id"] for h in plan.hypotheses}
    words: list[str] = []
    for verdict in bundle.verdicts:
        word = verdict["verdict"]
        if verdict["experiment_id"] in mains and word in _VERDICT_MEANING and word not in words:
            words.append(word)
    interval = (
        f"The {_LEVEL} interval is the range of values that fit the data. A wide interval "
        "means the estimate is uncertain."
    )
    margin = (
        "The margin is the smallest difference worth acting on. The plan fixed it before any "
        "result was seen."
    )
    if (example := _example(bundle, plan)) is not None:
        hid, estimate, sesoi = example
        interval += (
            f" For {hid} the estimate is {fmt(estimate['value'])} and the interval runs from "
            f"{fmt(estimate['ci_low'])} to {fmt(estimate['ci_high'])}."
        )
        if sesoi is not None:
            margin += (
                f" For {hid} it is {fmt(sesoi)}, so a difference smaller than {fmt(sesoi)} in "
                "either direction is too small to matter."
            )
    lines = ["## How to read these results", "", f"- Interval. {interval}", f"- Margin. {margin}"]
    lines += [f"- {word.capitalize()}: {_VERDICT_MEANING[word]}." for word in words]
    return [*lines, ""]


def _next_lines(bundle: EvidenceBundle, plan: AnalysisPlan) -> list[str]:
    """What the researcher can do with this report, from the facts of the run: a lead that held
    beyond the rows that suggested it becomes a hypothesis to write and lock before a new test, a
    result that depends on the adjustment set becomes a question, and an equivalent verdict is
    explained. Nothing here states a cause."""
    items = {h["id"]: h for h in plan.hypotheses}
    mains = {h["program"]["experiment_id"] for h in plan.hypotheses}
    lines = ["## What you can do next", ""]
    equivalent: list[str] = []
    for tiers, words in _TIER_GROUPS[:2]:
        for candidate in bundle.candidates:
            if candidate.confirmation_tier in tiers:
                lines.append(
                    f"- Write a new hypothesis about {_plain_claim(candidate.claim_key)} and "
                    f"lock it before you test it on new data. It {words}, but it came from "
                    "exploring, so it is a lead and not a result."
                )
    for verdict in bundle.verdicts:
        if verdict["experiment_id"] not in mains:
            continue
        hid, flags = verdict["hypothesis_id"], verdict.get("flags") or []
        program = (items.get(hid) or {}).get("program") or {}
        if "adjustment_dependent" in flags:
            lines.append(
                f"- {hid}: the answer changes with the variables adjusted for "
                f"({', '.join(program.get('covariates') or []) or 'none'} in the plan). Before "
                "you trust it, decide which of these variables were measured before "
                f"{', '.join(program.get('exposure') or [])} and which could lie on the path "
                f"between it and {', '.join(program.get('outcome') or [])}. Adjusting for a "
                "variable on that path can hide or create a difference."
            )
        if verdict["verdict"] == "equivalent":
            equivalent.append(hid)
    if equivalent:
        lines.append(
            f"- {', '.join(equivalent)}: the data show no difference that matters. This is "
            "evidence of no difference that matters, not a failure, and it tells you where more "
            "effort may not pay."
        )
    if len(lines) == 2:
        lines.append("- Nothing in this report calls for a new hypothesis or a new question.")
    return [*lines, ""]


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
    """``text`` with each mark replaced by its value and unit; a mark with no value stays."""

    def value(match: re.Match[str]) -> str:
        fact = facts.get(match.group(1))
        if fact is None:
            return match.group(0)
        unit = str(fact.get("unit") or "")
        return f"{fmt(fact.get('value'))}{f' {unit}' if unit else ''}"

    return _MARK.sub(value, text)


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
                f"  - If {say(x['case'])}: {say(x['reading'])}{refs(x)}" for x in a["alternatives"]
            ]
            out.append(f"  - What would settle it: {say(a['settles'])}")
        out.append("")
    if reading.get("explanations"):
        out += ["**Live explanations, strongest first**", ""]
        for i, e in enumerate(reading["explanations"], 1):
            kind = e["kind"].replace("_", " ")
            out.append(f"{i}. {kind}: {say(e['statement'])}{refs(e)}")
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
            f"**What would change the conclusion**: {say(change['text'])}{refs(change)}",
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


def _premortem_lines(interpretation: dict[str, Any] | None) -> list[str]:
    """The researcher's reasons at the lock for an opposite result, set against the results by
    the model, and what of the reading code did not publish."""
    if not interpretation:
        return []
    out: list[str] = []
    if marks := interpretation.get("premortem"):
        out += ["## Reasons for an opposite result, named at the lock", ""]
        out += [f"_{_INTERPRETATION_NOTE}_", ""]
        out += [
            f"- {m['item_id']}: {m['text']}: {m['status'].replace('_', ' ')}"
            + (f" [{', '.join(m['refs'])}]" if m.get("refs") else "")
            for m in marks
        ]
        out.append("")
    if not interpretation.get("readings") and interpretation.get("findings"):
        out += ["## Interpretation", "", "No reading is published: "]
        out += [f"- {f}" for f in interpretation["findings"]]
        out.append("")
    return out


def results_md(
    bundle: EvidenceBundle,
    plan: AnalysisPlan,
    split: dict[str, Any] | None = None,
    lock: Lock | None = None,
) -> str:
    """The report: one section per hypothesis, then robustness, deviations, the tried ledger and
    candidates, the replicator report, the scored model forecasts of the ``lock`` and the next
    step."""
    plan_items = {h["id"]: h for h in plan.hypotheses}
    results = {r["experiment_id"]: r for r in bundle.confirmatory_results}
    main_ids = {h["program"]["experiment_id"] for h in plan.hypotheses}
    out = ["# Results", "", f"Evidence bundle {bundle.id}, version {bundle.version}.", ""]
    out += _found_lines(bundle, plan)
    out += _road_lines(bundle, plan, split)
    out += _read_lines(bundle, plan)
    out += _summary_lines(bundle, plan)
    out += _method_lines(bundle)
    for verdict in bundle.verdicts:
        if verdict["experiment_id"] not in main_ids:
            continue
        out += _hypothesis_lines(
            verdict,
            results.get(verdict["experiment_id"]) or {},
            bundle.grade[verdict["hypothesis_id"]],
            plan_items.get(verdict["hypothesis_id"]) or {},
            _adjustment_lines(
                plan_items.get(verdict["hypothesis_id"]) or {},
                results.get(verdict["experiment_id"]) or {},
                plan,
                bundle,
            ),
        )
        out += _interpretation_lines(bundle.interpretation, verdict["hypothesis_id"])
    out += _premortem_lines(bundle.interpretation)
    out += _robustness_lines(bundle)
    out += ["## Deviations", ""]
    out += [f"- {_pairs(entry)}" for entry in bundle.deviation_log] or ["None recorded."]
    out += [""]
    out += _candidate_lines(bundle)
    out += _replicator_lines(bundle)
    out += _forecast_lines(bundle, plan, lock)
    out += _not_studied_lines(plan)
    out += ["## Next step", "", f"Next step: {_next_step_words(bundle)}", ""]
    out += _next_lines(bundle, plan)
    return "\n".join(out).rstrip("\n") + "\n"

"""Markdown renders of the plan and the run's research question."""

import hashlib
from html import escape
from typing import Any

from logos_contract.handoff import AnalysisPlan

from logos_experiment_design import adjustment, collinearity
from logos_experiment_design.families import EFFECT_MEASURES, measure_words
from logos_experiment_design.science.diagnosis import AT_SESOI
from logos_experiment_design.timing import ceiling_words, timing_words

NOT_DIAGNOSED = "not diagnosed"
LABEL_SCOPE = (
    "The label speaks of power only: the twin it was measured on holds no confounding and no "
    "relation of the outcome to any variable, so it says nothing about whether the claim is true."
)
PREREGISTRATION_TEMPLATE = (
    "Van den Akker et al., Preregistration of secondary data analysis: "
    "A template and tutorial, Meta-Psychology 2021"
)
#: The missing-data handling beyond the complete cases. The limit is the execution stage's own
#: setting, named in words so this stage reads no value from it.
MISSING_DATA_SENSITIVITY = (
    "- Missing-data sensitivity analysis: the main analysis uses the complete cases; when the "
    "share of incomplete rows passes the limit of the execution stage's missing-data setting, a "
    "sensitivity analysis on the missingness mechanism runs as well."
)
_SIGNIFICANT_DIGITS = 4


def render_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def fmt(value: Any) -> str:
    """Fixed formatting of a value: floats with four significant digits."""
    if value is None:
        return "none"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        if abs(value) >= 10**_SIGNIFICANT_DIGITS:
            return str(round(value))  # a bound like 1000000.0 reads in full, not as 1e+06
        return format(value, f".{_SIGNIFICANT_DIGITS}g")
    if isinstance(value, list):
        return ", ".join(fmt(item) for item in value) if value else "none"
    return str(value)


def _cell(value: Any) -> str:
    return fmt(value).replace("|", "\\|").replace("\n", " ")


def _table(header: list[str], rows: list[list[Any]]) -> list[str]:
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join("---" for _ in header) + " |",
    ]
    lines += ["| " + " | ".join(_cell(item) for item in row) + " |" for row in rows]
    return lines


def _hypotheses(plan: AnalysisPlan) -> list[dict[str, Any]]:
    return list(plan.hypotheses)


def _diagnosis(plan: AnalysisPlan, hid: str) -> dict[str, Any] | None:
    found = (plan.design_diagnosis.get("hypotheses") or {}).get(hid)
    return found or None


def _contrast(exposure: dict[str, Any]) -> str:
    contrast = exposure.get("contrast")
    if isinstance(contrast, list) and len(contrast) == 2:
        return f"{contrast[1]} compared with {contrast[0]}"
    return "per unit of the exposure"


def _filter_words(item: dict[str, Any]) -> str:
    if item.get("levels"):
        return f"{item.get('variable')} is one of {', '.join(item['levels'])}"
    low, high = item.get("min"), item.get("max")
    if low is not None and high is not None:
        return f"{item.get('variable')} from {fmt(low)} to {fmt(high)}"
    if low is not None:
        return f"{item.get('variable')} at least {fmt(low)}"
    return f"{item.get('variable')} at most {fmt(high)}"


def _transform_words(item: dict[str, Any]) -> str:
    text = f"{item.get('kind')} of {', '.join(item.get('variables') or [])}"
    if item.get("levels"):
        text += f" (levels {', '.join(item['levels'])})"
    if item.get("into"):
        text += f" into {item['into']}"
    return text


def _condition_words(condition: dict[str, Any]) -> str:
    if condition.get("never"):
        return "never"
    if condition.get("otherwise"):
        return "none of the other conditions holds"
    if condition.get("estimate_available") is False:
        return "no estimate from the program or its fallbacks"
    parts: list[str] = []
    if "p_below_adjusted_alpha" in condition:
        parts.append(
            "p value below the adjusted alpha"
            if condition["p_below_adjusted_alpha"]
            else "p value not below the adjusted alpha"
        )
    if condition.get("sign") == "predicted":
        parts.append("sign as predicted")
    elif condition.get("sign") == "opposite":
        parts.append("sign opposite to the prediction")
    if "interval_within_sesoi" in condition:
        parts.append(
            "interval inside the SESOI margin"
            if condition["interval_within_sesoi"]
            else "interval not inside the SESOI margin"
        )
    if condition.get("interval_outside_sesoi"):
        parts.append("interval entirely outside the SESOI margin")
    if "tost_p_below_adjusted_alpha" in condition:
        parts.append(
            "equivalence shown inside the SESOI margin (two one-sided tests, adjusted)"
            if condition["tost_p_below_adjusted_alpha"]
            else "equivalence not shown inside the SESOI margin"
        )
    if condition.get("equivalence_interval_within_sesoi"):
        parts.append("equivalence interval inside the SESOI margin")
    if condition.get("equivalence_interval_outside_sesoi"):
        parts.append("equivalence interval entirely outside the SESOI margin")
    return "; ".join(parts) if parts else fmt(condition)


def _program_lines(program: dict[str, Any]) -> list[str]:
    lines = [
        f"- Family: {fmt(program.get('family'))}",
        f"- Outcome: {fmt(program.get('outcome'))}",
        f"- Exposure: {fmt(program.get('exposure'))}",
        f"- Reference level: {fmt(program.get('reference_level'))}",
        f"- Covariates: {fmt(program.get('covariates'))}",
    ]
    filters = [_filter_words(item) for item in program.get("population") or []]
    lines.append(f"- Population filters: {'; '.join(filters) if filters else 'none'}")
    transforms = [_transform_words(item) for item in program.get("transforms") or []]
    lines.append(f"- Transforms: {'; '.join(transforms) if transforms else 'none'}")
    fallbacks = [
        f"{item.get('use')} when {item.get('when')}" for item in program.get("fallbacks") or []
    ]
    lines.append(f"- Fallbacks: {'; '.join(fallbacks) if fallbacks else 'none'}")
    lines.append(f"- Alpha: {fmt(program.get('alpha'))}")
    source = program.get("sesoi_source")
    lines.append(f"- SESOI: {fmt(program.get('sesoi'))}" + (f" ({source})" if source else ""))
    lines.append(f"- Rows: {fmt(program.get('rows'))}")
    return lines


def _dag_lines(dag: dict[str, Any] | None) -> list[str]:
    if not dag:
        return ["No causal diagram: the claim is not causal."]
    nodes = sorted(
        f"{node['name']} ({'measured' if node.get('measured') else 'unmeasured'})"
        for node in dag.get("nodes") or []
    )
    edges = sorted(f"{source} -> {target}" for source, target in dag.get("edges") or [])
    return [
        f"- Nodes: {', '.join(nodes) if nodes else 'none'}",
        f"- Edges: {', '.join(edges) if edges else 'none'}",
        f"- Adjustment set: {fmt(sorted(dag.get('adjustment_set') or []))}",
        *[f"- Limitation: {limit['text']}" for limit in dag.get("limitations") or []],
    ]


def _protocol_lines(item: dict[str, Any]) -> list[str]:
    protocol = item.get("protocol") or {}
    if not protocol:
        return ["No protocol fields."]
    if item.get("claim_type") == "causal":
        return _table(["Target trial element", "Specification"], sorted(protocol.items()))
    return [f"- {key}: {_cell(value)}" for key, value in sorted(protocol.items())]


def _effect_measure(measure: Any) -> str:
    if measure in EFFECT_MEASURES:
        return f"{measure} ({measure_words(measure)})"
    return fmt(measure)


def _estimand_lines(estimand: dict[str, Any]) -> list[str]:
    exposure = estimand.get("exposure") or {}
    outcome = estimand.get("outcome") or {}
    intercurrent = estimand.get("intercurrent") or {}
    return [
        f"- Population: {fmt(estimand.get('population'))}",
        f"- Exposure: {fmt(exposure.get('variable'))}, contrast {_contrast(exposure)}",
        f"- Outcome: {fmt(outcome.get('variable'))}, transform {fmt(outcome.get('transform'))}",
        f"- Intercurrent events: {fmt(intercurrent.get('strategy'))}. "
        f"{fmt(intercurrent.get('note'))}",
        f"- Effect measure: {_effect_measure(estimand.get('effect_measure'))}",
        f"- Summary measure: {fmt(estimand.get('summary_measure'))}",
    ]


def _interpretation_lines(item: dict[str, Any]) -> list[str]:
    rows = [
        [
            row.get("verdict"),
            _condition_words(row.get("condition") or {}),
            row.get("statement"),
            row.get("next_step"),
        ]
        for row in item.get("interpretation") or []
    ]
    if not rows:
        return ["No interpretation table."]
    return _table(["Verdict", "Condition", "Statement", "Next step"], rows)


def _decision_lines(item: dict[str, Any]) -> list[str]:
    rule = item.get("decision_rule") or {}
    if item.get("workbench") and not rule:
        return [
            "- No decision rule: no smallest effect that matters was set before the lock, so the "
            "result is shown as an estimate with its interval and cannot be read against a "
            "practical threshold."
        ]
    if rule.get("sesoi") is None:
        return [
            f"- Alpha: {fmt(rule.get('alpha'))}",
            "- SESOI: none. No smallest effect that matters was set before the lock, so the "
            "result is judged on its direction and cannot be read against a practical threshold.",
            f"- Direction: {fmt(rule.get('direction'))}",
            f"- Metric: {fmt(rule.get('metric'))}",
        ]
    return [
        f"- Alpha: {fmt(rule.get('alpha'))}",
        f"- SESOI: {fmt(rule.get('sesoi'))} ({fmt(rule.get('sesoi_source'))})",
        *([f"- SESOI unit: {rule['sesoi_unit']}"] if rule.get("sesoi_unit") else []),
        *(
            [
                f"- Smallest effect the design detects with power {fmt(rule.get('mde_power'))}: "
                f"{fmt(rule['mde'])}, in the same unit as the SESOI"
                + (
                    "; the SESOI is smaller than it, so the design is not sure to find an effect "
                    "as small as the SESOI."
                    if rule["mde"] > rule["sesoi"]
                    else "."
                )
            ]
            if rule.get("mde") is not None
            else []
        ),
        f"- SESOI source kind: {fmt(rule.get('sesoi_source_kind'))}"
        + (f" (card {rule['sesoi_card_id']})" if rule.get("sesoi_card_id") else ""),
        f"- Direction: {fmt(rule.get('direction'))}",
        f"- Metric: {fmt(rule.get('metric'))}",
        *(
            [
                f"- Limitation: nobody confirmed the SESOI {fmt(rule.get('sesoi'))}; "
                + (
                    "it is a generic small effect, not a value a researcher chose."
                    if rule.get("sesoi_source_kind") == "convention"
                    else "its source, the scale of the outcome, was not checked against a reply "
                    "of the researcher."
                )
            ]
            if rule.get("sesoi_unconfirmed")
            else []
        ),
        *(
            f"- SESOI changed from {fmt(r['from'])} to {fmt(r['to'])}"
            + (
                f" after a design diagnosis showed power {fmt(r['power_seen'])}"
                if r.get("power_seen") is not None
                else " before any design diagnosis"
            )
            for r in rule.get("sesoi_revisions") or []
        ),
    ]


def _workbench_lines(item: dict[str, Any]) -> list[str]:
    """What a workbench design says about the second path of its family and its first answer,
    which was computed on the exploration rows and is no test."""
    if not item.get("workbench"):
        return []
    lines = []
    if item.get("second_path") == "computed_once":
        lines.append(
            "- Second path: none for this family. Its result is computed once, so no claim on "
            "it can be assessed as supported."
        )
    elif item.get("second_path") == "covered":
        lines.append("- Second path: an independent recomputation covers this family.")
    answer = item.get("first_answer")
    if answer and "estimate" in answer:
        lines.append(
            f"- First answer (exploration rows only, not a test): {fmt(answer['metric'])} "
            f"{fmt(answer['estimate'])}, interval {fmt(answer['ci_low'])} to "
            f"{fmt(answer['ci_high'])}, {fmt(answer['n_used'])} rows used of "
            f"{fmt(answer['n_rows'])}. It is exploration: the confirmation rows were not read."
        )
    elif answer:
        lines.append(f"- First answer: none ({fmt(answer.get('reason'))}).")
    for entry in item.get("tried_designs") or []:
        if "estimate" not in entry:
            continue
        what = (
            f"adjusting only for {', '.join(entry['covariates'])}"
            if entry["covariates"]
            else "with no adjustment"
        )
        lines.append(
            "- Tried beside the plan (exploration rows only, not a test): the same design "
            f"{what} gives {fmt(entry['estimate'])}, interval {fmt(entry['ci_low'])} to "
            f"{fmt(entry['ci_high'])}."
        )
    return lines


def _gap_lines(plan: AnalysisPlan) -> list[str]:
    """The parts of a design that are open when it is locked, and the risks the reviewer raised."""
    reviewer = [g for g in plan.open_gaps if g["kind"] == "review_finding_open"]
    undone = [g for g in plan.open_gaps if g["kind"] != "review_finding_open"]
    lines: list[str] = []
    if undone:
        lines += ["## Chưa làm trước lock", "", *[f"- {g['text']}" for g in undone], ""]
    if reviewer:
        lines += [
            "## Rủi ro reviewer nêu",
            "",
            *[f"- {g['field']}: {g['text']}" for g in reviewer],
            "",
        ]
    return lines


def _robustness_lines(plan: AnalysisPlan, hid: str) -> list[str]:
    entry = plan.robustness.get(hid) or {}
    if not entry:
        return ["No robustness checks."]
    lines: list[str] = []
    forks = entry.get("forks") or []
    if forks:
        lines += _table(
            ["Fork", "Change", "Family"],
            [
                [fork.get("name"), fork.get("change"), (fork.get("program") or {}).get("family")]
                for fork in forks
            ],
        )
        if any(fork.get(adjustment.COMPARISON) for fork in forks):
            lines += [
                "",
                adjustment.SENTENCE,
                timing_words(
                    bool(entry.get("timing_confirmed")), str(entry.get("timing_source") or "")
                ),
                "",
            ]
    else:
        lines.append("No forks.")
    if ceiling := entry.get("claim_ceiling"):
        lines += [ceiling_words(str(ceiling)), ""]
    control = entry.get("negative_control") or {}
    if control.get("variable"):
        lines.append(f"- Negative control: {control['variable']}. {fmt(control.get('reason'))}")
    else:
        lines.append(f"- Negative control: none. {fmt(control.get('none_reason'))}")
    sensitivity = entry.get("sensitivity")
    lines.append(f"- Sensitivity analysis: {fmt((sensitivity or {}).get('method'))}")
    missing = entry.get("missing_data") or {}
    lines.append(
        f"- Missing data: {fmt(missing.get('strategy'))}. {fmt(missing.get('mechanism_note'))}"
        f" Anomalies: {fmt(missing.get('anomaly_ids'))}"
    )
    lines.append(MISSING_DATA_SENSITIVITY)
    return lines


def _code_decided_lines(plan: AnalysisPlan) -> list[str]:
    """Every decision code kept without asking the researcher, one line each, with the reason and
    how to reopen it."""
    return [
        f"- {hid}: {line['decision']} Why: {line['reason']} {line['reopen']}"
        for hid, entry in plan.robustness.items()
        for line in entry.get("code_decided") or []
    ]


def _label_limits(plan: AnalysisPlan, hid: str) -> list[str]:
    """The limits the diagnosis recorded on the label, in words."""
    return list((_diagnosis(plan, hid) or {}).get("label_limits") or [])


def false_positive_words(null: dict[str, Any]) -> str:
    """How the false-positive rate of a diagnosis was measured, over how many simulated tables,
    with its Monte Carlo error. An entry stored before the rate came from the null replicates
    says it counted permutations of one twin."""
    rate, error = fmt(null.get("false_positive_rate")), fmt(null.get("mcse"))
    if "replicates" not in null:
        return f"False-positive rate: {rate} over {fmt(null.get('permutations'))} permutations"
    if null.get("measured_on") == AT_SESOI:
        return (
            f"False-positive rate: {rate} (Monte Carlo error {error}), the share of "
            f"{fmt(null.get('replicates'))} simulated tables with the effect at the SESOI whose "
            "interval lies inside the SESOI band"
        )
    return (
        f"False-positive rate: {rate} (Monte Carlo error {error}), the share of "
        f"{fmt(null.get('replicates'))} simulated tables with no effect (fresh twins whose outcome "
        "is independent of every other column) on which the test is significant at the level"
    )


def _diagnosis_lines(diagnosis: dict[str, Any] | None) -> list[str]:
    if not diagnosis:
        return [NOT_DIAGNOSED]
    if diagnosis.get("light"):
        twin = diagnosis.get("twin") or {}
        return [
            f"- Twin: built from releases {fmt(twin.get('releases'))}, {fmt(twin.get('n'))} rows, "
            f"seed {fmt(twin.get('seed'))}",
            f"- Golden output sha256: {fmt((diagnosis.get('golden') or {}).get('sha256'))}",
            "- Light diagnosis: the twin and the golden output only. Power, false positives, "
            "coverage and bias were not measured before the lock.",
        ]
    twin = diagnosis.get("twin") or {}
    fidelity = twin.get("fidelity") or {}
    planted = diagnosis.get("planted") or {}
    power = diagnosis.get("power") or {}
    null = diagnosis.get("null") or {}
    closed = diagnosis.get("closed_form")
    golden = diagnosis.get("golden") or {}
    lines = [
        f"- Twin: built from releases {fmt(twin.get('releases'))}, {fmt(twin.get('n'))} rows, "
        f"seed {fmt(twin.get('seed'))}",
        f"- Fidelity: largest marginal total variation {fmt(fidelity.get('marginal_max_tv'))}, "
        f"largest correlation difference {fmt(fidelity.get('correlation_max_abs_diff'))}, "
        f"largest relative gap of a spread {fmt(fidelity.get('sd_max_rel_diff'))}",
        f"- Planted effect recovery: planted {fmt(planted.get('theta'))} "
        f"(strength {fmt(planted.get('gamma'))}), "
        f"mean estimate {fmt(planted.get('mean_estimate'))}, bias {fmt(planted.get('bias'))} "
        f"(Monte Carlo error {fmt(planted.get('mcse_bias'))}), "
        f"coverage {fmt(planted.get('coverage'))}, "
        f"{fmt(planted.get('reps'))} repetitions",
        f"- {false_positive_words(null)}",
        f"- Power at the SESOI {fmt(diagnosis.get('sesoi'))}: {fmt(power.get('value'))} "
        f"(Monte Carlo error {fmt(power.get('mcse'))}, {fmt(power.get('reps'))} repetitions, "
        f"{fmt(power.get('n'))} rows)",
    ]
    if closed:
        lines.append(
            f"- Closed-form cross-check: {fmt(closed.get('calculator'))} gives power "
            f"{fmt(closed.get('power'))}"
        )
    sensitivity = diagnosis.get("sesoi_sensitivity")
    if sensitivity:
        lines.append(
            f"- Sensitivity of the power to the SESOI ({fmt(sensitivity.get('calculator'))}, "
            f"outcome spread {fmt(sensitivity.get('sd'))}): "
            + "; ".join(
                f"{fmt(p.get('sesoi'))} ({fmt(p.get('standardized_sesoi'))} standard deviations) "
                f"gives power {fmt(p.get('power'))}"
                for p in sensitivity.get("points") or []
            )
        )
    lines.append(f"- Golden output hash: {fmt(golden.get('sha256'))}")
    split = diagnosis.get("split") or {}
    if split:
        lines.append(
            f"- Split: {fmt(split.get('kind'))}, "
            f"{fmt(split.get('n_confirmation'))} confirmation rows, "
            f"agrees with the twin: {fmt(split.get('agrees'))}. {fmt(split.get('reason'))}"
        )
    if diagnosis.get("stopped_by_time_cap"):
        lines.append(
            "- The diagnosis stopped at its time cap: the repetitions and simulated tables above "
            "are fewer than the stage asks for, so the power and the false-positive rate carry a "
            "larger Monte Carlo error than planned."
        )
    return lines


def _external_lines(plan: AnalysisPlan) -> list[str]:
    external = plan.external_validation
    if not external:
        return ["No external validation source."]
    lines: list[str] = []
    for hid in sorted(external):
        entry = external[hid]
        mapping = ", ".join(
            f"{key} -> {value}" for key, value in sorted((entry.get("column_map") or {}).items())
        )
        lines.append(
            f"- {hid}: source {fmt(entry.get('source_id'))}, columns {mapping or 'none'}, "
            f"applied {fmt(entry.get('when'))}"
            + (
                f", without the covariates {fmt(entry['unadjusted_for'])} (no counterpart)"
                if entry.get("unadjusted_for")
                else ""
            )
        )
    return lines


def _figure_lines(plan: AnalysisPlan) -> list[str]:
    if not plan.figure_slots:
        return ["No figure slots."]
    return _table(
        ["Id", "Placement", "Chart", "Question", "Standard", "Data source"],
        [
            [
                slot.get("id"),
                slot.get("placement"),
                slot.get("chart_key"),
                slot.get("question"),
                slot.get("standard"),
                slot.get("data_source"),
            ]
            for slot in plan.figure_slots
        ],
    )


def _family_lines(plan: AnalysisPlan) -> list[str]:
    structure = plan.family_structure
    if not structure:
        return ["No family structure."]
    return [
        f"- Alpha: {fmt(structure.get('alpha'))}",
        f"- Alpha of the power diagnosis of every hypothesis: "
        f"{fmt(structure.get('secondary_power_alpha'))}",
        f"- Primary hypothesis: {fmt(structure.get('primary'))}",
        f"- Order: {fmt(structure.get('order'))}",
        f"- Gatekeeping: {fmt(structure.get('gatekeeping'))}",
        f"- Correction across the family: {fmt(structure.get('secondary_correction'))}",
        f"- Rule: {fmt(structure.get('rule'))}",
    ]


def _release_lines(plan: AnalysisPlan) -> list[str]:
    releases = plan.design_diagnosis.get("releases") or []
    if not releases:
        return ["No aggregate was released before the lock."]
    lines: list[str] = []
    for release in releases:
        population = [_filter_words(item) for item in release.get("population") or []]
        parts = ((release.get("args") or {}).get("rows") or {}).get("parts")
        lines.append(
            f"- {release.get('id')}: operation {fmt(release.get('op'))}, "
            f"columns {fmt(release.get('columns'))}, "
            f"population {'; '.join(population) if population else 'all rows'}"
            + (f", read from the {' and '.join(parts)} part only" if parts else "")
        )
    return lines


def _prior_lines(plan: AnalysisPlan) -> list[str]:
    """What the researcher said they have already seen of the data; every hypothesis item holds
    the same reply."""
    items = _hypotheses(plan)
    prior = (items[0].get("prior_knowledge") if items else None) or {}
    status = prior.get("status")
    if status == "recorded":
        return [f"The researcher states what they have already seen of this data: {prior['text']}"]
    if status == "none_seen":
        return ["The researcher states that they have seen none of the data values."]
    why = prior.get("reason") or "no reply exists"
    return [
        "Prior knowledge of the researcher is not recorded: the plan has no statement of what "
        f"they have already seen of this data ({why})."
    ]


def aside_lines(item: dict[str, Any]) -> str:
    """One hypothesis the plan leaves out, as a limitation with its reason."""
    how = {
        "ok": "its test on the stand-in data did not pass",
        "not_diagnosed": "its test on the stand-in data did not finish",
    }.get(item["failure"], f"its program does not compute on the stand-in data ({item['failure']})")
    line = f"- Limitation: {item['id']} is set aside; {how}. {item['reason']}"
    if item.get("was_primary"):
        line += f" It was the primary; the new primary is {item['new_primary']}."
    return line


def _aside_lines(plan: AnalysisPlan) -> list[str]:
    """The hypotheses of the set that the plan leaves out, each as a limitation with its reason."""
    lines = []
    for item in plan.set_aside:
        lines.append(aside_lines(item))
    return [*lines, ""] if lines else []


def _pins(plan: AnalysisPlan) -> list[str]:
    return [f"- {key}: {value}" for key, value in sorted(plan.pinned.items())] or ["- none"]


def _finish(lines: list[str]) -> str:
    return "\n".join(lines).rstrip("\n") + "\n"


def _question_lines(question: str | None) -> list[str]:
    if not question:
        return []
    return ["## Research question", "", escape(" ".join(question.split()), quote=False), ""]


def render_sap(plan: AnalysisPlan, *, question: str | None = None) -> str:
    out: list[str] = [
        "# Statistical analysis plan",
        "",
        f"Plan {plan.id}, version {plan.version}.",
        "",
        *_question_lines(question),
        "## Pinned inputs",
        "",
        *_pins(plan),
        "",
        "## Data and split",
        "",
    ]
    rows: list[list[Any]] = []
    for item in _hypotheses(plan):
        diagnosis = _diagnosis(plan, item["id"]) or {}
        split = diagnosis.get("split") or {}
        rows.append(
            [
                item["id"],
                (item.get("program") or {}).get("rows"),
                split.get("kind", NOT_DIAGNOSED),
                split.get("n_confirmation"),
            ]
        )
    out += _table(["Hypothesis", "Rows used", "Split kind", "Confirmation rows"], rows)
    out += ["", *_prior_lines(plan)]
    out += ["", "## Hypotheses", ""]
    out += _aside_lines(plan)
    for item in _hypotheses(plan):
        hid = item["id"]
        program = item.get("program") or {}
        out += [
            f"### {hid}: {item.get('statement', '')}",
            "",
            f"- Claim type: {fmt(item.get('claim_type'))}",
            f"- Role: {fmt(item.get('role'))}",
            f"- Label: {fmt(item.get('label'))}. {fmt(item.get('label_reason'))} {LABEL_SCOPE}",
            *[f"- Label limit: {limit}." for limit in _label_limits(plan, hid)],
            *_workbench_lines(item),
            *[
                f"- Tail choice: {name} stays on its raw scale: {reason}."
                for name, reason in sorted((item.get("tail_choices") or {}).items())
            ],
            *[
                f"- Limitation: the researcher asked to leave {name} out of the adjustment "
                f"({reason}), so the estimate is not adjusted for it."
                for name, reason in sorted((item.get("waived_covariates") or {}).items())
            ],
            *[
                f"- Limitation: the researcher asked to add {name} to the adjustment ({reason}); "
                "code did not choose it, so the estimate is adjusted for it at their request."
                for name, reason in sorted((item.get("added_covariates") or {}).items())
            ],
            *[f"- Covariates: {text}" for text in item.get("covariate_notes") or []],
            *collinearity.plan_lines(item),
            *[
                f"- Limitation: {u['column']} looks recorded in another unit where {u['by']} is "
                f"{', '.join(u['levels'])}; "
                + (
                    "the population excludes those rows."
                    if u["how"] == "excludes"
                    else f"the researcher asked to keep those rows ({u['reason']}), so the "
                    "estimate mixes two units."
                    if u["how"] == "keeps"
                    else "nothing in the program handles it."
                )
                for u in item.get("unit_limitations") or []
            ],
            *[
                f"- Limitation: {b['column']} changes sharply where {b['by']} reaches "
                f"{b['cut']:.0f}, which looks like a unit change; "
                + (
                    f"the population filters on {b['by']}."
                    if b["how"] == "handled"
                    else "the program keeps it, so values on the two sides may be in "
                    "different units."
                )
                for b in item.get("break_limitations") or []
            ],
            *[
                f"- Limitation: the snapshot requires for the outcome {r['column']}: {r['what']}. "
                "A filter on an outcome selects rows by the outcome, so the plan applies no "
                "filter for it."
                for r in item.get("outcome_requirements") or []
            ],
            *[
                f"- Limitation: a share of {fmt(r['share'])} of the values of the outcome "
                f"{r['column']} sit at the {r['end']} of its scale, so a change past that end "
                "cannot show and the effect may be understated."
                for r in item.get("floor_ceiling_limitations") or []
            ],
            *[
                f"- Sensitivity request {r['id']} ({r['kind']}) on {r['column']}: {r['reason']}. "
                "Execution runs the analysis both ways and reports both."
                for r in item.get("sensitivity_requests") or []
            ],
            # what the result speaks for, stated by code from the program
            *([f"- Speaks for: {item['speaks_for']['words']}"] if item.get("speaks_for") else []),
            *[
                f"- Limitation: the question map sets the population ({r['requirement']}) through "
                f"{r['column']}, "
                + (
                    "but the researcher has not approved it, so no filter applies it."
                    if r.get("why") == "unconfirmed"
                    else "and no level of it was chosen, so the result speaks for every row of "
                    "the table."
                    if r.get("why") == "not_filtered"
                    else "a column with no levels, so no filter applies it."
                )
                for r in item.get("population_limitations") or []
            ],
            "",
            "#### Estimand",
            "",
            *_estimand_lines(item.get("estimand") or {}),
            "",
            "#### Protocol",
            "",
            *_protocol_lines(item),
            "",
            "#### Causal diagram",
            "",
            *_dag_lines(item.get("dag")),
            "",
            "#### Program",
            "",
            *_program_lines(program),
            "",
            "#### Decision rule",
            "",
            *_decision_lines(item),
            "",
            "#### Interpretation",
            "",
            *_interpretation_lines(item),
            "",
        ]
    out += ["## Family structure", "", *_family_lines(plan), "", "## Robustness", ""]
    for item in _hypotheses(plan):
        out += [f"### {item['id']}", "", *_robustness_lines(plan, item["id"]), ""]
    if decided := _code_decided_lines(plan):
        out += ["## Code decided for you", "", *decided, ""]
    out += ["## Design diagnosis", ""]
    for item in _hypotheses(plan):
        out += [f"### {item['id']}", "", *_diagnosis_lines(_diagnosis(plan, item["id"])), ""]
    out += [
        "## External validation",
        "",
        *_external_lines(plan),
        "",
        "## Figure slots",
        "",
        *_figure_lines(plan),
        "",
        *_gap_lines(plan),
        "## Deviations",
        "",
        "A change after the lock is a deviation recorded by the execution stage. "
        "Declared fallbacks switch automatically and are logged.",
    ]
    return _finish(out)


def render_preregistration(plan: AnalysisPlan, *, question: str | None = None) -> str:
    out: list[str] = [
        "# Preregistration of a secondary data analysis",
        "",
        f"Plan {plan.id}, version {plan.version}. Sections adapt {PREREGISTRATION_TEMPLATE}; "
        "the method cards of the experiment design stage record where they differ from it.",
        "",
        *_question_lines(question),
        "## Pinned inputs",
        "",
        *_pins(plan),
        "",
        "## Hypotheses",
        "",
        *_aside_lines(plan),
    ]
    for item in _hypotheses(plan):
        out.append(
            f"- {item['id']} ({fmt(item.get('role'))}, {fmt(item.get('label'))}, "
            f"{fmt(item.get('claim_type'))}): {item.get('statement', '')}"
        )
    out += ["", "## Data", ""]
    for item in _hypotheses(plan):
        program = item.get("program") or {}
        diagnosis = _diagnosis(plan, item["id"]) or {}
        split = diagnosis.get("split") or {}
        out.append(
            f"- {item['id']}: datasets {fmt(program.get('datasets'))}, "
            f"rows used {fmt(program.get('rows'))}, "
            f"confirmation rows {fmt(split.get('n_confirmation', NOT_DIAGNOSED))}"
        )
    out += [
        "",
        "## Prior knowledge of the data",
        "",
        *_prior_lines(plan),
        "",
        "No aggregate relating a variable to an outcome was released before the lock. "
        "These releases were made:",
        "",
        *_release_lines(plan),
        "",
        "## Variables",
        "",
    ]
    for item in _hypotheses(plan):
        program = item.get("program") or {}
        filters = [_filter_words(f) for f in program.get("population") or []]
        transforms = [_transform_words(t) for t in program.get("transforms") or []]
        out += [
            f"### {item['id']}",
            "",
            f"- Outcome: {fmt(program.get('outcome'))}",
            f"- Exposure: {fmt(program.get('exposure'))}",
            f"- Covariates: {fmt(program.get('covariates'))}",
            f"- Population filters: {'; '.join(filters) if filters else 'none'}",
            f"- Transforms: {'; '.join(transforms) if transforms else 'none'}",
            "",
        ]
    out += ["## Analyses", ""]
    for item in _hypotheses(plan):
        out += [f"### {item['id']}", "", *_program_lines(item.get("program") or {}), ""]
    out += ["## Inference criteria", "", *_family_lines(plan), ""]
    for item in _hypotheses(plan):
        out += [
            f"### {item['id']}",
            "",
            *_decision_lines(item),
            "",
            *_interpretation_lines(item),
            "",
        ]
    out += ["## Robustness", ""]
    for item in _hypotheses(plan):
        out += [f"### {item['id']}", "", *_robustness_lines(plan, item["id"]), ""]
    out += ["## Design diagnosis summary", ""]
    for item in _hypotheses(plan):
        diagnosis = _diagnosis(plan, item["id"])
        if not diagnosis:
            out.append(f"- {item['id']}: {NOT_DIAGNOSED}")
            continue
        power = diagnosis.get("power") or {}
        null = diagnosis.get("null") or {}
        out.append(
            f"- {item['id']}: power at the SESOI {fmt(power.get('value'))}, "
            f"false-positive rate {fmt(null.get('false_positive_rate'))} "
            f"(Monte Carlo error {fmt(null.get('mcse'))}), "
            f"golden output hash {fmt((diagnosis.get('golden') or {}).get('sha256'))}"
        )
    return _finish(out)

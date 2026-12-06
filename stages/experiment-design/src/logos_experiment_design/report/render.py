"""Markdown renders of the plan. They read only the plan object and never parse text back.

The labels and the fact templates are in the language of the run (``sap_words``); every sentence
that judges the design is the agent's own reason from the plan's records."""

import hashlib
import re
from typing import Any

from logos_contract.artifacts.experiment_design import PAIR_KINDS
from logos_contract.handoff import AnalysisPlan
from logos_contract.handoff_decisions import ADJUSTMENT_SET, EXPOSURE_FORM, FAMILY, in_force

from logos_experiment_design import adjustment, collinearity
from logos_experiment_design.families import EFFECT_MEASURES, measure_words
from logos_experiment_design.report.sap_words import language, plain, t
from logos_experiment_design.science.diagnosis import AT_SESOI
from logos_experiment_design.timing import ceiling_words, timing_words

_SIGNIFICANT_DIGITS = 4
_REF = re.compile(r"\{\{ref:[^}]*\}\}")


def render_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def fmt(value: Any) -> str:
    """Fixed formatting of a value: floats with four significant digits."""
    if value is None:
        return t("none")
    if isinstance(value, bool):
        return t("yes") if value else t("no")
    if isinstance(value, float):
        if abs(value) >= 10**_SIGNIFICANT_DIGITS:
            return str(round(value))  # a bound like 1000000.0 reads in full, not as 1e+06
        return format(value, f".{_SIGNIFICANT_DIGITS}g")
    if isinstance(value, list):
        return ", ".join(fmt(item) for item in value) if value else t("none")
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
        return t("contrast_pair", a=contrast[0], b=contrast[1])
    return t("contrast_unit")


def _filter_words(item: dict[str, Any]) -> str:
    variable = item.get("variable")
    if item.get("levels"):
        return t("filter_levels", variable=variable, levels=", ".join(item["levels"]))
    low, high = item.get("min"), item.get("max")
    if low is not None and high is not None:
        return t("filter_range", variable=variable, low=fmt(low), high=fmt(high))
    if low is not None:
        return t("filter_min", variable=variable, low=fmt(low))
    return t("filter_max", variable=variable, high=fmt(high))


def _transform_words(item: dict[str, Any]) -> str:
    if (
        item.get("kind") in PAIR_KINDS
        and len(item.get("variables") or []) == 2
        and item.get("into")
    ):
        first, second = item["variables"]
        return t(
            "transform_formula",
            into=item["into"],
            first=first,
            op={"ratio": "/", "difference": "-", "product": "*"}[item["kind"]],
            second=second,
            rule=t("transform_ratio_rule", second=second) if item["kind"] == "ratio" else "",
        )
    text = t(
        "transform_of", kind=item.get("kind"), variables=", ".join(item.get("variables") or [])
    )
    if item.get("levels"):
        text += t("transform_levels", levels=", ".join(item["levels"]))
    if item.get("against"):
        text += t("transform_against", levels=", ".join(item["against"]))
    if scores := item.get("scores"):
        text += t(
            "transform_levels", levels=", ".join(f"{label} = {v:g}" for label, v in scores.items())
        )
    if item.get("into"):
        text += t("transform_into", into=item["into"])
    return text


def _condition_words(condition: dict[str, Any]) -> str:
    """The condition of a verdict, in words."""
    if condition.get("never"):
        return t("c_never")
    if condition.get("otherwise"):
        return t("c_otherwise")
    if condition.get("estimate_available") is False:
        return t("c_no_estimate")
    parts: list[str] = []
    if "p_below_adjusted_alpha" in condition:
        parts.append(t("c_p_below" if condition["p_below_adjusted_alpha"] else "c_p_not_below"))
    if condition.get("sign") == "predicted":
        parts.append(t("c_sign_predicted"))
    elif condition.get("sign") == "opposite":
        parts.append(t("c_sign_opposite"))
    if "interval_within_sesoi" in condition:
        parts.append(t("c_within" if condition["interval_within_sesoi"] else "c_not_within"))
    if condition.get("interval_outside_sesoi"):
        parts.append(t("c_outside"))
    if condition.get("predicted_size_ruled_out"):
        parts.append(t("c_ruled_out"))
    if "tost_p_below_adjusted_alpha" in condition:
        parts.append(
            t("c_equivalence" if condition["tost_p_below_adjusted_alpha"] else "c_no_equivalence")
        )
    if condition.get("equivalence_interval_within_sesoi"):
        parts.append(t("c_eq_within"))
    if condition.get("equivalence_interval_outside_sesoi"):
        parts.append(t("c_eq_outside"))
    return "; ".join(parts) if parts else fmt(condition)


def _program_lines(program: dict[str, Any]) -> list[str]:
    nothing = t("none")
    lines = [
        t("p_family", v=plain(fmt(program.get("family")))),
        t("p_outcome", v=fmt(program.get("outcome"))),
        t("p_exposure", v=fmt(program.get("exposure"))),
        t("p_reference", v=fmt(program.get("reference_level"))),
        t("p_covariates", v=fmt(program.get("covariates"))),
    ]
    filters = [_filter_words(item) for item in program.get("population") or []]
    lines.append(t("p_filters", v="; ".join(filters) if filters else nothing))
    transforms = [_transform_words(item) for item in program.get("transforms") or []]
    lines.append(t("p_transforms", v="; ".join(transforms) if transforms else nothing))
    if coded := program.get("missing_codes"):
        lines.append(
            t(
                "p_missing_codes",
                v="; ".join(
                    f"{item['variable']} = {', '.join(fmt(c) for c in item['codes'])}"
                    for item in coded
                ),
            )
        )
    fallbacks = [
        t("fallback_when", use=plain(item.get("use")), when=plain(item.get("when")))
        for item in program.get("fallbacks") or []
    ]
    lines.append(t("p_fallbacks", v="; ".join(fallbacks) if fallbacks else nothing))
    lines.append(t("p_alpha", v=fmt(program.get("alpha"))))
    lines.append(t("p_sesoi", v=fmt(program.get("sesoi"))))
    lines.append(t("p_rows", v=plain(fmt(program.get("rows")))))
    return lines


def _dag_lines(dag: dict[str, Any] | None) -> list[str]:
    if not dag:
        return [t("dag_none")]
    nodes = sorted(
        t("dag_measured" if node.get("measured") else "dag_unmeasured", name=node["name"])
        for node in dag.get("nodes") or []
    )
    edges = sorted(f"{source} -> {target}" for source, target in dag.get("edges") or [])
    return [
        t("dag_nodes", v=", ".join(nodes) if nodes else t("none")),
        t("dag_edges", v=", ".join(edges) if edges else t("none")),
        t("dag_set", v=fmt(sorted(dag.get("adjustment_set") or []))),
        *[t("limitation", text=limit["text"]) for limit in dag.get("limitations") or []],
    ]


def _protocol_lines(item: dict[str, Any]) -> list[str]:
    protocol = item.get("protocol") or {}
    if not protocol:
        return [t("protocol_none")]
    if item.get("claim_type") == "causal":
        return _table([t("th_target"), t("th_spec")], sorted(protocol.items()))
    return [f"- {key}: {_cell(value)}" for key, value in sorted(protocol.items())]


def _effect_measure(measure: Any, summary: Any = None) -> str:
    """The effect measure by name; its meaning when no summary measure states it for this
    program."""
    if measure in EFFECT_MEASURES and not summary:
        return f"{plain(measure)} ({measure_words(measure)})"
    return plain(fmt(measure))


def _estimand_lines(estimand: dict[str, Any]) -> list[str]:
    exposure = estimand.get("exposure") or {}
    outcome = estimand.get("outcome") or {}
    intercurrent = estimand.get("intercurrent") or {}
    return [
        *(
            [t("e_quote", v=fmt(estimand["question_quote"]))]
            if estimand.get("question_quote")
            else []
        ),
        t("e_population", v=fmt(estimand.get("population"))),
        *(
            [t("e_population_described", v=fmt(estimand["population_described"]))]
            if estimand.get("population_described")
            and estimand["population_described"] != estimand.get("population")
            else []
        ),
        t("e_exposure", v=fmt(exposure.get("variable")), contrast=_contrast(exposure)),
        t("e_outcome", v=fmt(outcome.get("variable")), transform=fmt(outcome.get("transform"))),
        t(
            "e_intercurrent",
            strategy=plain(fmt(intercurrent.get("strategy"))),
            note=fmt(intercurrent.get("note")),
        ),
        t(
            "e_measure",
            v=_effect_measure(estimand.get("effect_measure"), estimand.get("summary_measure")),
        ),
        t("e_summary", v=fmt(estimand.get("summary_measure"))),
    ]


def _interpretation_lines(item: dict[str, Any]) -> list[str]:
    rows = [
        [
            plain(row.get("verdict")),
            _condition_words(row.get("condition") or {}),
            row.get("statement"),
            plain(row.get("next_step")),
        ]
        for row in item.get("interpretation") or []
    ]
    if not rows:
        return [t("interpretation_none")]
    return _table([t("th_verdict"), t("th_condition"), t("th_statement"), t("th_next")], rows)


def _direction(direction: Any) -> str:
    """The predicted sign in words, with the rule as the plan holds it."""
    words = {"< 0": "d_negative", "> 0": "d_positive"}.get(str(direction))
    return t(words) if words else fmt(direction)


def _decision_lines(item: dict[str, Any]) -> list[str]:
    rule = item.get("decision_rule") or {}
    if item.get("workbench") and not rule:
        return [t("d_none")]
    if rule.get("sesoi") is None:
        return [
            t("d_alpha", v=fmt(rule.get("alpha"))),
            t("d_no_sesoi"),
            t("d_direction", v=_direction(rule.get("direction"))),
            t("d_metric", v=plain(fmt(rule.get("metric")))),
        ]
    return [
        t("d_alpha", v=fmt(rule.get("alpha"))),
        t("d_sesoi", v=fmt(rule.get("sesoi")), source=fmt(rule.get("sesoi_source"))),
        *([t("d_unit", v=rule["sesoi_unit"])] if rule.get("sesoi_unit") else []),
        *(
            [
                t("d_mde", power=fmt(rule.get("mde_power")), mde=fmt(rule["mde"]))
                + (t("d_mde_smaller") if rule["mde"] > rule["sesoi"] else ".")
            ]
            if rule.get("mde") is not None
            else []
        ),
        t("d_source_kind", v=plain(fmt(rule.get("sesoi_source_kind"))))
        + (t("d_card", v=rule["sesoi_card_id"]) if rule.get("sesoi_card_id") else ""),
        t("d_direction", v=_direction(rule.get("direction"))),
        t("d_metric", v=plain(fmt(rule.get("metric")))),
        *(
            [
                t(
                    "d_unconfirmed_agent"
                    if rule.get("sesoi_source_kind") == "agent"
                    else "d_unconfirmed_convention"
                    if rule.get("sesoi_source_kind") == "convention"
                    else "d_unconfirmed_scale",
                    v=fmt(rule.get("sesoi")),
                )
            ]
            if rule.get("sesoi_unconfirmed")
            else []
        ),
        *(
            t("d_revised", a=fmt(r["from"]), b=fmt(r["to"]))
            + (
                t("d_revised_seen", power=fmt(r["power_seen"]))
                if r.get("power_seen") is not None
                else t("d_revised_blind")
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
        lines.append(t("w_computed_once"))
    elif item.get("second_path") == "covered":
        lines.append(t("w_covered"))
    answer = item.get("first_answer")
    if answer and "estimate" in answer:
        lines.append(
            t(
                "w_first",
                metric=plain(fmt(answer["metric"])),
                estimate=fmt(answer["estimate"]),
                low=fmt(answer["ci_low"]),
                high=fmt(answer["ci_high"]),
                used=fmt(answer["n_used"]),
                rows=fmt(answer["n_rows"]),
            )
        )
    elif answer:
        lines.append(t("w_first_none", reason=fmt(answer.get("reason"))))
    for entry in item.get("tried_designs") or []:
        if "estimate" not in entry:
            continue
        what = (
            t("w_only", columns=", ".join(entry["covariates"]))
            if entry["covariates"]
            else t("w_unadjusted")
        )
        lines.append(
            t(
                "w_tried",
                what=what,
                estimate=fmt(entry["estimate"]),
                low=fmt(entry["ci_low"]),
                high=fmt(entry["ci_high"]),
            )
        )
    return lines


_CLAUSES = re.compile(r"(?<=[;.])\s+")


def for_reader(text: str) -> str:
    """A gap as the researcher reads it: the clauses that name a tool of the agent (how the agent
    would close it) are left out; the first clause, which says what is open, always stays."""
    from logos_experiment_design.tools import TOOL_NAMES  # noqa: PLC0415  (tools import the plan)

    named = re.compile(r"\b(" + "|".join(sorted(TOOL_NAMES, key=len, reverse=True)) + r")\b")
    text = re.sub(r"\s*\([^()]*\)", lambda m: "" if named.search(m.group(0)) else m.group(0), text)
    parts = _CLAUSES.split(text)
    kept = [parts[0], *(p for p in parts[1:] if not named.search(p))]
    return re.sub(r"[;,]\s*$", ".", " ".join(kept).strip())


def _gap_lines(plan: AnalysisPlan) -> list[str]:
    """The parts of a design that are open when it is locked, and the risks the reviewer raised."""
    reviewer = [g for g in plan.open_gaps if g["kind"] == "review_finding_open"]
    undone = [g for g in plan.open_gaps if g["kind"] != "review_finding_open"]
    lines: list[str] = []
    if undone:
        lines += [t("h_undone"), "", *[f"- {for_reader(g['text'])}" for g in undone], ""]
    if reviewer:
        lines += [
            t("h_reviewer"),
            "",
            *[f"- {g['field']}: {g['text']}" for g in reviewer],
            "",
        ]
    return lines


#: How the plan's reading of a threat to validity is said.
_APPLIES_WORDS = {"yes": "applies", "no": "does not apply", "unclear": "may apply"}


def _design_lines(plan: AnalysisPlan) -> list[str]:
    """The study's design among the Writing Bank's, why, and each of its threats to validity as
    the plan read it: whether it applies, on what ground, and the fork of the plan that checks
    it. What the researcher and the reviewer weigh at the lock, before any result is seen."""
    if not (design := (plan.design or {}).get("design")):
        return []
    lines = [
        "## Design and its threats to validity",
        "",
        f"- Design: {design} (Writing Bank {fmt(plan.design.get('release'))}). "
        f"{fmt(plan.design.get('reason'))}",
        "",
    ]
    readings = plan.threat_readings or {}
    if not readings:
        return [*lines, "No threat of the design is read against the plan.", ""]
    lines += _table(
        ["Threat", "Reading", "Ground", "Checked by"],
        [
            [
                tid,
                _APPLIES_WORDS.get(r.get("applies"), r.get("applies")),
                r.get("ground"),
                r.get("fork") or "no fork",
            ]
            for tid, r in sorted(readings.items())
        ],
    )
    return [*lines, ""]


def _robustness_lines(plan: AnalysisPlan, hid: str) -> list[str]:
    entry = plan.robustness.get(hid) or {}
    if not entry:
        return [t("r_none")]
    lines: list[str] = []
    forks = entry.get("forks") or []
    if forks:
        lines += _table(
            [
                t("th_fork"),
                t("th_purpose"),
                t("th_decided_by"),
                t("th_change"),
                t("th_reason"),
                t("th_family"),
            ],
            [
                [
                    plain(fork.get("name")),
                    plain(fork.get("purpose")),
                    plain(fork.get("purpose_by")),
                    fork.get("change"),
                    fork.get("reason") or "",
                    plain((fork.get("program") or {}).get("family")),
                ]
                for fork in forks
            ],
        )
        if any(fork.get(adjustment.COMPARISON) for fork in forks):
            lines += [
                "",
                adjustment.SENTENCE,
                timing_words(
                    bool(entry.get("timing_confirmed")),
                    str(entry.get("timing_source") or ""),
                    entry.get("timing_plan_differs") or (),
                ),
                "",
            ]
    else:
        lines.append(t("r_no_forks"))
    if ceiling := entry.get("claim_ceiling"):
        lines += [ceiling_words(str(ceiling)), ""]
    control = entry.get("negative_control") or {}
    if control.get("variable"):
        lines.append(t("r_control", v=control["variable"], reason=fmt(control.get("reason"))))
    elif control.get("none_reason"):
        lines.append(t("r_no_control", reason=fmt(control.get("none_reason"))))
    else:
        lines.append(t("r_no_control_bare"))
    sensitivity = entry.get("sensitivity")
    lines.append(t("r_sensitivity", v=fmt((sensitivity or {}).get("method"))))
    missing = entry.get("missing_data") or {}
    if any(missing.get(k) for k in ("strategy", "mechanism_note", "anomaly_ids")):
        lines.append(
            t(
                "r_missing",
                strategy=plain(fmt(missing.get("strategy"))),
                note=fmt(missing.get("mechanism_note")),
                anomalies=fmt(missing.get("anomaly_ids")),
            )
        )
    else:
        lines.append(t("r_missing_bare"))
    lines.append(t("r_missing_sensitivity"))
    return lines


def _code_decided_lines(plan: AnalysisPlan) -> list[str]:
    """Every decision code kept without asking the researcher, one line each, with the reason and
    how to reopen it."""
    return [
        t(
            "decided_line",
            hid=hid,
            decision=line["decision"],
            reason=line["reason"],
            reopen=line["reopen"],
        )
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
        return t("fp_old", rate=rate, n=fmt(null.get("permutations")))
    key = "fp_sesoi" if null.get("measured_on") == AT_SESOI else "fp_null"
    return t(key, rate=rate, error=error, n=fmt(null.get("replicates")))


def _diagnosis_lines(diagnosis: dict[str, Any] | None) -> list[str]:
    if not diagnosis:
        return [t("not_diagnosed")]
    twin = diagnosis.get("twin") or {}
    twin_line = t(
        "g_twin",
        releases=fmt(twin.get("releases")),
        n=fmt(twin.get("n")),
        seed=fmt(twin.get("seed")),
    )
    if diagnosis.get("light"):
        return [
            twin_line,
            t("g_golden_sha", v=fmt((diagnosis.get("golden") or {}).get("sha256"))),
            t("g_light"),
        ]
    fidelity = twin.get("fidelity") or {}
    planted = diagnosis.get("planted") or {}
    power = diagnosis.get("power") or {}
    null = diagnosis.get("null") or {}
    closed = diagnosis.get("closed_form")
    golden = diagnosis.get("golden") or {}
    lines = [
        twin_line,
        t(
            "g_fidelity",
            tv=fmt(fidelity.get("marginal_max_tv")),
            corr=fmt(fidelity.get("correlation_max_abs_diff")),
            sd=fmt(fidelity.get("sd_max_rel_diff")),
        ),
        t(
            "g_planted",
            theta=fmt(planted.get("theta")),
            gamma=fmt(planted.get("gamma")),
            mean=fmt(planted.get("mean_estimate")),
            bias=fmt(planted.get("bias")),
            mcse=fmt(planted.get("mcse_bias")),
            coverage=fmt(planted.get("coverage")),
            reps=fmt(planted.get("reps")),
        ),
        f"- {false_positive_words(null)}",
        t(
            "g_power",
            sesoi=fmt(diagnosis.get("sesoi")),
            value=fmt(power.get("value")),
            mcse=fmt(power.get("mcse")),
            reps=fmt(power.get("reps")),
            n=fmt(power.get("n")),
        ),
    ]
    if closed:
        lines.append(
            t("g_closed", calculator=fmt(closed.get("calculator")), power=fmt(closed.get("power")))
        )
    sensitivity = diagnosis.get("sesoi_sensitivity")
    if sensitivity:
        points = "; ".join(
            t(
                "g_point",
                sesoi=fmt(p.get("sesoi")),
                std=fmt(p.get("standardized_sesoi")),
                power=fmt(p.get("power")),
            )
            for p in sensitivity.get("points") or []
        )
        lines.append(
            t(
                "g_sensitivity",
                calculator=fmt(sensitivity.get("calculator")),
                sd=fmt(sensitivity.get("sd")),
                points=points,
            )
        )
    lines.append(t("g_golden_hash", v=fmt(golden.get("sha256"))))
    split = diagnosis.get("split") or {}
    if split:
        lines.append(
            t(
                "g_split",
                kind=plain(fmt(split.get("kind"))),
                n=fmt(split.get("n_confirmation")),
                agrees=fmt(split.get("agrees")),
                reason=fmt(split.get("reason")),
            )
        )
    if diagnosis.get("stopped_by_time_cap"):
        lines.append(t("g_capped"))
    return lines


def _external_lines(plan: AnalysisPlan) -> list[str]:
    external = plan.external_validation
    if not external:
        return [t("x_none")]
    lines: list[str] = []
    for hid in sorted(external):
        entry = external[hid]
        mapping = ", ".join(
            f"{key} -> {value}" for key, value in sorted((entry.get("column_map") or {}).items())
        )
        lines.append(
            t(
                "x_line",
                hid=hid,
                source=fmt(entry.get("source_id")),
                mapping=mapping or t("none"),
                when=fmt(entry.get("when")),
            )
            + (
                t("x_unadjusted", v=fmt(entry["unadjusted_for"]))
                if entry.get("unadjusted_for")
                else ""
            )
        )
    return lines


def _figure_lines(plan: AnalysisPlan) -> list[str]:
    if not plan.figure_slots:
        return [t("f_none")]
    return _table(
        [
            t("th_id"),
            t("th_placement"),
            t("th_chart"),
            t("th_question"),
            t("th_standard"),
            t("th_source"),
        ],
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
        return [t("fam_none")]
    return [
        t("fam_alpha", v=fmt(structure.get("alpha"))),
        t("fam_secondary_alpha", v=fmt(structure.get("secondary_power_alpha"))),
        t("fam_primary", v=fmt(structure.get("primary"))),
        t("fam_order", v=fmt(structure.get("order"))),
        t("fam_gate", v=fmt(structure.get("gatekeeping"))),
        t("fam_correction", v=fmt(structure.get("secondary_correction"))),
        t("fam_rule", v=fmt(structure.get("rule"))),
    ]


def _prior_lines(plan: AnalysisPlan) -> list[str]:
    """What the researcher said they have already seen of the data; every hypothesis item holds
    the same reply."""
    items = _hypotheses(plan)
    prior = (items[0].get("prior_knowledge") if items else None) or {}
    status = prior.get("status")
    if status == "recorded":
        return [t("prior_recorded", text=prior["text"])]
    if status == "none_seen":
        return [t("prior_none_seen")]
    return [t("prior_not_recorded", why=prior.get("reason") or t("prior_no_reply"))]


def aside_lines(item: dict[str, Any]) -> str:
    """One hypothesis the plan leaves out, as a limitation with its reason."""
    failure = item["failure"]
    how = (
        t("aside_ok")
        if failure == "ok"
        else t("aside_unfinished")
        if failure == "not_diagnosed"
        else t("aside_other", failure=failure)
    )
    line = t("aside_line", id=item["id"], how=how, reason=item["reason"])
    if item.get("was_primary"):
        line += t("aside_primary", new=item["new_primary"])
    return line


def _aside_lines(plan: AnalysisPlan) -> list[str]:
    """The hypotheses of the set that the plan leaves out, each as a limitation with its reason."""
    lines = []
    for item in plan.set_aside:
        lines.append(aside_lines(item))
    return [*lines, ""] if lines else []


def _pins(plan: AnalysisPlan) -> list[str]:
    return [f"- {key}: {value}" for key, value in sorted(plan.pinned.items())] or [t("pins_none")]


def _finish(lines: list[str]) -> str:
    return "\n".join(lines).rstrip("\n") + "\n"


def _reasoned_lines(plan: AnalysisPlan, hid: str) -> list[str]:
    """The design choices of ``hid`` as the records in force hold them, each with who decided and
    the reason in that decider's own words: nothing here is written by code but the labels."""
    found = []
    for kind in (ADJUSTMENT_SET, FAMILY, EXPOSURE_FORM):
        record = in_force(plan.decisions, kind, hid)
        if record is None:
            continue
        if kind == ADJUSTMENT_SET and record.by != "code" and record.stage == "experiment_design":
            continue  # the covariates lines state this set, its reason and each column's order
        value = record.value
        shown = (", ".join(map(str, value)) or t("none")) if isinstance(value, list) else fmt(value)
        found.append(
            t(
                "reasoned" if str(record.reason or "").strip() else "reasoned_bare",
                kind=plain(kind),
                shown=plain(shown) if kind == FAMILY else shown,
                by=plain(record.by),
                status=plain(record.status),
                reason=fmt(record.reason),
            )
        )
    return found


def _unit_how(u: dict[str, Any]) -> str:
    if u["how"] == "excludes":
        return t("hy_unit_excludes")
    if u["how"] == "keeps":
        return t("hy_unit_keeps", reason=u["reason"])
    return t("hy_unit_nothing")


def _population_limit(r: dict[str, Any]) -> str:
    why = r.get("why")
    key = (
        "hy_pop_unconfirmed"
        if why == "unconfirmed"
        else "hy_pop_not_filtered"
        if why == "not_filtered"
        else "hy_pop_no_levels"
    )
    return t(key, requirement=r["requirement"], column=r["column"])


def render_sap(plan: AnalysisPlan, lang: str = "en") -> str:
    """The plan as markdown in the language ``lang`` (``vi``, else English). A ``{{ref:...}}``
    mark names a number the execution stage fills; the plan as written says so in its place."""
    known = _known_refs(plan)
    with language(lang):
        return _REF.sub(
            lambda m: known.get(m.group(0)) or t("computed_after_lock"), _render_sap(plan)
        )


def _known_refs(plan: AnalysisPlan) -> dict[str, str]:
    """The marks whose value the plan already fixes: the SESOI of each hypothesis is set before
    the lock, so the plan states it; every result is computed after the lock."""
    found = {}
    for item in _hypotheses(plan):
        sesoi = (item.get("decision_rule") or {}).get("sesoi")
        if isinstance(sesoi, int | float):
            found["{{ref:" + f"{item['id']}.sesoi" + "}}"] = fmt(float(sesoi))
    return found


def _render_sap(plan: AnalysisPlan) -> str:
    out: list[str] = [
        t("h_plan"),
        "",
        t("plan_version", id=plan.id, version=plan.version),
        "",
        t("h_pinned"),
        "",
        *_pins(plan),
        "",
        t("h_data"),
        "",
    ]
    rows: list[list[Any]] = []
    for item in _hypotheses(plan):
        diagnosis = _diagnosis(plan, item["id"]) or {}
        # the rows the split drew are the run's; a diagnosis's count is the size of its twin
        split = plan.design_diagnosis.get("split") or diagnosis.get("split") or {}
        rows.append(
            [
                item["id"],
                (item.get("program") or {}).get("rows"),
                plain(split["kind"]) if split.get("kind") else t("not_diagnosed"),
                split.get("n_confirmation"),
            ]
        )
    out += _table(
        [t("th_hypothesis"), t("th_rows_used"), t("th_split_kind"), t("th_confirmation")], rows
    )
    out += ["", *_prior_lines(plan)]
    out += ["", t("h_hypotheses"), ""]
    out += _aside_lines(plan)
    for item in _hypotheses(plan):
        hid = item["id"]
        program = item.get("program") or {}
        out += [
            f"### {hid}: {item.get('statement', '')}",
            "",
            t("hy_claim", v=plain(fmt(item.get("claim_type")))),
            t("hy_role", v=plain(fmt(item.get("role")))),
            t(
                "hy_label",
                label=plain(fmt(item.get("label"))),
                reason=fmt(item.get("label_reason")),
                scope=t("label_scope"),
            ),
            *[t("hy_label_limit", v=limit) for limit in _label_limits(plan, hid)],
            *_reasoned_lines(plan, hid),
            *_workbench_lines(item),
            *[
                t("hy_tail", name=name, reason=reason)
                for name, reason in sorted((item.get("tail_choices") or {}).items())
            ],
            *[
                t("hy_waived", name=name, reason=reason)
                for name, reason in sorted((item.get("waived_covariates") or {}).items())
            ],
            *[
                t("hy_added", name=name, reason=reason)
                for name, reason in sorted((item.get("added_covariates") or {}).items())
            ],
            *[t("hy_covariates", v=text) for text in item.get("covariate_notes") or []],
            *collinearity.plan_lines(item),
            *[
                t(
                    "hy_unit",
                    column=u["column"],
                    by=u["by"],
                    levels=", ".join(u["levels"]),
                    how=_unit_how(u),
                )
                for u in item.get("unit_limitations") or []
            ],
            *[
                t(
                    "hy_break",
                    column=b["column"],
                    by=b["by"],
                    cut=f"{b['cut']:.0f}",
                    how=t(
                        "hy_break_handled" if b["how"] == "handled" else "hy_break_kept", by=b["by"]
                    ),
                )
                for b in item.get("break_limitations") or []
            ],
            *[
                t(
                    "hy_outcome_req_compared"
                    if (item.get("speaks_for") or {}).get("outcome_comparison")
                    else "hy_outcome_req",
                    column=r["column"],
                    what=r["what"],
                )
                for r in item.get("outcome_requirements") or []
            ],
            *[
                t("hy_floor", share=fmt(r["share"]), column=r["column"], end=r["end"])
                for r in item.get("floor_ceiling_limitations") or []
            ],
            *[
                t("hy_outcome_issue", column=r["column"], text=r["text"])
                for r in item.get("outcome_data_issues") or []
            ],
            *[
                t(
                    "hy_sensitivity",
                    id=r["id"],
                    kind=plain(r["kind"]),
                    column=r["column"],
                    reason=r["reason"],
                )
                for r in item.get("sensitivity_requests") or []
            ],
            # what the result speaks for, stated by code from the program
            *(
                [t("hy_speaks_for", v=item["speaks_for"]["words"])]
                if item.get("speaks_for")
                else []
            ),
            *[_population_limit(r) for r in item.get("population_limitations") or []],
            "",
            t("h_estimand"),
            "",
            *_estimand_lines(item.get("estimand") or {}),
            "",
            t("h_protocol"),
            "",
            *_protocol_lines(item),
            "",
            t("h_dag"),
            "",
            *_dag_lines(item.get("dag")),
            "",
            t("h_program"),
            "",
            *_program_lines(program),
            "",
            t("h_decision"),
            "",
            *_decision_lines(item),
            "",
            t("h_interpretation"),
            "",
            *_interpretation_lines(item),
            "",
        ]
    out += [t("h_family"), "", *_family_lines(plan), "", t("h_robustness"), ""]
    for item in _hypotheses(plan):
        out += [f"### {item['id']}", "", *_robustness_lines(plan, item["id"]), ""]
    out += _design_lines(plan)
    if decided := _code_decided_lines(plan):
        out += [t("h_decided"), "", *decided, ""]
    out += [t("h_diagnosis"), ""]
    for item in _hypotheses(plan):
        out += [f"### {item['id']}", "", *_diagnosis_lines(_diagnosis(plan, item["id"])), ""]
    out += [
        t("h_external"),
        "",
        *_external_lines(plan),
        "",
        t("h_figures"),
        "",
        *_figure_lines(plan),
        "",
        *_gap_lines(plan),
        t("h_deviations"),
        "",
        t("deviations"),
    ]
    return _finish(out)

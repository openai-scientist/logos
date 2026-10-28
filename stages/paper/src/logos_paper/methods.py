"""The Methods section, written by code from the locked plan, the lock, the snapshot and the
bundle. Every sentence states what the plan fixed or what code ran, so the methods of the paper
cannot differ from the analysis that produced its numbers. Numbers are fact tokens."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from logos_contract.handoff import AnalysisPlan, DatasetSnapshot, EvidenceBundle

from logos_paper.document import Block
from logos_paper.facts import Fact

_FAMILIES = {
    "linear_regression": "ordinary least squares linear regression",
    "logistic_regression": "logistic regression",
    "rank_difference": "an unadjusted rank-based comparison of two groups",
}
_METRICS = {
    "linear_coefficient": "the regression coefficient of the exposure contrast",
    "a12_minus_half": "the Vargha-Delaney probability of superiority minus one half",
    "cramers_v": "Cramer's V",
}
_TRANSFORMS = {
    "scale_mean": "scored as the mean of its answer scale",
    "log": "transformed to the natural logarithm",
}


_ATTRIBUTES = {
    "cross_section": "cross-sectional",
    "self_report": "self-reported answers",
    "self_selected": "self-selected",
}


def _attribute(value: str | None, missing: str) -> str:
    return _ATTRIBUTES.get(value or "", _words(value)) or missing


def _text(*parts: str) -> str:
    return " ".join(" ".join(parts).split())


def _p(anchor: str, *parts: str) -> Block:
    return Block(kind="paragraph", anchor=anchor, text=_text(*parts))


def _h(anchor: str, text: str, level: int = 2) -> Block:
    return Block(kind="heading", anchor=anchor, level=level, text=text)


def _words(value: str | None) -> str:
    return (value or "").replace("_", " ")


def _list(items: list[str], last: str = "and") -> str:
    items = [i for i in items if i]
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + f" {last} " + items[-1]


def _ref(facts: Mapping[str, Fact], fact_id: str, missing: str = "not recorded") -> str:
    return "{{ref:" + fact_id + "}}" if fact_id in facts else missing


def quoted(value: Any) -> str:
    return f"“{value}”"


def filter_text(rule: Mapping[str, Any], fact_id: str) -> str:
    """One population filter of a program in words; its bounds print the facts
    ``<fact_id>.min`` and ``<fact_id>.max``."""
    variable = rule.get("variable", "")
    if rule.get("levels"):
        return f"{variable} is {_list([quoted(v) for v in rule['levels']], 'or')}"
    bounds = []
    if rule.get("min") is not None:
        bounds.append("at least {{ref:" + fact_id + ".min}}")
    if rule.get("max") is not None:
        bounds.append("at most {{ref:" + fact_id + ".max}}")
    return f"{variable} is {' and '.join(bounds)}" if bounds else f"{variable} is answered"


def _meaning(meanings: Mapping[str, Mapping[str, Any]], column: str) -> str:
    meaning = (meanings.get(column) or {}).get("meaning") or "no meaning recorded"
    return meaning.rstrip(".")


def _source(snapshot: DatasetSnapshot, role: str) -> dict[str, Any] | None:
    return next((s for s in snapshot.sources if s.get("role") == role), None)


def dag_slot(plan: AnalysisPlan, hid: str) -> str:
    for slot in plan.figure_slots:
        if slot.get("chart_key") == "dag" and slot.get("hypothesis_id") == hid:
            return slot["id"]
    return ""


def columns_used(plan: AnalysisPlan) -> list[str]:
    found: set[str] = set()
    for hypothesis in plan.hypotheses:
        program = hypothesis["program"]
        found |= {*program["exposure"], *program["outcome"], *program.get("covariates", [])}
    return sorted(found)


def methods_blocks(
    plan: AnalysisPlan,
    snapshot: DatasetSnapshot,
    bundle: EvidenceBundle,
    facts: Mapping[str, Fact],
    figures: set[str] | frozenset[str] = frozenset(),
) -> list[Block]:
    """``figures`` are the slot ids of the figures the pack holds; text points only at those."""
    meanings = {row["column"]: row for row in snapshot.dictionary}
    primary = _source(snapshot, "primary") or {}
    attributes = primary.get("attributes") or {}
    blocks: list[Block] = [_h("methods", "Methods", 1)]
    blocks += _design(attributes, facts)
    blocks += _setting(snapshot, primary, facts)
    blocks += _participants(plan, snapshot, facts)
    blocks += _variables(plan, bundle, meanings, figures)
    blocks += _measurement(plan, meanings)
    blocks += _bias()
    blocks += _size(plan, facts)
    blocks += _quantitative(plan, meanings)
    blocks += _statistics(plan, facts)
    if bundle.tried_ledger:
        blocks += _subgroups(facts)
    blocks += _missing(plan)
    blocks += _sampling(attributes)
    blocks += _sensitivity(plan, facts)
    blocks += _access(primary)
    blocks += [_h("methods.cleaning", "Data cleaning"), _p("methods.cleaning", _cleaning(snapshot))]
    return blocks


def _design(attributes: Mapping[str, Any], facts: Mapping[str, Fact]) -> list[Block]:
    design = _attribute(attributes.get("design"), "observational")
    measurement = _attribute(attributes.get("measurement"), "measurement not recorded")
    sampling = _attribute(attributes.get("sampling"), "sampling not recorded")
    return [
        _h("methods.design", "Study design"),
        _p(
            "methods.design",
            f"This is a {design} analysis of secondary survey data ({measurement}; {sampling}",
            "sample). The exposures were not assigned by the researchers. The analysis followed a",
            "statistical analysis plan that fixed the estimand, the model, the decision rule and",
            "the interpretation of every possible result of each hypothesis. The plan was locked",
            f"on {_ref(facts, 'lock.at')} (plan hash {_ref(facts, 'lock.spec_hash')}) before any",
            "confirmatory estimate was computed. Each confirmatory and robustness result was",
            "posted to a sealed envelope as it was computed, and all were opened together on",
            f"{_ref(facts, 'unseal.at')}, after the last confirmatory computation",
            f"({_ref(facts, 'unseal.last_confirmatory_at')}). Code then read the verdict of each",
            "hypothesis from its locked interpretation table.",
        ),
    ]


def _setting(
    snapshot: DatasetSnapshot, primary: Mapping[str, Any], facts: Mapping[str, Fact]
) -> list[Block]:
    parts = [
        f"The primary source is the survey file {primary.get('filename', '')}, with",
        f"{_ref(facts, 'data.rows')} responses and {_ref(facts, 'data.columns')} questions (file",
        f"hash {_ref(facts, 'primary.sha256')}). The dataset snapshot records the survey edition",
        "of the file but no dates of recruitment or data collection.",
    ]
    validation = _source(snapshot, "validation")
    if validation:
        licence = validation.get("licence") or "licence not recorded"
        parts += [
            f"An independent validation source, {validation.get('filename', '')}, holds",
            f"{_ref(facts, 'validation.rows')} responses of other respondents ({licence}; file",
            f"hash {_ref(facts, 'validation.sha256')}). Its questions were mapped to those of the",
            "primary source by the harmonisation table of the snapshot.",
        ]
    return [_h("methods.setting", "Setting and data source"), _p("methods.setting", *parts)]


def _participants(
    plan: AnalysisPlan, snapshot: DatasetSnapshot, facts: Mapping[str, Fact]
) -> list[Block]:
    parts = [
        "Before the analysis, code split the rows at random into a confirmation part",
        f"({_ref(facts, 'split.confirmation')} rows) and a reserve part",
        f"({_ref(facts, 'split.reserve')} rows) held back for confirming exploratory findings",
        f"(split digest {_ref(facts, 'lock.split_digest')}).",
    ]
    if (snapshot.split or {}).get("kind") == "three_way":
        parts.append(f"A third part ({_ref(facts, 'split.exploration')} rows) served exploration.")
    parts.append("All confirmatory analyses used the confirmation part only.")
    blocks = [_h("methods.participants", "Participants"), _p("methods.participants", *parts)]
    for hypothesis in plan.hypotheses:
        filters = _list(
            [
                filter_text(f, f"{hypothesis['id']}.population.{i}")
                for i, f in enumerate(hypothesis["program"].get("population") or [])
            ]
        )
        population = (hypothesis.get("estimand") or {}).get("population") or "eligible respondents"
        blocks.append(
            _p(
                "methods.participants",
                f"{hypothesis['id']} concerns {population[0].lower() + population[1:]}.",
                f"A response was eligible when {filters or 'it was answered'}, and it was",
                "analysed when every variable of the model was answered (complete cases).",
                *[
                    f"The plan records a requirement on the outcome ({r.get('what')}) that the "
                    "program did not apply as a filter; every answered value was analysed."
                    for r in hypothesis.get("outcome_requirements") or []
                ],
            )
        )
    blocks.append(
        _p(
            "methods.participants",
            "Eligibility used the respondents' own answers to the survey questions named above;",
            "no algorithm or code list was involved, and no validation study of these answers as",
            "selection criteria exists.",
        )
    )
    return blocks


def _variables(
    plan: AnalysisPlan,
    bundle: EvidenceBundle,
    meanings: Mapping[str, Mapping[str, Any]],
    figures: set[str] | frozenset[str],
) -> list[Block]:
    blocks = [_h("methods.variables", "Variables")]
    for hypothesis in plan.hypotheses:
        program = hypothesis["program"]
        estimand = hypothesis.get("estimand") or {}
        exposure = (estimand.get("exposure") or {}).get("variable") or _list(program["exposure"])
        contrast = (estimand.get("exposure") or {}).get("contrast") or []
        outcome = (estimand.get("outcome") or {}).get("variable") or _list(program["outcome"])
        adjustment = (hypothesis.get("dag") or {}).get("adjustment_set") or program.get(
            "covariates"
        )
        measure = (estimand.get("summary_measure") or "effect measure of the plan").rstrip(".")
        parts = [
            f"{hypothesis['id']} ({hypothesis.get('role', '')}, {hypothesis.get('label', '')}):",
            hypothesis.get("statement", ""),
            f"The exposure is {exposure} ({_meaning(meanings, exposure)})",
        ]
        reference = program.get("reference_level")
        others = [c for c in contrast if c != reference]
        if reference and others:
            parts[-1] += (
                f", contrasting {_list([quoted(c) for c in others])} with the reference level "
                f"{quoted(reference)}"
            )
        parts[-1] += "."
        parts.append(f"The outcome is {outcome} ({_meaning(meanings, outcome)}).")
        parts.append(f"The estimand is the {measure[0].lower() + measure[1:]}.")
        if adjustment:
            slot = dag_slot(plan, hypothesis["id"])
            where = f" ({{{{fig:{slot}}}}})" if slot in figures else ""
            parts.append(
                f"The adjustment set, chosen from the causal diagram of the plan{where}, is "
                f"{_list(list(adjustment))}."
            )
        else:
            parts.append("The model has no adjustment covariates.")
        blocks.append(_p("methods.variables", *parts))
    controls = []
    for hid, robustness in sorted(plan.robustness.items()):
        control = (robustness or {}).get("negative_control") or {}
        if control.get("variable"):
            reason = (control.get("reason") or "").rstrip(".")
            controls.append(f"{control['variable']} for {hid} ({reason})")
    if controls:
        blocks.append(
            _p(
                "methods.variables",
                "Negative control outcomes, which the exposure should not affect, were",
                _list(controls) + ".",
            )
        )
    modifiers = sorted(
        {
            m
            for entry in bundle.tried_ledger
            for m in (entry.get("arguments") or {}).get("modifiers") or []
        }
    )
    if modifiers:
        blocks.append(
            _p(
                "methods.variables",
                f"Effect modifiers were examined only in the exploration: {_list(modifiers)}.",
            )
        )
    return blocks


def _measurement(plan: AnalysisPlan, meanings: Mapping[str, Mapping[str, Any]]) -> list[Block]:
    units = [
        f"{c} ({meanings[c]['unit']})"
        for c in columns_used(plan)
        if c in meanings and meanings[c].get("unit") not in (None, "", "Not applicable")
    ]
    return [
        _h("methods.measurement", "Data sources and measurement"),
        _p(
            "methods.measurement",
            "Every variable is a self-reported answer to the survey questionnaire; all",
            "respondents answered the same questionnaire, so the exposure groups were assessed",
            "in the same way.",
            ("Units: " + _list(units) + ".") if units else "",
            "The meaning, type and unit of each variable come from the data dictionary of the",
            "snapshot, where each attribute is marked with its source (the researcher, code or a",
            "model). The variables and their transformations are listed in {{tab:S1}}.",
        ),
    ]


def _bias() -> list[Block]:
    return [
        _h("methods.bias", "Bias"),
        _p(
            "methods.bias",
            "The plan, the models and the interpretation tables were locked before any",
            "confirmatory estimate existed, and every confirmatory result stayed sealed until all",
            "of them were computed, so no analysis choice could follow a result. Confounding was",
            "addressed by the adjustment set of each causal diagram and probed with a negative",
            "control outcome; for a causal claim, the confounding E-value bounds the strength an",
            "unmeasured confounder would need. Multiplicity was controlled by gatekeeping",
            "(below). Exploratory findings could only be confirmed on the reserve rows, which no",
            "earlier analysis had touched.",
        ),
    ]


def _size(plan: AnalysisPlan, facts: Mapping[str, Fact]) -> list[Block]:
    parts = []
    for hypothesis in plan.hypotheses:
        hid = hypothesis["id"]
        if f"{hid}.power" in facts:
            parts.append(
                _text(
                    f"{hid} had a simulated power of {_ref(facts, hid + '.power')} at its",
                    f"smallest effect of interest ({_ref(facts, hid + '.sesoi')}) with",
                    f"{_ref(facts, hid + '.power_n')} rows, a false-positive rate of",
                    f"{_ref(facts, hid + '.false_positive_rate')} under permuted outcomes and an",
                    f"interval coverage of {_ref(facts, hid + '.coverage')}",
                )
            )
    diagnosis = "; ".join(parts) + "." if parts else "no diagnosis was recorded."
    return [
        _h("methods.size", "Study size"),
        _p(
            "methods.size",
            "The study size was set by the available responses, not chosen. Before the lock, a",
            "design diagnosis simulated each program on a synthetic twin of the data, built from",
            "released aggregates only:",
            diagnosis,
        ),
    ]


def _quantitative(plan: AnalysisPlan, meanings: Mapping[str, Mapping[str, Any]]) -> list[Block]:
    handled = []
    for hypothesis in plan.hypotheses:
        for transform in hypothesis["program"].get("transforms") or []:
            words = _TRANSFORMS.get(transform.get("kind"), _words(transform.get("kind")))
            into = f" (as {transform['into']})" if transform.get("into") else ""
            handled.append(
                f"{_list(transform.get('variables') or [])} was {words}{into} in {hypothesis['id']}"
            )
    used = columns_used(plan)
    numeric = [c for c in used if (meanings.get(c) or {}).get("measure") == "scale"]
    categorical = [
        c for c in used if (meanings.get(c) or {}).get("measure") in ("nominal", "ordinal")
    ]
    parts = []
    if handled:
        parts.append(_list(list(dict.fromkeys(handled))) + ".")
    if numeric:
        parts.append(f"Numeric variables entered the models as they were ({_list(numeric)}).")
    if categorical:
        parts.append(
            "Categorical variables entered as indicator variables against a reference level "
            f"({_list(categorical)})."
        )
    parts.append("No continuous variable was cut into categories.")
    return [
        _h("methods.quantitative", "Quantitative variables"),
        _p("methods.quantitative", *parts),
    ]


def _statistics(plan: AnalysisPlan, facts: Mapping[str, Fact]) -> list[Block]:
    blocks = [_h("methods.statistics", "Statistical methods")]
    for hypothesis in plan.hypotheses:
        program = hypothesis["program"]
        rule = hypothesis.get("decision_rule") or {}
        hid = hypothesis["id"]
        model = _FAMILIES.get(program["family"], _words(program["family"]))
        metric = _METRICS.get(rule.get("metric") or "", _words(rule.get("metric")))
        source = (rule.get("sesoi_source") or "source not recorded").rstrip(".")
        blocks.append(
            _p(
                "methods.statistics",
                f"{hid} was estimated by {model}; the effect measure is {metric}, reported with",
                f"its {_ref(facts, 'ci_level')} confidence interval. Its smallest effect size of",
                f"interest is {_ref(facts, hid + '.sesoi')} ({source[0].lower() + source[1:]}).",
                "A permutation test with",
                f"{_ref(facts, hid + '.permutations', 'a fixed number of')} outcome permutations",
                "checked the model p value.",
            )
        )
    family = plan.family_structure or {}
    blocks.append(
        _p(
            "methods.statistics",
            "Each verdict (supported, trivial, contradicted, equivalent, inconclusive or not",
            "computed) is the first row of the hypothesis's locked interpretation table whose",
            "conditions hold: whether the p value is below its adjusted level, the sign of the",
            f"estimate against the prediction, and whether the {_ref(facts, 'ci_level')} interval",
            f"(for equivalence, the {_ref(facts, 'ci90_level')} interval) lies inside the margin",
            "of the smallest effect of interest.",
            family.get("rule", ""),
            f"The family-wise level is {_ref(facts, 'alpha')}. The evidence grade of a verdict",
            "starts at four points and loses one for observational data, one for an exploratory",
            "label and one for each warning flag: a robustness fork with another verdict, a bad",
            "model diagnostic, a negative control associated with the exposure, or a permutation",
            "p value that disagrees with the model.",
        )
    )
    return blocks


def _subgroups(facts: Mapping[str, Fact]) -> list[Block]:
    return [
        _h("methods.subgroups", "Subgroups and interactions"),
        _p(
            "methods.subgroups",
            "Subgroups were examined only after the results were unsealed, as labelled",
            "exploration. Each procedure scanned the interaction of the exposure with the levels",
            "of candidate modifiers and compared its largest standardised interaction with a noise",
            "bar: what the same scan finds at the top of its permutation distribution when the",
            "outcome carries no signal ({{tab:S2}} lists the permutations of each procedure). A",
            "scan above its bar could only become a candidate, tested once on the reserve rows",
            "with a Bonferroni correction over the most candidates a run may propose. Every",
            f"procedure run is reported ({_ref(facts, 'explore.procedures')} procedures).",
        ),
    ]


def _missing(plan: AnalysisPlan) -> list[Block]:
    """The plan's note on the missing-data mechanism of each hypothesis, quoted as the plan's."""
    by_note: dict[str, list[str]] = {}
    for hid, robustness in plan.robustness.items():
        note = ((robustness or {}).get("missing_data") or {}).get("mechanism_note", "")
        if note.strip():
            by_note.setdefault(note.strip(), []).append(hid)
    notes = [
        f"The plan notes for {_list(sorted(hids))}: {quoted(note)}"
        for note, hids in sorted(by_note.items(), key=lambda item: sorted(item[1]))
    ]
    return [
        _h("methods.missing", "Missing data"),
        _p(
            "methods.missing",
            "Each analysis used complete cases: a response missing any variable of its model was",
            "excluded. The numbers missing per variable are in {{tab:S3}}.",
            *notes,
        ),
    ]


def _sampling(attributes: Mapping[str, Any]) -> list[Block]:
    sampling = _attribute(attributes.get("sampling"), "non-probability")
    return [
        _h("methods.sampling", "Sampling strategy"),
        _p(
            "methods.sampling",
            f"The respondents form a {sampling} sample of the survey's audience. No sampling",
            "weights exist, so all analyses are unweighted and describe the respondents, not a",
            "defined population.",
        ),
    ]


def _sensitivity(plan: AnalysisPlan, facts: Mapping[str, Fact]) -> list[Block]:
    items: list[str] = []
    for hid, robustness in sorted(plan.robustness.items()):
        for fork in (robustness or {}).get("forks") or []:
            change = (fork.get("change") or "").rstrip(".")
            items.append(
                f"{hid} was refit as the declared fork {quoted(fork.get('name'))}: {change}"
            )
        if ((robustness or {}).get("sensitivity") or {}).get("method") == "confounding_evalue":
            items.append(
                f"The confounding E-value of {hid} states how strongly an unmeasured confounder "
                "would need to be associated with both exposure and outcome to explain the "
                "estimate away"
            )
    for hid, external in sorted((plan.external_validation or {}).items()):
        if external:
            missing = external.get("unadjusted_for") or []
            without = (
                f", without the adjustment for {_list(missing)}, which the validation source lacks"
                if missing
                else ""
            )
            items.append(
                f"{hid} was re-estimated on the validation source with harmonised questions"
                + without
            )
    items.append(
        "Every program was rerun from its locked code and its result hash compared with the "
        f"published one ({_ref(facts, 'replicator.entries')} programs)"
    )
    return [
        _h("methods.sensitivity", "Sensitivity analyses"),
        Block(kind="list", anchor="methods.sensitivity", items=[i + "." for i in items]),
    ]


def _access(primary: Mapping[str, Any]) -> list[Block]:
    where = "on their own machine" if primary.get("location") == "local" else "on the platform"
    return [
        _h("methods.access", "Data access"),
        _p(
            "methods.access",
            f"The researchers held the full primary file {where}. Analysis code reached its rows",
            "only through isolated jobs that returned aggregates; cells below the disclosure",
            "threshold were suppressed, and no language model saw a data row. No records of two",
            "databases were linked.",
        ),
    ]


def _cleaning(snapshot: DatasetSnapshot) -> str:
    recipe = snapshot.cleaning_recipe or {}
    steps = recipe.get("steps") or []
    if steps:
        named = [_words(s.get("what") or s.get("kind") or "a step") for s in steps]
        text = "The cleaning recipe of the snapshot applied these steps, each tied to an "
        text += "anomaly: " + _list(named) + "."
    else:
        text = "No cleaning step changed the data: the cleaning recipe of the snapshot is empty."
    if recipe.get("replayed_hash") and recipe.get("replayed_hash") == recipe.get("hash"):
        text += " Replaying the recipe on the source gave the recorded hash."
    for requirement in recipe.get("plan_requirements") or []:
        reason = (requirement.get("reason") or "").rstrip(".")
        text += (
            f" An anomaly of {requirement.get('column')} was not cleaned but handed to the plan "
            f"as a requirement ({reason})."
        )
    return text

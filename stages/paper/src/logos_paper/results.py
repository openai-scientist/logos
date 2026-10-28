"""The Results section blocks that code writes: participant flow, missing data, the main results
table with the verdict statement of each hypothesis, and the other analyses. The Scribe's
narrative goes between the table and the statements.

The verdict comes from the bundle; the statement is this module's own wording of it, in the
words of an association: the locked interpretation rows are the plan's, and they may speak of an
effect that observational data cannot show."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from logos_contract.handoff import AnalysisPlan, EvidenceBundle

from logos_paper.document import Block, Table
from logos_paper.facts import Fact
from logos_paper.methods import _h, _list, _p, _ref, _text, quoted
from logos_paper.tokens import sentences

_EMPTY = "not computed"
#: The measure of an estimate in a table cell.
MEASURES = {
    "linear_coefficient": "regression coefficient",
    "a12_minus_half": "probability of superiority minus one half",
    "cramers_v": "Cramer's V",
}
_KINDS = {
    "fork": "declared fork",
    "validation": "external validation",
    "negative_control": "negative control outcome",
}


def tagged(text: str, claim: str) -> str:
    """``text`` with the claim token at the start of every sentence that lacks it: each sentence
    of a verdict statement states the result of its claim."""
    token = "{{claim:" + claim + "}}"
    return " ".join(
        s.text if token in s.text else token + s.text for s in sentences(" ".join(text.split()))
    )


def _cell(facts: Mapping[str, Fact], fact_id: str) -> str:
    return _ref(facts, fact_id, _EMPTY)


def _main_steps(bundle: EvidenceBundle) -> dict[str, list[dict[str, Any]]]:
    for figure in bundle.tables_and_figures:
        if figure.get("chart_key") == "flow_diagram":
            return (figure.get("data") or {}).get("programs") or {}
    return {}


def unadjusted_fork(plan: AnalysisPlan, hid: str) -> str | None:
    """The experiment id of the fork of ``hid`` that drops every covariate and keeps the model
    family, so its estimate is on the scale of the main one; None when the plan has none."""
    hypothesis = next((h for h in plan.hypotheses if h["id"] == hid), None)
    family = (hypothesis or {}).get("program", {}).get("family")
    for fork in (plan.robustness.get(hid) or {}).get("forks") or []:
        program = fork.get("program") or {}
        if (
            not program.get("covariates")
            and program.get("experiment_id")
            and program.get("family") == family
        ):
            return program["experiment_id"]
    return None


#: What the gate of a hypothesis did, in words that state no verdict of its own: the sentence
#: carries the claim of the hypothesis, so a verdict word here would be checked against it.
_GATES = {
    "primary": "It is the primary hypothesis, tested at its own alpha.",
    "open": "Gatekeeping opened this test because the primary hypothesis passed its test, and Holm "
    "adjusted its p value.",
    "closed": "Gatekeeping closed this test because the primary hypothesis did not pass its test, "
    "so its p value was not adjusted.",
}


def results_blocks(
    plan: AnalysisPlan, bundle: EvidenceBundle, facts: Mapping[str, Fact], main_figures: list[str]
) -> list[Block]:
    """``main_figures`` are the slot ids of the main figures, in plan order."""
    blocks: list[Block] = [_h("results", "Results", 1)]
    blocks += _participants(plan, bundle, facts, main_figures)
    blocks += _descriptive(plan, bundle, facts)
    blocks += [
        _h("results.main", "Main results"),
        _p(
            "results.main",
            "{{tab:T1}} gives the estimate, interval, p values and verdict of every",
            "prespecified hypothesis.",
        ),
        Block(kind="table", anchor="results.main", ref="T1"),
        Block(kind="paragraph", anchor="results.narrative", author="scribe"),
    ]
    blocks += _verdicts(plan, bundle, facts, main_figures)
    blocks += _other(plan, bundle, facts)
    return blocks


def _participants(
    plan: AnalysisPlan,
    bundle: EvidenceBundle,
    facts: Mapping[str, Fact],
    main_figures: list[str],
) -> list[Block]:
    steps_of = _main_steps(bundle)
    blocks = [_h("results.participants", "Participants")]
    for hypothesis in plan.hypotheses:
        experiment_id = hypothesis["program"]["experiment_id"]
        steps = steps_of.get(experiment_id) or []
        if not steps:
            continue
        parts = [
            f"For {hypothesis['id']}, the confirmation part held",
            f"{_ref(facts, experiment_id + '.rows.0')} responses.",
        ]
        removed = []
        for index, step in enumerate(steps[1:], start=1):
            name = str(step.get("step", ""))
            if name.startswith("filter "):
                reason = f"did not meet the eligibility condition on {name[len('filter ') :]}"
            elif name == "complete cases":
                reason = "missed a variable of the model"
            else:
                reason = name
            removed.append(f"{_ref(facts, f'{experiment_id}.excluded.{index}')} {reason}")
        if removed:
            parts.append("Of these, " + _list(removed) + ".")
        last = len(steps) - 1
        parts.append(f"{_ref(facts, f'{experiment_id}.rows.{last}')} responses were analysed.")
        blocks.append(_p("results.participants", *parts))
    flow = next((s for s in main_figures if s in _flow_slots(plan)), None)
    if flow:
        blocks.append(
            _p(
                "results.participants",
                f"{{{{fig:{flow}}}}} shows the responses left after each condition. No response",
                "was excluded for any other reason, and no record was linked to another source.",
            )
        )
        blocks.append(Block(kind="figure", anchor="results.participants", ref=flow))
    return blocks


def _flow_slots(plan: AnalysisPlan) -> set[str]:
    return {s["id"] for s in plan.figure_slots if s.get("chart_key") == "flow_diagram"}


def _descriptive(
    plan: AnalysisPlan, bundle: EvidenceBundle, facts: Mapping[str, Fact]
) -> list[Block]:
    parts = [
        "The evidence bundle releases no characteristics of the participants by exposure group,",
        "so none are reported here.",
    ]
    for hypothesis in plan.hypotheses:
        experiment_id = hypothesis["program"]["experiment_id"]
        outcome = (hypothesis["program"].get("outcome") or [""])[0]
        outcome_fact = next(
            (
                f"{experiment_id}.missing.{v}"
                for v in (outcome, f"{outcome}_score")
                if f"{experiment_id}.missing.{v}" in facts
            ),
            None,
        )
        if outcome_fact:
            parts.append(
                f"Among eligible responses of {hypothesis['id']}, the outcome {outcome} was "
                f"missing in {_ref(facts, outcome_fact)}."
            )
    parts.append("{{tab:S3}} gives the number missing for every variable of every model.")
    return [_h("results.descriptive", "Descriptive data"), _p("results.descriptive", *parts)]


def main_table(plan: AnalysisPlan, facts: Mapping[str, Fact]) -> Table:
    rows = []
    for hypothesis in plan.hypotheses:
        hid = hypothesis["id"]
        fork = unadjusted_fork(plan, hid)
        unadjusted = (
            f"{_cell(facts, fork + '.estimate')} {_cell(facts, fork + '.interval')}"
            if fork and f"{fork}.estimate" in facts
            else "no fork without covariates"
        )
        estimate = _cell(facts, f"{hid}.estimate")
        if f"{hid}.percent" in facts:
            estimate += f" ({_cell(facts, hid + '.percent')})"
        rows.append(
            [
                f"{{{{claim:{hid}}}}}{hid}",
                f"{hypothesis.get('role', '')}, {hypothesis.get('label', '')}",
                _cell(facts, f"{hid}.n"),
                estimate,
                _cell(facts, f"{hid}.interval"),
                _cell(facts, f"{hid}.p_value"),
                _ref(facts, f"{hid}.p_adjusted", "not adjusted (gate closed)"),
                unadjusted,
                _cell(facts, f"{hid}.sesoi"),
                _cell(facts, f"{hid}.verdict"),
                _cell(facts, f"{hid}.grade"),
            ]
        )
    notes = [
        f"Estimates are adjusted for the adjustment set of each hypothesis, with "
        f"{_ref(facts, 'ci_level')} confidence intervals; the unadjusted column is the declared "
        "fork without covariates.",
        "A percent in brackets is the estimate of a log outcome as a percent difference.",
        "An adjusted p value is given only when the gatekeeping rule tested the hypothesis.",
        "Grades run from A (strongest) to D.",
    ]
    return Table(
        id="T1",
        placement="main",
        caption="Prespecified hypotheses: estimates, verdicts and evidence grades.",
        columns=[
            "Hypothesis",
            "Role",
            "n",
            "Estimate",
            "Interval",
            "p",
            "Adjusted p",
            "Unadjusted",
            "SESOI",
            "Verdict",
            "Grade",
        ],
        rows=rows,
        notes=notes,
    )


_SIGNS = {
    "> 0": "the sign is positive as predicted",
    "< 0": "the sign is negative as predicted",
    "!= 0": "the hypothesis predicts a difference of either sign",
}
#: The statement of each verdict; ``{e}`` estimate, ``{i}`` interval, ``{p}`` p value, ``{s}``
#: margin, ``{sign}`` the predicted sign. Every word fits its verdict in the claims check.
_STATEMENTS = {
    "supported": "The data support the hypothesis: the estimate is {e} with interval {i}, the p "
    "value {p} is below the adjusted level, {sign}, and the interval is not inside the margin "
    "of {s} around zero.",
    "trivial": "The association is too small to matter: the estimate is {e} with interval {i}, "
    "and the whole interval lies inside the margin of {s} around zero.",
    "contradicted": "The data contradict the prediction: the estimate is {e} with interval {i}, "
    "the p value {p} is below the adjusted level, and the sign is opposite to the predicted one.",
    "equivalent": "The data show no difference larger than the margin: the p value {p} is not "
    "below the adjusted level, and the equivalence interval lies inside the margin of {s} around "
    "zero (estimate {e}, interval {i}).",
    "inconclusive": "The data do not settle the question: the estimate is {e} with interval {i} "
    "and the p value is {p}, and none of the other verdicts holds.",
    "not_computed": "No estimate exists: the program and its declared fallbacks gave no result.",
}


def verdict_statement(
    plan: AnalysisPlan, bundle: EvidenceBundle, facts: Mapping[str, Fact], hid: str
) -> str:
    """The verdict of ``hid`` in words, with its numbers as fact tokens."""
    hypothesis = next(h for h in plan.hypotheses if h["id"] == hid)
    experiment_id = hypothesis["program"]["experiment_id"]
    verdict = next((v for v in bundle.verdicts if v["experiment_id"] == experiment_id), None)
    if verdict is None:
        return f"{hid} has no verdict: its program did not run."
    template = _STATEMENTS.get(verdict["verdict"])
    if template is None:
        return f"The verdict of {hid} is {verdict['verdict']}."
    rule = hypothesis.get("decision_rule") or {}
    lead = "This result is exploratory. " if hypothesis.get("label") == "exploratory" else ""
    return lead + template.format(
        e=_ref(facts, f"{hid}.estimate"),
        i=_ref(facts, f"{hid}.interval"),
        p=_ref(facts, f"{hid}.p_value"),
        s=_ref(facts, f"{hid}.sesoi"),
        sign=_SIGNS.get(str(rule.get("direction")), "the sign is as the hypothesis states"),
    )


def _verdicts(
    plan: AnalysisPlan,
    bundle: EvidenceBundle,
    facts: Mapping[str, Fact],
    main_figures: list[str],
) -> list[Block]:
    figure_of = {
        s.get("hypothesis_id"): s["id"]
        for s in plan.figure_slots
        if s.get("chart_key") == "estimate_interval" and s["id"] in main_figures
    }
    verdicts = {v["experiment_id"]: v for v in bundle.verdicts}
    blocks: list[Block] = []
    for hypothesis in plan.hypotheses:
        hid = hypothesis["id"]
        verdict = verdicts.get(hypothesis["program"]["experiment_id"]) or {}
        grade = (bundle.grade or {}).get(hid) or {}
        parts = [
            f"{hid} ({hypothesis.get('role', '')}, {hypothesis.get('label', '')}).",
            verdict_statement(plan, bundle, facts, hid),
        ]
        if gate := _GATES.get(verdict.get("gate") or ""):
            parts.append(gate)
        if f"{hid}.permutation_p" in facts:
            parts.append(_permutation(facts, hid))
        if grade:
            reasons = [_reason(r) for r in grade.get("reasons") or []]
            parts.append(
                f"The evidence grade is {_ref(facts, hid + '.grade')}"
                + (", lowered for " + _list(reasons) + "." if reasons else ".")
            )
        if hid in figure_of:
            parts.append(f"{{{{fig:{figure_of[hid]}}}}} shows the estimate against its margin.")
        blocks.append(_p("results.main", tagged(_text(*parts), hid)))
        if hid in figure_of:
            blocks.append(Block(kind="figure", anchor="results.main", ref=figure_of[hid]))
    return blocks


def _reason(text: str) -> str:
    """A grade reason such as ``observational data: the exposure ...`` as one clause."""
    head, _, rest = text.rstrip(".").partition(": ")
    return f"{head} ({rest})" if rest else head


def _permutation(facts: Mapping[str, Fact], hid: str) -> str:
    text = f"The permutation p value was {_ref(facts, hid + '.permutation_p')}"
    count = facts.get(f"{hid}.permutations")
    if count and abs(facts[f"{hid}.permutation_p"].value * (count.value + 1) - 1) < 1e-9:
        return text + (
            f", the smallest that {_ref(facts, hid + '.permutations')} permutations can give."
        )
    return text + "."


def other_table(plan: AnalysisPlan, bundle: EvidenceBundle, facts: Mapping[str, Fact]) -> Table:
    changes = {
        (fork.get("program") or {}).get("experiment_id"): fork.get("name", "")
        for robustness in plan.robustness.values()
        for fork in (robustness or {}).get("forks") or []
    }
    rows = []
    for entry in bundle.robustness:
        kind, experiment_id = entry.get("kind"), entry.get("experiment_id")
        if kind not in _KINDS or not experiment_id:
            continue
        if kind == "negative_control":
            result = "associated" if entry.get("associated") else "not associated"
            control = (plan.robustness.get(entry.get("hypothesis_id")) or {}).get(
                "negative_control"
            ) or {}
            what = control.get("variable", "")
        else:
            result = _cell(facts, f"{experiment_id}.verdict")
            what = changes.get(experiment_id, "") if kind == "fork" else "validation source"
        metric = (entry.get("estimate") or {}).get("metric") or ""
        rows.append(
            [
                f"{{{{claim:{experiment_id}}}}}{experiment_id}",
                _KINDS[kind] + (f": {quoted(what)}" if what else ""),
                MEASURES.get(metric, metric.replace("_", " ")),
                _cell(facts, f"{experiment_id}.n"),
                _cell(facts, f"{experiment_id}.estimate"),
                _cell(facts, f"{experiment_id}.interval"),
                _cell(facts, f"{experiment_id}.p_value"),
                result,
            ]
        )
    for entry in bundle.robustness:
        if entry.get("kind") == "confounding_evalue":
            hid = entry["hypothesis_id"]
            rows.append(
                [
                    f"{{{{claim:{hid}}}}}{hid} E-value",
                    "confounding E-value (point; interval limit)",
                    "risk ratio",
                    _EMPTY,
                    _cell(facts, f"{hid}.evalue"),
                    _cell(facts, f"{hid}.evalue_interval"),
                    _EMPTY,
                    "sensitivity bound",
                ]
            )
    return Table(
        id="T2",
        placement="main",
        caption="Robustness, external validation and negative control analyses.",
        columns=["Analysis", "Kind", "Measure", "n", "Estimate", "Interval", "p", "Result"],
        rows=rows,
        notes=[
            "A fork or a validation result has its own verdict from the locked interpretation "
            "table; it changes no verdict of a hypothesis.",
            "Association of a negative control outcome with the exposure points to "
            "confounding or a shared reporting style.",
        ],
    )


def _other(plan: AnalysisPlan, bundle: EvidenceBundle, facts: Mapping[str, Fact]) -> list[Block]:
    blocks = [
        _h("results.other", "Other analyses"),
        _p(
            "results.other",
            "{{tab:T2}} gives the declared forks, the external validation, the negative control",
            "outcomes and the E-value.",
        ),
        Block(kind="table", anchor="results.other", ref="T2"),
    ]
    for entry in bundle.robustness:
        if entry.get("kind") != "negative_control" or not entry.get("experiment_id"):
            continue
        experiment_id = entry["experiment_id"]
        state = "was" if entry.get("associated") else "was not"
        blocks.append(
            _p(
                "results.other",
                f"{{{{claim:{experiment_id}}}}}For {entry.get('hypothesis_id')}, the negative",
                f"control outcome {state} associated with the exposure (Cramer's V",
                _ref(facts, experiment_id + ".estimate") + ",",
                _ref(facts, experiment_id + ".p") + ").",
            )
        )
    for entry in bundle.robustness:
        if entry.get("kind") == "confounding_evalue":
            hid = entry["hypothesis_id"]
            blocks.append(
                _p(
                    "results.other",
                    f"{{{{claim:{hid}}}}}For {hid}, an unmeasured confounder would need an",
                    "association of risk ratio",
                    f"{_ref(facts, hid + '.evalue')} with both exposure and outcome to explain",
                    f"the estimate away, and {_ref(facts, hid + '.evalue_interval')} to move the",
                    "interval to include the null value.",
                )
            )
    blocks += _exploration(bundle, facts)
    return blocks


def _exploration(bundle: EvidenceBundle, facts: Mapping[str, Fact]) -> list[Block]:
    if not bundle.tried_ledger:
        return []
    parts = [
        f"After the unseal, {_ref(facts, 'explore.procedures')} exploratory procedures ran",
        "({{tab:S2}}); each is post hoc and changes no verdict.",
    ]
    for index, entry in enumerate(bundle.tried_ledger):
        arguments = entry.get("arguments") or {}
        best = entry.get("best_cell") or {}
        claim = entry.get("candidate")
        prefix = f"{{{{claim:{claim}}}}}" if claim else ""
        above = "above" if entry.get("surprise") else "below"
        sentence = (
            f"{prefix}The exploratory {str(entry.get('procedure', '')).replace('_', ' ')} of "
            f"{arguments.get('hypothesis_id')} over {_list(arguments.get('modifiers') or [])} "
            "reached a maximum standardised interaction of "
            f"{_ref(facts, f'explore.{index}.signal')} "
            f"({best.get('modifier', 'a modifier')}), {above} its noise bar of "
            f"{_ref(facts, f'explore.{index}.noise_bar')}"
        )
        if claim:
            outcome = (entry.get("candidate_outcome") or "untested").rstrip(".")
            sentence += f", and became candidate {claim}, {outcome}"
        parts.append(sentence + ".")
    return [_p("results.other", *parts)]

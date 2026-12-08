"""The report of the package, ordered for a reader with ten minutes: the answer and its state
first, then what was done, the results with their figures, what they mean, what was known before,
the data and who decided what, and last the provenance. The words are plain; every number is read
from an object; a section prints only the facts the objects hold."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

from logos_contract.artifacts import SettledPremise
from logos_contract.handoff_decisions import (
    COLUMN_TIME,
    COVARIATE_ROLE,
    RELATIVE_TIME,
    in_force,
    of_kind,
)
from logos_contract.handoff_finding import ResearchFinding, first_screen

from management.research.package import data, tableone
from management.research.package import figures as fig
from management.research.package.common import (
    BUNDLE,
    EXPLORATORY_LABEL,
    LITERATURE,
    LOCK,
    MODEL,
    NOT_HELD,
    PLAN,
    RESULT,
    SNAPSHOT,
    as_dict,
    as_list,
    claim_columns,
    decision_records,
    get,
    interval,
    is_number,
    main_id,
    main_result,
    main_verdict,
    num,
    plain,
    plan_hypotheses,
    second_computation,
)
from management.research.package.finding import NO_FINDING, findings_of, reading_lines
from management.research.package.manifest import QUESTION_LEAD
from management.research.package.references import (
    doi_link,
    evidence_rows,
    method_references,
    parse_bibtex,
    reference_list,
    reference_text,
)
from management.research.package.render import Placed, Report
from management.research.package.specs import adjustment_words, covariates_of, specifications
from management.research.package.svg import esc

_WHO = {"user": "researcher", "pi": "AI PI", "system": "system", "model": "model"}
_DIAGNOSTIC_WORDS = {
    "heteroscedasticity": "p-value of a test that the spread of the errors is constant; a "
    "small value is a problem",
    "vif_above_10": "largest variance inflation factor of the adjusted columns, the overlap "
    "between them; above 10 is a problem",
    "few_clusters": "whether there are enough clusters for the interval to be reliable",
    "separation": "whether a column splits the outcome perfectly",
    "not_converged": "whether the fit converged",
}
_TIER_WORDS = {
    "replicated": "held again on the reserve rows and on a second data source; this tests neither "
    "confounding nor which column came first",
    "reserve": "held again on rows kept back from the start; this tests neither confounding nor "
    "which column came first",
    "unsealed_untouched": "checked only on rows already opened, with no earlier release about "
    "it: weaker than a reserve result",
    "unsealed_touched": "checked only on rows already opened, after earlier releases about its "
    "columns: weaker than a reserve result",
}
_WHEN_WORDS = {
    "before": "before the exposure",
    "concurrent": "at the same time as the exposure",
    "after": "after the exposure",
}
_OWNER_ORDER = ("researcher", "data owner", "next study")
_MORE_THAN = 5

#: Fixed phrases of the sections that print what the result package holds.
TRUST_LEAD = "What to weigh this result with, as the result package holds it:"
TRUST_HEADER = [
    "Specifications computed",
    "With the sign of the primary estimate",
    "Interval excludes zero",
    "Power at the smallest effect of interest",
    "Checks that failed",
]
CHECKS_LEAD = "Checks of the result package and the evidence of each:"
CHECKS_HEADER = ["Check", "Status", "Evidence"]
EVALUE_LEAD = (
    "How strong an unmeasured confounder would have to be to explain a comparison away (E-value):"
)
EVALUE_HEADER = ["Comparison", "Scale", "E-value of the estimate", "E-value of the interval limit"]
CONDITIONS_LEAD = "Conditions of the assurance level the result package states:"
#: Where a power the result package leaves empty was measured instead.
DESIGNED_POWER = "measured by the design stage on simulated tables before the lock"
#: The heading of the limits every hypothesis shares, said once before the hypotheses.
SHARED_LIMITS = "Limits that hold for every hypothesis, the most consequential first:"
#: What a later list says of the lines it leaves out because a list above states them.
SAID_ABOVE = "{n} more already stated above under the limits."
NEXT_STEPS_LEAD = "What to do next, as the result package lists it:"
NEXT_STEP_WHY = "why"
NEXT_STEP_TEST = "test"
NEXT_STEP_RAN = "ran"
NEXT_STEP_RUNNABLE = "a check in this stage can run this test"
NEXT_STEP_NOT_RUNNABLE = "no check in this stage can run this test"
PIPELINE_LEAD = "The pipeline that computed the results:"


def _who(value: Any) -> str:
    return _WHO.get(str(value), str(value) if value else "not recorded")


#: What each kind of decision record is about, with its subject in place.
_RECORD_WORDS = {
    COLUMN_TIME: "when {s} was fixed",
    RELATIVE_TIME: "when {s}",
    "column_meaning": "what {s} means",
    "column_unit": "the unit of {s}",
    "column_type": "the type of {s}",
    "column_measure": "how {s} measures",
    "column_role": "the role of {s}",
    "question_column": "which column covers {s}",
    "sensitive": "whether {s} is a sensitive attribute",
    "fitness": "the verdict of the table",
    "origin_part": "where the data came from: {s}",
    "hypothesis_aim": "why {s} is tested",
    "claim_part": "the {s} of your claim",
    "direction": "the predicted direction of {s}",
    "mechanism": "the mechanism of {s}",
    COVARIATE_ROLE: "what the third column is to the pair: {s}",
    "gap": "the gaps the review works on",
    "margin": "the margin {s} suggests",
}


def _record_row(d: Mapping[str, Any]) -> tuple[Any, ...] | None:
    """One row of who decided what for a record somebody stands behind, or a reading of the
    researcher or an agent that a later decider overruled; None for a reading nobody stands behind
    and for a default of code that was replaced."""
    status, by = d.get("status"), d.get("by")
    if (status in ("proposed", None) and by != "researcher") or (
        status == "overruled" and by == "code"
    ):
        return None
    subject = d.get("subject")
    if d.get("record_kind") == RELATIVE_TIME:
        subject = str(subject).replace("@", " was recorded against ")
    about = _RECORD_WORDS.get(str(d.get("record_kind")), "{s}").format(s=subject)
    value = d.get("value")
    said = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    line = f"{about}: {said}" + (f", because {d['reason']}" if d.get("reason") else "")
    if status == "overruled":
        line += f" (overruled by {d.get('overruled_by')})"
    elif status == "standing":
        line += " (stands on the agent's reason; nobody confirmed it)"
    return (_who(by), f"{plain(d.get('stage'))}: {line}", d.get("at") or "")


def _size_lines(finding: ResearchFinding) -> list[str]:
    """The size on a practical scale, as the finding holds it: the contrasts of a straight line,
    or the adjusted means at named exposure levels when code rejected the line."""
    lines = []
    for size in finding.sizes:
        if size.basis == "shape":
            levels = "; ".join(
                f"{x.label}: {num(x.mean)} {interval(x.ci_low, x.ci_high)}" for x in size.levels
            )
            lines.append(
                f"{size.label} ({size.experiment_id}; {size.derived_from}): {levels}. No slope is "
                "rescaled, because the relation is not a straight line."
            )
        else:
            lines.append(
                f"{size.label} ({size.experiment_id}): {num(size.value)} "
                f"{interval(size.ci_low, size.ci_high)}; {size.derived_from}."
            )
    return lines


def _computations(result: Mapping[str, Any]) -> str:
    state = second_computation(result)
    fields = as_list(as_dict(result.get("second_path")).get("fields"))
    matched = len([f for f in fields if f.get("status") == "match"])
    if state == "agreed":
        return f"Two independent computations agreed ({matched} of {len(fields)} fields match)."
    if state == "differs":
        return f"The two independent computations differ ({matched} of {len(fields)} fields match)."
    if state == "not run":
        return "Computed once: the second, independent computation did not run."
    return "No estimate was computed."


class _Builder:
    def __init__(
        self,
        objects: Mapping[str, Any],
        pkg: Mapping[str, Any],
        answers: Sequence[Mapping[str, Any]],
        premises: Sequence[SettledPremise] = (),
        case: Mapping[str, Any] | None = None,
    ):
        self.objects, self.pkg, self.answers = objects, pkg, answers
        self.case = as_dict(case)
        self.bundle = get(objects, BUNDLE)
        self.report = Report()
        self.summary = list(pkg.get("summary") or [])
        self.findings = findings_of(objects, answers, premises)
        self.exploratory = pkg.get("run_mode") == "exploratory"

    # ---- figures ------------------------------------------------------------------------

    def place(self, draft: fig.Draft | None) -> None:
        if draft is None:
            return
        if self.exploratory:
            title = f"{EXPLORATORY_LABEL}: {draft.title}"
            draft = replace(draft, title=title, svg=draft.svg.replace(esc(draft.title), esc(title)))
        number = len(self.report.figures) + 1
        suffix = f"-{draft.hypothesis_id}" if draft.hypothesis_id else ""
        placed = Placed(number, draft, f"figures/figure-{number}-{draft.kind}{suffix}.svg")
        self.report.figures.append(placed)
        self.report.add("figure", placed)

    def hypothesis(self, hid: Any) -> dict[str, Any]:
        return next((h for h in plan_hypotheses(self.objects) if h.get("id") == hid), {})

    def table(
        self, header: Sequence[str], rows: Sequence[Sequence[Any]], caption: str | None = None
    ) -> None:
        if self.exploratory:
            caption = f"{EXPLORATORY_LABEL}. {caption}" if caption else f"{EXPLORATORY_LABEL}."
        self.report.add("table", list(header), [list(r) for r in rows], caption)

    # ---- sections -----------------------------------------------------------------------

    def cover(self) -> None:
        r = self.report
        if self.exploratory:
            r.add(
                "p", f"{EXPLORATORY_LABEL}: every claim, figure and table below explores the data."
            )
        r.add("h", 2, "1. The question and the answer")
        self._objective()
        if not self.findings:
            r.add("p", NO_FINDING)
            return
        for hid, finding in self.findings.items():
            if len(self.findings) > 1:
                r.add("h", 3, f"{hid}. {_statement(self.hypothesis(hid))}")
            screen = first_screen(finding)
            if finding.selection is not None:
                # where the order that selects the answer was stated, and when
                screen.insert(2, ("The order", finding.selection.reason))
            r.add("cover", screen)
            self.place(fig.specification_figure(self.objects, self.hypothesis(hid)))

    def _objective(self) -> None:
        """What the researcher set out to answer, in their words, and what each hypothesis tests
        with the state of its claim: a reader sees at once which part of the question a result
        answers."""
        r = self.report
        problem = as_dict(self.case.get("problem")).get("text")
        intent = as_dict(self.case.get("intent")).get("text")
        limits = [str(c) for c in as_list(self.case.get("constraints")) if c]
        if problem:
            r.add("p", f"**What the study set out to answer.** {problem}")
        if intent:
            r.add("p", f"**What the answer is for.** {intent}")
        if limits:
            r.add("p", "**What the researcher set as bounds:**")
            r.add("ul", limits)
        rows = []
        for h in plan_hypotheses(self.objects):
            verdict = main_verdict(self.bundle, main_id(h))
            claim = as_dict(verdict.get("assessment")).get("value")
            rows.append(
                (
                    h.get("id"),
                    _statement(h),
                    plain(h.get("claim_type")) if h.get("claim_type") else "not recorded",
                    plain(verdict.get("verdict")) if verdict.get("verdict") else "not computed",
                    plain(claim) if claim else "not assessed",
                )
            )
        if rows:
            self.table(
                [
                    "Hypothesis",
                    "What it tests",
                    "Kind of claim",
                    "Verdict of its rule",
                    "Its claim",
                ],
                rows,
                "The hypotheses that test the question: the verdict their locked rule reached, "
                "and how far the claim stands beside it.",
            )

    def done(self) -> None:
        r = self.report
        plan, snapshot = get(self.objects, PLAN), get(self.objects, SNAPSHOT)
        r.add("h", 2, "2. What was done")
        if not plan:
            r.add("p", NOT_HELD)
            return
        programs = {
            p.get("experiment_id"): as_dict(p.get("program"))
            for p in as_list(as_dict(self.bundle.get("replication_package")).get("programs"))
        }
        confirmation = as_dict(as_dict(snapshot.get("split")).get("parts")).get("confirmation")
        rows = []
        for h in plan_hypotheses(self.objects):
            planned, experiment = as_dict(h.get("program")), main_id(h)
            done = programs.get(experiment) or {}
            result = main_result(self.bundle, experiment)
            forks = as_list(as_dict((plan.get("robustness") or {}).get(h.get("id"))).get("forks"))
            ran = [
                x
                for x in as_list(self.bundle.get("robustness"))
                if x.get("hypothesis_id") == h.get("id") and x.get("kind") == "fork"
            ]
            margin = as_dict(h.get("decision_rule")).get("sesoi")
            rows += [
                (
                    h.get("id"),
                    "Rows of the confirmation part",
                    num(confirmation),
                    num(result.get("n_used")),
                ),
                (
                    h.get("id"),
                    "Method",
                    plain(planned.get("family")),
                    plain(done.get("family")) if done else "not recorded",
                ),
                (
                    h.get("id"),
                    "Adjusted for",
                    adjustment_words(covariates_of(planned)),
                    adjustment_words(covariates_of(done)) if done else "not recorded",
                ),
                (
                    h.get("id"),
                    "Margin that matters",
                    num(margin),
                    num(done.get("sesoi")) if done else "not recorded",
                ),
                (h.get("id"), "Comparison analyses", len(forks), len(ran)),
            ]
        self.table(["Hypothesis", "Item", "Planned", "Done"], rows, "Planned against done.")
        self.place(fig.flow_figure(self.objects))
        assumptions = self._assumptions()
        if assumptions:
            r.add("p", "Assumptions, who made each, and whether anyone confirmed it:")
            self.table(["Assumption", "Made by", "Status"], assumptions)
        lines = []
        for h in plan_hypotheses(self.objects):
            first = as_dict(h.get("first_answer"))
            if first:
                lines.append(
                    f"{h.get('id')}: before the lock, the first answer on "
                    f"{num(first.get('n_used'))} "
                    f"{first.get('label')} rows was {num(first.get('estimate'))} "
                    f"{interval(first.get('ci_low'), first.get('ci_high'))}."
                )
            lines += [
                f"{h.get('id')}: {line}" for line in as_list(as_dict(h.get("outlook")).get("lines"))
            ]
        if lines:
            r.add("p", "What the plan expected before the lock:")
            r.add("ul", lines)

    def _order_assumptions(self) -> list[tuple[Any, ...]]:
        """When each third column was fixed, from the record in force of its tier; a run whose
        objects carry no record reads the snapshot's timeline. The claim's own columns are left
        out: a tier is placed against the exposure, never against itself."""
        own = claim_columns(self.objects)
        records = decision_records(self.objects)
        if records:
            found = [
                (r.subject, r.value, r.by, r.status)
                for subject in sorted({r.subject for r in of_kind(records, COLUMN_TIME)})
                if (r := in_force(records, COLUMN_TIME, subject)) is not None
            ]
        else:
            timeline = as_dict(as_dict(get(self.objects, SNAPSHOT).get("timeline")).get("columns"))
            found = [
                (column, item.get("value"), item.get("source"), item.get("status"))
                for column, item in sorted(timeline.items())
            ]
        return [
            (
                f"{column} was measured {_WHEN_WORDS.get(str(value), plain(value))}",
                _who(by),
                plain(status),
            )
            for column, value, by, status in found
            if value in _WHEN_WORDS and column not in own
        ]

    def _cannot_tell(self) -> list[str]:
        """The columns whose order the researcher said they cannot tell, as the plan states them
        (``timing_cannot_tell`` of each robustness entry). Such an answer places nothing, so the
        record in force of the order never shows it; it is a limit the reader needs."""
        robustness = as_dict(get(self.objects, PLAN).get("robustness"))
        found = (
            str(c)
            for entry in robustness.values()
            for c in as_list(as_dict(entry).get("timing_cannot_tell"))
        )
        return sorted(set(found))

    def _assumptions(self) -> list[tuple[Any, ...]]:
        rows: list[tuple[Any, ...]] = self._order_assumptions()
        for d in self.pkg.get("decisions") or []:
            if d["kind"] == "adjusted_on_agent_reason":
                rows.append((d["detail"], "agent", "not confirmed"))
            elif d["kind"] == "code_decision":
                rows.append((d["detail"], "code", "set by code"))
        for h in plan_hypotheses(self.objects):
            rule = as_dict(h.get("decision_rule"))
            rows.append(
                (
                    f"{h.get('id')}: the margin that matters is {num(rule.get('sesoi'))}",
                    _who(rule.get("sesoi_source_kind")),
                    "stated",
                )
            )
        return rows

    def results(self) -> None:
        r = self.report
        r.add("h", 2, "3. Results")
        if not self.bundle:
            r.add("p", NOT_HELD)
            return
        for row in self.summary:
            hid = row["hypothesis_id"]
            hypothesis = self.hypothesis(hid)
            experiment = main_id(hypothesis)
            verdict, result = (
                main_verdict(self.bundle, experiment),
                main_result(self.bundle, experiment),
            )
            if len(self.summary) > 1:
                r.add("h", 3, str(hid))
            se = result.get("se_method")
            r.add(
                "p",
                f"Main estimate on the confirmation rows, planned design: {num(row['estimate'])}, "
                f"95% interval {interval(row['ci_low'], row['ci_high'])}, p {num(row['p'])}, "
                f"{num(row['rows_used'])} rows, margin {num(row['margin'])}."
                + (f" Its standard errors: {_SE_WORDS.get(se, se)}." if se else ""),
            )
            self.place(fig.lock_figure(self.objects, hypothesis))
            self.place(fig.shape_figure(self.objects, hypothesis))
            specs = specifications(self.objects, hypothesis)
            if specs:
                r.add(
                    "p", "The estimate under every specification; the answer may hang on a column."
                )
                self.table(
                    [
                        "Specification",
                        "Adjusted for",
                        "Estimate",
                        "95% interval",
                        "p",
                        "Rows",
                        "Verdict",
                    ],
                    [
                        (
                            s["label"],
                            adjustment_words(s["covariates"]),
                            num(s["value"]),
                            interval(s["low"], s["high"])
                            if s["low"] is not None or s["high"] is not None
                            else "not computed",
                            num(s["p"])
                            if s["p"] is not None or s["value"] is None
                            else "not recorded",
                            num(s["n"]),
                            _spec_state(s),
                        )
                        for s in specs
                    ],
                )
            else:
                r.add("p", "No specifications were published for this hypothesis.")
            if specs and any(s["metric"] != specs[0]["metric"] for s in specs):
                r.add(
                    "p",
                    "A row on another scale is in the table and not in the first figure, because "
                    "its numbers do not share that axis.",
                )
            self._sensitivity(hypothesis, verdict)
            self._table_one(hid)
            self._diagnostics(result)
            self._held(hid)
            self._exploratory(hid)
        r.add("p", "The second computation.")
        lines = []
        for h in plan_hypotheses(self.objects):
            lines.append(f"{h.get('id')}: {_computations(main_result(self.bundle, main_id(h)))}")
        reproduced = as_dict(self.bundle.get("replicator_report"))
        if reproduced:
            lines.append(
                "Every saved result reproduced exactly when recomputed."
                if reproduced.get("all_equal")
                else "Not every saved result reproduced when recomputed."
            )
        r.add("ul", lines)

    def _sensitivity(self, hypothesis: Mapping[str, Any], verdict: Mapping[str, Any]) -> None:
        draft = fig.sensitivity_figure(self.objects, hypothesis)
        reason = as_dict(verdict.get("identification")).get("reason")
        if draft is not None:
            self.report.add("p", "Sensitivity to a cause no column measures.")
            self.place(draft)
        if reason:
            self.report.add("p", f"What the code concludes: {reason}")

    def _table_one(self, hid: Any) -> None:
        found = tableone.found_for(self.bundle, hid)
        if not found:
            for gap in tableone.gaps_for(self.bundle, hid):
                self.report.add("p", f"Table 1 was not made. {gap}")
            return
        header, rows, caption = tableone.table(found)
        if rows:
            self.table(header, rows, caption)

    def _diagnostics(self, result: Mapping[str, Any]) -> None:
        checks = as_list(result.get("diagnostics"))
        if not checks:
            return
        self.report.add("p", "Diagnostics of the main program:")
        self.table(
            ["Check", "What it measures", "Value", "Problem"],
            [
                (
                    plain(d.get("check")),
                    d.get("measures")
                    or _DIAGNOSTIC_WORDS.get(str(d.get("check")), "no description recorded"),
                    num(d.get("value")),
                    "yes" if d.get("bad") else "no",
                )
                for d in checks
            ],
        )

    def _held(self, hid: Any) -> None:
        """What the result package holds for one hypothesis and the report did not print: the trust
        block, the checks with their evidence, and the E-value. Each is read as held."""
        package = as_dict(get(self.objects, RESULT))
        trust = as_dict(as_dict(as_dict(package.get("quality")).get("trust")).get(hid))
        if trust:
            power = trust.get("power_at_sesoi")
            designed = designed_power(self.objects, hid) if power is None else None
            self.report.add("p", TRUST_LEAD)
            self.table(
                TRUST_HEADER,
                [
                    (
                        num(trust.get("specifications")),
                        num(trust.get("same_sign")),
                        num(trust.get("exclude_zero")),
                        num(power) if designed is None else f"{num(designed)} ({DESIGNED_POWER})",
                        ", ".join(as_list(trust.get("failed_checks"))) or "none",
                    )
                ],
            )
        results = as_dict(package.get("results"))
        checks = [
            c
            for c in as_list(results.get("checks"))
            if isinstance(c, dict) and c.get("analysis_id") == f"{hid}-analysis"
        ]
        if checks:
            self.report.add("p", CHECKS_LEAD)
            self.table(
                CHECKS_HEADER,
                [(c.get("check_id"), c.get("status"), c.get("evidence")) for c in checks],
            )
        sensitivity = [
            s
            for s in as_list(results.get("confounding_sensitivity"))
            if isinstance(s, dict) and s.get("hypothesis_id") == hid
        ]
        if sensitivity:
            self.report.add("p", EVALUE_LEAD)
            self.table(
                EVALUE_HEADER,
                [
                    (
                        s.get("comparison_id"),
                        s.get("measure") or "not computed",
                        num(s.get("evalue_point")),
                        num(s.get("evalue_limit")),
                    )
                    for s in sensitivity
                ],
            )

    def _next_step_line(self, step: Mapping[str, Any]) -> str:
        line = (
            f"{step.get('what')}: {NEXT_STEP_WHY} {step.get('why')}; "
            f"{NEXT_STEP_TEST} {step.get('test')}"
        )
        check = as_dict(step.get("check"))
        if "result" in check:
            said = json.dumps(check["result"], ensure_ascii=False)
            line += f"; {NEXT_STEP_RAN} {check.get('op')}: {said}"
        if "runnable" in step:
            line += f" ({NEXT_STEP_RUNNABLE if step['runnable'] else NEXT_STEP_NOT_RUNNABLE})"
        return line

    def _exploratory(self, hid: Any) -> None:
        leads = [
            c
            for c in as_list(self.bundle.get("candidates"))
            if as_dict(c.get("details")).get("hypothesis_id") == hid
        ]
        if not leads:
            return
        self.report.add("h", 3, "Exploratory findings: not part of the answer above")
        rows = []
        for c in leads:
            card = as_dict(as_dict(c.get("details")).get("card"))
            test = as_dict(as_dict(card.get("confirmation")).get("test"))
            # a modification lead names the modifier and its level, not a pair of its own
            pair = (
                f"{card.get('exposure')} and {card.get('outcome')}"
                if card.get("exposure")
                else f"the relation of {hid} where {card.get('modifier')} is {card.get('level')}"
            )
            rows.append(
                (
                    f"{pair}, {card.get('direction') or 'direction not stated'}",
                    num(test.get("estimate")),
                    num(test.get("p_adjusted", as_dict(c.get("details")).get("p_adjusted"))),
                    _TIER_WORDS.get(
                        str(c.get("confirmation_tier")), f"tier {plain(c.get('confirmation_tier'))}"
                    ),
                )
            )
        self.table(
            ["Lead", "Estimate on the reserve rows", "Adjusted p", "Status"],
            rows,
            "These were not planned. Each is a lead for a next study, not a result.",
        )

    def meaning(self) -> None:
        r = self.report
        r.add("h", 2, "4. What it means")
        own = {hid: [x.text for x in f.limits] for hid, f in self.findings.items()}
        shared = (
            [t for t in next(iter(own.values())) if all(t in mine for mine in own.values())]
            if len(own) > 1
            else []
        )
        if shared:
            r.add("p", SHARED_LIMITS)
            r.add("ul", shared)
        stated = set(shared)
        for hid, finding in self.findings.items():
            if len(self.findings) > 1:
                r.add("h", 3, str(hid))
            if sizes := _size_lines(finding):
                r.add("p", "The size on a practical scale:")
                r.add("ul", sizes)
            if alone := [t for t in own[hid] if t not in shared]:
                r.add(
                    "p",
                    f"Limits of {hid} alone, the most consequential first:"
                    if shared
                    else "Limits, each once, the most consequential first:",
                )
                r.add("ul", alone)
                stated.update(alone)
            if finding.reviews:
                self.table(
                    ["Stage", "Severity", "What the reviewer raised", "What was done"],
                    [
                        (plain(x.stage), x.severity, x.issue, x.action or plain(x.outcome))
                        for x in finding.reviews
                    ],
                    "What the reviewers raised and what was done about each.",
                )
            if finding.reading:
                r.add("p", f"{MODEL}a model's reading of the result; it decides nothing:")
                r.add("ul", reading_lines(finding.reading, self.bundle))
            else:
                r.add("p", f"No model reading: {finding.reading_missing}.")
        r.add("h", 3, "Open questions, by who can settle them")
        questions = self.pkg.get("open_questions") or []
        if not questions:
            r.add("p", NOT_HELD)
        for owner in _OWNER_ORDER:
            asked = [
                q["question"].removeprefix(QUESTION_LEAD[owner])
                for q in questions
                if q["owner"] == owner
            ]
            mine = [q for q in asked if q not in stated]
            if len(mine) < len(asked):
                mine.append(SAID_ABOVE.format(n=len(asked) - len(mine)))
            if mine:
                r.add(
                    "p",
                    {
                        "researcher": "The researcher can settle:",
                        "data owner": "The data owner can say more on:",
                        "next study": "A next study can settle:",
                    }[owner],
                )
                shown = mine[:_MORE_THAN]
                if len(mine) > len(shown):
                    shown.append(
                        f"and {len(mine) - len(shown)} more, listed in research_package.json."
                    )
                r.add("ul", shown)
        if limits := as_list(self.pkg.get("stated_limits")):
            r.add("h", 3, "Limits the stages stated")
            r.add("p", "Each stage went on past these items it could not meet:")
            r.add(
                "ul",
                [f"{plain(x.get('stage'))}: {x.get('label')}. {x.get('reason')}" for x in limits],
            )
        if unsure := self._cannot_tell():
            r.add("p", "The order of these columns stays unconfirmed, a limit of the claim:")
            r.add("ul", [f"the researcher could not tell when {c} was recorded" for c in unsure])
        package = as_dict(get(self.objects, RESULT))
        if conditions := as_list(
            as_dict(as_dict(package.get("quality")).get("assurance")).get("conditions")
        ):
            new = [str(c) for c in conditions if str(c) not in stated]
            records = as_list(get(self.objects, SNAPSHOT).get("limit_records"))
            lines = _grouped(new, [x for x in records if isinstance(x, dict)])
            if len(new) < len(conditions):
                lines.append(SAID_ABOVE.format(n=len(conditions) - len(new)))
            r.add("p", CONDITIONS_LEAD)
            r.add("ul", lines)
        if steps := [
            s
            for s in as_list(as_dict(package.get("results")).get("next_steps"))
            if isinstance(s, dict)
        ]:
            r.add("p", NEXT_STEPS_LEAD)
            r.add("ul", [self._next_step_line(s) for s in steps])
        studies = as_list(as_dict(get(self.objects, RESULT).get("results")).get("next_study"))
        if studies:
            r.add("p", "What a next study needs:")
            r.add(
                "ul",
                [
                    f"{s.get('statement')} (candidate {s.get('candidate_id')}, tier "
                    f"{plain(s.get('confirmation_tier'))})"
                    for s in studies
                ],
            )

    def known(self) -> None:
        r = self.report
        base = get(self.objects, LITERATURE)
        r.add("h", 2, "5. What was known before")
        if not base:
            r.add("p", NOT_HELD)
            return
        flow = as_dict(base.get("prisma_flow"))
        sentence = (
            f"The literature review found {num(flow.get('identified'))} records, removed "
            f"{num(flow.get('duplicates_removed'))} duplicates, screened "
            f"{num(flow.get('screened'))}, "
            f"excluded {num(flow.get('excluded'))} and included {num(flow.get('included'))}."
        )
        if is_number(base.get("screening_agreement")):
            sentence += (
                f" The two screeners agreed with Cohen's kappa {num(base['screening_agreement'])}."
            )
        if is_number(flow.get("title_only")) and flow["title_only"]:
            sentence += (
                f" {num(flow['title_only'])} of the screened records had no abstract and were "
                "judged on their title alone."
            )
        r.add("p", sentence)
        evidence = as_dict(base.get("evidence_map"))
        for cell in as_list(evidence.get("cells")):
            directions = ", ".join(
                f"{n} {plain(k)}" for k, n in as_dict(cell.get("directions")).items()
            )
            r.add(
                "p",
                f"On {cell.get('exposure')} and {cell.get('outcome')}: "
                f"{cell.get('study_count')} studies, certainty {cell.get('certainty')} "
                f"({'; '.join(as_list(cell.get('certainty_reasons')))}); strongest design "
                f"{cell.get('strongest_design')}; directions of the studies' cards: "
                f"{directions or 'none'}; gaps: "
                f"{'; '.join(plain(g) for g in as_list(cell.get('gaps'))) or 'none recorded'}.",
            )
        if evidence.get("direction_basis"):
            r.add("p", f"How to read the direction counts: {evidence['direction_basis']}")
        self._chosen_gaps(base)
        rows = evidence_rows(self.objects)
        if rows:
            self.table(
                [
                    "Study",
                    "Design",
                    "Direction",
                    "Effect as quoted, with its unit",
                    "Group the result is about",
                    "On the scale of this table",
                    "Risk of bias",
                ],
                rows,
                "Effects are quoted as the abstracts state them, with the unit the abstract "
                "gives. They are not pooled and not converted; the scale column says whether "
                "the review judged an effect to be in the unit of this table's columns.",
            )
        refs = reference_list(self.objects)
        held = max(len(parse_bibtex(base.get("bibtex"))), len(as_list(base.get("references"))))
        if refs:
            r.add(
                "p",
                f"References cited above ({len(refs)} of the {held} the review holds; "
                "the full list is in references.bib):",
            )
            r.add(
                "refs",
                [
                    {
                        "text": reference_text(x),
                        "link": doi_link(x),
                        "label": f"doi:{x['doi']}" if x["doi"] else x["url"],
                    }
                    for x in refs
                ],
            )
        restrictions = as_list(as_dict(base.get("evidence_map")).get("restrictions"))
        not_done = as_list(as_dict(as_dict(base.get("prisma_flow")).get("method")).get("not_done"))
        if restrictions or not_done:
            r.add("p", "Limits of the review:")
            r.add("ul", [str(x) for x in [*restrictions[:2], *not_done]])
        self._method_references()

    def _chosen_gaps(self, base: Mapping[str, Any]) -> None:
        for gap in as_list(base.get("chosen_gaps")):
            if not isinstance(gap, dict):
                continue
            said = gap.get("sentences")
            words = " ".join(str(s) for s in said) if isinstance(said, list) else str(said or "")
            chosen = f"chosen by the {_who(gap.get('chosen_by'))}" + (
                ", confirmed" if gap.get("confirmed") else ", not confirmed"
            )
            self.report.add(
                "p",
                f"The gap the review chose to work on ({chosen}): "
                f"{gap.get('label') or plain(gap.get('kind'))}. {words}".strip(),
            )

    def _method_references(self) -> None:
        r = self.report
        methods = method_references(self.objects)
        if methods:
            r.add("h", 3, "Method references")
            r.add("p", "The methods the analysis ran, each with its published source.")
            r.add(
                "refs",
                [
                    {
                        "text": f"{m['method']} (used for {m['used_for']}). {reference_text(s)}",
                        "link": doi_link(s),
                        "label": f"doi:{s['doi']}" if s["doi"] else s["url"],
                    }
                    for m in methods
                    for s in m["refs"]
                ],
            )
            return
        standards = list(
            dict.fromkeys(
                str(s.get("standard"))
                for s in as_list(get(self.objects, PLAN).get("figure_slots"))
                if s.get("standard")
            )
        )
        if standards:
            r.add("p", "Method references the figures follow:")
            r.add("ul", standards)

    def data_and_decisions(self) -> None:
        r = self.report
        snapshot = get(self.objects, SNAPSHOT)
        r.add("h", 2, "6. The data and who decided what")
        if not snapshot:
            r.add("p", NOT_HELD)
        given = [x for x in as_list(self.case.get("references")) if isinstance(x, dict)]
        if given:
            r.add("p", "References the researcher gave with the question, in their words:")
            r.add(
                "ul",
                [
                    f"{x.get('citation')}" + (f" ({x.get('note')})" if x.get("note") else "")
                    for x in given
                    if x.get("citation")
                ],
            )
        for source in as_list(snapshot.get("sources")):
            attrs = as_dict(source.get("attributes"))
            r.add(
                "p",
                f"{source.get('filename')}: {num(source.get('rows'))} rows, "
                f"{num(source.get('columns'))} columns; "
                "private, not in this package. "
                f"Described as a {plain(attrs.get('design'))}; sampling "
                f"{attrs.get('sampling')}; represents "
                f"{attrs.get('represents')}. Stated by the {_who(attrs.get('stated_from'))}; "
                f"{'confirmed' if attrs.get('confirmed') else 'not confirmed'} by the researcher.",
            )
            if not snapshot.get("origin"):
                origin = [
                    f"{label}: {source[key]}"
                    for label, key in (
                        ("citation", "citation"),
                        ("licence", "licence"),
                        ("address", "source_url"),
                    )
                    if source.get(key)
                ]
                r.add(
                    "p",
                    "Origin: "
                    + (
                        "; ".join(origin)
                        if origin
                        else "citation, licence and address are not recorded."
                    ),
                )
        self._origin(snapshot)
        split = as_dict(snapshot.get("split"))
        parts = as_dict(split.get("parts"))
        if parts:
            r.add(
                "p",
                f"The rows were divided ({plain(split.get('kind'))}, "
                f"{plain(split.get('method'))}): "
                + ", ".join(f"{k} {num(v)} rows" for k, v in parts.items())
                + ".",
            )
            if counted := data.counted_line(split):
                r.add("p", counted)
        meanings = {d.get("column"): d for d in as_list(snapshot.get("dictionary"))}
        rows = []
        for item in as_list(snapshot.get("question_map")):
            column = item.get("column")
            meaning = as_dict(meanings.get(column))
            written = as_dict(meaning.get("origin")).get("meaning") or "none"
            text = meaning.get("meaning") or "no column covers it"
            rows.append(
                (
                    item.get("kind"),
                    column or "none",
                    item.get("coverage"),
                    f"{MODEL}{text}" if written == "model" else text,
                    _who(written),
                    item.get("note") or "",
                )
            )
        if rows:
            self.table(
                ["Asked", "Column", "Coverage", "Meaning", "Written by", "Note"],
                rows,
                "What each question column means, and who wrote it.",
            )
        if snapshot:
            self._profile(snapshot)
        if fitness := data.fitness_lines(snapshot):
            r.add("p", fitness[0])
            if fitness[1:]:
                r.add("ul", fitness[1:])
        if snapshot:
            r.add("p", data.search_line(snapshot))
        assumed = [str(c) for c in as_list(snapshot.get("sensitive_assumed"))]
        if assumed:
            r.add(
                "p",
                "Columns treated as sensitive without an answer from the researcher: "
                + ", ".join(assumed)
                + ".",
            )
        r.add("h", 3, "Who decided what")
        decided = self._decided()
        if decided:
            self.table(["Who", "Decision", "When"], decided)
        else:
            r.add("p", NOT_HELD)

    def _origin(self, snapshot: Mapping[str, Any]) -> None:
        rows = data.origin_rows(snapshot)
        if not rows:
            return
        self.table(
            ["Where the data came from", "What the researcher said"],
            rows,
            "Origin of the data, in the researcher's words. A part they did not state is shown "
            "as not stated; a report cannot say it for them.",
        )

    def _profile(self, snapshot: Mapping[str, Any]) -> None:
        """The profile of the columns the question and the plan name."""
        r = self.report
        wanted: list[str] = []
        for item in as_list(snapshot.get("question_map")):
            if item.get("column"):
                wanted.append(str(item["column"]))
        for h in plan_hypotheses(self.objects):
            program = as_dict(h.get("program"))
            for key in ("exposure", "outcome", "covariates"):
                wanted += [str(c) for c in as_list(program.get(key))]
        r.add("p", data.profile_where(snapshot))
        rows = data.profile_rows(snapshot, list(dict.fromkeys(wanted)))
        if rows:
            self.table(
                ["Column", "Kind", "Empty cells", "Summary"],
                rows,
                "The columns of the question and the planned covariates, on the rows named above.",
            )

    def _decided(self) -> list[tuple[Any, ...]]:
        rows: list[tuple[Any, ...]] = []
        unbacked = 0
        for d in self.pkg.get("decisions") or []:
            kind = d["kind"]
            if kind == "record":
                if row := _record_row(d):
                    rows.append(row)
                else:
                    unbacked += 1
            elif kind == "timing_answer":
                rows.append((_who(d["by"]), f"Said when a column was measured: {d['detail']}", ""))
            elif kind == "adjusted_on_agent_reason":
                rows.append(
                    ("agent", f"Adjusted for a column on its own reason: {d['detail']}", "")
                )
            elif kind == "code_decision":
                rows.append(("code", f"Set by rule: {d['detail']}", ""))
            elif kind == "lock":
                said = (
                    f"; teach-back by {_who(d.get('teach_back_by'))}"
                    if d.get("teach_back_by")
                    else ""
                )
                rows.append((_who(d.get("by")), f"Locked the design{said}", d.get("at") or ""))
            elif kind == "unseal":
                rows.append(
                    (
                        _who(d.get("by")),
                        (
                            f"The results were open, with no unseal step: {d.get('detail')}"
                            if d.get("open_seal")
                            else f"Opened the sealed results: {d.get('detail')}"
                        ),
                        d.get("at") or "",
                    )
                )
            elif kind == "claim_acceptance":
                verb = "Accepted" if d.get("accepted") else "Did not accept"
                words = d.get("teach_back")
                rows.append(
                    (
                        _who(d.get("by")),
                        f"{verb} the claim of {d.get('hypothesis_id')}"
                        + (f': "{words}"' if words else ""),
                        d.get("at") or "",
                    )
                )
        for a in self.answers:
            asked = str(a.get("question") or a.get("topic") or plain(a.get("action") or "decision"))
            asked = asked if asked.endswith((".", "?", ":", "!")) else asked + "."
            said = "; ".join(str(x) for x in (a.get("answer"), a.get("reason")) if x)
            who = _who(a.get("actor")) + (f" (by rule: {a['by_rule']})" if a.get("by_rule") else "")
            rows.append(
                (
                    who,
                    f"{plain(a.get('stage') or 'stage')}: {asked} "
                    f"Answer: {said or 'no words recorded'}",
                    a.get("at") or "",
                )
            )
        if unbacked:
            rows.append(
                (
                    "code and model",
                    f"{unbacked} more readings nobody stands behind yet (a rule's default or a "
                    "one-shot model reading); the manifest lists each",
                    "",
                )
            )
        return rows

    def provenance(self) -> None:
        r = self.report
        lock, replication = get(self.objects, LOCK), as_dict(self.bundle.get("replication_package"))
        r.add("h", 2, "Appendix: provenance, members and checklist")
        for hid, entry in as_dict(self.bundle.get("grade")).items():
            r.add(
                "p",
                f"{hid}: the records carry the letter {entry.get('grade')}, a summary of the "
                "computation and of whether any limit bears on the claim; the finding above "
                "states each dimension.",
            )
        missing = as_list(
            as_dict(as_dict(get(self.objects, RESULT).get("quality")).get("validation")).get(
                "missing_items"
            )
        )
        if missing:
            r.add("p", "What the result package says it still lacks:")
            r.add("ul", [f"{m.get('item')}: {m.get('action')}" for m in missing])
        if lock:
            r.add(
                "p",
                f"Locked by {_who(lock.get('locked_by'))} at {lock.get('locked_at')}. Plan hash "
                f"{lock.get('spec_hash')}; program hash {lock.get('program_hash')}; split "
                f"digest {lock.get('split_digest')}.",
            )
        for source in self.pkg.get("inputs") or []:
            r.add(
                "p",
                f"Source {source['name']}: sha256 {source['sha256']} ({source['rows']} rows; "
                "private, not in this package).",
            )
        programs = as_list(replication.get("programs"))
        if programs:
            self.table(
                ["Program", "Program sha256 (the digest the lock hashes)", "Computation sha256"],
                [
                    (
                        p.get("experiment_id"),
                        p.get("program_sha256"),
                        p.get("computation_sha256") or "not recorded",
                    )
                    for p in programs
                ],
                "The computation digest covers what the program computes; compare it with the "
                "one the plan records for the first answer.",
            )
        pipeline = [
            c
            for c in as_list(as_dict(get(self.objects, RESULT).get("provenance")).get("code"))
            if isinstance(c, dict) and c.get("kind") == "pipeline"
        ]
        for c in pipeline:
            r.add("p", f"{PIPELINE_LEAD} {c.get('entrypoint')}; sha256 {c.get('sha256')}.")
        libraries = as_dict(replication.get("library_versions"))
        if libraries:
            r.add("p", "Libraries: " + ", ".join(f"{k} {v}" for k, v in libraries.items()) + ".")
        environments = [
            e
            for e in as_list(
                as_dict(get(self.objects, RESULT).get("provenance")).get("environments")
            )
            if isinstance(e, dict)
        ]
        if environments:
            self.table(
                ["Environment", "Runtime", "Packages", "Hardware", "OS", "Lockfile sha256"],
                [
                    (
                        e.get("environment_id"),
                        e.get("runtime"),
                        num(e.get("packages")),
                        e.get("hardware"),
                        e.get("os") or "not recorded",
                        e.get("lockfile_sha256"),
                    )
                    for e in environments
                ],
            )
        r.add(
            "p",
            "To reproduce: recompute each program of the lock on the source with the same "
            "sha256, with the seeds of the replication package, and compare each result with "
            "the one in the bundle.",
        )
        pinned = [
            (k, v) for k, v in sorted(as_dict(self.pkg.get("pinned")).items()) if isinstance(v, str)
        ]
        if pinned:
            self.table(["Pinned member", "sha256"], pinned)
        r.add("p", f"Package hash: {self.pkg.get('package_hash')}.")
        files = [f"{f['path']} ({f['role']})" for f in self.pkg.get("files") or []]
        generated = [
            "research_package.json",
            "research_report.md",
            "report.html",
            "references.bib",
        ] + [x.path for x in self.report.figures]
        r.add("p", "Members of the package:")
        r.add("ul", files + [f"{g} (made from the members above)" for g in generated])


#: How the interval of a result was computed, by the ``se_method`` the result records.
_SE_WORDS = {
    "model": "from the fitted model, rows read as independent",
    "hc3": "robust to unequal variance (HC3)",
    "cluster": "clustered by the unit the rows repeat",
}


#: The origins of a hypothesis whose sentence code set from the researcher's own claim: no model
#: wrote it, so it is not marked as a model's.
_STATED_BY_RESEARCHER = ("student", "user")


def _statement(hypothesis: Mapping[str, Any]) -> str:
    """The hypothesis as the plan states it, marked as a model's words only when a model wrote
    them."""
    text = str(hypothesis.get("statement") or "")
    return text if hypothesis.get("origin") in _STATED_BY_RESEARCHER else f"{MODEL}{text}"


def designed_power(objects: Mapping[str, Any], hid: Any) -> Any:
    """The power at the smallest effect of interest that the design stage measured on simulated
    tables for ``hid``, or None when it measured none."""
    diagnosis = as_dict(as_dict(get(objects, PLAN).get("design_diagnosis")).get("hypotheses"))
    return as_dict(as_dict(diagnosis.get(hid)).get("power")).get("value")


def _grouped(lines: Sequence[str], records: Sequence[Mapping[str, Any]]) -> list[str]:
    """``lines`` with each set of two or more lines that limit records of one kind and rule
    state shown once: the first line, then the subjects of the others. A line no record states
    stays as it is."""
    of_text = {str(r.get("text")): r for r in records if r.get("text")}
    groups: dict[tuple[Any, Any], list[str]] = {}
    for line in lines:
        record = of_text.get(line)
        if record is not None:
            groups.setdefault((record.get("kind"), record.get("rule")), []).append(line)
    out: list[str] = []
    for line in lines:
        record = of_text.get(line)
        group = (
            groups.get((record.get("kind"), record.get("rule")), []) if record is not None else []
        )
        if len(group) < 2:
            out.append(line)
        elif line == group[0]:
            others = "; ".join(str(of_text[x].get("subject")) for x in group[1:])
            out.append(f"{line}; the same holds for {len(group) - 1} more: {others}")
    return out


def _spec_state(row: Mapping[str, Any]) -> str:
    if row.get("not_computed"):
        return f"not computed: {row['not_computed']}"
    return str(row.get("verdict") or ("not recorded" if row.get("planned") else "no verdict"))


def build(
    objects: Mapping[str, Any],
    pkg: Mapping[str, Any],
    answers: Sequence[Mapping[str, Any]] = (),
    premises: Sequence[SettledPremise] = (),
    case: Mapping[str, Any] | None = None,
) -> Report:
    builder = _Builder(objects, pkg, answers, premises, case)
    builder.cover()
    builder.done()
    builder.results()
    builder.meaning()
    builder.known()
    builder.data_and_decisions()
    builder.provenance()
    return builder.report

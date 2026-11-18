"""The report of the package, ordered for a reader with ten minutes: the answer and its state
first, then what was done, the results with their figures, what they mean, what was known before,
the data and who decided what, and last the provenance. The words are plain; every number is read
from an object; a section prints only the facts the objects hold."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from management.research.package import figures as fig
from management.research.package.common import (
    BUNDLE,
    LITERATURE,
    LOCK,
    MODEL,
    NOT_HELD,
    PLAN,
    RESULT,
    SNAPSHOT,
    as_dict,
    as_list,
    freshness,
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
from management.research.package.manifest import QUESTION_LEAD
from management.research.package.references import (
    doi_link,
    evidence_rows,
    parse_bibtex,
    reference_list,
    reference_text,
)
from management.research.package.render import Placed, Report
from management.research.package.specs import adjustment_words, covariates_of, specifications

_WHO = {"user": "researcher", "pi": "AI PI", "system": "system", "model": "model"}
_CODE_WORDS = {
    "adjustment_flips": "the estimate changes a lot when one column leaves the adjustment",
    "adjustment_dependent": "the estimate depends on the choice of adjustment",
    "rivals_open": "rival explanations are still open",
    "not_fresh": "the rows were seen in earlier runs",
    "not_computed": "a result was not computed",
}
_NEXT_WORDS = {
    "collect_more_data": "collect more data.",
    "explore_signal": "explore the signal.",
    "replicate": "replicate the result on new data.",
    "revise_plan": "revise the plan.",
}
_SIZE_WORDS = {
    "above_margin": "beyond the margin of {m} that matters",
    "below_margin": "inside the margin of {m}, too small to matter",
    "not_settled": "so the data do not settle whether it passes the margin of {m}",
    "opposite": "in the opposite direction to the one predicted",
    "direction": "in the predicted direction; no margin was judged",
}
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
_CLAIM_WITHHELD = ("invalid", "inconclusive")
_OWNER_ORDER = ("researcher", "data owner", "next study")
_MORE_THAN = 5


def _who(value: Any) -> str:
    return _WHO.get(str(value), str(value) if value else "not recorded")


def _codes(assessment: Mapping[str, Any]) -> str:
    codes = [_CODE_WORDS.get(str(c), plain(c)) for c in as_list(assessment.get("codes"))]
    return f" ({'; '.join(codes)})" if codes else ""


def claim_opening(row: Mapping[str, Any], verdict: Mapping[str, Any]) -> str:
    """The first words of the answer: the state of the claim, before any estimate."""
    assessment = row["claim_assessment"]
    value = assessment.get("value")
    reason = (verdict.get("assessment") or {}).get("reason")
    if value in _CLAIM_WITHHELD:
        return f"Claim withheld ({value}){_codes(assessment)}: {reason or NOT_HELD}"
    if value == "unsupported":
        return f"Claim not supported{_codes(assessment)}."
    if value == "supported":
        return f"Claim supported{_codes(assessment)}."
    return "Claim assessment: none recorded."


def _next_step(step: Any) -> str:
    if step == "write_paper":
        return (
            "The result is ready to use as it stands; a manuscript is optional and reads this "
            "package."
        )
    if not step:
        return "Not recorded."
    words = _NEXT_WORDS.get(str(step), f"{plain(step)}.")
    return words[:1].upper() + words[1:]


def _class(estimate: Mapping[str, Any], margin: Any) -> str | None:
    low, high = estimate.get("ci_low"), estimate.get("ci_high")
    if not (is_number(low) and is_number(high) and is_number(margin)):
        return None
    if low >= margin:
        return "above"
    if high <= -margin:
        return "below"
    if low >= -margin and high <= margin:
        return "inside"
    return "unsettled"


def _flips(result: Mapping[str, Any], margin: Any) -> list[dict[str, Any]]:
    """The fits that leave one adjustment column out and land on another side of the margin than
    the main estimate."""
    own = _class(as_dict(result.get("estimate")), margin)
    fits = as_list(
        as_dict(as_dict(result.get("unmeasured_confounding")).get("without")).get("fits")
    )
    found = []
    for fit in fits:
        if own and _class(fit, margin) not in (None, own):
            found.append(fit)
    return found


def _timing_source(objects: Mapping[str, Any], hid: Any, column: str) -> str:
    """Who made the assumption that a column was measured before the exposure, and whether
    anyone confirmed it."""
    entry = as_dict((get(objects, PLAN).get("robustness") or {}).get(hid))
    if column in as_dict(entry.get("timing_answers")) and entry.get("timing_confirmed"):
        return f"made and confirmed by the {_who(entry.get('timing_source') or 'researcher')}"
    if column in as_dict(entry.get("timing_agent_order")):
        return "made by the agent on its own reason; nobody has confirmed it"
    item = as_dict(
        as_dict(as_dict(get(objects, SNAPSHOT).get("timeline")).get("columns")).get(column)
    )
    if item.get("source"):
        return f"proposed by the {_who(item.get('source'))}; status: {plain(item.get('status'))}"
    return "no object says who made it"


def _answer(
    row: Mapping[str, Any],
    verdict: Mapping[str, Any],
    hypothesis: Mapping[str, Any],
    result: Mapping[str, Any],
) -> str:
    """The answer in two sentences, from the numbers and the headline's own fields."""
    headline = as_dict(verdict.get("headline"))
    size, margin = headline.get("size"), row["margin"]
    rule = hypothesis.get("decision_rule") or {}
    if size not in _SIZE_WORDS or row["estimate"] is None:
        return str(headline.get("text") or "No headline is recorded for this result.")
    unit = f" ({rule['sesoi_unit']})" if rule.get("sesoi_unit") else ""
    first = (
        f"The estimate is {num(row['estimate'])}{unit}, 95% interval {num(row['ci_low'])} to "
        f"{num(row['ci_high'])}, {_SIZE_WORDS[size].format(m=num(margin))}."
    )
    second = []
    limit = headline.get("limit")
    if limit == "association" or verdict.get("claim_ceiling") == "association":
        second.append(
            "It is an association: the design cannot show that one column causes the other."
        )
    if limit == "seen_before":
        earlier = as_dict(verdict.get("not_fresh")).get("earlier_runs")
        second.append(
            "These rows were used in "
            + (f"{earlier} earlier runs" if earlier else "earlier runs")
            + ", so this is a second look, not a new test of the claim."
        )
    elif limit and limit != "association":
        second.append(f"The claim is limited by: {plain(limit)}.")
    flips = _flips(result, margin)
    if flips:
        fit = flips[0]
        second.append(
            f"It also depends on the adjustment: without {fit.get('covariate')} the estimate is "
            f"{num(fit.get('value'))} (95% interval {num(fit.get('ci_low'))} to "
            f"{num(fit.get('ci_high'))})."
        )
    elif "adjustment_flips" in as_list(verdict.get("flags")) and verdict.get("adjustment_note"):
        second.append(str(verdict["adjustment_note"]))
    return " ".join([first, *second])


def _rests_on(
    objects: Mapping[str, Any],
    row: Mapping[str, Any],
    verdict: Mapping[str, Any],
    result: Mapping[str, Any],
) -> list[str]:
    items = []
    for fit in _flips(result, row["margin"])[:2]:
        column = str(fit.get("covariate"))
        items.append(
            f"{column} was measured before the exposure, so it belongs in the adjustment. This "
            f"assumption was {_timing_source(objects, row['hypothesis_id'], column)}."
        )
    if "rivals_open" in row["claim_assessment"].get("codes", []):
        items.append(
            "No column measures a cause of both the exposure and the outcome, so such a cause "
            "cannot be excluded; this limit comes from the table, not from a choice."
        )
    return items[:2]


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
    ):
        self.objects, self.pkg, self.answers = objects, pkg, answers
        self.bundle = get(objects, BUNDLE)
        self.report = Report()
        self.summary = list(pkg.get("summary") or [])

    # ---- figures ------------------------------------------------------------------------

    def place(self, draft: fig.Draft | None) -> None:
        if draft is None:
            return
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
        self.report.add("table", list(header), [list(r) for r in rows], caption)

    # ---- sections -----------------------------------------------------------------------

    def cover(self) -> None:
        r = self.report
        r.add("h", 2, "1. The question and the answer")
        if not self.summary:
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
            speaks = as_dict(hypothesis.get("speaks_for"))
            claim = claim_opening(row, verdict)
            states = (
                f"Three separate readings: execution {row['execution_status'] or 'not recorded'}; "
                f"statistical verdict {row['verdict'] or 'not recorded'}; claim assessment "
                f"{row['claim_assessment'].get('value') or 'not recorded'}."
            )
            question = [
                ("Question", f"{hid}. {MODEL}{row['statement']}"),
                ("Who it is about", str(speaks.get("rows_words") or NOT_HELD)),
            ]
            answer = ("Answer", _answer(row, verdict, hypothesis, result))
            state = ("Claim", f"{claim} {states}")
            withheld = row["claim_assessment"].get("value") in _CLAIM_WITHHELD
            items: list[tuple[str, Any]] = (
                [state, *question, answer] if withheld else [*question, answer, state]
            )
            rests = _rests_on(self.objects, row, verdict, result)
            if rests:
                items.append(("What this rests on", rests))
            items += [
                ("How fresh the rows are", _fresh_words(freshness(verdict) if verdict else None)),
                ("Independent computations", _computations(result)),
                ("Next step", _next_step(row["next_step"])),
            ]
            r.add("cover", items)
            self.place(fig.specification_figure(self.objects, hypothesis))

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

    def _assumptions(self) -> list[tuple[Any, ...]]:
        rows: list[tuple[Any, ...]] = []
        timeline = as_dict(as_dict(get(self.objects, SNAPSHOT).get("timeline")).get("columns"))
        for column, item in sorted(timeline.items()):
            if item.get("value"):
                rows.append(
                    (
                        f"{column} was measured "
                        f"{_WHEN_WORDS.get(str(item.get('value')), plain(item.get('value')))}",
                        _who(item.get("source")),
                        plain(item.get("status")),
                    )
                )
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
            r.add(
                "p",
                f"Main estimate on the confirmation rows, planned design: {num(row['estimate'])}, "
                f"95% interval {interval(row['ci_low'], row['ci_high'])}, p {num(row['p'])}, "
                f"{num(row['rows_used'])} rows, margin {num(row['margin'])}.",
            )
            for words in _practical(verdict, self.bundle, hid):
                r.add("p", words)
            if verdict.get("headline", {}).get("text"):
                r.add("p", "In the words the code wrote: " + str(verdict["headline"]["text"]))
            self.place(fig.lock_figure(self.objects, hypothesis))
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
                            interval(s["low"], s["high"]),
                            num(s["p"]),
                            num(s["n"]),
                            s["verdict"] or "the plan",
                        )
                        for s in specs
                    ],
                )
            if specs and any(s["metric"] != specs[0]["metric"] for s in specs):
                r.add(
                    "p",
                    "A row on another scale is in the table and not in the first figure, because "
                    "its numbers do not share that axis.",
                )
            if verdict.get("adjustment_note"):
                r.add("p", str(verdict["adjustment_note"]))
            self._sensitivity(hypothesis, verdict)
            self._groups(hid)
            self._diagnostics(result)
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

    def _groups(self, hid: Any) -> None:
        for entry in as_list(self.bundle.get("tables_and_figures")):
            if entry.get("chart_key") == "table_one":
                self._table_one(entry, hid)
        for entry in as_list(self.bundle.get("tables_and_figures")):
            draft = fig.group_figure(entry) if fig.is_group_entry(entry) else None
            if draft is None:
                continue
            self.place(draft)
            rows = fig.group_rows(entry)
            self.table(
                ["Level", "Estimate", "95% interval", "Rows"],
                [
                    (
                        x["label"],
                        num(x["value"]),
                        interval(x["low"], x["high"]),
                        x["detail"].removeprefix("· "),
                    )
                    for x in rows
                ],
            )

    def _table_one(self, entry: Mapping[str, Any], hid: Any) -> None:
        found = as_dict(as_dict(as_dict(entry.get("data")).get("hypotheses")).get(hid))
        groups = as_list(found.get("groups"))
        if not groups:
            return
        header = ["Column and level"] + [f"{g.get('label')} (n {num(g.get('n'))})" for g in groups]
        names: dict[str, dict[int, str]] = {}
        for i, g in enumerate(groups):
            for column in as_list(g.get("columns")):
                for level in as_list(column.get("levels")):
                    if is_number(level.get("share")):
                        key = f"{column.get('column')}: {level.get('label')}"
                        names.setdefault(key, {})[i] = f"{level['share'] * 100:.1f}%"
        if not names:
            return
        self.table(
            header,
            [[k, *[v.get(i, "") for i in range(len(groups))]] for k, v in names.items()],
            "Table 1. Who is in each exposure group: the share of the group at each level of a "
            "column.",
        )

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
                    _DIAGNOSTIC_WORDS.get(str(d.get("check")), "no description recorded"),
                    num(d.get("value")),
                    "yes" if d.get("bad") else "no",
                )
                for d in checks
            ],
        )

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
            rows.append(
                (
                    f"{card.get('exposure')} and {card.get('outcome')}, "
                    f"{card.get('direction') or 'direction not stated'}",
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
        for row in self.summary:
            hid = row["hypothesis_id"]
            verdict = main_verdict(self.bundle, main_id(self.hypothesis(hid)))
            for words in _readings(self.objects, self.bundle, verdict, hid):
                r.add("model", words)
            assessment = as_dict(verdict.get("assessment"))
            r.add("p", f"{hid}: {claim_opening(row, verdict)}")
            if (
                assessment.get("reason")
                and row["claim_assessment"].get("value") not in _CLAIM_WITHHELD
            ):
                r.add("p", f"Why: {assessment['reason']}")
        for hid, entry in as_dict(self.bundle.get("grade")).items():
            r.add(
                "p",
                f"{hid}: evidence grade {entry.get('grade')}, from the points the code gave "
                "the result.",
            )
            if as_list(entry.get("reasons")):
                r.add("ul", [str(x) for x in as_list(entry.get("reasons"))])
        limits = as_list(get(self.objects, SNAPSHOT).get("table_limits"))
        if limits:
            r.add("h", 3, "Limits of the data")
            r.add("ul", [str(x) for x in limits])
        r.add("h", 3, "Open questions, by who can settle them")
        questions = self.pkg.get("open_questions") or []
        if not questions:
            r.add("p", NOT_HELD)
        for owner in _OWNER_ORDER:
            mine = [
                q["question"].removeprefix(QUESTION_LEAD[owner])
                for q in questions
                if q["owner"] == owner
            ]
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
        missing = as_list(
            as_dict(as_dict(get(self.objects, RESULT).get("quality")).get("validation")).get(
                "missing_items"
            )
        )
        if missing:
            r.add("p", "What the result package says it still lacks:")
            r.add("ul", [f"{m.get('item')}: {m.get('action')}" for m in missing])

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
        r.add("p", sentence)
        for cell in as_list(as_dict(base.get("evidence_map")).get("cells")):
            directions = ", ".join(
                f"{n} {plain(k)}" for k, n in as_dict(cell.get("directions")).items()
            )
            r.add(
                "p",
                f"On {cell.get('exposure')} and {cell.get('outcome')}: "
                f"{cell.get('study_count')} studies, certainty {cell.get('certainty')} "
                f"({'; '.join(as_list(cell.get('certainty_reasons')))}); strongest design "
                f"{cell.get('strongest_design')}; directions as the review coded them: "
                f"{directions or 'none'}; gaps: "
                f"{'; '.join(as_list(cell.get('gaps'))) or 'none recorded'}.",
            )
        rows = evidence_rows(self.objects)
        if rows:
            self.table(
                ["Study", "Design", "Direction", "Effect as quoted", "Risk of bias"],
                rows,
                "Effects are quoted as the abstracts state them. They are not pooled and not "
                "put on the scale of this table.",
            )
        refs = reference_list(self.objects)
        entries = parse_bibtex(base.get("bibtex"))
        if refs:
            r.add(
                "p",
                f"References cited above ({len(refs)} of the {len(entries)} the review holds; "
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
        if restrictions:
            r.add("p", "Limits of the review:")
            r.add("ul", [str(x) for x in restrictions[:2]])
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
        r.add("h", 3, "Who decided what")
        decided = self._decided()
        if decided:
            self.table(["Who", "Decision", "When"], decided)
        else:
            r.add("p", NOT_HELD)

    def _decided(self) -> list[tuple[Any, ...]]:
        rows: list[tuple[Any, ...]] = []
        for d in self.pkg.get("decisions") or []:
            kind = d["kind"]
            if kind == "timing_answer":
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
                        f"Opened the sealed results: {d.get('detail')}",
                        d.get("at") or "",
                    )
                )
            elif kind == "claim_acceptance":
                verb = "Accepted" if d.get("accepted") else "Did not accept"
                rows.append(
                    (
                        _who(d.get("by")),
                        f"{verb} the claim of {d.get('hypothesis_id')}",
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
        return rows

    def provenance(self) -> None:
        r = self.report
        lock, replication = get(self.objects, LOCK), as_dict(self.bundle.get("replication_package"))
        r.add("h", 2, "7. Provenance and how to reproduce")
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
                ["Program", "sha256"],
                [(p.get("experiment_id"), p.get("program_sha256")) for p in programs],
            )
        libraries = as_dict(replication.get("library_versions"))
        if libraries:
            r.add("p", "Libraries: " + ", ".join(f"{k} {v}" for k, v in libraries.items()) + ".")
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


def _fresh_words(state: str | None) -> str:
    if not state:
        return "not recorded."
    if state == "new test":
        return "New test: no earlier run of the platform used these rows for this claim."
    return state.capitalize() + "."


def _practical(verdict: Mapping[str, Any], bundle: Mapping[str, Any], hid: Any) -> list[str]:
    """The effect on a practical scale, when a stage published one under a known name."""
    found = []
    for item in (
        verdict.get("practical_effect"),
        as_dict(bundle.get("practical_effects")).get(hid),
    ):
        words = (
            item
            if isinstance(item, str)
            else as_dict(item).get("text") or as_dict(item).get("words")
        )
        if words:
            found.append(f"On a practical scale: {words}")
    return found


def _readings(
    objects: Mapping[str, Any], bundle: Mapping[str, Any], verdict: Mapping[str, Any], hid: Any
) -> list[str]:
    """The readings a model wrote of the result, when a stage published them."""
    raw = (
        verdict.get("readings")
        or bundle.get("readings")
        or as_dict(get(objects, RESULT).get("results")).get("readings")
    )
    items = raw.get(hid) if isinstance(raw, dict) else raw
    out = []
    for item in [items] if isinstance(items, str) else as_list(items):
        if isinstance(item, dict) and item.get("hypothesis_id") not in (None, hid):
            continue
        words = (
            item
            if isinstance(item, str)
            else as_dict(item).get("text") or as_dict(item).get("reading")
        )
        if words:
            out.append(f"{MODEL}{words}")
    return out


def build(
    objects: Mapping[str, Any], pkg: Mapping[str, Any], answers: Sequence[Mapping[str, Any]] = ()
) -> Report:
    builder = _Builder(objects, pkg, answers)
    builder.cover()
    builder.done()
    builder.results()
    builder.meaning()
    builder.known()
    builder.data_and_decisions()
    builder.provenance()
    return builder.report

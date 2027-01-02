"""The report of the package, in the order of a Registered Report (Chambers & Tzavella 2022): the
question and the plan as they stood before any result, then the results read by the rules written
before them, then every deviation beside the plan it departs from, the limitations, the
researcher's own conclusions, and how to check each number.

It is written from what the Workspaces recorded; nothing in it is new: a sentence is either a
recorded product, a computed result, or the researcher's own words, marked as such."""

from __future__ import annotations

from collections.abc import Iterable, Mapping

from logos_design.model import Protocol
from logos_design.parts import AS_RECORDED
from logos_design.standard import ALPHA, coverage, exact

from logos_execution.answer import widened
from logos_execution.decide import Decision
from logos_execution.family import Reading
from logos_execution.forks import ForkReading, agrees, names_of
from logos_execution.label import Deviation
from logos_execution.package import Product
from logos_execution.results import Arm
from logos_execution.words import Scale, both

#: the reporting guidelines a reader checks the report against (``contents.GUIDELINES``)
GUIDELINES = {
    "TRIPOD+AI": "(Collins et al. 2024): a prediction model, developed and validated",
    "REFORMS": "(Kapoor et al. 2024): a study that uses machine learning",
    "STROBE": "(von Elm et al. 2007): an observational study",
}

#: a design whose unit is not known
PLAIN = Scale({}, {})

LEVEL_TEXT = {
    "confirmation": "confirmation",
    "exploration": "exploration (not checked on other rows)",
    "not_usable": "not usable",
}


def _table(head: list[str], rows: Iterable[list[str]]) -> str:
    def cell(text: str) -> str:
        return text.replace("|", "\\|").replace("\n", " ")

    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    lines += ["| " + " | ".join(cell(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def _limit(x: dict) -> str:
    """One entry of ``contents.limitations`` as a line."""
    text, who = str(x["text"] or ""), f"{x['member']}: " if x.get("member") else ""
    if x["source"] == "dry_run":
        text = f"The dry run warned: {text} {x['detail']}"
    elif x["source"] == "diagnosis":
        power, low = x["power_at_the_margin"], x["power_at_the_margin_low"]
        at = "not known" if power is None else f"{power:.0%}"
        at += "" if low is None else f" ({low:.0%} if the sealed rows are noisier)"
        text = (
            "The chance, worked out before the run, that these rows show the smallest difference "
            f"that matters, if it is there: {at}. {text}"
        )
    elif x["source"] == "request":
        text = f"Asked of the {x['to']} Workspace and not part of this result: {text} ({x['why']})"
    elif x.get("stands"):
        by = f" ({x['model']})" if x.get("model") else ""
        text = f"An independent reviewer{by} noted, on {_point(x)}"
    elif x["source"] == "review" and x["kind"] != "not_current":
        text = f"Not independently reviewed: {text}"
    return who + text.rstrip()


def _point(x: Mapping) -> str:
    """A point of the review: what it is on, what is wrong, what harm it does, how it stands."""
    said = (f"{x['where']}: {x['text']}", x["harm"], f"How it stands: {x['stands']}")
    return " ".join(f"{t.strip().rstrip('.')}." for t in said if t.strip())


#: every limit on record; the page gives those that bear on the answer (``page._limits``)
LIMITS_FILE = "limitations.md"


def _limitations(held: Mapping) -> list[str]:
    """Every limit the contents hold, then the minor points of the independent reviews and what
    became of all of them."""
    done = [x for x in held.get("reviews") or [] if x["state"] == "done"]
    out = list(dict.fromkeys(f"- {_limit(x)}" for x in held.get("limitations") or []))
    points = [p for x in done for p in x["points"]]
    if minor := [f"- On {_point(p)}" for p in points if p["level"] == "minor"]:
        out += ["", "Minor points of the review:", "", *minor]
    if done:
        out += ["", f"Independent reviews that read the work: {len(done)} "
                f"({', '.join(dict.fromkeys(x['model'] or '' for x in done))}). "
                f"{held.get('review_counts') or 'They noted nothing'}."]  # fmt: skip
    return out or ["- None recorded."]


def limits_file(held: Mapping) -> bytes:
    """``LIMITS_FILE``. Inside the report these fifty lines or so, most of them on the plan or on
    how the work went, outweighed the answer: of ten reports whose first page was read as
    answering, none was once they stood beside it (30/12)."""
    return "\n".join(["# Everything on record that limits this study", "", *_limitations(held),
                      ""]).encode("utf-8")  # fmt: skip


#: The question each test of a rule answers, in the report's words.
TESTS = {
    "better": "better than zero",
    "worse": "worse than zero",
    "beyond_margin": "beyond the margin",
    "beyond_margin_worse": "beyond the margin on the worse side",
    "within_margin": "within the margin",
}


def _ran_with(d: Decision) -> dict:
    """A decision as the words of a result read it."""
    low, high = d.interval
    return {"estimate": d.estimate, "low": low, "high": high, "alpha": d.alpha}


def _tests(r: Reading) -> str:
    """Each test's p-value, and after the family's adjustment when there is one."""
    d = r.decision
    if d is None or not d.p:
        return "—"
    return "; ".join(
        f"{TESTS.get(k, k.replace('_', ' '))}: {p:.2g}"
        + (f" ({d.p_adjusted[k]:.2g})" if k in d.p_adjusted else "")
        for k, p in d.p.items()
    )


def _ranges(d: Decision, s: Scale) -> str:
    """The range of a result, and the wider one its answer is read on beside others."""
    out = s.range(_ran_with(d))
    return out + (f"; with the others, {s.range(wide)}" if (wide := widened(d)) else "")


def _concluded(r: Reading, held: Mapping) -> str:
    """The rule's conclusion, and the checks that answer otherwise (``words.both``)."""
    if r.decision is None:
        return r.why_no_conclusion or "—"
    said = " ".join(
        both({**a, "results": [x for x in a["results"] if x["key"] == r.key]})
        for a in held.get("answers") or []
    ).strip()
    return f"{r.decision.text}. {said}" if said else r.decision.text


def _models(p: Protocol) -> bool:
    """Whether the design compares models, not a registered estimate."""
    return any(c.role != "estimate" for c in p.matrix)


def _by_fold(arms: list) -> list[str]:
    """Average precision fold by fold beside the share of positives of each fold, which is what a
    guess scores: where the share moves from fold to fold, a mean over the folds hides it."""
    out: list[str] = []
    for member, part in dict.fromkeys((m, p) for m, p, _ in arms):
        mine = [a for m, p, a in arms if (m, p) == (member, part) and a.by_fold]
        guess = next((a for a in mine if a.metric == "prevalence"), None)
        models = [a for a in mine if a.metric == "average_precision"]
        if guess is None or not models:
            continue
        rows = [
            [str(i), exact(share), *(exact(a.by_fold[i - 1]) if i <= len(a.by_fold) else "—"
                                       for a in models)]
            for i, share in enumerate(guess.by_fold, 1)
        ]  # fmt: skip
        out += [
            f"{member} on the {part} rows, fold by fold: the share of positives is what a guess "
            "scores in average precision, so each model is read against its own fold's share.",
            "",
            _table(["Fold", "Share of positives", *(a.name for a in models)], rows),
            "",
        ]
    return out


def _fork_row(f: ForkReading, s: Scale) -> list[str]:
    if f.posterior is not None:
        p = f.posterior
        said = (
            f"P(worse) {p['worse']:.1%}, P(equivalent) {p['equivalent']:.1%}, "
            f"P(better) {p['better']:.1%}"
        )
        return [f.member, f.name, f.part, f.item or "", said, f.main_text or f.main or "—", "—"]
    if f.decision is not None:
        d = f.decision
        result = f"{f.item}: {s.result(_ran_with(d))}"
        holds = {None: "—", True: "yes", False: "**no**"}[agrees(f.fork, f.holds)]
        if f.why:
            holds = f.why
        return [f.member, f.name, f.part, result, d.text, f.main_text or f.main or "—", holds]
    return [f.member, f.name, f.part, f.why or "", "—", "—", "—"]


def render(
    *,
    held: Mapping,
    products: list[Product],
    protocols: dict[str, Protocol],
    readings: list[Reading],
    deviations: list[Deviation],
    conclusions: dict[str, str],
    not_computed: list[str],
    forks: Iterable[ForkReading] = (),
    analyses: Iterable[dict] = (),
    arms: Iterable[tuple[str, str, Arm]] = (),
    run_coverage: list[dict] | None = None,
    first_page: str = "",
) -> str:
    """The report as Markdown: ``first_page`` (``page.first_page``), which gives the answer, then
    the whole record as an appendix. ``held``: the contents of the package (``contents.build``);
    ``protocols``: each design's locked Protocol by design id; ``conclusions``: the researcher's
    own conclusion by hypothesis id."""
    said = {d["design"]: Scale(d, held["data"]) for d in held.get("designs") or []}
    names = {(d, k): name for d, p in protocols.items() for k, name in names_of(p).items()}
    out = [f"# {held['title']}", ""]
    member_of = {r.design: r.member for r in readings}
    stale = [p for p in products if p.stale]
    if stale:
        out += [
            "> **Stale.** "
            + "; ".join(f"{p.title} ({p.stage}) changed since it was handed on" for p in stale)
            + ". The results below read the versions named by their hashes.",
            "",
        ]
    if first_page:
        out += [first_page, "# Appendix: the full record", ""]
    out += ["## 1. What each stage handed on", ""]
    out.append(
        _table(
            ["Stage", "Product", "Kind", "sha256"],
            ([p.stage, p.title, p.kind, f"`{p.sha256[:16]}…`"] for p in products),
        )
    )
    out += ["", "## 2. The plan, locked before any result", ""]
    for design, p in protocols.items():
        out += [f"### {member_of.get(design, design)}: {p.question.text}", ""]
        if p.estimand is not None:
            e = p.estimand
            out += [
                f"- Population: {e.population}",
                f"- Compared: {e.contrast}",
                f"- Summary: {e.summary}",
            ]
            if e.prediction:
                out.append(f"- Prediction: {e.prediction}")
            if e.falsification:
                out.append(f"- Refuted if: {e.falsification}")
            if e.answered_when:
                out.append(f"- Answered when: {e.answered_when}")
        out += [
            f"- Level locked: {p.level}; rows of the confirmation: {p.ceiling.basis or 'none'}",
            f"- Validation: {p.validation.scheme}; test: {p.analysis.test}; "
            f"multiplicity: {p.analysis.multiplicity}",
            f"- Rule: {p.analysis.rule.said()}",
            *(
                [
                    "- The sealed rows: the models fitted on the development rows score the sealed "
                    "rows once; each comparison is one difference there, with a paired bootstrap "
                    "interval. "
                    "Whether that confirms is the level each result carries below. "
                    "The summary above is the development rows' lead."
                ]
                if p.ceiling.basis == "sealed_part" and _models(p)
                else [
                    "- The sealed rows: the same method is computed once on the sealed rows alone. "
                    "Whether that confirms is the level each result carries below."
                ]
                if p.ceiling.basis == "sealed_part"
                else []
            ),
            "",
        ]
    out += ["## 3. Results, read by the rules", ""]
    if run_coverage:
        statuses = {
            "finished": "Finished",
            "failed": "Failed",
            "running": "Running",
            "interrupted": "Interrupted",
            "not_run": "Pending",
        }
        out += [
            "### Runs and data coverage",
            "",
            "Counts for each part are before any analysis-specific exclusions. "
            "A dash marks a count missing from the run record.",
            "",
            _table(
                [
                    "Hypothesis", "Part", "Status", "Rows in this part", "Whole data version",
                    "Results",
                ],
                (
                    [
                        row["member"], row["part"], statuses[row["status"]],
                        *["—" if row[key] is None else f"{row[key]:,}"
                          for key in ("scope_rows", "version_rows", "result_items")],
                    ]
                    for row in run_coverage
                ),
            ),
            "",
        ]  # fmt: skip

    out.append(
        _table(
            [
                "Hypothesis",
                "Result",
                "Rows",
                "Independent units",
                "Level",
                "Estimate",
                "Interval",
                "Conclusion",
                "p (adjusted)",
                "Adjusted",
            ],
            (
                [
                    r.member,
                    r.item,
                    r.part,
                    "—" if r.units is None else str(r.units),
                    LEVEL_TEXT.get(r.level, r.level),
                    said.get(r.design, PLAIN).exact(r.decision.estimate) if r.decision else "—",
                    _ranges(r.decision, said.get(r.design, PLAIN)) if r.decision else "—",
                    _concluded(r, held),
                    _tests(r),
                    (
                        f"{r.decision.adjusted_by} with {len(r.decision.read_with)} other(s)"
                        if r.decision and r.decision.adjusted_by != "none"
                        else "none"
                    ),
                ]
                for r in readings
            ),
        )  # fmt: skip
    )

    # only the methods behind a result above: a sealed bootstrap is named once the sealed rows ran
    def _ran(part: str) -> bool:
        return any(
            r.part == part and (p := protocols.get(r.design)) is not None and _models(p)
            for r in readings
        )

    intervals = "; ".join(
        text
        for asked, text in (
            (
                _ran("development"),
                "a t interval over the folds, corrected for their overlapping training sets "
                "(Nadeau & Bengio 2003), on the development rows",
            ),
            (
                _ran("sealed"),
                "a paired bootstrap over the independent units on the sealed rows",
            ),
            (
                any(not _models(p) for p in protocols.values()),
                "for an estimate with no model compared, the t interval of the method the plan "
                "names, over the independent units where rows repeat them",
            ),
        )
        if asked
    )
    level = coverage(next((r.decision.alpha for r in readings if r.decision), ALPHA))
    out += [
        "",
        "A confirmation is a claim the plan allowed; an exploration answers for the rows "
        "it read and was not checked on others. The interval is the "
        f"{level} interval before the family's adjustment, and where "
        "results were read together, the wider one that holds for all of them at once"
        + (f" ({intervals}). " if intervals else ". ")
        + "The conclusion is read from the tests after the adjustment, not from the interval: in "
        "the rule's order, the first whose adjusted p-value is under the level (beyond the "
        "margin: the difference exceeds it; within the margin: both one-sided tests against "
        "-margin and +margin, each on the two-sided scale, Schuirmann 1987; better or worse than "
        "zero); none: inconclusive. With no adjustment both say the same; with one, a result "
        "whose interval lies within the margin can still be inconclusive.",
        "",
    ]
    noted = [(r, x) for r in readings for x in [*r.notes, *r.if_blanks_differ]]
    noted += [(r, x) for r in readings if r.units is not None and r.level == "exploration"
              for x in r.reasons]  # fmt: skip
    if noted:
        out += ["What limits a result above:", ""]
        out += [f"- {r.member}, {r.item}: {x}" for r, x in noted]
        out.append("")
    sensed = [r for r in readings if r.sensitivity is not None]
    if sensed:
        out += [
            "Sensitivity after the run (Gelman & Carlin 2014) uses the uncertainty of each "
            "estimate at the unadjusted test threshold. It assumes the true difference equals "
            "the smallest effect that matters. The table gives the chance of detecting it, "
            "and among significant estimates, the chance of a wrong sign and the expected "
            "exaggeration. These quantities describe repeated studies under that assumed effect. "
            "A margin marked 'a loss only' applies to decreases. Results with too few independent "
            "units for this calculation are omitted. The planning diagnosis uses the assumptions "
            "recorded in the locked plan.",
            "",
            _table(
                ["Hypothesis", "Result", "Rows", "Margin", "Power", "Wrong sign", "Exaggeration"],
                (
                    [
                        r.member,
                        r.item,
                        r.part,
                        said.get(r.design, PLAIN).exact(r.sensitivity.true_difference)
                        + (" (a loss only)" if r.loss_only else ""),
                        f"{r.sensitivity.power:.0%}",
                        f"{r.sensitivity.type_s:.1%}",
                        "—"
                        if r.sensitivity.exaggeration is None
                        else f"×{r.sensitivity.exaggeration:.2f}",
                    ]
                    for r in sensed
                    if r.sensitivity is not None
                ),
            ),  # fmt: skip
            "",
        ]
    if not_computed:
        out += ["What could not be computed:", ""] + [f"- {m}" for m in not_computed] + [""]
    arms = list(arms)
    if arms:
        out += [
            "What each model scored by itself, in the primary metric and in every secondary one "
            "the plan locked (the mean over the folds on the development rows, one score on the "
            "sealed rows). The rule reads the differences above, not these:",
            "",
            _table(
                ["Hypothesis", "Rows", "Model", "Metric", "Score"],
                ([member, part, a.name, a.metric, exact(a.value)] for member, part, a in arms),
            ),
            "",
        ]
        out += _by_fold(arms)
    forks = list(forks)
    if forks:
        out += [
            "### The other analyses locked beside the main one",
            "",
            "Each is read by the same locked rule with no adjustment: it says whether the main "
            "conclusion holds when one reasonable choice changes, never a second chance at a "
            "conclusion.",
            "",
            _table(
                [
                    "Hypothesis",
                    "Analysis",
                    "Rows",
                    "Result",
                    "Conclusion",
                    "Main conclusion",
                    "Holds",
                ],
                (
                    _fork_row(f.model_copy(update={"name": names.get((f.design, f.fork), f.name)}),
                              said.get(f.design, PLAIN))
                    for f in forks
                ),
            ),  # fmt: skip
            "",
        ]
    analyses = list(analyses)
    done = [a for a in analyses if a.get("result")]
    failed = [a for a in analyses if not a.get("result")]
    if done:
        rows = []
        for a in done:
            for item in a["result"]["items"]:
                low, high = item.get("low"), item.get("high")
                ci = "" if low is None or high is None else f" [{exact(low)}, {exact(high)}]"
                rows.append([
                    f"#{a['seq']}", member_of.get(a["design"], a["design"]), a["part"],
                    a.get("purpose") or "", item["label"], f"{exact(item['estimate'])}{ci}",
                    str(item["n"]), "yes" if a.get("reproduced") else "**no**",
                ])  # fmt: skip
            for i, t in enumerate(a["result"].get("tables") or [], start=1):
                rows.append([
                    f"#{a['seq']}", member_of.get(a["design"], a["design"]), a["part"],
                    a.get("purpose") or "", t["title"], f"`analyses/{a['seq']}-{i}.csv`", "",
                    "yes" if a.get("reproduced") else "**no**",
                ])  # fmt: skip
        out += [
            "### Analyses beside the plan (exploration)",
            "",
            "Written by the assistant after the plan was locked, run in the sandbox on the rows "
            "the family could read; each is a lead, not a conclusion. Its code is in "
            "`analyses/`, started by `code/platform/analysis_prelude.py`, and it was run twice in "
            "fresh sandboxes.",
            "",
            _table(
                [
                    "Analysis",
                    "Hypothesis",
                    "Rows",
                    "Purpose",
                    "Item",
                    "Estimate",
                    "n",
                    "Same on a re-run",
                ],
                rows,
            ),  # fmt: skip
            "",
        ]
    if failed:
        out += ["Analyses the assistant tried that gave no result:", ""]
        out += [
            f"- #{a['seq']} ({member_of.get(a['design'], a['design'])}, {a['part']} rows): "
            f"{a.get('purpose') or ''}: {a.get('failure') or 'no result'}"
            for a in failed
        ]
        out.append("")
    out += ["## 4. Deviations from the plan", ""]
    locked = [(design, d) for design, p in protocols.items() for d in p.deviations]
    if locked:
        out += [
            "Changes from the platform's defaults, locked with the plan before any result:",
            "",
            _table(
                ["Hypothesis", "What", "The default", "The plan", "Why"],
                (
                    [
                        member_of.get(design, design),
                        d.field,
                        str(d.standard_value),
                        str(d.value),
                        d.reason,
                    ]
                    for design, d in locked
                ),
            ),  # fmt: skip
            "",
            "Changes made while running:",
            "",
        ]
    if deviations:
        out.append(
            _table(
                ["Hypothesis", "What changed", "Why", "After a result", "Changes a test", "When"],
                (
                    [
                        member_of.get(d.design, d.design),
                        d.what,
                        d.why,
                        "yes" if d.after_results else "no",
                        "yes" if d.changes_test else "no",
                        _when(d.at),
                    ]
                    for d in deviations
                ),
            )  # fmt: skip
        )
    else:
        out.append("None after the lock; the departures locked with the plan are in its Protocol.")
    out += ["", "## 5. Limitations", "", "What bears on the answer stands under “What could "
            f"change this answer”. Everything on record is in `{LIMITS_FILE}`: each limit of the "
            "data and the plan, how the work went, and each point of the reviewers with how it "
            "stands."]  # fmt: skip
    out += ["", "## 6. The researcher's conclusions", ""]
    last = [r for r in readings if r.part == "sealed" and r.decision is not None]
    if last:
        out += ["What the locked rule says on the sealed rows, with what limits it:", ""]
        out += [
            f"- {r.item}: **{_concluded(r, held)}** ({LEVEL_TEXT.get(r.level, r.level)})"
            + "".join(
                f" {x}" for x in (*r.notes, *(r.reasons if r.level != "confirmation" else []))
            )
            for r in last
        ]
        out.append("")
        given = list(dict.fromkeys(x for r in last for x in r.conditions))
        if given:
            out += ["These conclusions hold under these conditions:", ""]
            out += [*(f"- {x}" for x in given), ""]
    if conclusions:
        for member, text in conclusions.items():
            out += [f"**{member}** (the researcher's own words): {text}", ""]
            if named := (held.get("named_in_conclusions") or {}).get(member):
                ids = ", ".join(f"{i} is {n}" for i, n in named.items())
                out += [f"In these words, {ids}.", ""]
    else:
        out += ["Not written yet.", ""]
    out += ["## 7. Reporting guidelines to check this report against", ""]
    out += [f"- {g} {GUIDELINES[g]}" for g in held.get("guidelines") or []]
    reporting = held.get("reporting")
    if reporting:
        out += [
            "",
            "Read by code: whether the package holds what each item asks, and where. Whether it "
            "is well said is for a reader to judge.",
            "",
            _table(
                ["What is asked", "Asked by", "In the package"],
                (
                    [
                        x["topic"],
                        ", ".join(f"{g} {i}" for g, i in x["asked_by"].items()),
                        f"`{x['where']}`" if x["where"] else "**missing**",
                    ]
                    for x in reporting
                ),
            ),
        ]
    table = ((held.get("data") or {}).get("table") or {}).get("file")
    given = "" if table else " <clean table>"
    out += [
        "",
        "## 8. How to check it",
        "",
        "Every file of this folder is listed with its sha256 in `SHA256SUMS` "
        "(`sha256sum -c SHA256SUMS`) and in `ro-crate-metadata.json`, with each run's inputs, "
        "code and outputs. "
        + (f"`{table}` is the cleaned table. " if table else "The cleaned table is not here. ")
        + "`code/` holds each "
        "design's run function and, under `code/platform/`, the harness and scorer every run "
        "used; `plans/` what each run was told to do; `splits.json` which rows of the data "
        f"version each run read, so `python rerun.py{given}` runs the main runs and "
        "the checks beside the plan (`forks/`) again and compares each model's score, each "
        "difference by fold and each bootstrap interval; it does not run `analyses/` again"
        + (". The check with a column as it was recorded runs from the marks `splits.json` keeps "
           "of the cells whose unit was changed; where it keeps none, `rerun.py` says which table "
           "to give it"
           if any(f.fork.startswith(AS_RECORDED) for f in forks) else "")
        + (". The other ways to clean the data (`cleanings/`) are not run again: the table they "
           "start from stays with the platform, which finds each by the hashes and steps there"
           if held.get("cleanings") else "")
        + ". Two numbers "
        "agree when they differ by at most an absolute plus a relative part of the number: "
        "1e-5 plus 1e-5 of the value for a score or a difference of scores, 1e-5 plus 1e-4 of "
        "the value for an interval's width; a random forest moves by about 1e-6 in a fold "
        "between two runs of one seed, and a number below 1 that moves by 0.0001 is reported as "
        "different (`TOLERANCE` in `rerun.py` says why); "
        "`seal.json` is the one opening of the sealed rows, with its reason.",
        "",
        f"`python recount.py{given}` computes each estimate a second time from the clean "
        "table and the locked plan, by code that shares nothing with the harness, and says where "
        "the two differ or what it does not compute.",
        "",
        "`python verify.py` checks the package without BeyondAI (Python with SciPy): the hashes, "
        "then each tested result's p-values from its frozen evidence under its locked rule, "
        "their adjustment within the set it was read with, its estimate, range, level and "
        "conclusion, and each locked plan and frozen result against its own hash. It reads every "
        "hash from this folder: someone who rewrites all of it passes, so it prints the one value "
        "to compare with BeyondAI.",
        "",
    ]
    return "\n".join(out)


def _when(at: str) -> str:
    """A recorded time as a reader reads it: the date and the minute, in UTC."""
    return at[:16].replace("T", " ") + " UTC" if len(at) >= 16 else at

"""Data and Methods of a paper on several studies (``studies.several``), from its record alone.

What the studies share is said once and what sets one apart is said of it by name; what a table
holds is pointed at. The sentences are the ones ``verbalize`` writes for one study wherever they
say the same thing, and they are held to the same rules."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from logos_contract.artifacts.experiment_result import ExperimentResultPackage, StudyPart

from logos_writing import studies as st
from logos_writing.evidence import Evidence, fits_models, role_said
from logos_writing.paper import DraftParagraph
from logos_writing.sources import Source
from logos_writing.verbalize import (
    POSITIVE,
    _absent,
    _cite,
    _cited,
    _count_word,
    _day,
    _end,
    _in_words,
    _lower,
    _method_name,
    _para,
    _upper,
    amendment_sentences,
    deviation_sentences,
    evaluation_sentences,
    methods_paragraphs,
    outcome_sentence,
    preprocessing_sentences,
    relock_sentences,
    reproduce_sentences,
    sourced,
    tuning_sentences,
    what_it_is,
    withdrawn_too,
)

joined = st.joined


def data_section(evidence: Evidence, sources: list[Source]) -> list[DraftParagraph]:
    """One paragraph for each study's data, then what holds for all of them."""
    pkg = evidence.pkg
    spec = pkg.protocol.specification
    out = []
    for n, s in enumerate(pkg.studies, start=1):
        opening = _told_apart(evidence) if n == 1 else []
        out.append(_para(f"data-{n}", [*opening, *_data_of(evidence, s, sources)], "source"))
    used = [g for g in spec.inputs if g.used]
    columns = {st.study_of(g): g.columns for g in used}
    counts = [(columns[s.study_id], s.name) for s in pkg.studies if s.study_id in columns]
    # the noun once: "read 20 predictors in German Credit, 9 in Adult Income and 84 in COIL 2000"
    read = joined([f"{n}{' predictors' if i == 0 else ''} in {name}"
                   for i, (n, name) in enumerate(counts)])  # fmt: skip
    common = [f"The models read {read}"] if read else []
    if all(g.column_names for g in used):
        common.append("Supplementary Table S3 names the columns of each study")
    common += _end_each(
        pkg, st.alike(pkg, lambda s: s.exclusion_rule), "In every study, "
    )  # fmt: skip
    # said once for the files that miss nothing: one sentence a study said it word for word
    whole = [s for s in pkg.studies if st.data_of(pkg, s).facts.get("missing_values") == 0]
    if whole:
        files = "each file" if len(whole) == len(pkg.studies) else f"the files of {st.named(whole)}"
        common.append(f"A check of {files} found no missing value")
    out.append(_para(f"data-{len(out) + 1}", common, "inputs"))
    return out


def _told_apart(evidence: Evidence) -> list[str]:
    """What the paper is on, and what its first table shows of the studies: how far apart they
    are in size and in how common their positive class is."""
    pkg, ledger = evidence.pkg, evidence.ledger
    said = [
        f"The paper draws on {_count_word(len(pkg.studies))} studies, each on its own data: "
        f"{joined(st.names(pkg))}"
    ]

    def ends(fact: str) -> tuple[str, str] | None:
        """The keys of the least and the greatest value of a fact; None when a study lacks it."""
        keys = [f"{s.data_id}.{fact}" for s in pkg.studies]
        if not all(k in ledger for k in keys):
            return None
        low, *_, high = sorted(keys, key=lambda k: ledger[k].value)
        return (low, high) if ledger[low].value != ledger[high].value else None

    apart = []
    if rows := ends("rows"):
        apart.append(f"in size, from {{{{{rows[0]}|int}}}} to {{{{{rows[1]}}}}}")
    if rate := ends("positive_rate"):
        apart.append(
            f"in the share of positive outcomes, from {{{{{rate[0]}|pct}}}} to "
            f"{{{{{rate[1]}|pct}}}}"
        )
    if apart:
        said.append(f"They differ {', and '.join(apart)} ({{{{tab:studies}}}})")
    else:
        said[0] += " ({{tab:studies}})"
    return said


def _end_each(
    pkg: ExperimentResultPackage, groups: list[tuple[str, list]], every: str
) -> list[str]:
    """A text of the plans, once with ``every`` before it when the studies share it, else each
    under the names of the studies that hold it."""
    if len(groups) == 1:
        return [_end(every + _lower(groups[0][0]))]
    return [_end(f"In {st.named(who)}, {_lower(text)}") for text, who in groups if text]


def _data_of(evidence: Evidence, s: StudyPart, sources: list[Source]) -> list[str]:
    """One study's data: where they come from, who they describe, the outcome and the rows."""
    pkg, ledger = evidence.pkg, evidence.ledger
    d = st.data_of(pkg, s)
    held = {k: v for k in ("version", "license", "citation")
            if (v := getattr(d, k)) and _absent(v) is None}  # fmt: skip
    source = f"For {s.name} we used *{d.name}*"
    if "version" in held:
        source += f" ({held['version']})"
    if "license" in held:
        source += f", released under {held['license']}"
    if "citation" in held:
        source += _cite(held["citation"], sources)
    out = [
        source,
        f"Its population was {_lower(s.population)}",
        outcome_sentence(SimpleNamespace(outcome=s.outcome)),
    ]
    rows = f"The file holds {{{{{d.data_id}.rows}}}}"
    if all(f"{d.data_id}.{k}" in ledger for k in POSITIVE):
        rows += (
            f", of which {{{{{d.data_id}.positive_rate|pct}}}} are in the positive class "
            f"({{{{{d.data_id}.positive_rows}}}})"
        )
    out.append(rows)
    # the count of a file a reader knows by another count is explained where it is given
    out += evidence.left_out_rows.get(s.study_id, [])
    if d.facts.get("missing_values") and f"{d.data_id}.missing_values" in ledger:
        out.append(f"A check of the file found {{{{{d.data_id}.missing_values}}}}")
    return out


def methods_section(evidence: Evidence, sources: list[Source] = ()) -> list[DraftParagraph]:
    pkg = evidence.pkg
    return methods_paragraphs(
        [
            ("design", [("", _design(evidence))]),
            (
                "models",
                [
                    ("", _models(pkg, list(sources))),
                    (
                        "To fix what each test was to show, each plan stated its hypotheses "
                        "before its first run",
                        _hypotheses(pkg),
                    ),
                    (
                        "To fit the models, each study chose their settings and prepared their "
                        "inputs as follows",
                        _fitting(pkg),
                    ),
                ],
            ),
            ("evaluation", [("", _evaluation(pkg))]),
            (
                "analysis",
                [
                    ("", _analysis(pkg, list(sources))),
                    (
                        "To look beyond the planned tests, the studies also ran analyses that "
                        "decide no hypothesis",
                        _beside(pkg),
                    ),
                ],
            ),
            ("lock_and_deviations", [("", _history(pkg))]),
            ("reproducibility", [("", reproduce_sentences(evidence))]),
        ]
    )


def _design(evidence: Evidence) -> list[str]:
    pkg = evidence.pkg
    spec = pkg.protocol.specification
    choice = pkg.study_choice
    n = _count_word(len(pkg.studies))
    out = [
        f"The {n} studies answer one {spec.claim_kind} question together: {spec.question}",
        f"What the answer is for, as recorded with the question: {_end(spec.objective)}",
    ]
    if choice is not None:
        # chosen from approved results: a reader has to know that the choice came after them
        out.append(
            "They were brought into one paper after each had been run and its results approved, "
            f"for this reason: {_end(_lower(choice.reason))}"
        )
        out += [
            f"{x['name']}, an approved study of the same comparison, was left out: "
            f"{_end(_lower(x['reason']))}"
            for x in choice.left_out
        ] or ["No approved study of the same comparison was left out"]
    out.append(
        "Each study was planned, locked and run on its own data and is read by its own locked "
        "rule; no test, interval or verdict was computed over the studies together"
    )
    parts = [s for s in pkg.studies if s.split is not None]
    if len(parts) == len(pkg.studies):
        out.append(
            "In each study a part of the rows was sealed before any look at the outcome and "
            + (
                "scored once by the locked models; the other rows, the development rows, were "
                "divided into folds"
                if all(s.split.folds for s in parts)
                else "read once under the locked plan; the other rows, the development rows, were "
                "read before it"
            )
        )
        # two readers of the first paper on three studies asked what the models of the sealed
        # results were fitted on: said of every study, whether or not it tuned anything
        out += [
            f"The models that scored them were each fitted on {rows}"
            if len(who) == len(pkg.studies)
            else f"In {st.named(who)}, the models that scored them were each fitted on {rows}"
            for rows, who in st.alike(pkg, lambda s: s.split.fitted_on)
            if rows
        ]
        drawn = st.alike(pkg, lambda s: s.split.drawn)
        if len(drawn) == 1 and drawn[0][0]:
            out.append(f"The sealed part of each was {drawn[0][0]}")
        else:
            out += [f"The sealed part of {st.named(who)} was {how}" for how, who in drawn if how]
        out += [
            f"How the groups compared in {st.named(who)} were formed, as the plan records it: "
            f"{_end(how)}"
            for how, who in st.alike(pkg, lambda s: s.assignment)
            if how
        ]
        folds = [x for x in st.alike(pkg, lambda s: (s.split.folds, s.split.repeats)) if x[0][0]]
        said = [
            f"{st.named(who)} used {k} folds" + (f" repeated {r} times" if r > 1 else "")
            for (k, r), who in folds
        ]
        sizes = "{{tab:studies}} gives the sizes"
        out.append(f"{joined(said)}; {sizes}" if said else sizes)
    return out


def _models(pkg: ExperimentResultPackage, sources: list[Source]) -> list[str]:
    """Each model once, with the studies that had it when not all did."""
    spec = pkg.protocol.specification
    out = [
        f"To test their hypotheses, the studies compared {_count_word(len(spec.treatments))} "
        + ("models" if fits_models(spec) else "groups of rows")
    ]
    for t in spec.treatments:
        had = [s for s in pkg.studies if t.treatment_id in s.treatment_ids]
        out.append(
            f"{t.treatment_id} ({role_said(t)}) is {what_it_is(t, spec.treatments)}"
            + ("" if len(had) == len(pkg.studies) else f"; only {st.named(had)} had it")
        )
    fitted = [t for t in spec.treatments if t.model and t.inputs]
    software = list(dict.fromkeys(_method_name(_in_words(t.model)) for t in fitted))
    if software:
        out.append(
            _cited(
                _upper(joined(software)),
                len(software) > 1,
                [t.reference for t in fitted],
                sources,
                f"the publication or software reference of {joined(software)}",
            )
        )
    return out


def _hypotheses(pkg: ExperimentResultPackage) -> list[str]:
    """Each shared hypothesis once, by what it claims, its margin and the studies that tested it:
    the statements of the plans, which say one claim in three wordings, are in the supplement."""
    metrics = {m.metric_id: m for m in pkg.protocol.specification.metrics}
    decided = {st.family_of(pkg)[h].family_id: [] for h in st.family_of(pkg)}
    for c in st.deciding(pkg):
        analysis = next(a for a in pkg.analyses() if a.analysis_id == c.analysis_id)
        for h in analysis.hypothesis_ids:
            decided[st.family_of(pkg)[h].family_id].append((c, analysis))
    out = []
    for f in pkg.families:
        members = joined([f"{h} in {st.name_of(pkg, x)}" for x, h in f.members.items()])
        held = decided[f.family_id]
        if not held or f.claim is None:
            own = [h for h in pkg.protocol.specification.hypotheses
                   if h.hypothesis_id in f.members.values()]  # fmt: skip
            out += [f"{h.hypothesis_id} states that {_lower(h.statement)}" for h in own]
            continue
        metric = metrics[f.metric_id].name
        pair = (f.target_treatment_id, f.control_treatment_id)
        margins = {st.margin_of(pkg, c) for c, _ in held}
        margin = f"{margins.pop():g}" if len(margins) == 1 and None not in margins else ""
        rule = held[0][1].decision
        less = rule is not None and rule.direction == "less"
        if f.claim == "below" or "difference" in metric.lower():
            # a metric that is the difference of two groups belongs to neither of them
            what = _lower(metric) if "difference" in metric.lower() else f"difference in {metric}"
            edge = margin or "the margin of each study"
            where = (
                f"lies within {edge} of zero"
                if f.claim == "equivalence"
                else f"is {'above minus' if less else 'less than'} {edge}"
                if f.claim == "below"
                else f"is {'below minus' if less else 'more than'} {edge}"
            )
            said = f"the {what}, {pair[0]} minus {pair[1]}, {where}"
        elif f.claim == "equivalence":
            said = f"{pair[0]} and {pair[1]} have practically the same {metric}" + (
                f", within {margin} either way" if margin else ", within the margin of each study"
            )
        else:
            side = "lower" if less else "higher"
            said = f"{pair[0]} has a {side} {metric} than {pair[1]}" + (
                f", by more than {margin}" if margin else ", by more than the margin of each study"
            )
        out.append(f"{f.family_id} states that {said}; it was tested as {members}")
    out.append("Supplementary Table S4 gives each hypothesis as its plan worded it")
    return out


def _fitting(pkg: ExperimentResultPackage) -> list[str]:
    """How each study tuned its models and prepared their inputs; the studies that did it alike
    are told together."""
    spec = pkg.protocol.specification
    if spec.treatments and not fits_models(spec):
        return []

    def held(s: StudyPart):
        why = st.in_shared_ids(pkg, s.tuning_reason) if s.tuning_reason else s.tuning_reason
        return s.tuning, why, {t: x["grid"] for t, x in s.tuned.items() if x["grid"]}

    out = []
    for (tuning, why, grids), who in st.alike(pkg, held):
        told = tuning_sentences(
            SimpleNamespace(
                tuning=tuning,
                tuning_reason=why,
                treatments=[SimpleNamespace(grid=g) for g in grids.values()],
                # a plan's reason speaks of the models its hypotheses compare ("all three"), fewer
                # than the study ran: they are named before it
                compared=_compared(pkg, who),
            )
        )
        out += [f"In {st.named(who)}, {_lower(told[0])}", *told[1:]]
        if grids:
            out.append("Supplementary Table S3 gives each grid and the settings the searches chose")
    if getattr(spec, "preprocessing", None) is not None:
        out += preprocessing_sentences(spec)
    else:
        for steps, who in st.alike(pkg, lambda s: s.preprocessing):
            told = preprocessing_sentences(SimpleNamespace(preprocessing=steps))
            out += [f"In {st.named(who)}, {_lower(t)}" for t in told]
    out += _leakage(pkg)
    out.append(
        "The sample size of each study was fixed by the data available; no power analysis set it"
    )
    return out


def _compared(pkg: ExperimentResultPackage, who: list[StudyPart]) -> list[str]:
    """The models the hypotheses of these studies compare, in the plan's order."""
    letters = {s.study_id for s in who}
    held = {
        t
        for f in pkg.families
        if letters & set(f.members)
        for t in (f.target_treatment_id, f.control_treatment_id)
    }
    return [t.treatment_id for t in pkg.protocol.specification.treatments if t.treatment_id in held]


def _leakage(pkg: ExperimentResultPackage) -> list[str]:
    from logos_writing.verbalize import leakage_sentences

    out = []
    for s in pkg.studies:
        checks = st.of_study(pkg.results.checks, s.study_id)
        told = leakage_sentences(SimpleNamespace(results=SimpleNamespace(checks=checks)))
        out += [f"In {s.name}, {_lower(t)}" for t in told]
    return out


def _evaluation(pkg: ExperimentResultPackage) -> list[str]:
    out = evaluation_sentences(pkg, "the studies")
    if st.skills(pkg):
        spec = pkg.protocol.specification
        metric = next(m for m in spec.metrics if m.primary)
        constant = next(t for t in spec.treatments if not t.inputs)
        out.append(
            "To put data sets with different shares of positive outcomes on one scale, the paper "
            f"also gives a skill score: 1 minus the {metric.name} of a model over that of the "
            f"constant prediction ({constant.treatment_id}) on the same sealed rows"
        )
        out.append(
            "The skill score was in no plan: it was computed for this paper after the results of "
            "every study were known, and it decides no hypothesis"
        )
    return out


def _analysis(pkg: ExperimentResultPackage, sources: list[Source]) -> list[str]:
    """How the hypotheses were decided: the method the studies share, the rule, the adjustment."""
    spec = pkg.protocol.specification
    confirmatory = [a for a in pkg.analyses() if a.analysis_class == "confirmatory"]
    out = [
        f"Each hypothesis was decided in each study by one comparison on its sealed rows "
        f"({joined([a.analysis_id for a in confirmatory])})"
    ]
    of = {}
    for a in confirmatory:
        of.setdefault(st.study_of(a), []).append((a.method, a.interval))
    ways = {k: v[0] for k, v in of.items() if len(set(v)) == 1}
    if len(ways) == len(pkg.studies):
        # the plans may word one method apart by a note of their own: the shared words once
        shortest = min((m for m, _ in ways.values()), key=len)
        intervals = {i for _, i in ways.values()}
        if len(intervals) == 1 and all(m.startswith(shortest) for m, _ in ways.values()):
            interval = intervals.pop()
            out.append(
                f"Each used a {_lower(shortest)}"
                + (f", with a {_lower(interval)}" if interval else "")
            )
            out += [
                f"In {st.name_of(pkg, k)} it was{rest}"
                for k, (m, _) in ways.items()
                if (rest := m[len(shortest) :].lstrip(",;"))
            ]
        else:
            out += [
                f"{st.named(who)} used a {_lower(m)}" + (f", with a {_lower(i)}" if i else "")
                for (m, i), who in st.alike(pkg, lambda s: ways[s.study_id])
            ]
    else:
        out += [
            f"{a.analysis_id} used a {_lower(a.method)}"
            + (f", with a {_lower(a.interval)}" if a.interval else "")
            for a in confirmatory
        ]
    named = list(
        dict.fromkeys(
            _lower(_in_words(_method_name(x)))
            for a in confirmatory
            for x in (a.method, a.interval or "")
            if x
        )
    )
    named = [n for n in named if n]
    if named:
        methods = joined([f"the {n}" for n in named])
        out.append(
            _cited(
                _upper(methods),
                len(named) > 1,
                [a.reference for a in confirmatory],
                sources,
                f"the publication of {methods}",
            )
        )
    out.append(_end(spec.decision_rule))
    out += _margins(pkg, sources)
    out += _multiplicity(pkg, confirmatory)
    return out


def _margins(pkg: ExperimentResultPackage, sources: list[Source]) -> list[str]:
    """Why each shared margin has its size. A margin several plans hold is told by the plan that
    locked it first, and a study with a margin of its own by that study's plan; every plan's own
    words are in the supplement."""
    plans = {a.analysis_id: a for a in pkg.analyses()}
    locked = {s.study_id: s.lock.frozen_at for s in pkg.studies if s.lock}
    decided = st.deciding(pkg)
    out, kept = [], []
    for f in pkg.families:
        first: dict[float, Any] = {}
        held = [plans[c.analysis_id] for c in decided
                if set(plans[c.analysis_id].hypothesis_ids) & set(f.members.values())]  # fmt: skip
        held = [a for a in held if a.sesoi_source and a.decision and a.decision.min_effect]
        held.sort(key=lambda a: str(locked.get(st.study_of(a), "")))
        sizes = [a.decision.min_effect for a in held]
        if len(set(sizes)) > 1:
            # one reason with the figures of each study is told once (the paper on three SMOTE
            # studies gave "a tenth of the Brier score of a constant prediction" five times)
            whys = [st.in_shared_ids(pkg, _lower(a.sesoi_source)) for a in held]
            if (once := st.in_one_text(whys)) is not None:
                each = joined([f"{x:g} in {st.name_of(pkg, st.study_of(a))}"
                               for x, a in zip(sizes, held, strict=True)])  # fmt: skip
                out.append(
                    f"The margins of {f.family_id}, {each}, were locked for one reason, given "
                    f"here with the figures of the studies in that order: {sourced(once, sources)}"
                )
                continue
        elif len(held) == len(pkg.studies):
            # one margin and one reason, each plan naming its own rows in it: the first plan's
            # words alone gave all three data sets "a random positive animal"
            whys = [st.in_shared_ids(pkg, _lower(a.sesoi_source)) for a in held]
            once = st.in_one_text(whys, a_word=True)
            if once is not None and once != whys[0]:
                out.append(
                    f"The margin of {f.family_id}, {sizes[0]:g}, is the same in every plan and "
                    f"was locked for one reason, given here with each plan's word for its rows: "
                    f"{sourced(once, sources)}"
                )
                continue
        for a in held:
            if a.decision.min_effect in first and f.family_id not in kept:
                kept.append(f.family_id)
            first.setdefault(a.decision.min_effect, a)
        out += [
            f"The margin of {f.family_id}, {size:g}, was first locked in the plan of "
            f"{st.name_of(pkg, st.study_of(a))}, for this reason: "
            f"{sourced(_lower(a.sesoi_source), sources)}"
            for size, a in first.items()
        ]
    if out:
        plural = "margins" if kept[1:] else "margin"
        same = f"The later plans kept the {plural} of {joined(kept)}; " if kept else ""
        out.append(f"{same}Supplementary Table S4 gives the reason each plan recorded")
    return out


def _multiplicity(pkg: ExperimentResultPackage, confirmatory: list) -> list[str]:
    of: dict[str, list[str]] = {}
    for a in confirmatory:
        if a.multiplicity:
            of.setdefault(st.study_of(a), []).append(a.multiplicity)
    if not of:
        return []
    texts = {k: v[0] for k, v in of.items()}
    if len(texts) == len(pkg.studies) and all(len(set(v)) == 1 for v in of.values()):
        once = st.told_once(pkg, texts)
        if once is not None:
            return [
                f"On multiplicity, within each study: {_end(_lower(once))}",
                "No adjustment was made across the studies, whose families of tests stay apart",
            ]
    return [
        *(f"On multiplicity in {st.name_of(pkg, k)}: {_end(_lower(m))}"
          for k, v in of.items() for m in dict.fromkeys(v)),
        "No adjustment was made across the studies, whose families of tests stay apart",
    ]  # fmt: skip


def _beside(pkg: ExperimentResultPackage) -> list[str]:
    """What decides nothing: the robustness checks, by how they were made, the secondary analyses
    the plans locked and the analyses added after the locks, each in the supplement."""
    out = _robustness(pkg)
    spec = pkg.protocol.specification
    locked = [a for a in spec.analyses if a.secondary]
    by_study = {s.study_id: st.of_study(locked, s.study_id) for s in pkg.studies}
    # what every plan locked is told once, with its id in each study
    alike: dict[str, list[str]] = {}
    for a in locked:
        alike.setdefault(_lower(a.estimand), []).append(a.analysis_id)
    every = {k: ids for k, ids in alike.items() if len(ids) == len(pkg.studies)}
    if every:
        out.append(
            f"Every plan also locked {_count_word(len(every))} secondary "
            f"analys{'is' if len(every) == 1 else 'es'}: "
            + "; ".join(f"{k} ({joined(ids)})" for k, ids in every.items())
        )
        by_study = {k: [a for a in v if _lower(a.estimand) not in every]
                    for k, v in by_study.items()}  # fmt: skip
    for s in pkg.studies:
        mine = by_study[s.study_id]
        if mine and every:
            out.append(
                f"The plan of {s.name} locked {_count_word(len(mine))} more: "
                + joined([f"{_lower(a.estimand)} ({a.analysis_id})" for a in mine])
            )
        elif mine:
            out.append(
                f"The plan of {s.name} also locked {_count_word(len(mine))} secondary "
                f"analys{'is' if len(mine) == 1 else 'es'}: "
                + joined([f"{a.analysis_id} ({_lower(a.estimand)})" for a in mine])
            )
    if locked:
        out.append("Supplementary Table S4 says how each was made")
    added = {s.name: len(st.of_study(pkg.results.added_analyses, s.study_id)) for s in pkg.studies}
    added = {k: n for k, n in added.items() if n}
    if added:
        out.append(
            "After the locks the studies added exploratory analyses ("
            + joined([f"{_count_word(n)} in {k}" for k, n in added.items()])
            + "); Supplementary Table S5 gives when, why and how each was made"
            + withdrawn_too(pkg)
        )
    return out


def _robustness(pkg: ExperimentResultPackage) -> list[str]:
    of: dict[str, list[str]] = {}  # each way of checking: the studies that made it
    for c in pkg.results.comparisons:
        if c.role == "robustness" and c.method:
            who = of.setdefault(c.method, [])
            if (letter := st.study_of(c)) and letter not in who:
                who.append(letter)
    if not of:
        return []

    def studies_of(who: list[str]) -> str:
        return (
            "every study"
            if len(who) == len(pkg.studies)
            else joined([st.name_of(pkg, x) for x in who])
        )

    shared = {m: who for m, who in of.items() if len(who) > 1}
    alone = {m: who[0] for m, who in of.items() if len(who) == 1}
    out = []
    if shared:
        said = [f"{_lower(m)} (in {studies_of(who)})" for m, who in shared.items()]
        out.append(f"As robustness checks, the comparisons were repeated by {joined(said)}")
    if alone:
        # the words the checks of one study's own share are said once, then what each changed
        words = [m.split() for m in alone]
        n = 0
        while all(len(w) > n + 1 for w in words) and len({w[n] for w in words}) == 1:
            n += 1
        head = " ".join(words[0][:n]) if n >= 3 else ""
        parts = []
        for s in pkg.studies:
            mine = [m[len(head) :].strip() for m, x in alone.items() if x == s.study_id]
            if mine:
                parts.append(f"{joined(mine)} in {s.name}")
        lead = "Further checks" if shared else "The robustness checks"
        out.append(f"{lead} were made in one study only: " + (f"{_lower(head)} " if head else "")
                   + "; ".join(parts))  # fmt: skip
    out.append("Supplementary Table S2 gives the result of each")
    return out


def _history(pkg: ExperimentResultPackage) -> list[str]:
    """When each plan was locked against its first run and against the other studies, then what
    departed from the plans."""
    out = []
    before = [s for s in pkg.studies if s.lock and s.lock.frozen_at <= s.started_at]
    if len(before) == len(pkg.studies):
        out.append(
            "To keep the planned analyses apart from what the runs showed, each study locked its "
            "plan before its first run; {{tab:studies}} gives the dates"
        )
    else:
        out += [
            f"The plan of {s.name} was locked on {_day(s.lock.frozen_at)}, "
            + ("before" if s in before else "after")
            + f" its first run on {_day(s.started_at)}"
            if s.lock
            else f"No plan of {s.name} was locked, so its analyses are exploratory"
            for s in pkg.studies
        ]
    # a later plan was written by people who had seen the earlier runs: said by the dates
    later = []
    for n, s in enumerate(pkg.studies):
        seen = [x for x in pkg.studies[:n] if s.lock and x.started_at < s.lock.frozen_at]
        if seen:
            later.append(f"that of {s.name} after the runs of {st.named(seen)}")
    if later:
        out.append(
            f"The plans were not written blind to one another: {joined(later)}, so what the "
            "earlier runs showed could shape the later hypotheses and margins, but not the "
            "sealed rows they were tested on"
        )
    if any(s.prior_knowledge for s in pkg.studies):
        out.append(
            "Supplementary Table S4 gives what was known of each data set before its plan was "
            "locked"
        )
    out += relock_sentences(pkg)
    out += deviation_sentences(pkg)
    out += amendment_sentences(pkg)
    return out

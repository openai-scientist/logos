"""A record made of several studies (``ExperimentResultPackage.studies``), as the paper reads it.

Every record of such a package says which study it is of (``study_id``), and every id of it carries
the study's letter (H1a, A3a, D1a). Nothing here computes a result over the studies: each keeps its
plan, its rule, its margins and its verdicts, and what the studies share is the hypothesis they
each tested (``families``). The package of one study has none of this, and every function here
gives nothing for it."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Sequence
from typing import Any

from logos_contract.artifacts.experiment_result import (
    ExperimentResultPackage,
    HypothesisFamily,
    StudyPart,
)

#: A hypothesis's id, alone or as one study tested it: "H1", "H1a".
HYPOTHESIS = r"H\d+[a-z]?"
#: What a result says it was read on when that is the rows its study kept aside.
SEALED_BASIS = "on the sealed rows"
#: The key of a skill score: the treatment and the study it is scored in.
SKILL = "skill-{}-{}"


def several(pkg: ExperimentResultPackage) -> bool:
    return len(pkg.studies) > 1


def study_of(record: Any) -> str | None:
    """The letter of the study a record of the package is of."""
    extra = getattr(record, "model_extra", None) or {}
    return extra.get("study_id")


def of_study(records: Iterable[Any], letter: str) -> list[Any]:
    return [r for r in records if study_of(r) == letter]


def letters_of(pkg: ExperimentResultPackage, ids: Iterable[str]) -> set[str]:
    """The studies the records of these ids are of; empty for the package of one study."""
    if not several(pkg):
        return set()
    wanted = set(ids)
    spec, res = pkg.protocol.specification, pkg.results
    held = (
        *((h.hypothesis_id, h) for h in spec.hypotheses),
        *((a.analysis_id, a) for a in (*spec.analyses, *res.added_analyses)),
        *((c.comparison_id, c) for c in res.comparisons),
        *((d.descriptive_id, d) for d in res.descriptives),
        *((f.flag_id, f) for f in res.flags),
    )
    return {letter for i, r in held if i in wanted and (letter := study_of(r))}


def name_of(pkg: ExperimentResultPackage, letter: str) -> str:
    return next((s.name for s in pkg.studies if s.study_id == letter), letter)


def names(pkg: ExperimentResultPackage) -> list[str]:
    return [s.name for s in pkg.studies]


def family_of(pkg: ExperimentResultPackage) -> dict[str, HypothesisFamily]:
    """The shared hypothesis of each hypothesis of a study."""
    return {h: f for f in pkg.families for h in f.members.values()}


def shared_ids(pkg: ExperimentResultPackage) -> dict[str, str]:
    """The id a paper groups each hypothesis under: the shared hypothesis its studies each tested
    ("H1" for H1a and H1b); empty for the package of one study."""
    return {h: f.family_id for h, f in family_of(pkg).items()}


def in_shared_ids(pkg: ExperimentResultPackage, text: str) -> str:
    """``text`` with each hypothesis under the id the studies share ("the design of H2a" is "the
    design of H2"): what the plans say alike reads alike."""
    shared = shared_ids(pkg)
    return re.sub(r"\bH\d+[a-z]\b", lambda m: shared.get(m[0], m[0]), text)


def by_study(pkg: ExperimentResultPackage, records: Iterable[Any]) -> list[list[Any]]:
    """Records the paper says together: those of one study, in the studies' order. Each alone for
    the package of one study."""
    held = list(records)
    if not several(pkg):
        return [[r] for r in held]
    return [mine for s in pkg.studies if (mine := of_study(held, s.study_id))]


def data_of(pkg: ExperimentResultPackage, study: StudyPart):
    return next(d for d in pkg.provenance.data if d.data_id == study.data_id)


def split_of(pkg: ExperimentResultPackage, study: StudyPart):
    """The rows the study kept aside, or None when it kept none."""
    if study.split is None:
        return None
    splits = pkg.design.randomization.splits
    return next((s for s in splits if s.split_id == study.split.split_id), None)


def deciding(pkg: ExperimentResultPackage) -> list[Any]:
    """The comparisons that decide a hypothesis, by shared hypothesis and then by study."""
    by_id = {c.comparison_id: c for c in pkg.results.comparisons}
    verdicts = {v.hypothesis_id: v for v in pkg.results.verdicts}
    return [
        by_id[c]
        for f in pkg.families
        for h in f.members.values()
        if h in verdicts
        for c in verdicts[h].comparison_ids
        if c in by_id
    ]


def repeats_apart(pkg: ExperimentResultPackage) -> list[Any]:
    """The comparisons over a study's development folds that repeat one a hypothesis is decided
    by and do not say what the sealed rows said: the locked rule reads them otherwise, or their
    interval leaves zero on the other side of the sealed estimate. Every other repeat over the
    folds says the same again, which a paper on several studies leaves to its supplement."""
    out = []
    for d in deciding(pkg):
        for c in pkg.results.comparisons:
            if (
                c.role != "primary"
                or not c.per_seed
                or study_of(c) != study_of(d)
                or (c.metric_id, c.target_treatment_id, c.control_treatment_id)
                != (d.metric_id, d.target_treatment_id, d.control_treatment_id)
            ):
                continue
            read, decided = getattr(c, "read_as", None), getattr(d, "read_as", None)
            across = (
                None not in (c.ci_low, c.ci_high, c.estimate, d.estimate)
                and (c.ci_low > 0 or c.ci_high < 0)
                and c.estimate * d.estimate < 0
            )
            if (read and decided and read != decided) or across:
                out.append(c)
    return out


def beside_tests(pkg: ExperimentResultPackage) -> list[Any]:
    """The comparisons on the sealed rows that the plans report beside the tests: another pair of
    models, compared the same way, that decides no hypothesis."""
    noted = {
        a.analysis_id
        for a in pkg.protocol.specification.analyses
        if a.analysis_class == "exploratory" and not a.secondary
    }
    return [
        c
        for c in pkg.results.comparisons
        if c.role == "primary" and not c.per_seed and c.analysis_id in noted
    ]


def added_on_sealed(pkg: ExperimentResultPackage) -> list[tuple[Any, list[Any]]]:
    """The analyses added after the locks that read the sealed rows, each with its results: those
    with an interval first."""
    out = []
    for a in pkg.results.added_analyses:
        held = [
            d
            for d in pkg.results.descriptives
            if d.analysis_id == a.analysis_id and getattr(d, "basis", None) == SEALED_BASIS
        ]
        if held:
            out.append((a, sorted(held, key=lambda d: getattr(d, "ci_low", None) is None)))
    return out


def with_interval(row: Any) -> bool:
    return getattr(row, "ci_low", None) is not None


def results_of(pkg: ExperimentResultPackage, analysis: Any) -> list[Any]:
    return [d for d in pkg.results.descriptives if d.analysis_id == analysis.analysis_id]


def same_question(analyses: Iterable[Any]) -> list[list[Any]]:
    """Analyses grouped by the question their plans put in the same words ("The three comparisons
    with curved terms" of three studies), in the order each question is first asked: what the
    studies each asked is told once, the studies side by side."""
    out: dict[str, list[Any]] = {}
    for a in analyses:
        out.setdefault(" ".join(a.estimand.lower().split()).rstrip("."), []).append(a)
    return list(out.values())


def other_form(pkg: ExperimentResultPackage, analysis: Any) -> list[Any]:
    """The models' own scores an analysis gives when it fits the compared models in another form:
    rows in the primary metric without an interval, beside differences that have one, whose value
    is no tested model's score on the sealed rows."""
    held = results_of(pkg, analysis)
    primary = next((m.metric_id for m in pkg.protocol.specification.metrics if m.primary), None)
    if primary is None or not any(with_interval(d) for d in held):
        return []
    tested = {
        o.value
        for (letter, _, metric), o in sealed_scores(pkg).items()
        if letter == study_of(analysis) and metric == primary
    }
    if not tested:
        return []
    own = [d for d in held if d.metric_id == primary and not with_interval(d)]
    return [] if any(abs(d.value - v) < 1e-9 for d in own for v in tested) else own


def told_of(pkg: ExperimentResultPackage, analysis: Any, most: int) -> list[str]:
    """The results a note on several studies names of one analysis: the reference model's own
    score where the analysis fits the models in another form, then the estimates that have an
    interval in the primary metric; the first it gives when none has one."""
    held = results_of(pkg, analysis)
    primary = next((m.metric_id for m in pkg.protocol.specification.metrics if m.primary), None)
    sure = [d for d in held if with_interval(d) and d.metric_id == primary] or [
        d for d in held if with_interval(d)
    ]
    rows = [*other_form(pkg, analysis)[:1], *(sure or held)[:most]]
    return [d.descriptive_id for d in rows]


def added_on_development(pkg: ExperimentResultPackage) -> list[tuple[Any, list[Any]]]:
    """The analyses added after the locks that read no sealed row and estimate something with an
    interval, each with those estimates: what the studies asked of why a result came out as it
    did."""
    sealed = {a.analysis_id for a, _ in added_on_sealed(pkg)}
    out = []
    for a in pkg.results.added_analyses:
        held = [d for d in results_of(pkg, a) if with_interval(d)]
        if held and a.analysis_id not in sealed:
            out.append((a, held))
    return out


def margin_of(pkg: ExperimentResultPackage, comparison: Any) -> float | None:
    """The margin the comparison is read against, as its study's plan locked it."""
    analysis = next((a for a in pkg.analyses() if a.analysis_id == comparison.analysis_id), None)
    rule = getattr(analysis, "decision", None)
    return rule.min_effect if rule is not None else None


def sealed_scores(pkg: ExperimentResultPackage) -> dict[tuple[str, str, str], Any]:
    """Each model's score on the rows its study kept aside, by (study, treatment, metric)."""
    treatment = {j.job_id: j.treatment_id for j in pkg.design.jobs}
    run = {r.run_id: treatment.get(r.job_id) for r in pkg.execution.runs}
    out: dict[tuple[str, str, str], Any] = {}
    for o in pkg.results.observations:
        letter, tid = study_of(o), run.get(o.run_id)
        if o.value is not None and letter and tid:
            out.setdefault((letter, tid, o.metric_id), o)
    return out


def skills(pkg: ExperimentResultPackage) -> list[tuple[str, str, Any, Any]]:
    """The scores a skill score is taken from, for each study and model: (study, treatment, the
    model's score, the constant prediction's), in the primary metric when less of it is better.
    A skill score, 1 minus the first over the second, puts scores of data sets with different
    shares of positive outcomes on one scale. The constant prediction is the model of the plan
    that reads no input."""
    if not several(pkg):
        return []
    spec = pkg.protocol.specification
    metric = next((m for m in spec.metrics if m.primary), None)
    constant = next((t for t in spec.treatments if not t.inputs), None)
    if metric is None or constant is None or metric.direction != "lower":
        return []
    scores = sealed_scores(pkg)
    out = []
    for s in pkg.studies:
        floor = scores.get((s.study_id, constant.treatment_id, metric.metric_id))
        if floor is None or floor.value <= 0:
            continue
        for t in spec.treatments:
            mine = scores.get((s.study_id, t.treatment_id, metric.metric_id))
            if mine is not None and t is not constant:
                out.append((s.study_id, t.treatment_id, mine, floor))
    return out


#: The kinds of flag a person or a reader worded for one study: two of one kind say two things.
#: Every other kind is a check the platform makes of each study alike.
WORDED = frozenset({"review", "diagnosis", "critique"})


def kin_flags(pkg: ExperimentResultPackage) -> list[list[Any]]:
    """The flags on the results, those one check raised in several studies together: one limit of
    the paper, said once for the studies it holds in. Each flag alone for the package of one
    study."""
    out: list[list[Any]] = []
    held: dict[str, list[Any]] = {}
    for f in pkg.results.flags:
        kind = (getattr(f, "model_extra", None) or {}).get("kind")
        if not several(pkg) or not kind or kind in WORDED:
            out.append([f])
        elif kind in held:
            held[kind].append(f)
        else:
            held[kind] = [f]
            out.append(held[kind])
    return out


def grid_of(pkg: ExperimentResultPackage, treatment_id: str, letter: str | None) -> dict[str, Any]:
    """The grid a model was tuned over, in the study it is compared in; {} when it was not."""
    if several(pkg):
        study = next((s for s in pkg.studies if s.study_id == letter), None)
        return (study.tuned.get(treatment_id) or {}).get("grid") or {} if study else {}
    treatments = pkg.protocol.specification.treatments
    return next((t.grid for t in treatments if t.treatment_id == treatment_id), None) or {}


def data_named(pkg: ExperimentResultPackage) -> str:
    """The data the paper is on, each by its name; "" when the record names none."""
    return joined([d.name for d in pkg.provenance.data])


# ---- words ---------------------------------------------------------------------------------------


def joined(items: Sequence[str], word: str = "and") -> str:
    if len(items) < 3:
        return f" {word} ".join(items)
    return ", ".join(items[:-1]) + f" {word} {items[-1]}"


def alike(
    pkg: ExperimentResultPackage, value: Callable[[StudyPart], Any]
) -> list[tuple[Any, list]]:
    """The studies grouped by what ``value`` gives for each, in their order: the groups are told
    one after the other, so what several studies share is said once."""
    out: list[tuple[Any, list]] = []
    for s in pkg.studies:
        held = value(s)
        for known, members in out:
            if known == held:
                members.append(s)
                break
        else:
            out.append((held, [s]))
    return out


def named(members: list) -> str:
    return joined([s.name for s in members])


WORD = re.compile(r"\s+")
#: A figure as a word of a text, with the mark that follows it.
FIGURE = re.compile(r"(\d[\d,.]*\d|\d)([,.;:)]*)")


def in_one_text(texts: Sequence[str], a_word: bool = False) -> str | None:
    """The one text of several that differ in their figures alone, with the figures in the texts'
    order: "about 0.085, 0.087 and 0.036 here". None when they differ in a word, unless ``a_word``
    lets one word differ: "a random positive animal, drawing or image"."""
    split = [WORD.split(t.strip()) for t in texts]
    if len({len(w) for w in split}) != 1:
        return None
    out = []
    for words in zip(*split, strict=True):
        if len(set(words)) == 1:
            out.append(words[0])
            continue
        figures = [FIGURE.fullmatch(w) for w in words]
        if a_word and not any(figures):
            a_word = False
            out.append(joined(list(dict.fromkeys(words)), "or"))
            continue
        if not all(figures) or len({f[2] for f in figures if f}) != 1:
            return None
        out.append(joined([f[1] for f in figures if f]) + (figures[0] or [""] * 3)[2])
    return " ".join(out)


def told_once(pkg: ExperimentResultPackage, texts: dict[str, str]) -> str | None:
    """One sentence for the texts the studies' plans give (study letter -> text), when they differ
    in a figure or two only: "Holm-adjusted across the 2 (German Credit) or 3 (Adult Income and
    COIL 2000) confirmatory hypotheses". None when they differ in more than that."""
    split = {k: WORD.split(t.strip()) for k, t in texts.items()}
    lengths = {len(w) for w in split.values()}
    if len(lengths) != 1:
        return None
    out, apart = [], 0
    for words in zip(*split.values(), strict=True):
        if len(set(words)) == 1:
            out.append(words[0])
            continue
        apart += 1
        if apart > 2 or not all(re.fullmatch(r"\d[\d,.]*", w) for w in words):
            return None
        held: dict[str, list[str]] = {}
        for letter, word in zip(split, words, strict=True):
            held.setdefault(word, []).append(name_of(pkg, letter))
        out.append(joined([f"{w} ({joined(who)})" for w, who in held.items()], "or"))
    return " ".join(out)

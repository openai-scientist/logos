"""The sentences code writes: Data and Methods, from the experiment result package alone.

What the package states is said in fixed sentences, so a model can neither drop it nor bend it:
every value prints from a ledger mark, and every name, date, rule and method is the package's own
text. What the package does not hold becomes a placeholder the authors fill, never a sentence
saying it is missing. These sentences are ``origin="code"``: no later step may change them, and
the shared gates check that they are still exactly what this module writes.
"""

from __future__ import annotations

import re

from logos_writing.evidence import Evidence, ceiling_of_package, chosen_directions
from logos_writing.journal import deviation_analyses, verdict_free
from logos_writing.paper import TO_COMPLETE, DraftParagraph, Sentence, WrittenSection
from logos_writing.sources import Source, names_source
from logos_writing.style import PROPER, running

#: The sections code writes in full.
CODE_SECTIONS = ("data", "methods")
#: Each supplementary table and what it gives; the package module writes them.
SUPPLEMENTARY = {
    "S1": "every run's value of every metric",
    "S2": "the results by group, with each group's size",
    "S3": "each model's tuning grid and the inputs it used, with when each input is known",
    "S4": "the analysis plan as it was locked",
    "S5": "the deviations from the plan and the analyses added after the lock",
    "S6": "the computing environment and the checksums of the data, code and plan",
}


def _step_word(planned: str | None) -> str:
    """The word a deviation's plan names its step by ("one-hot" of "one-hot categories", "day" of
    "the day bootstrap of A1"): its first word that is not an article."""
    words = [w for w in (planned or "").lower().split() if w not in ("the", "a", "an")]
    return words[0] if words else ""


def _end(text: str) -> str:
    text = text.strip()
    return text if text.endswith((".", "?", "!")) else text + "."


def _lower(text: str) -> str:
    """A phrase from the package, lowered to sit inside a sentence (acronyms keep their case)."""
    head, _, rest = text.partition(" ")
    keep = len(head) > 1 and head[1].isupper()
    return text if keep else head[:1].lower() + head[1:] + (" " + rest if rest else "")


def _join(items: list[str]) -> str:
    if len(items) < 3:
        return " and ".join(items)
    return ", ".join(items[:-1]) + f" and {items[-1]}"


def _upper(text: str) -> str:
    return text[:1].upper() + text[1:]


def tuning_sentences(spec) -> list[str]:
    """How the hyperparameters were chosen, as the record states it. A record that does not say
    whether anything was tuned leaves it to the authors; it is never written as done."""
    tuning = getattr(spec, "tuning", None)
    grids = any(t.grid for t in spec.treatments)
    if tuning == "none" and not grids:
        return ["No hyperparameters were tuned"]
    if isinstance(tuning, dict) and tuning.get("procedure") and tuning.get("data"):
        metric = (
            f", by {_lower(str(tuning['selection_metric']))}"
            if tuning.get("selection_metric")
            else ""
        )
        return [
            f"Hyperparameters were selected by {_lower(str(tuning['procedure']))} on "
            f"{_lower(str(tuning['data']))}{metric}"
        ]
    if grids:
        return [
            "Hyperparameters were selected by "
            + TO_COMPLETE.format("the hyperparameter selection procedure and its data")
        ]
    return [TO_COMPLETE.format("whether and how hyperparameters were tuned")]


def preprocessing_sentences(spec) -> list[str]:
    """Where each learned preprocessing step was fitted, as the record states it; the authors'
    to complete when the record does not say whether any step learned from the data."""
    steps = getattr(spec, "preprocessing", None)
    if steps == []:
        return ["No preprocessing step was learned from the data"]
    rows = [s for s in steps or [] if isinstance(s, dict) and s.get("step") and s.get("fitted_on")]
    if steps and len(rows) == len(steps):
        return [
            f"{_upper(str(s['step']))} was fitted on {_lower(str(s['fitted_on']))}" for s in rows
        ]
    return [
        TO_COMPLETE.format(
            "whether any preprocessing step was learned from the data, and on which data each "
            "was fitted"
        )
    ]


def _method_name(text: str) -> str:
    """A method as the package names it, without its settings: "Paired bootstrap over test
    students, 10,000 resamples …" is the paired bootstrap; "95% percentile interval" the
    percentile interval; "LogisticRegression (L2)" LogisticRegression."""
    name = re.split(r"\s+(?:over|with|within|on|for|using)\s+|[,(;:]", text, maxsplit=1)[0]
    return re.sub(r"^\d+(?:\.\d+)?%\s+", "", name).strip()


#: Small counts as a reader says them in running text.
COUNT_WORDS = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine")


def _binary_outcome(d) -> tuple[str, str] | None:
    """The outcome a two-class analysis keeps, when the data alone fix it: the two classes whose
    rows add up to the analysed records, the one counted by a fact of its own (``dropouts``)
    first. None when the data leave it open."""
    analysed = d.facts.get("analysed")
    if not isinstance(analysed, int):
        return None
    pairs = [
        (a, b)
        for i, a in enumerate(d.classes)
        for b in list(d.classes)[i + 1 :]
        if d.classes[a] + d.classes[b] == analysed
    ]
    if len(pairs) != 1:
        return None
    a, b = pairs[0]
    counted = {k for k, v in d.facts.items() if k != "analysed" and isinstance(v, int)}
    named = [c for c in (a, b) if any(c.lower() in k for k in counted)]
    if len(named) != 1:
        return None
    other = b if named[0] == a else a
    return named[0].lower(), other.lower()


def _count_word(n: int) -> str:
    return COUNT_WORDS[n] if 0 <= n < len(COUNT_WORDS) else f"{n:,}"


def _day(stamp) -> str:
    return f"{stamp.day} {stamp:%B %Y}"


def _moment(stamp, other) -> str:
    """A date, with the UTC time when ``other`` falls on the same day (so the order shows)."""
    clock = f" at {stamp:%H:%M} UTC" if stamp.date() == other.date() else ""
    return f"{_day(stamp)}{clock}"


def _para(pid: str, texts: list[str], move: str | None = None) -> DraftParagraph:
    """A paragraph code writes; ``move``: the logos move it does, which names its bank steps."""
    return DraftParagraph(
        paragraph_id=pid,
        sentences=[Sentence(text=_end(t), role="method", origin="code") for t in texts if t],
        move=move,
    )


def _cite(citation: str, sources: list[Source]) -> str:
    """The verified source a data citation names ("Realinho et al., 2022"), as a mark."""
    for s in sources:
        if names_source(citation, s):
            return f" [@{s.key}]"
    return f" (cited as {citation})"


def data_section(evidence: Evidence, sources: list[Source]) -> list[DraftParagraph]:
    pkg = evidence.pkg
    spec = pkg.protocol.specification
    ledger = evidence.ledger
    out: list[DraftParagraph] = []
    for n, d in enumerate(pkg.provenance.data, start=1):
        key = d.data_id
        source = [
            f"We used *{d.name}* ({d.version}), released under {d.license}"
            + _cite(d.citation, sources),
            f"The study population was {_lower(spec.population)}",
        ]
        units = [u for u in spec.units if u.nested_in]
        source += [
            f"The unit of analysis was the {u.name.lower()}, {_lower(u.definition)}; "
            f"{u.name.lower()}s are nested in {u.nested_in}s"
            for u in units
        ]
        out.append(_para(f"data-{2 * n - 1}", source, "source"))
        classes = [f"{{{{{key}.classes.{c}}}}}" for c in d.classes]
        file = [
            f"The file holds {{{{{key}.rows}}}} and {{{{{key}.columns}}}}"
            + (
                f", and each row records one of {_count_word(len(d.classes))} outcome classes: "
                f"{_join(list(d.classes))}"
                if len(d.classes) > 1
                else ""
            ),
            f"Before exclusions it records {_join(classes)}" if classes else "",
            _end(spec.exclusion_rule),
        ]
        facts = {
            k: v
            for k, v in d.facts.items()
            if k != "analysed"
            and isinstance(v, int)
            and v not in d.classes.values()  # already said as a class count
            and f"{key}.{k}" in ledger
        }
        # What the data hold, apart from what a check of them found none of.
        counts = [f"{{{{{key}.{k}}}}}" for k, v in facts.items() if v]
        none_of = [f"{{{{{key}.{k}}}}}" for k, v in facts.items() if not v]
        shares = [
            f"a {k.replace('_', ' ')} of {{{{{key}.{k}|pct}}}}"
            for k in d.facts
            if f"{key}.{k}" in ledger and ledger[f"{key}.{k}"].kind == "share"
        ]
        if "analysed" in d.facts:
            file.append(
                f"This left {{{{{key}.analysed}}}} for analysis"
                + (f", with {_join(shares)}" if shares else "")
            )
        elif shares:
            file.append(f"The analysed records have {_join(shares)}")
        binary = _binary_outcome(d)
        if binary:
            file.append(f"The outcome analysed is {binary[0]} against {binary[1]}")
        if counts:
            file.append(f"The data also hold {_join(counts)}")
        if none_of:
            file.append(f"A check of the file found {_join(none_of)}")
        out.append(_para(f"data-{2 * n}", file, "population"))
    used = [g for g in spec.inputs if g.used]
    unused = [g for g in spec.inputs if not g.used]
    inputs = [
        "The models drew on "
        + _join([f"group {g.group_id} ({g.columns} columns: {_lower(g.name)})" for g in used])
    ]
    # A reader who wants to repeat the study needs the columns of each group: the package names
    # them, or the authors give the list.
    if all(g.column_names for g in used):
        inputs += [f"Group {g.group_id} holds {_join(g.column_names)}" for g in used]
    else:
        inputs.append(
            "The columns of each group are listed in [[To be completed by the authors: the names "
            "of the columns of each input group]]"
        )
    inputs += [
        f"Group {g.group_id} ({g.columns} columns: {_lower(g.name)}) was left out of the primary "
        "models" + _noted(g.note)
        for g in unused
    ]
    out.append(_para(f"data-{len(out) + 1}", inputs, "inputs"))
    return out


def _noted(note: str | None) -> str:
    """A note the record gives in its own words: one clause reads as the reason; more than one
    is quoted, since code cannot reword it."""
    if not note:
        return ""
    if ";" not in note and ":" not in note:
        return f": {_lower(note.rstrip('.'))}"
    return f"; the study protocol notes {_quoted(note)}"


def _quoted(text: str) -> str:
    return f"“{text.strip().rstrip('.')}”."


def _tuned(treatment, before: list) -> str:
    """How a model was tuned, said once: a grid an earlier model was tuned over is named by that
    model ("tuned over the same grid as GB-C"), not printed again."""
    if not treatment.grid:
        return ""
    same = next((t for t in before if t.grid == treatment.grid), None)
    if same is not None:
        return f", tuned over the same grid as {same.treatment_id}"
    return f", tuned over {_grid(treatment.grid)}"


def _grid(grid: dict) -> str:
    return "; ".join(
        f"{k.replace('_', ' ')} ∈ {{{', '.join(str(v) for v in values)}}}"
        for k, values in grid.items()
    )


def _cited(named: str, plural: bool, references: list, sources: list[Source], missing: str) -> str:
    """The sentence that cites the works ``named`` is taken from: the verified sources the
    package's references name, else the place the authors fill in. ``references``: one for each
    use, None where the package gives none."""
    wanted = list(dict.fromkeys(references))
    keys = [m for r in wanted if r and (m := _cite(r, sources)).startswith(" [@")]
    if wanted and None not in wanted and len(keys) == len(wanted):
        return f"{named} {'were' if plural else 'was'} used as published{''.join(keys)}"
    return f"{named} {'are' if plural else 'is'} cited as " + TO_COMPLETE.format(missing)


def deferred_sentence(h) -> str:
    """A hypothesis the protocol did not test, introduced by its id with what it says and why it
    was put off: "H3 states that …; it was deferred because the data has no entry year"; a
    reason that opens with the word goes on from it ("…; it was deferred in the plan")."""
    status = h.status.replace("_", " ")
    # A deferred one prints its verdict from its mark: the Methods is where the paper reports it.
    word = f"{{{{{h.hypothesis_id}.verdict}}}}" if h.status == "deferred" else status
    said = f"{h.hypothesis_id} states that {_lower(h.statement.strip().rstrip('.'))}; it was {word}"
    reason = (h.reason or "").strip().rstrip(".")
    rest = re.sub(rf"^\s*{re.escape(status)}\b\s*", "", reason, flags=re.I)
    if not reason:
        return said
    if rest != reason:
        return f"{said} {rest}".rstrip()
    return f"{said} because {_lower(reason)}"


def hypotheses_sentence(pkg, ids: list[str]) -> str | None:
    """The Introduction's sentence on what the study tested, as code words it from the
    protocol: each planned hypothesis of ``ids`` by what it predicts, its direction and its
    threshold, with its label (H1, …), the models named in words (the ids are introduced in
    Methods), and the primary metric said what it measures where the reader first meets it.
    The writer, asked to fit three predictions in one sentence, dropped their direction and
    threshold ("We planned comparisons of … (H1)")."""
    spec = pkg.protocol.specification
    tested = [h for h in spec.hypotheses if h.hypothesis_id in ids and h.status == "planned"]
    if not tested:
        return None
    names = {
        t.treatment_id: t.name if PROPER.match(t.name) else _lower(t.name)
        for t in spec.treatments
        if t.name
    }
    ordered = sorted(names, key=len, reverse=True)

    def named(text: str) -> str:
        for tid in ordered:
            model = names[tid].split(" on ", 1)[0]
            # "LR-E on the same inputs": the inputs are said once.
            text = re.sub(
                rf"(?<![\w-]){re.escape(tid)}(?![\w-])(?= on the same inputs)", model, text
            )
            text = re.sub(rf"(?<![\w-]){re.escape(tid)}(?![\w-])", names[tid], text)
        return text

    clauses = []
    for n, h in enumerate(tested):
        said = _lower(h.statement.strip().rstrip("."))
        earlier = [x.hypothesis_id for x in tested[:n]]
        for x in earlier:
            said = re.sub(rf"\bthe gain of {re.escape(x)}\b", "that gain", said, flags=re.I)
        clauses.append(f"whether {named(said)} ({h.hypothesis_id})")
    text = "We tested " + (
        clauses[0]
        if len(clauses) == 1
        else "; ".join(clauses[:-1]) + f"; and {clauses[-1]}"
        if len(clauses) > 2
        else f"{clauses[0]} and {clauses[1]}"
    )
    primary = next((m for m in spec.metrics if m.primary), None)
    if (
        primary is not None
        and primary.definition
        and re.search(rf"\b{re.escape(primary.name)}\b", text, re.I)
    ):
        text += f", where {_lower(primary.name)} is the {_lower(primary.definition.rstrip('.'))}"
    return text + "."


def open_questions_sentence(pkg, ids: list[str]) -> str | None:
    """The Conclusion's sentence on what the study leaves open, as code words it from the
    protocol: each hypothesis of ``ids`` it did not test, by what it says and its label. Why
    each was put off is said once, in Methods: the writer, asked for the questions, gave one
    hypothesis's reason for all three ("H3, H5 and H6 were deferred because the data lack entry
    year")."""
    spec = pkg.protocol.specification
    open_ = [h for h in spec.hypotheses if h.hypothesis_id in ids and h.status != "planned"]
    if not open_:
        return None
    clauses = [
        f"whether {_lower(h.statement.strip().rstrip('.'))} ({h.hypothesis_id})" for h in open_
    ]
    said = _join(clauses) if len(clauses) < 3 else "; ".join(clauses[:-1]) + f"; and {clauses[-1]}"
    return f"{_upper(said)} {'remains' if len(open_) == 1 else 'remain'} open."


#: How the sentence that bounds a comparison names each attribute the synthesis plan records.
ATTRIBUTE_NAMES = {
    "dataset": "data set",
    "population": "population",
    "outcome": "outcome",
    "metric": "metric",
    "split": "split procedure",
}


def comparison_bounds_sentence(comparison, key: str) -> str | None:
    """How far a prior study's evaluation is like this one, as code words it from the synthesis
    plan: what the two share, where they differ, and what the source does not report, each as
    the plan records it, then what that leaves of the comparison. Asked to bound a comparison,
    the writer named four things the source never reported (an operating point, overlap
    handling, exclusions, timing) and called its population different from this study's own.
    None when the plan records no difference and nothing unreported."""
    from logos_writing.cards import NOT_REPORTED

    def named(attrs) -> str:
        return _join([ATTRIBUTE_NAMES[a] for a in dict.fromkeys(attrs)])

    shared = [a.attribute for a in comparison.attributes if a.same and a.atom_id != NOT_REPORTED]
    apart = [a.attribute for a in comparison.attributes if not a.same and a.atom_id != NOT_REPORTED]
    silent = [a.attribute for a in comparison.attributes if a.atom_id == NOT_REPORTED]
    one_data = getattr(comparison, "same_data", "") == "same"
    if not apart and not silent and not one_data:
        return None
    if shared and apart:
        said = f"That study and this one share the {named(shared)} but differ in {named(apart)}"
    elif apart:
        said = f"That study and this one differ in {named(apart)}"
    elif shared:
        said = f"That study and this one share the {named(shared)}"
    else:
        said = ""
    if silent:
        unsaid = f"that study does not report its {named(silent)}"
        said = f"{said}, and {unsaid}" if said else _upper(unsaid)
    measures = getattr(comparison, "metric_words", "")
    if measures:
        said = f"{said} ({measures})"
    if not apart and not silent:
        # The same measure and setting on the same data set: compared in size, but not as
        # independent evidence.
        return (
            f"{said}; as both analyse the same data set, their agreement is not independent "
            f"evidence [@{key}]."
        )
    end = f"{said}, so the two results are compared in direction, not in size"
    if one_data:
        # Two analyses of one data set: their agreement is not independent evidence.
        end += (
            ", and as both analyse the same data set, their agreement is not independent evidence"
        )
    return f"{end} [@{key}]."


def method_references(pkg) -> list[str]:
    """The works the package says its models and analyses are taken from."""
    spec = pkg.protocol.specification
    named = [t.reference for t in spec.treatments] + [a.reference for a in pkg.analyses()]
    return list(dict.fromkeys(r for r in named if r))


#: The kinds of decision a Methods section justifies, as the record names them, with their words.
DECISION_WORDS = {
    "adjustment_set": "the adjustment set",
    "margin": "the smallest effect that matters",
    "family": "the model family",
    "exposure_form": "the form in which the exposure entered the model",
    "rows_kept": "the rows kept for the analysis",
}
#: Who decided, in the paper's words.
DECIDED_BY = {"researcher": "the researcher", "agent": "the assistant", "code": "the platform"}


def _decision_value(kind: str, value) -> str:
    if kind == "adjustment_set" and isinstance(value, list):
        return _join([str(v) for v in value]) if value else "no covariate"
    if kind == "family" and isinstance(value, str):
        return value.replace("_", " ")
    if kind == "rows_kept" and isinstance(value, dict):
        filters = value.get("filters") or []
        return "every row" if not filters else _join([str(f) for f in filters])
    if kind == "margin" and value is None:
        return "none stated"
    return str(value)


def decision_sentences(pkg) -> list[str]:
    """Each procedural choice of the confirmatory analyses, who made it, and why, from the decision
    records the package carries with its findings (``results.findings[].premises``): one sentence
    for each hypothesis on the choices made with a reason, and one for the platform's defaults and
    the choices proposed with no reason on record, said once for the hypotheses they are alike
    for. A choice is never given a reason the record does not hold."""
    reasoned: list[str] = []
    rest: dict[str, list[str]] = {}
    for finding in pkg.results.findings:
        premises = [
            p
            for p in (
                x.model_dump(mode="json") if hasattr(x, "model_dump") else x
                for x in (getattr(finding, "premises", None) or [])
            )
            if isinstance(p, dict) and p.get("kind") in DECISION_WORDS
        ]
        if not premises:
            continue
        hid = getattr(finding, "hypothesis_id", None) or premises[0].get("subject")
        mine, defaults, unreasoned = [], [], []
        for p in premises:
            kind = p["kind"]
            said = f"{DECISION_WORDS[kind]} ({_decision_value(kind, p.get('value'))})"
            reason = (p.get("reason") or "").strip().rstrip(".")
            who = DECIDED_BY.get(p.get("by"), p.get("by") or "the platform")
            if p.get("by") == "code":
                defaults.append(said)
            elif not reason:
                unreasoned.append(f"{who} proposed {said}")
            else:
                verb = "approved" if p.get("state") == "confirmed" else "proposed"
                mine.append(f"{who} {verb} {said}, giving as its reason “{reason}”")
        if mine:
            reasoned.append(f"For {hid}, " + "; ".join(mine))
        parts = []
        if defaults:
            parts.append(f"the platform's defaults set {_join(defaults)}")
        if unreasoned:
            parts.append(_join(unreasoned) + ", with no reason on record")
        if parts:
            rest.setdefault("; ".join(parts), []).append(hid)
    alike = [f"For {_join(hids)}, {text}" for text, hids in rest.items()]
    return reasoned + alike


def methods_section(evidence: Evidence, sources: list[Source] = ()) -> list[DraftParagraph]:
    pkg = evidence.pkg
    spec = pkg.protocol.specification
    ledger = evidence.ledger
    random = pkg.design.randomization
    splits = random.splits
    same = len({(s.n_train, s.n_test, s.method) for s in splits}) == 1
    design = [
        f"To {_lower(spec.objective).rstrip('.')}, the study asked a {spec.claim_kind} question: "
        f"{spec.question}",
        "The data were split by the rule the study protocol states: "
        + _quoted(random.method)
        + (
            f" Each of the {len(splits)} splits ({_lower(splits[0].method)}) holds "
            f"{{{{{splits[0].split_id}.n_train}}}} for training and "
            f"{{{{{splits[0].split_id}.n_test}}}} for testing"
            if splits and same
            else ""
        ),
    ]
    # Each paragraph opens on what its procedure was for, then gives the procedure (Schimel,
    # Writing Science, 8.1: "To characterize …, … was incubated").
    tested = [h for h in spec.hypotheses if h.status == "planned"]
    models = (
        [
            f"To test its {_count_word(len(tested))} planned "
            f"hypothes{'es' if len(tested) > 1 else 'is'}, the study compared "
            f"{_count_word(len(spec.treatments))} models"
        ]
        if tested
        else []
    )
    models += [
        f"{t.treatment_id} ({t.role}) is {t.model} on group{'s' if len(t.inputs) > 1 else ''} "
        + _join(list(t.inputs))
        + _tuned(t, spec.treatments[:i])
        for i, t in enumerate(spec.treatments)
    ]
    # Each hypothesis id is tied to what it says where the paper first names it: every
    # hypothesis of the protocol, by the id the record gives it, so any section may call it by
    # its label. One the protocol put off says so, with why.
    models += [f"{h.hypothesis_id} states that {_lower(h.statement)}" for h in tested]
    models += [deferred_sentence(h) for h in spec.hypotheses if h.status != "planned"]
    models += tuning_sentences(spec)
    preprocessing = preprocessing_sentences(spec)
    models += preprocessing
    # A step the plan named but some runs did not follow is said where the step is, so the two
    # paragraphs never read as two accounts of one procedure.
    at_step = [
        dev
        for dev in pkg.protocol.deviations
        if (step := _step_word(dev.planned))
        and any(re.search(rf"\b{re.escape(step)}\b", t, re.I) for t in preprocessing)
    ]
    models += [
        f"In the runs as first made, {_lower(dev.description.rstrip('.'))} "
        f"(deviation {dev.deviation_id})"
        for dev in at_step
    ]
    # Secondary data fix their own sample: the size is what the data hold, not a power
    # calculation's.
    if not getattr(pkg.design, "power", None) and not getattr(spec, "power", None):
        models.append("The sample size was fixed by the data available; no power analysis set it")
    # Methods and software taken from others are cited where they are used: the package names
    # them but holds no reference, so the authors add one.
    software = list(dict.fromkeys(_method_name(t.model) for t in spec.treatments if t.model))
    if software:
        models.append(
            _cited(
                _join(software),
                len(software) > 1,
                [t.reference for t in spec.treatments if t.model],
                list(sources),
                f"the publication or software reference of {_join(software)}",
            )
        )
    metrics = sorted(spec.metrics, key=lambda m: not m.primary)
    evaluation = [
        f"To judge how well each model meets the objective, the study used "
        f"{_count_word(len(metrics))} metric{'s' if len(metrics) > 1 else ''}"
    ]
    # A metric named by an abbreviation is defined where it is introduced: its definition is
    # the long form.
    supporting = [m for m in metrics if not m.primary]
    ordinals = ("first", "second", "third", "fourth", "fifth", "sixth")

    def role(m) -> str:
        # Two supporting metrics are not both "the supporting metric": each is told apart.
        if m.primary:
            return "The primary metric is "
        if len(supporting) == 1:
            return "The supporting metric is "
        n = supporting.index(m)
        return f"The {ordinals[n] if n < len(ordinals) else f'{n + 1}th'} supporting metric is "

    def defined(m) -> str:
        """The metric and what it is: a definition that opens on the name ("mean Poisson
        deviance of the hourly count") is the name said with its scope, so it is said once."""
        definition = _lower(m.definition)
        if ABBREVIATION.fullmatch(m.name):
            return f"the {definition} ({m.name})"
        name = running(m.name)
        if definition.lower().startswith(name.lower()):
            return name + definition[len(name) :]
        return f"{name}: {definition}"

    evaluation += [
        role(m) + defined(m) + f"; {m.direction} is better, taken as the {_lower(m.aggregation)}"
        for m in metrics
    ]
    # A metric whose best possible value the data hold down: the reader is told why here, before
    # the Results print how near the models came.
    ceiling = ceiling_of_package(pkg)
    if ceiling is not None and ceiling.basis:
        name = next(m.name for m in metrics if m.metric_id == ceiling.metric_id)
        evaluation.append(f"{name} has a ceiling set by the data: {_lower(ceiling.basis)}")
    analysis: list[str] = []
    for a in pkg.analyses():
        if a.analysis_class != "confirmatory":
            continue
        analysis.append(
            f"To test {_join(a.hypothesis_ids)}, {a.analysis_id} estimated the "
            f"{_lower(a.estimand)}, using a {_lower(a.method)}"
            + (f", with a {_lower(a.interval)}" if a.interval else "")
        )
    named = [
        _lower(_method_name(x))
        for a in pkg.analyses()
        if a.analysis_class == "confirmatory"
        for x in (a.method, a.interval or "")
        if x
    ]
    named = list(dict.fromkeys(n for n in named if n))
    if named:
        methods = _join([f"the {n}" for n in named])
        analysis.append(
            _cited(
                f"{methods[:1].upper()}{methods[1:]}",
                len(named) > 1,
                [a.reference for a in pkg.analyses() if a.analysis_class == "confirmatory"],
                list(sources),
                f"the publication of {methods}",
            )
        )
    analysis.append(_end(spec.decision_rule))
    multiplicity = dict.fromkeys(a.multiplicity for a in pkg.analyses() if a.multiplicity)
    analysis += [f"On multiplicity: {_end(_lower(m))}" for m in multiplicity]
    if "tree.tried" in ledger and "tree.tests" in ledger:
        # the search that came before the confirmation is disclosed with its counts
        method = (pkg.model_extra.get("research_tree") or {}).get("multiplicity") or {}
        analysis.append(
            "The search tried {{tree.tried}} and ran {{tree.tests}}"
            + (
                ", with p-values adjusted by the Benjamini-Hochberg procedure across all of them"
                if method.get("method") == "BH"
                else ""
            )
        )
        if "tree.chosen" in ledger:
            # what the search chose, with its exploratory estimates, and why they are not the
            # evidence for the claim the confirmation tests
            where = (
                " in round {{tree.round}} on {{tree.rows}}"
                if "tree.round" in ledger and "tree.rows" in ledger
                else ""
            )
            picks = _join(
                [f"{n} {{{{tree.{n}}}}} ({{{{tree.{n}.ci}}}})" for n, _ in chosen_directions(pkg)]
            )
            analysis.append(
                f"Of these, the researcher chose {{{{tree.chosen}}}} to confirm; their estimates"
                f"{where} were exploratory, computed on the rows the search used: {picks}"
            )
            # the method that ran for each chosen direction, as the package's analyses name it
            ran = [
                f"{node} by {_lower(a.method)}"
                for a in pkg.analyses()
                for node in (a.model_extra or {}).get("node_ids") or []
            ]
            analysis.append(
                "The tested method was chosen out of these tries, so those estimates are not "
                "evidence for the claim; the confirmation"
                + (" in round {{tree.confirm_round}}" if "tree.confirm_round" in ledger else "")
                + " tests the chosen direction on rows no try touched"
                + (f": {_join(ran)}" if ran else "")
            )
    exploratory = [a for a in spec.analyses if a.analysis_class == "exploratory"]
    if exploratory:
        analysis.append(
            "The exploratory analyses were "
            + _join([f"{a.analysis_id} ({_lower(a.estimand)})" for a in exploratory])
        )
    # Why each procedural choice was made, and by whom, as the record of the decisions says it
    # (the step that justifies procedural decisions): a choice with no reason on record is said
    # to be the default, never given a reason the record does not hold.
    analysis += decision_sentences(pkg)
    added = pkg.results.added_analyses
    analysis += [
        f"{a.analysis_id} was added after the lock, on {_day(a.added_at)}, and is exploratory: "
        f"{_lower(a.reason)}"
        for a in added
    ]
    lock = pkg.protocol.lock
    history: list[str] = []
    if lock is not None:
        history.append(
            "To keep the planned analyses apart from what the runs showed, the analysis plan was "
            f"locked on {_moment(lock.frozen_at, pkg.execution.started_at)}, before the first run "
            f"on {_moment(pkg.execution.started_at, lock.frozen_at)}"
        )
    else:
        history.append(
            "To keep the planned analyses apart from what the runs showed, a plan has to be "
            "locked before them; none was, so every analysis is exploratory"
        )
    if spec.prior_knowledge:
        history.append(
            "Before the lock the team had done the following: "
            + "; ".join(_lower(p).rstrip(".") for p in spec.prior_knowledge)
        )
    for dev in pkg.protocol.deviations:
        # A deviation is said once: one the models' paragraph described at its step is only
        # named here, with when it was found and what was done about it.
        found = (
            f"{dev.found}, we found deviation {dev.deviation_id}"
            if dev in at_step
            else f"{dev.found}, we found deviation {dev.deviation_id}: "
            f"{_lower(dev.description)} (planned: {dev.planned}; ran: {dev.ran})"
        )
        history += [found, _end(dev.remediation)]
        if verdict_free(pkg, dev) and not (dev.check and dev.check.results):
            # Said with the deviation, once: whether the verdicts change.
            named = sorted(deviation_analyses(pkg, dev))
            what = "an exploratory analysis" if len(named) == 1 else "exploratory analyses"
            history.append(f"No verdict rests on {_join(named)}, {what}, so none changes")
        # The rerun's values are results: they sit with the deviations in the supplementary
        # material, and Methods says only what the rerun changed.
        if dev.check and dev.check.results:
            # Why the verdicts come from the runs as first made: the rerun as planned changed
            # none. Its values are results, which the supplementary table prints.
            history.append(
                (
                    "The rerun as planned left every verdict unchanged, so the verdicts are "
                    "decided from the runs as first made"
                    if dev.check.verdicts_unchanged
                    else "The verdicts are decided from the runs as first made"
                )
                + "; Supplementary Table S5 gives the rerun's results"
            )
    reproduce = [
        "To let others repeat the analysis, the record fixes its code, environment and data by "
        "their SHA-256 checksums"
    ]
    for c in pkg.provenance.code:
        reproduce.append(f"The analysis runs with `{c.command}` (code SHA-256 {c.sha256[:12]}…)")
    for e in pkg.provenance.environments:
        reproduce.append(
            f"The environment is {e.runtime} with {e.packages} packages pinned by `{e.lockfile}` "
            f"(SHA-256 {e.lockfile_sha256[:12]}…)"
            + (f", on {_lower(e.hardware)}" if e.hardware else "")
        )
    reproduce += [f"The data file has SHA-256 {d.sha256[:12]}…" for d in pkg.provenance.data]
    if lock is not None:
        reproduce.append(
            f"The protocol (version {lock.ees_version}, SHA-256 {lock.ees_sha256[:12]}…) and the "
            f"job matrix {pkg.design.matrix_id} (SHA-256 {lock.matrix_sha256[:12]}…) were fixed "
            "at the lock"
        )
    reproduce.append(
        "All planned runs completed ({{runs.completed}}), with {{runs.failed}} and {{runs.retries}}"
        if ledger["runs.completed"].value == ledger["runs.planned"].value
        else "{{runs.completed}} of {{runs.planned}} completed, with {{runs.failed}}"
    )
    # The supplementary material is named where the record it holds is described, three tables
    # to a sentence so no sentence runs past what a reader holds at once.
    tables = list(SUPPLEMENTARY.items())
    reproduce += [
        "The supplementary material gives "
        + _join([f"{what} (Supplementary Table {k})" for k, what in tables[:3]]),
        "It also gives " + _join([f"{what} (Supplementary Table {k})" for k, what in tables[3:]]),
    ]
    return [
        _para("methods-1", design, "design"),
        _para("methods-2", models, "models"),
        _para("methods-3", evaluation, "evaluation"),
        _para("methods-4", analysis, "analysis"),
        _para("methods-5", history, "lock_and_deviations"),
        _para("methods-6", reproduce, "reproducibility"),
    ]


#: An abbreviation: a word of capitals, with digits or a hyphenated part ("AUROC", "SHA-256").
ABBREVIATION = re.compile(r"\b[A-Z][A-Z0-9]*[A-Z](?:-[A-Z0-9]+)*\b|\b[A-Z]{2,}-\d+\b")
#: The long forms of the abbreviations code writes or copies from the record.
LONG_FORMS = {
    "ROC": "receiver operating characteristic",
    "CPU": "central processing unit",
    "GPU": "graphics processing unit",
    "UTC": "Coordinated Universal Time",
    "UCI": "University of California, Irvine",
    "CI": "confidence interval",
    "SHA-256": "Secure Hash Algorithm 256",
}
#: What a sentence holds that is a name, never prose: marks, citations, code, placeholders.
HELD = re.compile(r"\{\{.*?\}\}|\[@[^\]]*\]|`[^`]*`|\[\[.*?\]\]")


def spell_out(paragraphs: list[DraftParagraph]) -> list[DraftParagraph]:
    """The code-written paragraphs with each abbreviation of ``LONG_FORMS`` defined at its first
    use as "long form (ABBR)", or written out in full when it is used no more than twice."""
    texts = [s.text for p in paragraphs for s in p.sentences]

    def bare(text: str) -> str:
        return HELD.sub(" ", text)

    for abbr, long in LONG_FORMS.items():
        word = re.compile(rf"(?<![\w-]){re.escape(abbr)}(?![\w-])")
        uses = sum(len(word.findall(bare(t))) for t in texts)
        if not uses:
            continue
        done = False
        for i, text in enumerate(texts):
            parts = re.split(f"({HELD.pattern})", text)
            for j in range(0, len(parts), 2):  # the even parts are prose
                if uses <= 2:
                    parts[j] = word.sub(long, parts[j])
                elif not done and word.search(parts[j]):
                    parts[j] = word.sub(f"{long} ({abbr})", parts[j], count=1)
                    done = True
            texts[i] = "".join(parts)
    it = iter(texts)
    return [
        p.model_copy(
            update={"sentences": [s.model_copy(update={"text": next(it)}) for s in p.sentences]}
        )
        for p in paragraphs
    ]


#: A metric whose values are fractions needs no unit after the number; any other does.
DIMENSIONLESS = re.compile(r"\b(?:share|proportion|probabilit|fraction|ratio|score)", re.I)


def unit_after(pkg, metric_id: str) -> str:
    """What follows an estimate of a metric: its unit (" rentals per hour"), or nothing for a
    share, a probability or a score, whose number says it."""
    metric = next((m for m in pkg.protocol.specification.metrics if m.metric_id == metric_id), None)
    unit = (metric.unit or "").strip() if metric else ""
    return f" {unit}" if unit and not DIMENSIONLESS.search(unit) else ""


def without_ids(text: str, pkg) -> str:
    """A phrase of the package outside Methods: an analysis it names by id ("the gain of A1
    below the median") is named by what that analysis compares ("the gain of GB-ES1 − GB-E
    below the median"). Methods introduces the ids; a reader of the other sections does not keep
    them in mind."""
    compared = {
        c.analysis_id: c.label
        for c in pkg.results.comparisons
        if c.comparison_id == c.analysis_id and c.label
    }
    for aid, label in compared.items():
        if not re.search(rf"(?<![\w-]){re.escape(aid)}(?![\w-])", label):
            text = re.sub(rf"(?<![\w-]){re.escape(aid)}(?![\w-])", label, text)
    return text


def result_sentence(evidence: Evidence, cid: str, scale: bool) -> str | None:
    """The core sentence of a planned result, as code writes it: the analysis's estimand, the
    estimate with its interval under the paper's one label, the practical scale when ``scale``,
    and the verdict of each hypothesis it tests. None when the result is not a planned
    comparison with an interval."""
    ledger = evidence.ledger
    pkg = evidence.pkg
    comparison = next((c for c in pkg.results.comparisons if c.comparison_id == cid), None)
    analysis = next(
        (a for a in pkg.analyses() if comparison and a.analysis_id == comparison.analysis_id), None
    )
    if (
        comparison is None
        or analysis is None
        or analysis.analysis_class != "confirmatory"
        or f"{cid}.ci" not in ledger
    ):
        return None
    unit = unit_after(pkg, comparison.metric_id)
    level = re.search(r"\d+(?:\.\d+)?%", analysis.interval or "")
    label = f"{level[0] if level else f'{comparison.ci_level:g}%'} interval"
    role = getattr(comparison, "role", None)
    if role == "component" and comparison.label:
        # A part of the analysis's estimate: said by its own name, and judged by none.
        return _end(
            f"The {_lower(without_ids(comparison.label, pkg))} was {{{{{cid}}}}}{unit} "
            f"({label} {{{{{cid}.ci}}}})"
        )
    if role == "robustness":
        # The planned estimate again under another method: what it checks, never a second
        # verdict, which the planned comparison alone decides.
        how = f" ({_lower(comparison.method)})" if comparison.method else ""
        estimand = _lower(without_ids(analysis.estimand, pkg))
        return _end(
            f"Under the robustness check{how}, the {estimand} was "
            f"{{{{{cid}}}}}{unit} ({label} {{{{{cid}.ci}}}})"
        )
    estimand = _lower(without_ids(analysis.estimand, pkg))
    text = f"The {estimand} was {{{{{cid}}}}}{unit} ({label} {{{{{cid}.ci}}}})"
    if scale and f"{cid}.cases.lo" in ledger:
        text += (
            f", that is, {{{{{cid}.cases}}}} per test set (from {{{{{cid}.cases.lo}}}} to "
            f"{{{{{cid}.cases.hi}}}} at the ends of the interval)"
        )
    verdicts = [h for h in analysis.hypothesis_ids if f"{h}.verdict" in ledger]
    if verdicts:
        text += "; " + _join([f"{h} was {{{{{h}.verdict}}}}" for h in verdicts])
    return _end(text)


def components_sentence(evidence: Evidence, cids: list[str]) -> str | None:
    """The parts a planned difference is taken between, in one sentence, each with its interval:
    "The gain below the median admission grade was … (…), and the gain above the median
    admission grade was … (…)". v128's sentence for them printed the first part only: code wrote
    the result of the first key it met. None unless every id is a part of one analysis."""
    parts = {c.comparison_id: c for c in evidence.pkg.results.comparisons}
    said = [parts.get(c) for c in cids]
    if (
        len(said) < 2
        or any(c is None or getattr(c, "role", None) != "component" for c in said)
        or len({c.analysis_id for c in said}) != 1
    ):
        return None
    texts = [result_sentence(evidence, c, False) for c in cids]
    if not all(texts):
        return None
    first, *rest = (t.rstrip(".") for t in texts)
    return _end(", and ".join([first, *(t[:1].lower() + t[1:] for t in rest)]))


#: The end of an interval a result reaches on the side its hypothesis predicted.
REACH = re.compile(r"^(?P<cid>.+)\.(?:hi|lo)$")


def reach_sentence(evidence: Evidence, key: str) -> str | None:
    """How far a result the study could not settle reaches the way its hypothesis predicted,
    from the end of its interval on that side: what the Results says after the estimate and its
    verdict, in place of the writer's reading ("its interval extended to the upper end", v128).
    None for anything but the end of a planned comparison's interval."""
    m = REACH.match(key)
    if not m or key not in evidence.ledger or f"{m['cid']}.ci" not in evidence.ledger:
        return None
    # Only the planned comparison of a hypothesis the study could not settle: the end of a
    # supported result's interval, or of a robustness check's, says nothing of what is left open.
    unsettled = {
        c for j in evidence.judgements if j.verdict == "not_shown" for c in j.comparison_ids
    }
    if m["cid"] not in unsettled:
        return None
    c = next(c for c in evidence.pkg.results.comparisons if c.comparison_id == m["cid"])
    # The end on the side the hypothesis predicted, and only one that holds the null value on
    # the other side: any other end says nothing of a difference left open that way.
    from logos_writing.evidence import default_rule

    analysis = next((a for a in evidence.pkg.analyses() if a.analysis_id == c.analysis_id), None)
    if analysis is None:
        return None
    rule = analysis.decision or default_rule(evidence.pkg, analysis)
    up = rule.direction == "greater"
    if key.endswith(".hi") != up or c.ci_low is None or c.ci_high is None:
        return None
    if not c.ci_low <= rule.null_value <= c.ci_high:
        return None
    # Named, never "its": a robustness check's sentence may stand between the estimate and this.
    label = c.label or c.comparison_id
    if label[:1].isupper() and not label[:2].isupper():
        label = f"the {label[:1].lower()}{label[1:]}"
    return (
        f"The interval of {label} reaches {{{{{key}}}}}, so a difference that large in the "
        "predicted direction cannot be ruled out."
    )


def result_sentences(evidence: Evidence) -> set[str]:
    """Every core sentence code may write for a planned result."""
    comparisons = evidence.pkg.results.comparisons
    out = {
        t
        for c in comparisons
        for scale in (False, True)
        if (t := result_sentence(evidence, c.comparison_id, scale))
    }
    by_analysis: dict[str, list[str]] = {}
    for c in comparisons:
        if getattr(c, "role", None) == "component":
            by_analysis.setdefault(c.analysis_id, []).append(c.comparison_id)
    out |= {t for ids in by_analysis.values() if (t := components_sentence(evidence, ids))}
    out |= {
        t
        for c in comparisons
        for end in ("hi", "lo")
        if (t := reach_sentence(evidence, f"{c.comparison_id}.{end}"))
    }
    return out


def code_sections(evidence: Evidence, sources: list[Source], headings: dict[str, str]):
    """The sections code writes, by section id."""
    data, methods = data_section(evidence, sources), methods_section(evidence, sources)
    spelled = spell_out(data + methods)
    data, methods = spelled[: len(data)], spelled[len(data) :]
    return {
        "data": WrittenSection(
            section_id="data",
            heading=headings.get("data", "Data"),
            paragraphs=data,
        ),
        "methods": WrittenSection(
            section_id="methods",
            heading=headings.get("methods", "Methods"),
            paragraphs=methods,
        ),
    }


def core_problems(sections: list[WrittenSection], expected: dict[str, WrittenSection]) -> list[str]:
    """Code-written sentences that a later step changed, dropped or moved: each one is a break of
    the rule that only code writes them."""
    problems: list[str] = []
    for sid, want in expected.items():
        got = next((s for s in sections if s.section_id == sid), None)
        if got is None:
            problems.append(f"{sid}: the code-written section is missing")
            continue
        have = [
            (p.paragraph_id, s.text)
            for p in got.paragraphs
            for s in p.sentences
            if s.origin == "code"
        ]
        need = [(p.paragraph_id, s.text) for p in want.paragraphs for s in p.sentences]
        if have != need:
            changed = next(
                (f"{pid}" for (pid, a), (_, b) in zip(have, need, strict=False) if a != b),
                "order or count",
            )
            problems.append(f"{sid}: a code-written sentence was changed ({changed})")
    return problems

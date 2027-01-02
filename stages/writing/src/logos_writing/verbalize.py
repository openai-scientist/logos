"""The sentences code writes: Data and Methods, from the experiment result package alone.

What the package states is said in fixed sentences, so a model can neither drop it nor bend it:
every value prints from a ledger mark, and every name, date, rule and method is the package's own
text. What the package does not hold becomes a placeholder the authors fill, never a sentence
saying it is missing. These sentences are ``origin="code"``: no later step may change them, and
the shared gates check that they are still exactly what this module writes.
"""

from __future__ import annotations

import re
from datetime import datetime

from logos_contract.artifacts.experiment_result import (
    AS_DESCRIBED,
    AS_LOCKED,
    WITHDRAWN,
    ExperimentResultPackage,
)

from logos_writing import patterns, style
from logos_writing.evidence import (
    Evidence,
    ceiling_of_package,
    chosen_directions,
    fits_models,
    part_words,
    role_said,
)
from logos_writing.journal import deviation_analyses, verdict_free
from logos_writing.paper import TO_COMPLETE, DraftParagraph, Sentence, WrittenSection
from logos_writing.sources import Source, names_source
from logos_writing.studies import several
from logos_writing.style import PROPER, running

#: The sections code writes in full.
CODE_SECTIONS = ("data", "methods")
#: Each supplementary table and what it gives; the package module writes them.
SUPPLEMENTARY = {
    "S1": "every run's value of every metric",
    "S2": "the results by group, each with the count it is taken over",
    "S3": "each model's tuning grid and the inputs it used, with when each input is known",
    "S4": "the locked analysis plan, restated for reading",
    "S5": "the deviations from the plan and the analyses added after the lock",
    "S6": "the computing environment and the checksums of the data, code and plan",
}
#: What the second table gives in a paper on several studies: the comparisons its main table
#: leaves out stand there too, study by study.
SEVERAL_S2 = (
    "the comparisons that decide no hypothesis, study by study, and the results by group, each "
    "with the count it is taken over"
)


def supplementary_of(pkg) -> dict[str, str]:
    """``SUPPLEMENTARY`` as this record fills it. A confirmation's record holds the values of the
    runs on the rows kept aside and, of the others, only the analyses taken over them: "every
    run's value" stood over 12 values of 156 runs (COIL run 1356f196), in the Methods and as the
    table's title."""
    held = SUPPLEMENTARY
    if several(pkg):
        held = {**held, "S2": SEVERAL_S2}
    spec = pkg.protocol.specification
    if spec.treatments and not fits_models(spec):
        held = {**held, "S3": "the groups compared and the columns held equal between them"}
    observed = {o.run_id for o in pkg.results.observations}
    done = {r.run_id: r.job_id for r in pkg.execution.runs if r.status == "completed"}
    if set(done) <= observed:
        return held
    splits = pkg.design.randomization.splits
    of_job = {j.job_id: j.split_id for j in pkg.design.jobs}
    parts = {of_job.get(done.get(x)) for x in observed}
    by_run = (
        f"each model's value of every metric on the {part_words(splits[0])[1]} records"
        if splits and parts and parts <= {s.split_id for s in splits}
        else "each recorded value of every metric, by run"
    )
    return {**held, "S1": by_run}


def _step_word(planned: str | None) -> str:
    """The word a deviation's plan names its step by ("one-hot" of "one-hot categories", "day" of
    "the day bootstrap of A1"): its first word that is not an article."""
    words = [w for w in (planned or "").lower().split() if w not in ("the", "a", "an")]
    return words[0] if words else ""


def _end(text: str | None) -> str:
    """A sentence ended with its stop; nothing for a field the record leaves empty (a deviation
    with no remediation: the contract allows None, and C01 v3 failed on it)."""
    text = (text or "").strip()
    if not text:
        return ""
    return text if text.endswith((".", "?", "!")) else text + "."


def _lower(text: str) -> str:
    """A phrase from the package, lowered to sit inside a sentence. An acronym keeps its case,
    and so does an identifier (a first word with a digit in it: "A1 with its interval …")."""
    head, _, rest = text.partition(" ")
    keep = len(head) > 1 and (head[1].isupper() or any(c.isdigit() for c in head))
    return text if keep else head[:1].lower() + head[1:] + (" " + rest if rest else "")


def _join(items: list[str], word: str = "and") -> str:
    if len(items) < 3:
        return f" {word} ".join(items)
    return ", ".join(items[:-1]) + f" {word} {items[-1]}"


def _planned_like(added, shared: dict) -> str:
    """The planned analysis whose method an added analysis repeats, named as the paper names it:
    of the planned analyses with its method and interval, the one making its comparison (A2
    again in the runs as first made is made as A2 is, not as A1 is), the only one, or all of
    them when the record does not tell which. Empty when no planned analysis has its method.
    The record names the analysis repeated first, as its estimand opens ("A2 in the runs as
    first made"); its comparison tells it otherwise."""
    group = shared.get((added.method, added.interval), [])
    head = added.estimand.split(" ", 1)[0]
    same = [a for a in group if a.analysis_id == head]
    if not same:
        same = [a for a in group if a.comparison and a.comparison == added.comparison]
    if len(same) == 1:
        return same[0].analysis_id
    return _join([a.analysis_id for a in group])


def _upper(text: str) -> str:
    return text[:1].upper() + text[1:]


def _the(phrase: str) -> str:
    """A noun phrase of the package with "the" before it, unless it already opens with it: an
    estimand recorded as "the log odds ratio …" is not said "the the log odds ratio"."""
    phrase = phrase.strip()
    return phrase if phrase.lower().startswith("the ") else f"the {phrase}"


#: How the record says a field has no value, with why: "none: own unpublished data".
ABSENT = "none:"
#: A value the record gives as an identifier of its own, words joined by underscores.
IDENTIFIER = re.compile(r"[a-z]+(?:_[a-z]+)+")


def _absent(value) -> str | None:
    """Why a field of the record has no value, when the record says so ("none: <why>"); None for
    a field that holds one. A paper never prints the statement of an absence as the value."""
    text = str(value or "").strip()
    if not text.lower().startswith(ABSENT):
        return None
    return text[len(ABSENT) :].strip().rstrip(".") or "no reason is recorded"


def _in_words(value: str) -> str:
    """A value the record gives as one identifier ("logistic_regression", "random_rows"), in
    words; any other text (a class name, a sentence, a column) as it is."""
    text = value.strip()
    return text.replace("_", " ") if IDENTIFIER.fullmatch(text) else text


def tuning_sentences(spec) -> list[str]:
    """How the hyperparameters were chosen, as the record states it. A record that does not say
    whether anything was tuned leaves it to the authors; it is never written as done."""
    tuning = getattr(spec, "tuning", None)
    grids = any(t.grid for t in spec.treatments)
    if tuning == "none" and not grids:
        # a planned or added analysis may search a setting (COIL's P3), so the scope is said
        why = getattr(spec, "tuning_reason", None)
        compared = getattr(spec, "compared", None)
        of = f", those of {_join(compared)}" if compared else ""
        return [
            f"No hyperparameters were tuned in the main comparisons{of}",
            *([why] if why else []),
        ]
    if isinstance(tuning, dict) and tuning.get("procedure") and tuning.get("data"):
        metric = (
            f", by {running(str(tuning['selection_metric']))}"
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
        # steps fitted on the same rows are one sentence, in the record's order
        by_rows: dict[str, list[str]] = {}
        for s in rows:
            by_rows.setdefault(_lower(str(s["fitted_on"])), []).append(_lower(str(s["step"])))
        return [
            f"{_upper(names[0])} was fitted on {where}"
            if len(names) == 1
            else f"These steps were fitted on {where}: {_join(names)}"
            for where, names in by_rows.items()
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
    name = re.split(
        r"\s+(?:(?:trained|fitted)\s+)?(?:over|with|within|on|for|using)\s+|[,(;:]",
        text,
        maxsplit=1,
    )[0]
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


def sourced(text: str, sources: list[Source]) -> str:
    """A text of the record that names a work by author and year ("van den Goorbergh et al. 2022
    found …") with that work cited: the year in its bracket, as a named source carries it, and
    its mark before the stop. A work the paper has no verified source for stays as written."""
    marks = []
    for s in sources:
        family = (s.authors[0] if s.authors else "").split(",")[0].strip()
        if not family or not s.year:
            continue
        others = r"(?:\s+et\s+al\.|\s+and\s+[^\s(]+)?"
        said = re.compile(rf"\b({re.escape(family)}{others}),?\s+{s.year}\b")
        text, n = said.subn(rf"\1 ({s.year})", text)
        marks += [f"@{s.key}"] if n else []
    if not marks:
        return text
    return f"{text.rstrip().rstrip('.')} [{'; '.join(marks)}]"


def margin_sentences(pkg: ExperimentResultPackage, sources: list[Source]) -> list[str]:
    """Why each smallest difference that matters has its size, in the words of the locked plan."""
    return [
        f"The margin of {_join(a.hypothesis_ids)}, {a.decision.min_effect:g}, was locked with the "
        f"plan for this reason: {sourced(_lower(a.sesoi_source), sources)}"
        for a in pkg.analyses()
        if a.analysis_class == "confirmatory"
        and a.sesoi_source
        and a.decision is not None
        and a.decision.min_effect
    ]


def outcome_sentence(spec) -> str:
    """What the outcome is, as the record defines it: the column, the dictionary's words for it
    and the class counted as positive. Empty when the record defines none."""
    outcome = getattr(spec, "outcome", None)
    if not isinstance(outcome, dict) or not outcome.get("definition"):
        return ""
    meaning, column = outcome.get("meaning"), outcome.get("column")
    if not meaning or not column:
        return f"The outcome is defined as follows: {_lower(str(outcome['definition']))}"
    positive = outcome.get("positive_word") or outcome.get("positive_class")
    # a letter keeps the case the dictionary gives it: "letter_z", an image of "a Z", was printed
    # "letter z" (run 4d857d45)
    capital = set(re.findall(r"\b[B-HJ-Z]\b", str(meaning)))
    words = str(column).split("_")
    if capital & {w.upper() for w in words}:
        column = " ".join(w.upper() if w.upper() in capital else w for w in words)
    return f"The outcome was {column}, which the data dictionary defines as “{meaning}”" + (
        f", with {positive} counted as the positive class" if positive else ""
    )


#: The facts of a data source the outcome's own sentence gives.
POSITIVE = ("positive_rows", "positive_rate")


def data_section(evidence: Evidence, sources: list[Source]) -> list[DraftParagraph]:
    if several(evidence.pkg):
        from logos_writing import verbalize_studies

        return verbalize_studies.data_section(evidence, sources)
    pkg = evidence.pkg
    spec = pkg.protocol.specification
    ledger = evidence.ledger
    out: list[DraftParagraph] = []
    for n, d in enumerate(pkg.provenance.data, start=1):
        key = d.data_id
        # A field the record says has no value is not printed as one: what the source lacks is
        # said once, with the record's reason.
        states = d.states or {}
        lacks: dict[str, list[str]] = {}
        held: dict[str, str] = {}
        for name in ("version", "license", "citation"):
            value = getattr(d, name)
            why = _absent(value)
            if why is not None or states.get(name) == "none_by_nature":
                lacks.setdefault(why or "it has none by its nature", []).append(name)
            elif value:
                held[name] = value
        used = f"We used *{d.name}*"
        if "version" in held:
            used += f" ({held['version']})"
        if "license" in held:
            used += f", released under {held['license']}"
        if "citation" in held:
            used += _cite(held["citation"], sources)
        if said := (d.model_extra or {}).get("described_as"):
            used += f": {_lower(_end(said))}"
        source = [used]
        source += [
            f"The record gives no {_join(names, 'or')} for it: {_lower(why)}"
            for why, names in lacks.items()
        ]
        source.append(f"The study population was {_lower(spec.population)}")
        units = [u for u in spec.units if u.nested_in]
        source += [
            f"The unit of analysis was the {u.name.lower()}, {_lower(u.definition)}; "
            f"{u.name.lower()}s are nested in {_unit_name(spec, u.nested_in)}s"
            for u in units
        ]
        source.append(outcome_sentence(spec) if n == 1 else "")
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
            f"Of these rows, {{{{{key}.positive_rate|pct}}}} are in the positive class "
            f"({{{{{key}.positive_rows}}}})"
            if all(f"{key}.{k}" in ledger for k in POSITIVE)
            else "",
            _end((d.model_extra or {}).get("prepared")),
            _end(spec.exclusion_rule),
        ]
        facts = {
            k: v
            for k, v in d.facts.items()
            if k not in ("analysed", *POSITIVE)
            and isinstance(v, int)
            and v not in d.classes.values()  # already said as a class count
            and f"{key}.{k}" in ledger
        }

        # What the data hold, apart from what a check of them found none of.
        def counted(k: str, key: str = key) -> str:
            """A count with what it counts: the mark prints its noun, and where that noun is
            not the fact's own name ("2,193 records" of the confirmation part), the name is
            said beside it."""
            name = k.replace("_", " ")
            noun = str(getattr(ledger[f"{key}.{k}"], "noun", "") or "").lower()
            stem = name[:-1] if name.endswith("s") else name
            return f"{{{{{key}.{k}}}}}" + ("" if stem in noun else f" ({name})")

        counts = [counted(k) for k, v in facts.items() if v]
        none_of = [counted(k) for k, v in facts.items() if not v]
        shares = [
            f"a {k.replace('_', ' ')} of {{{{{key}.{k}|pct}}}}"
            for k in d.facts
            if k not in POSITIVE and f"{key}.{k}" in ledger and ledger[f"{key}.{k}"].kind == "share"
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
    drew = "The models drew on" if fits_models(spec) else "The comparison held equal"
    inputs = [
        f"{drew} "
        + (
            _join([f"group {g.group_id} ({g.columns} columns: {_lower(g.name)})" for g in used])
            if len(spec.inputs) > 1
            # one group needs no name of its own: its id would be a label the reader never uses
            else _join([f"{g.columns} columns of {_lower(g.name)}" for g in used])
        )
    ]
    # A reader who wants to repeat the study needs the columns of each group: the package names
    # them, in the supplementary table of the inputs (a list of every variable reads as a table,
    # never as a sentence), or the authors give the list.
    if all(g.column_names for g in used):
        inputs.append("Supplementary Table S3 names the columns of each group")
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
    # a comparison of groups that holds no column equal has no inputs to tell of
    if spec.inputs or fits_models(spec):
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


def recorded_use(spec) -> dict[str, str]:
    """What the study's answer is for (``use``) and who uses it (``users``), where the record
    holds them."""
    extra = spec.model_extra or {}
    return {k: str(v) for k in ("use", "users") if (v := extra.get(f"intended_{k}"))}


def what_it_is(treatment, treatments: list) -> str:
    """What a model of the study is, in the record's words. Two that fit one kind of model on the
    same inputs are told apart by their names: COIL's Methods said of the weighted model and of
    the unweighted one that each "is logistic regression"."""
    twin = any(
        t.treatment_id != treatment.treatment_id
        and (t.model, t.inputs) == (treatment.model, treatment.inputs)
        for t in treatments
    )
    return _in_words(_lower(treatment.name) if twin and treatment.name else treatment.model)


def _tuned(treatment, before: list) -> str:
    """How a model was tuned, said once: a grid an earlier model was tuned over is named by that
    model ("tuned over the same grid as GB-C"), not printed again."""
    if not treatment.grid:
        return ""
    same = next((t for t in before if t.grid == treatment.grid), None)
    over = (
        f", tuned over the same grid as {same.treatment_id}"
        if same is not None
        else f", tuned over {_grid(treatment.grid)}"
    )
    return over + _chosen((getattr(treatment, "model_extra", None) or {}).get("chosen") or {})


def _chosen(chosen: dict) -> str:
    """What the search chose, as the record holds it: the setting of the model scored on the
    sealed rows, and how often each setting won over the development folds."""
    parts = []
    sealed = chosen.get("sealed") or {}
    if sealed:
        parts.append(
            "the model scored on the sealed rows used "
            + "; ".join(f"{k.replace('_', ' ')} = {v}" for k, v in sealed.items())
        )
    dev = chosen.get("development") or {}
    if dev.get("counts"):
        parts.append(
            f"over the {dev['fits']} development fits the search chose "
            + "; ".join(
                f"{k.replace('_', ' ')} = "
                + ", ".join(f"{v} ({n})" for v, n in sorted(c.items(), key=lambda x: -x[1]))
                for k, c in dev["counts"].items()
            )
        )
    return f" ({'; '.join(parts)})" if parts else ""


def _grid(grid: dict) -> str:
    return "; ".join(
        f"{k.replace('_', ' ')} ∈ {{{', '.join(str(v) for v in values)}}}"
        for k, values in grid.items()
    )


#: The adjective of a claim kind that does not read as one.
_STUDY_KIND = {"association": "associational"}


def works_of(reference: str) -> list[str]:
    """The works one reference of the record names: a record may give two for one method
    ("Schuirmann (1987) …; Lakens (2017) …"), and each is a source of its own."""
    return [w.strip() for w in reference.split("; ") if w.strip()]


def _cited(named: str, plural: bool, references: list, sources: list[Source], missing: str) -> str:
    """The sentence that cites the works ``named`` is taken from: the verified sources the
    package's references name, else the place the authors fill in. ``references``: one for each
    use, None where the package gives none."""
    wanted = list(dict.fromkeys(w for r in references for w in (works_of(r) if r else [None])))
    keys = [m for r in wanted if r and (m := _cite(r, sources)).startswith(" [@")]
    if wanted and None not in wanted and len(keys) == len(wanted):
        # Works cited together stand in one bracket: two side by side print "(A, 2003) (B, 1961)".
        cited = "; ".join(dict.fromkeys(k.strip()[1:-1] for k in keys))
        return f"{named} {'were' if plural else 'was'} used as published [{cited}]"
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
    plan: what the two share and where they differ, each as the plan records it from the
    source's own sentences, then what that leaves of the comparison. Asked to bound a
    comparison, the writer named four things the source never reported (an operating point,
    overlap handling, exclusions, timing) and called its population different from this study's
    own. What the source's sentences do not state is left unsaid: a study read from its abstract
    that names no split procedure may well report one, so "does not report" would be a claim
    about the study that the reading cannot bear. A data set is said to differ only where code
    found it another, never because the sentences do not name it. None when the plan records
    no difference."""
    from logos_writing.cards import NOT_REPORTED
    from logos_writing.synthesis import THAT_STUDY_REPORTS, THIS_STUDY

    def named(attrs) -> str:
        return _join([ATTRIBUTE_NAMES[a] for a in dict.fromkeys(attrs)])

    one_data = getattr(comparison, "same_data", "") == "same"
    another_data = getattr(comparison, "same_data", "") == "different"
    measures = getattr(comparison, "metric_words", "")
    stated = [a for a in comparison.attributes if a.atom_id != NOT_REPORTED]
    # The data set both analysed is said at the end, with what it means for the comparison.
    shared = [a.attribute for a in stated if a.same and not (one_data and a.attribute == "dataset")]
    apart = [
        a.attribute
        for a in stated
        if not a.same
        and not (a.attribute == "metric" and measures)  # said by the two measures' names
        and not (a.attribute == "dataset" and not another_data)
    ]
    differs = bool(apart or measures)
    if not differs and not one_data:
        return None
    if shared and apart:
        said = f"That study and this one share the {named(shared)} but differ in {named(apart)}"
    elif apart:
        said = f"That study and this one differ in {named(apart)}"
    elif shared:
        said = f"That study and this one share the {named(shared)}"
    else:
        said = ""
    if measures:
        # The two measures open the sentence by their names, so that the bounds of two
        # comparisons do not open alike ("That study and this one …" twice in one paragraph).
        theirs, _, mine = measures.removeprefix(THAT_STUDY_REPORTS).partition(THIS_STUDY)
        if measures.startswith(THAT_STUDY_REPORTS) and mine:
            both = f"{_upper(theirs)} in that study and {mine} in this one are different measures"
            rest = said.replace("That study and this one", "the two studies", 1)
            said = f"{both}, and {rest}" if said else both
        else:
            said = f"{said}; {measures}" if said else _upper(measures)
    if not differs:
        # The same measure and setting on the same data set: compared in size, but not as
        # independent evidence.
        lead = f"{said}; as both" if said else "As both"
        return (
            f"{lead} analyse the same data set, their agreement is not independent evidence "
            f"[@{key}]."
        )
    end = f"{said}, so the two results are compared in direction, not in size"
    if one_data:
        # Two analyses of one data set: their agreement is not independent evidence.
        end += (
            ", and as both analyse the same data set, their agreement is not independent evidence"
        )
    return f"{end} [@{key}]."


def what_made(entry) -> str | None:
    """What a script or an environment of the record made, when the record says it (its note)."""
    note = getattr(entry, "note", None)
    return note.strip().rstrip(".") if isinstance(note, str) and note.strip() else None


def _made(entry, link: str) -> str:
    made = what_made(entry)
    return f"{link}{made}" if made else ""


def robustness_sentences(pkg) -> list[str]:
    """How each robustness check was made: a comparison the record gives as a check of a planned
    analysis is computed by a method of its own, and the Results report its interval, so the
    Methods say that method. Checks made the same way are said together, with whether the plan
    asked for them (``planned``) and, for one made after the runs, when (``made_at``)."""
    by_method: dict[str, list] = {}
    for c in pkg.results.comparisons:
        if c.role == "robustness" and c.method:
            by_method.setdefault(c.method, []).append(c)
    out = []
    # The same analyses rechecked several ways are named once, with each way beside the ending
    # its checks carry (COIL run c8ae194c: five sentences, each naming the same ten ids).
    ways: dict[tuple, list[tuple[str, str]]] = {}
    for method, group in by_method.items():
        endings = {c.comparison_id.removeprefix(f"{c.analysis_id}-") for c in group}
        extra = [c.model_extra or {} for c in group]
        of = tuple(dict.fromkeys(c.analysis_id for c in group))
        if len(endings) == 1 and len(of) == len(group) and not any(x.get("made_at") for x in extra):
            key = (of, all(x.get("planned") for x in extra))
            ways.setdefault(key, []).append((method, endings.pop()))
    for (of, planned), made in ways.items():
        if len(made) < 2 or None in of:
            continue
        for method, _ in made:
            del by_method[method]
        each = f"each of {_join(list(of))}" if len(of) > 1 else of[0]
        opening = (
            "As the locked plan asked, as robustness checks,"
            if planned
            else ("As robustness checks,")
        )
        out.append(
            f"{opening} {each} was repeated in {_count_word(len(made))} ways, each check named by "
            f"its analysis and how it was made ({of[0]}-{made[0][1]}): "
            + "; ".join(f"{_lower(method)} ({ending})" for method, ending in made)
        )
    for method, group in by_method.items():
        ids = [c.comparison_id for c in group]
        of = list(dict.fromkeys(c.analysis_id for c in group if c.analysis_id))
        each = ", respectively," if len(ids) > 1 and len(ids) == len(of) else ""
        extra = [c.model_extra or {} for c in group]
        planned = all(x.get("planned") for x in extra)
        lead = (
            "As the locked plan asked, as robustness checks" if planned else "As robustness checks"
        )
        if len(ids) == 1:
            lead = lead.replace("robustness checks", "a robustness check")
        sentence = f"{lead}, {_join(ids)} repeated {_join(of)}{each} by {_lower(method)}"
        late = [(c, x["made_at"]) for c, x in zip(group, extra, strict=True) if x.get("made_at")]
        if late:
            when = _join(list(dict.fromkeys(_day(_at(at)) for _, at in late)))
            left_out = _join([c.comparison_id for c, _ in late])
            ran = _day(pkg.execution.started_at)
            sentence += (
                f"; the runs of {ran} left out {left_out}, which was made on {when} from the "
                "scores the planned runs stored"
            )
        out.append(sentence)
    return out


def says_again(text: str, before: str) -> bool:
    """Whether a text of the record says over what the text before it said: most of its words of
    content, and all of its figures, stand there."""
    said, new = style.stems(before), style.stems(text)
    figures = set(FIGURE.findall(text)) <= set(FIGURE.findall(before))
    return not new or (figures and len(new & said) >= 0.75 * len(new))


FIGURE = re.compile(r"\d+(?:[.,]\d+)*")


#: A model's id that says what the model is ("LR-CW"); a bare "T1" says nothing.
TELLING_ID = re.compile(r"[A-Za-z]{2}")


def by_id(text: str, treatments: list) -> str:
    """What an analysis estimated, with each model by the id the models' paragraph gave it. An
    estimand holds the full descriptions, and said again in every analysis they run into each
    other (COIL run c8ae194c: "between Logistic regression with balanced class weights,
    probabilities corrected for the training prior and Logistic regression without class weights
    or resampling")."""
    named = [
        (t.name, t.treatment_id)
        for t in treatments
        if len(t.name) > len(t.treatment_id) and TELLING_ID.match(t.treatment_id)
    ]
    # the longest first: one model's description may open another's
    for name, tid in sorted(named, key=lambda x: -len(x[0])):
        text = re.sub(rf"(?<![\w-]){re.escape(name)}(?![\w-])", tid, text, flags=re.I)
    return text


def exploratory_sentences(analyses: list, spec) -> list[str]:
    """What the exploratory analyses of the plan estimated. Those that estimate one quantity for
    several pairs of models say it once, with the pairs after it (COIL run c8ae194c: seven
    estimands in one list, each naming the metric, two models and the rows in a bracket)."""
    names = sorted({t.name for t in spec.treatments if t.name}, key=len, reverse=True)
    model = "|".join(re.escape(n) for n in names)
    pair = re.compile(rf"^(.+?) (between (?:{model}) and (?:{model}))(?= |$)(.*)$", re.I)
    groups: dict[tuple[str, str], list[tuple[str, str]]] = {}
    alone = []
    for a in analyses:
        m = pair.match(a.estimand.strip().rstrip(".")) if names else None
        if m is None:
            alone.append(a)
        else:
            groups.setdefault((_lower(m[1]), m[3]), []).append((a.analysis_id, m[2]))
    out = []
    if alone:
        out.append(
            f"The exploratory analys{'is was' if len(alone) == 1 else 'es were'} "
            + _join([f"{a.analysis_id} ({_lower(a.estimand)})" for a in alone])
        )
    for n, ((quantity, where), pairs) in enumerate(groups.items()):
        ids = [i for i, _ in pairs]
        kind = (
            ""
            if n or alone
            else f", as {'an ' if len(analyses) == 1 else ''}exploratory "
            + ("analysis," if len(analyses) == 1 else "analyses,")
        )
        said = pairs[0][1] if len(pairs) == 1 else _listed([f"{p} ({i})" for i, p in pairs])
        out.append(f"{_join(ids)}{kind} estimated {_the(quantity)}{where} {said}")
    return out


#: A method that opens on where it was applied, then says it after a colon ("On the held-out
#: rows: the share …").
WHERE_FIRST = re.compile(r"^(?:On|In|Over|Within|Among|For)\s[^.:;]{3,80}:\s")


def _listed(items: list[str]) -> str:
    """Items that may hold commas and "and" of their own, as a list a reader can tell apart."""
    return f"{'; '.join(items[:-1])}; and {items[-1]}" if len(items) > 1 else items[0]


#: What a plan says it will do, in its own tense and its researcher's person.
WILL_DO = re.compile(r"\b(I|[Ww]e)( also| then)? (will|plan)\b")
IS_PLANNED = re.compile(r"\b(is|are) planned\b")


def as_planned(text: str) -> str:
    """A sentence of the locked plan as the paper that reports it says it: "We would conclude",
    "a rerun was planned" (COIL run c8ae194c printed "We plan a rerun … as a sensitivity
    analysis" of an analysis it reports, and its plan says "I will conclude")."""

    def done(m: re.Match[str]) -> str:
        opens = not m.string[: m.start()].strip() or m.string[: m.start()].rstrip()[-1] in ".?!"
        who = m[1] if m[1] != "I" else "We" if opens else "we"
        return f"{who}{m[2] or ''} {'would' if m[3] == 'will' else 'planned'}"

    return IS_PLANNED.sub(
        lambda m: f"{'was' if m[1] == 'is' else 'were'} planned", WILL_DO.sub(done, text)
    )


def _at(stamp):
    """A moment of the record, given as text or as a datetime."""
    from datetime import datetime

    return (
        stamp
        if isinstance(stamp, datetime)
        else datetime.fromisoformat(str(stamp).replace("Z", "+00:00"))
    )


#: "once", "twice", then a count in words.
TIMES = ("", "once", "twice")


def relock_sentences(pkg) -> list[str]:
    """Which hypotheses' plans were locked again after the first run, when, and whether the
    sealed rows had been opened by then."""
    out = []
    for x in getattr(pkg.protocol.lock, "relocked", None) or []:
        at = datetime.fromisoformat(str(x["at"]))
        seal = {
            True: ", before the sealed rows were opened",
            False: ", after the sealed rows were opened",
        }
        out.append(
            f"The plan of {x['hypothesis_id']} was locked again after the first run, on "
            f"{_moment(at, pkg.execution.started_at)}" + seal.get(x.get("before_seal"), "")
        )
    return out


def leakage_sentences(pkg) -> list[str]:
    """The checks of the design for leakage that were not met, each with what the check found:
    once for the hypotheses that share it, and without the advice the check gives the
    researcher. An editor's checklist of COIL run c8ae194c asked Methods for the one check that
    failed; only Limitations told its count."""
    failed = dict.fromkeys(
        (
            _lower(c.assumption).rstrip("."),
            "".join(style.split_sentences(c.evidence)[:1]).rstrip("."),
        )
        for c in pkg.results.checks
        if c.status == "violated" and (c.model_extra or {}).get("concerns") == "leakage"
    )
    return [
        f"One check of the design for leakage was not met, that {assumption}"
        + (f": {_lower(found)}" if found else "")
        for assumption, found in failed
    ]


def amendment_sentences(pkg) -> list[str]:
    """What became of the plan after the lock: how often it was amended, when, to which version,
    and whether the outcomes had been seen. The lock names one version and the record's plan
    another; without this a reader cannot tell which plan was fixed before the runs. The digest
    of the plan as it stands is given with the digest of the locked one."""
    amendments = sorted(pkg.protocol.amendments, key=lambda a: a.to_version)
    if not amendments:
        return []
    n = len(amendments)
    times = TIMES[n] if n < len(TIMES) else f"{_count_word(n)} times"
    days = _join(list(dict.fromkeys(_day(a.at) for a in amendments)))
    seen = sum(a.outcome_accessed for a in amendments)
    if seen == n:
        outcomes = (
            ", each time after the outcomes had been seen"
            if n > 1
            else (", after the outcomes had been seen")
        )
    elif seen:
        outcomes = f", {_count_word(seen)} of these after the outcomes had been seen"
    else:
        outcomes = ", before any outcome had been seen"
    out = [
        f"After the lock the protocol was amended {times}, on {days}, to version "
        f"{amendments[-1].to_version}{outcomes}; Supplementary Table S5 gives the reason for "
        "each amendment and what it changed"
    ]
    # What a later amendment took back of an earlier one is said, so a reader of the history
    # need not infer it from two entries that read as contradicting each other.
    for a in amendments:
        for undone in (a.model_extra or {}).get("undoes") or []:
            out.append(
                f"{a.amendment_id} took back {undone['what']} that {undone['amendment_id']} had "
                "made, so the rule in force is that of the locked plan"
            )
    return out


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


def _unit_name(spec, unit_id: str) -> str:
    """A unit the record nests others in, by its name in lower case (its id is the record's key,
    often a column name, never words for a reader)."""
    unit = next((u for u in spec.units if u.unit_id == unit_id), None)
    return unit.name.lower() if unit is not None and unit.name else unit_id


def evaluation_sentences(pkg, who: str = "the study") -> list[str]:
    """The metrics the models are judged by, each defined where it is introduced, and the ceiling
    the data set on one of them."""
    spec = pkg.protocol.specification
    metrics = sorted(spec.metrics, key=lambda m: not m.primary)
    evaluation = [
        f"To {'judge how well each model meets' if fits_models(spec) else 'answer'} "
        f"{'the objective' if fits_models(spec) else 'the question'}, {who} used "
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
        role(m)
        + defined(m)
        + (f"; {m.direction} is better" if fits_models(spec) else "")
        + f", taken as the {_lower(m.aggregation)}"
        for m in metrics
    ]
    # A metric whose best possible value the data hold down: the reader is told why here, before
    # the Results print how near the models came.
    ceiling = ceiling_of_package(pkg)
    if ceiling is not None and ceiling.basis:
        name = next(m.name for m in metrics if m.metric_id == ceiling.metric_id)
        evaluation.append(f"{name} has a ceiling set by the data: {_lower(ceiling.basis)}")
    return evaluation


def withdrawn_too(pkg) -> str:
    """The words that point a reader to the added analyses withdrawn after they ran: the text
    counts the ones it reports, and a count that leaves the others unsaid hides them."""
    held = any(dev.ran == WITHDRAWN for dev in pkg.protocol.deviations)
    return ", and lists those withdrawn after they ran" if held else ""


def deviation_sentences(pkg, at_step: list = ()) -> list[str]:
    """Each deviation from the plan, once; ``at_step``: those the paragraph of the models told at
    the step they changed."""
    history: list[str] = []
    told = [dev for dev in pkg.protocol.deviations if dev.ran != WITHDRAWN]
    for dev in told:
        # A deviation is said once, in one sentence: one the models' paragraph described at its
        # step is only named here, with when it was found. Why it arose and what was done are
        # the supplement's (an outside review of I16: Methods printed a NameError and the
        # harness from the deviations' why).
        said = _lower(dev.description)
        if (dev.planned, dev.ran) != (AS_LOCKED, AS_DESCRIBED):
            # the brackets are part of the sentence: its stop comes after them
            said = f"{said.rstrip().rstrip('.')} (planned: {dev.planned}; ran: {dev.ran})"
        found = f"{dev.found}, we found deviation {dev.deviation_id}"
        found += "" if dev in at_step else f": {said}"
        history.append(found)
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
    if any(dev.remediation for dev in told):
        history.append(
            "Supplementary Table S5 gives why each deviation arose and what was done about it"
        )
    return history


def reproduce_sentences(evidence: Evidence) -> list[str]:
    """What the record fixes so that others repeat the analysis, and the supplementary tables."""
    pkg, ledger = evidence.pkg, evidence.ledger
    # How to repeat the analysis, said in summary: the checksums and the environment in full are
    # the supplement's (Supplementary Table S6), the commands the Code availability statement's.
    reproduce = [
        "To let others repeat the analysis, the record fixes its code, "
        + ("environment, " if pkg.provenance.environments else "")
        + "data and plan by their SHA-256 checksums; Supplementary Table S6 lists each"
        + (
            ", with the record's conventions of counting and rounding"
            if pkg.conventions.notes
            else ""
        )
        + ", and the Code availability statement gives the commands that repeat the runs"
    ]
    envs = pkg.provenance.environments
    if envs and len({(e.lockfile, e.packages) for e in envs}) == 1:
        e = envs[0]
        reproduce.append(
            f"Every run used the {e.packages} packages pinned by `{e.lockfile}`, under "
            + _join(list(dict.fromkeys(x.runtime for x in envs)))
        )
    reproduce += [
        f"The record gives no command for {c.code_id}: {_lower(why)}"
        for c in pkg.provenance.code
        if (why := _absent(c.command)) is not None
    ]
    # a record that keeps no attempts knows of no failed one: it says only what completed
    counted = ", with {{runs.failed}} and {{runs.retries}}" if pkg.execution.attempts else ""
    reproduce.append(
        "All planned runs completed ({{runs.completed}})" + counted
        if ledger["runs.completed"].value == ledger["runs.planned"].value
        else "{{runs.completed}} of {{runs.planned}} completed, with {{runs.failed}}"
    )
    # The supplementary material is named where the record it holds is described, three tables
    # to a sentence so no sentence runs past what a reader holds at once.
    tables = list(supplementary_of(pkg).items())
    reproduce += [
        "The supplementary material gives "
        + _join([f"{what} (Supplementary Table {k})" for k, what in tables[:3]]),
        "It also gives " + _join([f"{what} (Supplementary Table {k})" for k, what in tables[3:]]),
    ]
    return reproduce


#: A method that is the study's own, or the absence of an interval.
OWN_METHOD = re.compile(r"\s*(?:the estimator written|no interval)\b", re.I)


def _with_article(words: str) -> str:
    """A method as it stands after "using": with "a" or "an" unless it opens with its own word."""
    if re.match(r"(?:an?|the|no)\b", words, re.I):
        return words
    return f"{'an' if words[:1].lower() in 'aeio' else 'a'} {words}"


def methods_section(evidence: Evidence, sources: list[Source] = ()) -> list[DraftParagraph]:
    if several(evidence.pkg):
        from logos_writing import verbalize_studies

        return verbalize_studies.methods_section(evidence, sources)
    pkg = evidence.pkg
    spec = pkg.protocol.specification
    ledger = evidence.ledger
    random = pkg.design.randomization
    splits = random.splits
    same = len({(s.n_train, s.n_test, s.method) for s in splits}) == 1
    kind = _STUDY_KIND.get(spec.claim_kind, spec.claim_kind)
    # An objective the record gives as a statement of why the answer matters ("Analysts need
    # …") is given as recorded; one given as an aim ("support a choice …") follows "To".
    as_recorded = bool((spec.model_extra or {}).get("objective_as_recorded"))
    # How the rows were split, unless the rule quoted just before it says it already.
    how_split = _lower(_in_words(splits[0].method)) if splits else ""
    how_split = "" if says_again(how_split, _in_words(random.method)) else f" ({how_split})"
    design = [
        *(
            [
                f"The study asked a {kind} question: {spec.question}",
                f"Why the answer matters, as recorded with the question: {_end(spec.objective)}",
            ]
            if as_recorded
            # a record with no aim of its own repeats the question there
            else [f"The study asked a {kind} question: {spec.question}"]
            if spec.objective == spec.question
            else [
                f"To {_lower(spec.objective).rstrip('.')}, the study asked a "
                f"{kind} question: {spec.question}"
            ]
        ),
        # TRIPOD+AI asks a report for both
        *(
            f"Its intended {k}, as recorded with the question: {_end(_lower(v))}"
            for k, v in recorded_use(spec).items()
        ),
        _end((spec.model_extra or {}).get("literature_search")),
        # how the units came into the groups, where groups are compared: never the split below
        *(
            [f"How the groups compared were formed, as the plan records it: {_end(said)}"]
            if (said := (random.model_extra or {}).get("assignment"))
            else []
        ),
        "The data were split by the rule the study protocol states: "
        + _quoted(_in_words(random.method))
        + (
            (
                f" Each of the {len(splits)} splits{how_split} holds "
                if len(splits) > 1
                # one split is "the split", never "each of the 1 splits"
                else f" The split{how_split} holds "
            )
            + (
                f"{{{{{splits[0].split_id}.n_train}}}} in its exploration part, searched before "
                f"the plan was locked, and {{{{{splits[0].split_id}.n_test}}}} in its "
                "confirmation part, held sealed until a valid unseal"
                if part_words(splits[0])[0] == "exploration"
                else f"{{{{{splits[0].split_id}.n_train}}}} in its {part_words(splits[0])[0]} part "
                f"and {{{{{splits[0].split_id}.n_test}}}} in its {part_words(splits[0])[1]} part"
                if part_words(splits[0])[0] != "training"
                else f"{{{{{splits[0].split_id}.n_train}}}} for training and "
                f"{{{{{splits[0].split_id}.n_test}}}} for testing"
            )
            if splits and same and splits[0].n_train
            else ""
        ),
    ]
    # A part of the rows with none to train on is no training split: it is named as the record
    # names it, with the rows it holds.
    design += [
        f"The {_in_words(x.split_id)} part ({_lower(_in_words(x.method))}) holds "
        f"{{{{{x.split_id}.n_test}}}}"
        for x in splits
        if not x.n_train
    ]
    # Each paragraph opens on what its procedure was for, then gives the procedure (Schimel,
    # Writing Science, 8.1: "To characterize …, … was incubated").
    tested = [h for h in spec.hypotheses if h.status == "planned"]
    models = (
        [
            f"To test its {_count_word(len(tested))} planned "
            f"hypothes{'es' if len(tested) > 1 else 'is'}, the study compared "
            f"{_count_word(len(spec.treatments))} "
            + ("models" if fits_models(spec) else "groups of rows")
        ]
        if tested
        else []
    )
    models += [
        f"{t.treatment_id} ({role_said(t)}) is {what_it_is(t, spec.treatments)}"
        + (
            f" on group{'s' if len(t.inputs) > 1 else ''} " + _join(list(t.inputs))
            # with one group of inputs every model reads it: its id names nothing to tell apart
            if len(spec.inputs) > 1
            else ""
        )
        + _tuned(t, spec.treatments[:i])
        for i, t in enumerate(spec.treatments)
    ]
    # Each hypothesis id is tied to what it says where the paper first names it: every
    # hypothesis of the protocol, by the id the record gives it, so any section may call it by
    # its label. One the protocol put off says so, with why.
    stated = [f"{h.hypothesis_id} states that {_lower(h.statement)}" for h in tested]
    stated += [deferred_sentence(h) for h in spec.hypotheses if h.status != "planned"]
    # a comparison of groups of rows has no model to tune and no input to prepare
    groups = bool(spec.treatments) and not fits_models(spec)
    fitted = [] if groups else tuning_sentences(spec)
    preprocessing = (
        [] if groups and not getattr(spec, "preprocessing", None) else preprocessing_sentences(spec)
    )
    fitted += preprocessing
    fitted += leakage_sentences(pkg)
    # A step the plan named but some runs did not follow is said where the step is, so the two
    # paragraphs never read as two accounts of one procedure.
    at_step = [
        dev
        for dev in pkg.protocol.deviations
        if (step := _step_word(dev.planned))
        and any(re.search(rf"\b{re.escape(step)}\b", t, re.I) for t in preprocessing)
    ]
    fitted += [
        f"In the runs as first made, {_lower(dev.description.rstrip('.'))} "
        f"(deviation {dev.deviation_id})"
        for dev in at_step
    ]
    # Secondary data fix their own sample: the size is what the data hold, not a power
    # calculation's.
    if not getattr(pkg.design, "power", None) and not getattr(spec, "power", None):
        fitted.append("The sample size was fixed by the data available; no power analysis set it")
    # Methods and software taken from others are cited where they are used: the package names
    # them but holds no reference, so the authors add one.
    # A treatment that reads no input (a constant prediction) is no method taken from others.
    fitted_models = [t for t in spec.treatments if t.model and t.inputs]
    software = list(dict.fromkeys(_method_name(_in_words(t.model)) for t in fitted_models))
    if software:
        models.append(
            _cited(
                _upper(_join(software)),
                len(software) > 1,
                [t.reference for t in fitted_models],
                list(sources),
                f"the publication or software reference of {_join(software)}",
            )
        )
    evaluation = evaluation_sentences(pkg)
    analysis: list[str] = []
    # Analyses that share a method and an interval say them once, after what each estimated.
    shared: dict[tuple[str, str | None], list] = {}
    for a in pkg.analyses():
        if a.analysis_class == "confirmatory":
            shared.setdefault((a.method, a.interval), []).append(a)
    for (method, interval), group in shared.items():
        how = _with_article(_lower(method))
        how += f", with {_with_article(_lower(interval))}" if interval else ""
        estimated = [
            f"To test {_join(a.hypothesis_ids)}, {a.analysis_id} estimated "
            f"{by_id(_the(_lower(a.estimand)), spec.treatments)}"
            for a in group
        ]
        if len(group) == 1:
            analysis.append(f"{estimated[0]}, using {how}")
        else:
            analysis += estimated
            analysis.append(f"{_join([a.analysis_id for a in group])} each used {how}")
    named = [
        _lower(_in_words(_method_name(x)))
        for a in pkg.analyses()
        if a.analysis_class == "confirmatory"
        for x in (a.method, a.interval or "")
        # what the study wrote itself, and an interval that was not taken, have no publication
        if x and not OWN_METHOD.match(x)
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
    analysis += margin_sentences(pkg, list(sources))
    multiplicity = dict.fromkeys(a.multiplicity for a in pkg.analyses() if a.multiplicity)
    analysis += [f"On multiplicity: {_end(_lower(m))}" for m in multiplicity]
    analysis += robustness_sentences(pkg)
    searched: list[str] = []
    if "tree.tried" in ledger and "tree.tests" in ledger:
        # the search that came before the confirmation is disclosed with its counts
        method = (pkg.model_extra.get("research_tree") or {}).get("multiplicity") or {}
        searched.append(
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
            searched.append(
                f"Of these, the researcher chose {{{{tree.chosen}}}} to confirm; their estimates"
                f"{where} were exploratory, computed on the rows the search used: {picks}"
            )
            # the method that ran for each chosen direction, as the package's analyses name it
            ran = [
                f"{node} by {_lower(a.method)}"
                for a in pkg.analyses()
                for node in (a.model_extra or {}).get("node_ids") or []
            ]
            searched.append(
                "The tested method was chosen out of these tries, so those estimates are not "
                "evidence for the claim; the confirmation"
                + (" in round {{tree.confirm_round}}" if "tree.confirm_round" in ledger else "")
                + " tests the chosen direction on rows no try touched"
                + (f": {_join(ran)}" if ran else "")
            )
    explored: list[str] = []
    # a secondary analysis locked with the plan is planned: said as one, with how it was made
    locked = [a for a in spec.analyses if a.secondary]
    if locked:
        n = len(locked)
        explored.append(
            f"The plan also locked {_count_word(n)} secondary analys{'is' if n == 1 else 'es'}: "
            + _join([f"{a.analysis_id} ({_lower(a.estimand)})" for a in locked])
        )
        explored += [
            f"{a.analysis_id} was made as planned"
            + (", " if WHERE_FIRST.match(a.method) else ": ")
            + _lower(a.method)
            for a in locked
        ]
    exploratory = [
        a for a in spec.analyses if a.analysis_class == "exploratory" and not a.secondary
    ]
    explored += [by_id(t, spec.treatments) for t in exploratory_sentences(exploratory, spec)]
    # Why each procedural choice was made, and by whom, as the record of the decisions says it
    # (the step that justifies procedural decisions): a choice with no reason on record is said
    # to be the default, never given a reason the record does not hold.
    explored += decision_sentences(pkg)
    # The analyses added after the lock, each named with what it estimates; when and why each
    # was added is the supplement's (Supplementary Table S5), as the paper's allocation of the
    # record between the text and the supplement holds: the text gives what a reader needs to
    # judge the results, the supplement how the record came to be (an outside review of v142:
    # the Methods read as an audit log).
    added = [f"{a.analysis_id} ({_lower(a.estimand)})" for a in pkg.results.added_analyses]
    if added:
        n = len(added)
        explored.append(
            f"After the lock, the study added {_count_word(n)} exploratory "
            f"analys{'is' if n == 1 else 'es'}; Supplementary Table S5 gives when and why each "
            "was added" + withdrawn_too(pkg)
        )
    # How each added analysis was made: the method of a planned analysis by that analysis's
    # name, any other method in the record's words, each said once for the analyses that share it.
    made_by: list[str] = []
    made: dict[tuple[str, str | None, str], list[str]] = {}
    for a in pkg.results.added_analyses:
        made.setdefault((a.method, a.interval, _planned_like(a, shared)), []).append(a.analysis_id)
    # Each added analysis is said once, with what it estimates, where its method is (an outside
    # review of v143: a list of them, "They were …; They also were …", read as data, not prose).
    estimand = {a.analysis_id: _lower(a.estimand) for a in pkg.results.added_analyses}
    for (method, interval, like), ids in made.items():
        named = [f"{i} ({estimand[i]})" if estimand.get(i) else i for i in ids]
        used = f"{_join(named)} {'used' if len(ids) == 1 else 'each used'}"
        if like:
            made_by.append(f"{used} the method of {like}")
        else:
            made_by.append(
                f"{used} a {_lower(method)}" + (f", with a {_lower(interval)}" if interval else "")
            )
    # A method of an added analysis that the planned analyses do not use is cited where the
    # record names the work it is taken from.
    planned_works = {a.reference for group in shared.values() for a in group}
    taken = [
        a for a in pkg.results.added_analyses if a.reference and a.reference not in planned_works
    ]
    if taken:
        ids = _join([a.analysis_id for a in taken])
        made_by.append(
            _cited(
                f"The method{'s' if len(taken) > 1 else ''} of {ids}",
                len(taken) > 1,
                [a.reference for a in taken],
                list(sources),
                f"the publication of the method{'s' if len(taken) > 1 else ''} of {ids}",
            )
        )
    lock = pkg.protocol.lock
    history: list[str] = []
    if lock is not None and not lock.dated:
        history.append(
            "The runs followed a locked analysis plan; the record of the study holds no date of "
            f"its lock, and the first run was on {_day(pkg.execution.started_at)}"
        )
    elif lock is not None:
        history.append(
            "To keep the planned analyses apart from what the runs showed, the analysis plan was "
            f"locked on {_moment(lock.frozen_at, pkg.execution.started_at)}, "
            + ("before" if lock.frozen_at <= pkg.execution.started_at else "after")
            + f" the first run on {_moment(pkg.execution.started_at, lock.frozen_at)}"
        )
    else:
        history.append(
            "To keep the planned analyses apart from what the runs showed, a plan has to be "
            "locked before them; none was, so every analysis is exploratory"
        )
    if spec.prior_knowledge:
        history.append(
            "The plan recorded what was known when it was locked: "
            + "; ".join(_lower(p).rstrip(".") for p in spec.prior_knowledge)
        )
    # A second lock is said with the deviation that tells what it changed, not before what
    # the team knew at the first (COIL run c8ae194c: ten lines of prior knowledge stood
    # between the two, and the editor read a plan revised with no account of it).
    history += relock_sentences(pkg)
    history += deviation_sentences(pkg, at_step)
    # What became of the plan after the lock closes the paragraph of the lock.
    if lock is not None:
        history += amendment_sentences(pkg)
    reproduce = reproduce_sentences(evidence)
    # A move the record gives more than a paragraph holds is written as several, each on one of
    # its topics: the models, the hypotheses they test and how they were fitted; the planned
    # analyses, the search before them, the analyses explored and added, and how those were made.
    # A topic that starts a paragraph opens on what it was for, as every Methods paragraph does.
    held = len(spec.hypotheses)
    moves: list[tuple[str, list[tuple[str, list[str]]]]] = [
        ("design", [("", design)]),
        (
            "models",
            [
                ("", models),
                (
                    f"To fix what each test was to show, the protocol stated "
                    f"{_count_word(held)} hypothes{'es' if held > 1 else 'is'} by label",
                    stated,
                ),
                (
                    "To fit the models, the study chose their settings and prepared their "
                    "inputs as follows",
                    fitted,
                ),
            ],
        ),
        ("evaluation", [("", evaluation)]),
        (
            "analysis",
            [
                ("", analysis),
                ("To choose what to confirm, the study searched before it tested", searched),
                (
                    "To look beyond the planned tests, the study also ran analyses that decide "
                    "no hypothesis",
                    explored,
                ),
                (
                    "To compute the analyses added after the lock, the study used the methods "
                    "that follow",
                    made_by,
                ),
            ],
        ),
        ("lock_and_deviations", [("", history)]),
        ("reproducibility", [("", reproduce)]),
    ]
    return methods_paragraphs(moves)


def methods_paragraphs(
    moves: list[tuple[str, list[tuple[str, list[str]]]]],
) -> list[DraftParagraph]:
    """The paragraphs of Methods, move by move, each move's topics as ``_paragraphs_of`` lays
    them out."""
    out: list[DraftParagraph] = []
    for move, topics in moves:
        for sentences in _paragraphs_of(topics):
            planned = [as_planned(t) for t in sentences]
            out.append(_para(f"methods-{len(out) + 1}", planned, move))
    return out


def _paragraphs_of(topics: list[tuple[str, list[str]]]) -> list[list[str]]:
    """The topics of one move as paragraphs, in order. A topic joins the paragraph before it
    while the two hold no more sentences than a paragraph is planned with, or when either is too
    short to stand alone; a topic is never cut. ``topics``: each topic's sentences, with the
    sentence that says what it was for, written only when the topic starts a paragraph that is
    not the move's first."""
    low, high = patterns.SENTENCES
    out: list[list[str]] = []
    for n, (opening, topic) in enumerate(topics):
        if not topic:
            continue
        rest = sum(len(t) for _, t in topics[n + 1 :])
        short = len(topic) < low and not rest
        if out and (len(out[-1]) + len(topic) <= high or len(out[-1]) < low or short):
            out[-1] = [*out[-1], *topic]
        else:
            out.append([*([opening] if opening and out else []), *topic])
    return out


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
            f"{_upper(_the(_lower(without_ids(comparison.label, pkg))))} was {{{{{cid}}}}}{unit} "
            f"({label} {{{{{cid}.ci}}}})"
        )
    if role == "robustness":
        # The planned estimate again under another method: what it checks, never a second
        # verdict, which the planned comparison alone decides. The estimate is named by the
        # planned comparison's label, which the sentence before it defined: its whole estimand
        # again made C01's Results read "(…), the difference … (No-skill … scored 0.5 …) was".
        how = f" ({_lower(comparison.method)})" if comparison.method else ""
        main = next(
            (
                c
                for c in pkg.results.comparisons
                if c.comparison_id == comparison.analysis_id and c.label
            ),
            None,
        )
        named = (
            f"the {without_ids(main.label, pkg)} difference"
            if main is not None
            else _the(_lower(without_ids(analysis.estimand, pkg)))
        )
        return _end(
            f"Under the robustness check{how}, {named} was "
            f"{{{{{cid}}}}}{unit} ({label} {{{{{cid}.ci}}}})"
        )
    estimand = _lower(without_ids(analysis.estimand, pkg))
    text = f"{_upper(_the(estimand))} was {{{{{cid}}}}}{unit} ({label} {{{{{cid}.ci}}}})"
    if scale and f"{cid}.cases.lo" in ledger:
        text += (
            f", that is, {{{{{cid}.cases}}}} per test set (from {{{{{cid}.cases.lo}}}} to "
            f"{{{{{cid}.cases.hi}}}} at the ends of the interval)"
        )
    verdicts = [h for h in analysis.hypothesis_ids if f"{h}.verdict" in ledger]
    if verdicts:
        text += "; " + _join([f"{h} was {{{{{h}.verdict}}}}" for h in verdicts])
    return _end(text + minimum_clause(analysis, comparison))


def minimum_clause(analysis, comparison) -> str:
    """Where the analysis's rule asks the estimate to reach a smallest effect of interest, what
    its interval says of that effect: a rule met by the estimate alone does not show the effect
    is at least that large (a reviewer of v142: "0.060 [0.010, 0.110]" would pass it). The near
    end of the interval says it, from the rule and the interval, both the record's."""
    rule = analysis.decision
    lo, hi, est = comparison.ci_low, comparison.ci_high, comparison.estimate
    if rule is None or not rule.min_effect or lo is None or hi is None or est is None:
        return ""
    if (rule.model_extra or {}).get("claim") == "below":
        return ""  # it asks the effect to fall short of that size: the verdict says it
    up = rule.direction != "less"
    edge = rule.null_value + rule.min_effect if up else rule.null_value - rule.min_effect
    if (est < edge) if up else (est > edge):
        return ""  # the estimate itself falls short: the verdict says it
    if (lo > edge) if up else (hi < edge):
        return (
            f"; the whole interval lies beyond the smallest effect of interest, {rule.min_effect}"
        )
    return (
        "; the interval does not exclude an effect smaller than the smallest effect of interest, "
        f"{rule.min_effect}"
    )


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


def identifiers_of(pkg) -> set[str]:
    """The identifiers the record uses as values of its own (a model family, a way of
    splitting, a kind of metric: "logistic_regression"), apart from the names of its columns:
    every field of the record that holds one identifier and nothing else."""
    found: set[str] = set()

    def walk(node) -> None:
        if isinstance(node, str):
            if IDENTIFIER.fullmatch(node):
                found.add(node)
        elif isinstance(node, dict):
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    walk(pkg.model_dump(mode="json"))
    columns = {c for g in pkg.protocol.specification.inputs for c in g.column_names or []}
    return found - columns


def in_words(paragraphs: list[DraftParagraph], identifiers: set[str]) -> list[DraftParagraph]:
    """The paragraphs with each identifier of the record said in words wherever it stands in
    prose ("the one logistic regression estimate"); marks, citations and code keep theirs."""
    if not identifiers:
        return paragraphs
    known = "|".join(sorted(map(re.escape, identifiers), key=len, reverse=True))
    word = re.compile(rf"(?<![\w.-])(?:{known})(?![\w.-])")

    def said(text: str) -> str:
        parts = re.split(f"({HELD.pattern})", text)
        for j in range(0, len(parts), 2):  # the even parts are prose
            parts[j] = word.sub(lambda m: m[0].replace("_", " "), parts[j])
        return "".join(parts)

    return [
        p.model_copy(
            update={"sentences": [x.model_copy(update={"text": said(x.text)}) for x in p.sentences]}
        )
        for p in paragraphs
    ]


def code_sections(evidence: Evidence, sources: list[Source], headings: dict[str, str]):
    """The sections code writes, by section id."""
    data, methods = data_section(evidence, sources), methods_section(evidence, sources)
    spelled = in_words(spell_out(data + methods), identifiers_of(evidence.pkg))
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

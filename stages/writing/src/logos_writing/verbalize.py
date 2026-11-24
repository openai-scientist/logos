"""The sentences code writes: Data and Methods, from the experiment result package alone.

What the package states is said in fixed sentences, so a model can neither drop it nor bend it:
every value prints from a ledger mark, and every name, date, rule and method is the package's own
text. What the package does not hold becomes a placeholder the authors fill, never a sentence
saying it is missing. These sentences are ``origin="code"``: no later step may change them, and
the shared gates check that they are still exactly what this module writes.
"""

from __future__ import annotations

import re

from logos_writing.evidence import Evidence, chosen_directions, part_words
from logos_writing.paper import TO_COMPLETE, DraftParagraph, Sentence, WrittenSection
from logos_writing.sources import Source, names_source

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


def _para(pid: str, texts: list[str]) -> DraftParagraph:
    return DraftParagraph(
        paragraph_id=pid,
        sentences=[Sentence(text=_end(t), role="method", origin="code") for t in texts if t],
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
        out.append(_para(f"data-{2 * n - 1}", source))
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
        out.append(_para(f"data-{2 * n}", file))
    used = [g for g in spec.inputs if g.used]
    unused = [g for g in spec.inputs if not g.used]
    inputs = [
        "The models drew on "
        + _join([f"group {g.group_id} ({g.columns} columns: {_lower(g.name)})" for g in used])
    ]
    # The package counts the columns of each group but does not name them: a reader who wants to
    # repeat the study needs the list, so the authors give it.
    inputs.append(
        "The columns of each group are listed in [[To be completed by the authors: the names of "
        "the columns of each input group]]"
    )
    inputs += [
        f"Group {g.group_id} ({g.columns} columns: {_lower(g.name)}) was left out of the primary "
        "models" + _noted(g.note)
        for g in unused
    ]
    out.append(_para(f"data-{len(out) + 1}", inputs))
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


def _grid(grid: dict) -> str:
    return "; ".join(
        f"{k.replace('_', ' ')} ∈ {{{', '.join(str(v) for v in values)}}}"
        for k, values in grid.items()
    )


#: The adjective of a claim kind that does not read as one.
_STUDY_KIND = {"association": "associational"}


def methods_section(evidence: Evidence) -> list[DraftParagraph]:
    pkg = evidence.pkg
    spec = pkg.protocol.specification
    ledger = evidence.ledger
    random = pkg.design.randomization
    splits = random.splits
    same = len({(s.n_train, s.n_test, s.method) for s in splits}) == 1
    design = [
        f"The study is {_STUDY_KIND.get(spec.claim_kind, spec.claim_kind)}. "
        f"It asks: {spec.question}",
        f"Its objective was to {_lower(spec.objective)}",
        "The data were split by the rule the study protocol states: "
        + _quoted(random.method)
        + (
            f" Each of the {len(splits)} splits ({_lower(splits[0].method)}) holds "
            + (
                f"{{{{{splits[0].split_id}.n_train}}}} in its exploration part, searched before "
                f"the plan was locked, and {{{{{splits[0].split_id}.n_test}}}} in its "
                "confirmation part, held sealed until the plan was locked"
                if part_words(splits[0])[0] == "exploration"
                else f"{{{{{splits[0].split_id}.n_train}}}} for training and "
                f"{{{{{splits[0].split_id}.n_test}}}} for testing"
            )
            if splits and same
            else ""
        ),
    ]
    # Each paragraph opens on what its procedure was for, then gives the procedure (Schimel,
    # Writing Science, 8.1: "To characterize …, … was incubated").
    tested = [h.hypothesis_id for h in spec.hypotheses if h.status == "planned"]
    models = (
        [f"To test {_join(tested)}, the study compared {_count_word(len(spec.treatments))} models"]
        if tested
        else []
    )
    models += [
        f"{t.treatment_id} ({t.role}) is {t.model} on group{'s' if len(t.inputs) > 1 else ''} "
        + _join(list(t.inputs))
        + (f", tuned over {_grid(t.grid)}" if t.grid else "")
        for t in spec.treatments
    ]
    models += tuning_sentences(spec)
    models += preprocessing_sentences(spec)
    # Secondary data fix their own sample: the size is what the data hold, not a power
    # calculation's.
    if not getattr(pkg.design, "power", None) and not getattr(spec, "power", None):
        models.append("The sample size was fixed by the data available; no power analysis set it")
    # Methods and software taken from others are cited where they are used: the package names
    # them but holds no reference, so the authors add one.
    software = list(dict.fromkeys(_method_name(t.model) for t in spec.treatments if t.model))
    if software:
        models.append(
            f"{_join(software)} {'is' if len(software) == 1 else 'are'} cited as "
            + TO_COMPLETE.format(f"the publication or software reference of {_join(software)}")
        )
    metrics = sorted(spec.metrics, key=lambda m: not m.primary)
    evaluation = [
        f"To judge how well each model meets the objective, the study used "
        f"{_count_word(len(metrics))} metric{'s' if len(metrics) > 1 else ''}"
    ]
    evaluation += [
        f"The {'primary' if m.primary else 'supporting'} metric is {m.name}: "
        f"{_lower(m.definition)}; {m.direction} is better, taken as the {_lower(m.aggregation)}"
        for m in metrics
    ]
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
            f"{methods[:1].upper()}{methods[1:]} {'is' if len(named) == 1 else 'are'} cited as "
            + TO_COMPLETE.format(f"the publication of {methods}")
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
            f"The analysis plan was locked on {_moment(lock.frozen_at, pkg.execution.started_at)}, "
            f"before the first run on {_moment(pkg.execution.started_at, lock.frozen_at)}"
        )
    else:
        history.append(
            "No analysis plan was locked before the runs, so every analysis is exploratory"
        )
    if spec.prior_knowledge:
        history.append(
            "Before the lock the team had done the following: "
            + "; ".join(_lower(p).rstrip(".") for p in spec.prior_knowledge)
        )
    for dev in pkg.protocol.deviations:
        text = (
            f"{dev.found}, we found deviation {dev.deviation_id}: {_lower(dev.description)} "
            f"(planned: {dev.planned}; ran: {dev.ran}). {_end(dev.remediation)}"
        )
        reran = dev.check.results if dev.check else []
        if reran:
            text += (
                " The rerun as planned gave "
                + _join(
                    [
                        f"{{{{{dev.deviation_id}.{r.analysis_id}}}}} "
                        f"{{{{{dev.deviation_id}.{r.analysis_id}.ci}}}} for {r.analysis_id}"
                        for r in reran
                        if f"{dev.deviation_id}.{r.analysis_id}.ci" in ledger
                    ]
                )
                + (
                    ", and the verdicts did not change; the verdicts are decided from the runs "
                    "as first made"
                    if dev.check and dev.check.verdicts_unchanged
                    else ""
                )
            )
        history.append(text)
    runs = [
        "All planned runs completed ({{runs.completed}}), with {{runs.failed}} and {{runs.retries}}"
        if ledger["runs.completed"].value == ledger["runs.planned"].value
        else "{{runs.completed}} of {{runs.planned}} completed, with {{runs.failed}}"
    ]
    reproduce = []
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
    # The supplementary material is named where the record it holds is described.
    reproduce.append(
        "The supplementary material gives "
        + _join([f"{what} (Supplementary Table {k})" for k, what in SUPPLEMENTARY.items()])
    )
    return [
        _para("methods-1", design),
        _para("methods-2", models),
        _para("methods-3", evaluation),
        _para("methods-4", analysis),
        _para("methods-5", history),
        _para("methods-6", runs + reproduce),
    ]


def code_sections(evidence: Evidence, sources: list[Source], headings: dict[str, str]):
    """The sections code writes, by section id."""
    return {
        "data": WrittenSection(
            section_id="data",
            heading=headings.get("data", "Data"),
            paragraphs=data_section(evidence, sources),
        ),
        "methods": WrittenSection(
            section_id="methods",
            heading=headings.get("methods", "Methods"),
            paragraphs=methods_section(evidence),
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

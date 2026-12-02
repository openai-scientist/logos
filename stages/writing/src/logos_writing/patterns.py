"""The paragraph patterns of an experimental article: the slots of each, in order, as sentence
roles, the required ones marked.

A paragraph plan follows its pattern: its required slots stand in it in their order, and the
others come when the paragraph has what they need. A paragraph has two sentences at least, unless
it declares one of three single-sentence exceptions code can check: a transition between two
parts, a declaration, or one method sentence that enumerates (a grid of settings). A body
paragraph is planned with three sentences at least, so that it develops its point (The Craft of
Research, 13.5: long enough to develop the point; a string of choppy paragraphs means the points
are not developed); one the record gives too little for is joined with the paragraph next to it
where the skeleton lets the two share one. Seven at most is a target the plan is scored on, not
a rule a paragraph breaks alone (not so long that readers lose focus). The patterns come from the
paragraph-patterns reference of the lab's writing
skills; warrant-first and acknowledge-respond paragraphs follow The Craft of Research (10.4,
12.1.4).
"""

from __future__ import annotations

from collections import Counter
from typing import Literal

#: Each pattern's slots in order: (role, required).
SLOTS: dict[str, tuple[tuple[str, bool], ...]] = {
    # Introduction: context; the niche (what is known, its limit, the gap, its cost); the response.
    "PP01": (("topic", True), ("evidence", False), ("qualification", False), ("transition", False)),
    "PP02": (
        ("evidence", False),
        ("qualification", False),
        ("topic", True),
        ("consequence", False),
    ),
    "PP02-N": (("topic", True), ("placeholder", False), ("consequence", False)),
    "PP03": (("topic", True), ("method", False), ("summary", False), ("point", True)),
    # Results: evidence first; a hypothesis answered (its finding, then the numbers).
    "PP09": (("evidence", True), ("evidence", False), ("summary", False)),
    "PP10": (("topic", True), ("evidence", True), ("qualification", False), ("summary", False)),
    # Discussion: the finding beside prior work; a claim with its grounds, warrant and limits; a
    # warrant that builds to its claim; an objection granted and answered.
    "PP11": (
        ("topic", True),
        ("evidence", False),
        ("comparison", True),
        ("qualification", False),
        ("summary", False),
    ),
    "PP11-N": (
        ("topic", True),
        ("evidence", False),
        ("placeholder", False),
        ("qualification", False),
    ),
    "PP12": (
        ("topic", True),
        ("evidence", False),
        ("definition", False),
        ("qualification", False),
    ),
    "PP12-W": (("topic", True), ("evidence", False), ("summary", True)),
    "PP15": (("topic", True), ("evidence", False), ("qualification", False)),
    # Limitations: the threat, how it works, what was done, what remains of the claim.
    "PP13": (("topic", True), ("evidence", False), ("method", False), ("qualification", False)),
    # Conclusion: the claims with their verdicts, their evidence and limit, the research left
    # open, then what the study learned, the main point said once, which it ends on.
    "PP14": (
        ("topic", True),
        ("evidence", False),
        ("qualification", False),
        ("further_research", False),
        ("summary", True),
    ),
}
#: A role a required slot also takes: the Introduction's last sentence is a launching point
#: instead of the main point when the paper builds to its point.
ALSO = {"point": ("point", "launch")}
#: A related-work section describes prior studies; its paragraphs need no comparison sentence.
SECTION_SLOTS = {"related_work": (("topic", True), ("evidence", False), ("qualification", False))}
#: The single-sentence exceptions, and the role the one sentence must have.
SingleSentence = Literal["transition", "declaration", "enumeration"]
SINGLE_ROLE = {"transition": ("transition",), "enumeration": ("method", "definition")}
#: Sections whose paragraphs are declarations of the back matter.
DECLARING = ("declarations", "back_matter")
#: The roles of a model sentence that may carry no statement, value or citation: a transition
#: claims nothing, a placeholder is the authors', a launching point names the key terms, a
#: consequence says the story's span, a definition defines a term.
BARE_ROLES = ("transition", "placeholder", "launch", "consequence", "definition")
#: A body paragraph's sentences: the fewest it is planned with, and the most of the target the
#: plan is scored on.
SENTENCES = (3, 7)
#: The share of paragraphs a paper may hold outside that target (plan 04, §16.2).
OUTSIDE_SHARE = 0.10


def slots_of(section_id: str, pattern: str) -> tuple[tuple[str, bool], ...]:
    return SECTION_SLOTS.get(section_id) or SLOTS.get(pattern, ())


def brief(section_id: str, pattern: str) -> dict[str, list[str]]:
    """A pattern as the planner reads it: its slots in order, the required ones named."""
    slots = slots_of(section_id, pattern)
    return {
        "slots": [role for role, _ in slots],
        "required": [role for role, required in slots if required],
    }


def paragraph_problems(
    section_id: str,
    paragraph_id: str,
    pattern: str,
    roles: list[str],
    single: str | None = None,
    *,
    point: bool = True,
    least: int = 2,
) -> list[str]:
    """What a paragraph plan breaks of its pattern: a required slot missing or out of order, one
    sentence without an exception code can confirm, or fewer sentences than a body paragraph
    develops its point in. ``point``: the story gives a main point (without one, no paragraph
    can state it); ``least``: the fewest sentences the paragraph is planned with."""
    where = f"paragraph {paragraph_id}"
    allowed = SINGLE_ROLE.get(single or "", ())
    declared_ok = (single == "declaration" and section_id in DECLARING) or (
        single in SINGLE_ROLE and len(roles) == 1 and roles[0] in allowed
    )
    if declared_ok:
        return []  # a confirmed exception is a sentence of its own kind, not a pattern's slots
    out = []
    at = 0
    for role, required in slots_of(section_id, pattern):
        if not required or (role == "point" and not point):
            continue
        accepted = ALSO.get(role, (role,))
        found = next((i for i in range(at, len(roles)) if roles[i] in accepted), None)
        if found is None:
            missing = " or ".join(accepted)
            article = "an" if missing[0] in "aeiou" else "a"
            later = any(r in accepted for r in roles[:at])
            out.append(
                f"{where}: its pattern {pattern} needs {article} {missing} sentence"
                + (" after the slots before it" if later else "")
            )
            continue
        at = found + 1
    if len(roles) < 2:
        out.append(
            f"{where}: one sentence does not develop a point; plan two or more (three to "
            "seven for a body paragraph), unless it is a transition, a declaration or a "
            "method sentence that enumerates, declared as single_sentence"
        )
    elif len(roles) < least:
        out.append(
            f"{where}: {len(roles)} sentences do not develop a point; a body paragraph is "
            f"planned with {least} at least: plan what the record gives it that the paragraph "
            "has not said (a value, a check, a component, a limit, the claim's bound, a "
            "statement the task recalls), never words about the paper"
        )
    return out


def patchwork_problems(where: str, cited: list[list[str]]) -> list[str]:
    """A review of prior studies that gives each its own sentence is a patchwork of sources, not
    an analysis of them (The Craft of Research, 12.2, item 2): sentences group the sources by what
    they share or where they differ. ``cited``: the sources each sentence cites."""
    citing = [c for c in cited if c]
    if len({k for c in citing for k in c}) < 3:
        return []
    alone = sum(len(c) == 1 for c in citing)
    if alone <= 1:
        return []
    return [
        f"{where}: {alone} sentences each cite one study; group the studies by what they share "
        "or where they differ, so that a sentence cites the studies it is true of"
    ]


def outside_target(counts: dict[str, int]) -> list[str]:
    """The paragraphs outside the three-to-seven-sentence target, when they are more than the
    share a paper may hold; none when they are within it."""
    low, high = SENTENCES
    outside = {pid: n for pid, n in counts.items() if not low <= n <= high}
    if not counts or len(outside) <= OUTSIDE_SHARE * len(counts):
        return []
    return [
        f"{pid}: {n} sentence{'s' if n != 1 else ''}; a body paragraph develops its point in "
        f"{low}-{high}"
        for pid, n in outside.items()
    ]


#: The roles of a sentence that states a claim; a qualification carries the claim it bounds.
CLAIMING = ("topic", "point", "summary", "evidence")


def claimed_twice_problems(
    paragraph_id: str, sentences: list[tuple[str, list[str]]], claims: set[str]
) -> list[str]:
    """A paragraph states a claim once, then bounds it, gives its evidence or says what it leaves
    open. Only a paragraph that leads with the claim may close on it again, in its last sentence,
    within the bounds it set (Schimel, 11.2: "strong at both opening and resolution"; the
    Discussion ends on what was learned); said again anywhere else, the claim adds nothing the
    second time. ``sentences``: each sentence's role and statements; ``claims``: the ids of the
    conclusions and implications."""
    out = []
    first: dict[str, int] = {}
    last = len(sentences)
    for n, (role, statements) in enumerate(sentences, start=1):
        if role not in CLAIMING:
            continue
        for x in statements:
            if x not in claims:
                continue
            if x in first and not (first[x] == 1 and n == last):
                out.append(
                    f"paragraph {paragraph_id}.s{n}: {x} is stated at s{first[x]} already; state "
                    "it once, in the sentence of the role the pattern gives it, and let this one "
                    "say what comes next (its evidence, its limit, what it leaves open)"
                )
            else:
                first[x] = n
    return out


def compared_twice_problems(
    paragraph_id: str, sentences: list[tuple[list[str], list[str]]], comparisons: set[str]
) -> list[str]:
    """A comparison with a prior study is made in one sentence: the source's result beside this
    study's, with how far the two evaluations are alike. Planned again in a second sentence that
    cites the same source, it says the source's finding twice ("X reported …; this study adds
    …" then "X reported …, as did this study; however, …"). ``sentences``: each sentence's
    statements and citations; ``comparisons``: the ids of the comparison statements."""
    out = []
    first: dict[str, tuple[int, set[str]]] = {}
    for n, (statements, cites) in enumerate(sentences, start=1):
        for x in statements:
            if x not in comparisons:
                continue
            if x in first and (set(cites) & first[x][1] or not cites):
                out.append(
                    f"paragraph {paragraph_id}.s{n}: {x} is planned at s{first[x][0]} already, "
                    "citing the same source; plan the comparison in one sentence, with how far "
                    "the two evaluations are alike, so the source's finding is said once"
                )
            elif x not in first:
                first[x] = (n, set(cites))
    return out


def same_objection_problems(paragraph_id: str, sentences: list[list[str]]) -> list[str]:
    """One objection raised against two results of a paragraph (that no clear difference means
    no effect, against two hypotheses) is raised once, in one sentence that carries both, and
    each result is then answered: raised in a sentence of its own for each, the paragraph says
    the objection twice in the same frame. An acknowledgment is ``ACK-<what>.<objection>``.
    ``sentences``: each sentence's statements."""
    raised: dict[str, int] = {}
    out = []
    for n, statements in enumerate(sentences, start=1):
        for x in statements:
            if not x.startswith("ACK-") or "." not in x:
                continue
            kind = x.rsplit(".", 1)[1]
            first = raised.get(kind)
            if first is None:
                raised[kind] = n
            elif (
                first != n
                and not any(
                    y.startswith("ACK-") and y.endswith(f".{kind}") and y != x
                    for y in sentences[n - 1]
                )
                and x not in sentences[first - 1]
            ):
                out.append(
                    f"paragraph {paragraph_id}.s{n}: {x} raises the objection ({kind}) that "
                    f"s{first} raises against another result; raise it once, in one sentence "
                    "carrying both acknowledgments, then answer each"
                )
    return out


def deferred_again_problems(
    paragraph_id: str, sentences: list[list[str]], deferred_limits: set[str]
) -> list[str]:
    """The limits of the hypotheses the study put off are said once, together: why each was put
    off is said in Methods, so a later sentence of the paragraph on one of them can only give
    that reason again ("H3, H5 and H6 were deferred." then "Second-semester results arrive
    after the decision point, leaving H6 untested."). ``sentences``: each sentence's
    statements; ``deferred_limits``: the limitations that state a put-off hypothesis."""
    out = []
    said: dict[str, int] = {}
    for n, statements in enumerate(sentences, start=1):
        again = sorted(x for x in statements if x in deferred_limits and x in said)
        if again:
            out.append(
                f"paragraph {paragraph_id}.s{n}: {', '.join(again)} is said at "
                f"s{said[again[0]]} already; the limits of the hypotheses put off are said once, "
                "together, and why each was put off is said in Methods"
            )
        for x in statements:
            if x in deferred_limits:
                said.setdefault(x, n)
    return out


def bounds_plan_problems(
    paragraph_id: str, sentences: list[tuple[str, list[str], list[str]]], bounded: set[str]
) -> list[str]:
    """The qualification of a comparison that agrees is code's sentence, written from the
    synthesis plan (what the two studies share, where they differ, what the source does not
    report): it is planned with no statement and cites only its source, so code can write it.
    Planned with the comparison's statement or two sources, the writer bounded it and named four
    things the source never reported. ``sentences``: each sentence's role, statements and
    citations; ``bounded``: the sources whose comparison code bounds."""
    return [
        f"paragraph {paragraph_id}.s{n}: the qualification of the comparison with "
        f"{', '.join(cites)} is code's sentence on how far the two studies are alike: plan it "
        "with no statement, citing only that source"
        for n, (role, statements, cites) in enumerate(sentences, start=1)
        if role == "qualification" and set(cites) & bounded and (statements or len(cites) != 1)
    ]


def one_assumption_problems(
    paragraph_id: str, sentences: list[list[str]], assumption_of: dict[str, str]
) -> list[str]:
    """Two limits of one assumption (units not independent, for two comparisons) are one limit
    said once, its checks side by side: in two sentences of the same frame the second says the
    first again ("…, violating the student-independence assumption for A; the check …" then
    "For B, the same assumption was violated, and the check …"). ``sentences``: each
    sentence's statements; ``assumption_of``: the assumption each limitation's check tests."""
    out = []
    by_assumption: dict[str, list[str]] = {}
    for x in dict.fromkeys(x for statements in sentences for x in statements):
        if x in assumption_of:
            by_assumption.setdefault(assumption_of[x], []).append(x)
    for limits in by_assumption.values():
        first = limits[0]
        for x in limits[1:]:
            if any(first in st and x in st for st in sentences):
                continue  # said together already
            n = next(i for i, st in enumerate(sentences, start=1) if x in st)
            at = next(i for i, st in enumerate(sentences, start=1) if first in st)
            out.append(
                f"paragraph {paragraph_id}.s{n}: {x} limits by the same assumption as {first} "
                f"(s{at}); plan both in one sentence, the assumption once and each check's "
                "result beside it"
            )
    return out


def discussed_values_problems(
    section_id: str,
    paragraph_id: str,
    sentences: list[list[str]],
    components: set[str],
    deferred: set[str],
) -> list[str]:
    """What the Discussion does not print again. The parts a difference is taken between (the
    gain below and above a median) are reported in the Results; the Discussion reads which way
    the difference went, in words. The verdict of a hypothesis the study deferred says what was
    left open, which the Limitations and the Conclusion say; the Discussion argues from what was
    tested (a deferred calibration check given as evidence that recall varied by course).
    ``sentences``: each sentence's keys."""
    if section_id != "discussion":
        return []
    out = []
    for n, keys in enumerate(sentences, start=1):
        parts = sorted(k for k in keys if k in components)
        if parts:
            out.append(
                f"paragraph {paragraph_id}.s{n}: {', '.join(parts)} "
                f"{'is a part' if len(parts) == 1 else 'are the parts'} of a difference the "
                "Results report; the Discussion says which way the difference went, in words, "
                "and prints its parts nowhere"
            )
        put_off = sorted(k for k in keys if k.removesuffix(".verdict") in deferred)
        if put_off:
            out.append(
                f"paragraph {paragraph_id}.s{n}: {', '.join(put_off)} is the verdict of a "
                "hypothesis the study deferred; the Limitations and the Conclusion say what was "
                "left open, and the Discussion argues from what was tested"
            )
    return out


def hypothesis_twice_problems(
    paragraph_id: str, sentences: list[list[str]], hypothesis_of: dict[str, str]
) -> list[str]:
    """A paragraph says each hypothesis once. Two sentences that carry different statements of
    one hypothesis (that it was put off, as a limit, then the same question, as research left
    open) say it twice, one after the other: the paragraph carries one of them, or one sentence
    says both. ``sentences``: the statements of each sentence; ``hypothesis_of``: the hypothesis
    each statement is of, for those that are of one."""
    out = []
    first: dict[str, tuple[int, str]] = {}
    for n, statements in enumerate(sentences, start=1):
        for x in statements:
            h = hypothesis_of.get(x)
            if h is None:
                continue
            if h not in first:
                first[h] = (n, x)
                continue
            at, said = first[h]
            if at != n and said != x:
                out.append(
                    f"paragraph {paragraph_id}.s{n}: {x} and {said} (s{at}) are both of {h}, "
                    "and a paragraph says a hypothesis once: carry one of them, or say both in "
                    "one sentence"
                )
    return out


#: How many sentences of a paragraph may carry a statement of a type: an acknowledgment is the
#: objection and then the paper's answer, two sentences of one statement; the finding of a
#: hypothesis the study could not settle is its result and then what that result means; any
#: other statement is said once.
CARRIED = {"acknowledgment": 2, "interpreted": 2}


def restated_problems(
    paragraph_id: str,
    sentences: list[tuple[str, list[str], list[str], list[str]]],
    types: dict[str, str],
    closes_on: str | None = None,
    written: set[int] = frozenset(),
) -> list[str]:
    """A sentence brings the reader something the paragraph has not given yet: a statement it has
    not stated, a value it has not printed, a source it has not cited. One that carries only what
    earlier sentences carried can only say it again, and the writer pads it out (The Craft of
    Research, 12.1.4: a summary that reads clumsily is cut; 13.4, item 6: parts that share their
    terms may only repeat each other). ``sentences``: each sentence's role, statements, keys and
    citations; ``types``: each statement's type. A sentence that states several together may be
    followed by one sentence for each of them alone: the point, then its parts (12.1.4).
    ``closes_on``: the claim the paragraph's last sentence may say again, as what was learned
    (the Conclusion ends on its main point said for the question it asked). ``written``: the
    numbers of the sentences whose content code writes from the record, as the sentence that
    bounds a comparison with the one source it cites again: each says something of its own."""
    out = []
    times: Counter[str] = Counter()
    grouped: set[str] = set()  # said only with others so far
    keys: set[str] = set()
    cites: set[str] = set()
    for n, (role, statements, own_keys, own_cites) in enumerate(sentences, start=1):
        values = {k for k in own_keys if not k.startswith(("fig:", "tab:"))}
        fresh = (
            (n == len(sentences) and closes_on is not None and closes_on in statements)
            or n in written
            or any(times[x] < CARRIED.get(types.get(x, ""), 1) for x in statements)
            or (len(statements) == 1 and statements[0] in grouped)
            or values - keys
            or set(own_cites) - cites
        )
        if len(statements) == 1:
            grouped.discard(statements[0])
        else:
            grouped |= {x for x in statements if not times[x]}
        # A sentence with no statement says only its values and sources: printed or cited
        # already, they are said again. One with none at all is told it has nothing to say.
        if n > 1 and role not in BARE_ROLES and (statements or values or own_cites) and not fresh:
            out.append(
                f"paragraph {paragraph_id}.s{n}: it carries only what the sentences before it "
                f"carry ({', '.join([*statements, *sorted(values), *own_cites])}), so it can only "
                "say it again; give it what the "
                "paragraph has not said (the claim's bound or limit as its own statement; closing "
                "a Limitations paragraph, the claim the limit bears on; a value not printed yet, "
                "a source not cited yet), or leave the sentence out"
            )
        times.update(statements)
        keys |= values
        cites |= set(own_cites)
    return out


def bare_problems(
    paragraph_id: str, sentences: list[tuple[str, list[str], list[str], list[str]]]
) -> list[str]:
    """A sentence a model writes says a locked statement, prints a value or cites a source: a
    planned sentence with none of them has nothing to say and is written as filler ("the table
    reports this comparison"). A pointer at a table or figure is not something to say.
    ``sentences``: each sentence's role, statements, keys and citations."""
    if any(role == "placeholder" for role, *_ in sentences):
        return []  # the authors' paragraph: they complete what it says
    out = []
    said: set[str] = set()
    for n, (role, statements, keys, cites) in enumerate(sentences, start=1):
        before, said = set(said), said | set(statements)
        if (
            role == "summary"
            and statements
            and not cites
            and keys
            and all(k.startswith(("fig:", "tab:")) for k in keys)
            and set(statements) <= before
        ):
            # A summary that points at the exhibit for what the paragraph said already: the
            # table is named where its values are, and a summary says what they add up to.
            out.append(
                f"paragraph {paragraph_id}.s{n}: the summary only points at {', '.join(keys)} for "
                f"{', '.join(statements)}, which the paragraph has said; name the exhibit in the "
                "sentence that prints the values and leave this summary out, or have it carry "
                "what the finding adds up to (the claim it supports)"
            )
            continue
        if role in BARE_ROLES or statements or cites:
            continue
        # A value is something to say; a pointer at the table or figure that holds one is not:
        # an evidence sentence that only points ("the main comparison shows the interval
        # includes zero (Table 2)") carries the finding it shows, or it says the result again.
        if any(not k.startswith(("fig:", "tab:")) for k in keys):
            continue
        out.append(
            f"paragraph {paragraph_id}.s{n}: the {role} sentence carries no statement, value or "
            "citation, so it has nothing to say; give it what it says: the statement it states (a "
            "qualification: the limit it states, a statement of its own, or, closing a "
            "Limitations paragraph, the claim the limit bears on; a summary: what the "
            "paragraph's findings add up to; a method: the analysis it reports), or, in a "
            "paragraph on prior work, "
            "the source whose result it reports (its citation); leave the slot out only when "
            "neither the pattern nor the skeleton requires it"
        )
    return out

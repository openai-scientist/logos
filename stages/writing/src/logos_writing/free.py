"""A section written free inside its plan (spec 15, section 5 item 6).

The plan of the stage stays: what each section says (the statements of its paragraphs, their
obligations, the studies they cite), and the researcher's review of it. What is the writer's:
how the section is divided into paragraphs, how many sentences say a thing, which statements a
sentence joins, and the words. The Writing Bank is used at every level, each in the pass it
belongs to: the moves and the rules of the paper, the section and the paragraph to the draft;
the rules of the sentence and the word to the reader's edit.

While it writes, the writer is held to the stage's checks of the text (``edits.paper_faults``,
on the whole paper as it stands), to what a plan otherwise keeps (``paper.free_shape_problems``,
``paper.free_cite_problems``), to the truth of each sentence (marks, numbers, verdicts, sources,
strength) and to the researcher's notes; a fault goes back to the writer, never to a fixer of
one sentence. Then each sentence is judged by the verifier's two passes, and only a sentence
refused at two looks counts as refused (one look refuses about a fifth of true sentences; two
looks, measured, about one in twelve, while every planted false sentence is still caught).
Refused sentences go back to the writer with why, twice at most: the second time to write the
paragraph without what they add. A sentence still refused gives way to the researcher's
approved words of the statements only it carried, or goes when it carried none; one that alone
carries a statement with no approved words stays, reported, for the researcher to rule on. A
sentence that passed and did not change is never judged again. Each paragraph is then edited for
its reader; an edit is kept only where no sentence of it is refused and the checks find nothing
the paragraph did not have.

A paragraph written free is never rewritten alone by a later step: what a later step finds in
it is given to ``revise_paragraph``, held to the same checks and judged the same way.
"""

from __future__ import annotations

import difflib
import re
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

from logos_engine import RunContext
from pydantic import BaseModel, Field, model_validator

from logos_writing import craft, style, verify
from logos_writing.bank.guidance import LEVEL_ORDER
from logos_writing.citing import Studies
from logos_writing.edits import Faults
from logos_writing.evidence import flag_readings
from logos_writing.limit_weighing import ASIDE_POINTER, aside_problems
from logos_writing.package.overlap import copied, overlaps
from logos_writing.paper import (
    NAMED_ONLY,
    READ_AS_FOUND,
    DraftParagraph,
    Frame,
    Paper,
    ParagraphContract,
    Sentence,
    WrittenSection,
    abstract_id_problems,
    abstract_key_term_problems,
    abstract_length_problems,
    abstract_opening_problems,
    abstract_scope,
    abstract_verdict_problems,
    citing_problems,
    defined_before,
    free_id,
    free_paragraph,
    main_point_homes,
    opens_the_abstract,
    printable,
    reading_little,
    recap_problems,
    said_on_condition,
    said_once_problems,
    section_words,
    source_spans,
    statement_id_problems,
    values_to_print,
)
from logos_writing.parallel import even_parts
from logos_writing.reader_edit import (
    EditedParagraph,
    ParagraphOnFindings,
    edited_paragraph,
    editor_task,
    form_problems,
    not_carried_out,
    said_by_one,
    system_for,
)
from logos_writing.render import narrated
from logos_writing.sources import Source, short_authors
from logos_writing.steps.common import (
    NOTE_RULE,
    ask,
    brief,
    case_of,
    glossary,
    results_carried,
    side_by_side,
    statements_brief,
    writing_ledger,
)
from logos_writing.studies import several
from logos_writing.tokens import (
    CITE,
    TOKEN,
    VALUE_KINDS,
    cite_keys,
    mend_marks,
    printed,
    render,
    token_keys,
)

#: The checks of a sentence that let it stand.
OK = ("entailed", "speculative")
#: What a sentence that is not judged again holds: passed, or put in the researcher's words.
SETTLED = (*OK, "template", "ruled")
#: A citation typed by hand in brackets, author and year ("(Realinho et al., 2022)"): a study is
#: cited by its mark, which prints this itself.
TYPED_CITE = re.compile(r"\((?:[A-Z][^()\d]{1,60}?),?\s+(?:19|20)\d{2}[a-z]?(?:;[^()]*)?\)")
#: The levels of a bank rule each pass follows, from the bank's own order of levels: the
#: paragraph and above to the draft, below it to the reader's edit.
EDIT_LEVELS = LEVEL_ORDER[: LEVEL_ORDER.index("paragraph")]
DRAFT_LEVELS = LEVEL_ORDER[LEVEL_ORDER.index("paragraph") :]
#: How many times what a writing still breaks goes back with the writing, to be mended.
MEND_ROUNDS = 2
#: The faults of a writing told to the writer at once, at most.
TOLD = 30
#: How what is left open names a sentence refused at two looks that no words could replace.
REFUSED = "refused at two looks, kept for the researcher to rule on"

WRITER = """You write one section of a research article (its heading is in `section`), for a reader
of the field who has read the sections before it and will read this one once.

You are given the study (`study`), the sections before this one as the reader has them
(`before`), the statements this section must say (`statements`), the values you may print
(`ledger`), what each study you may cite states (`sources`), the paper's terms (`terms`), and the
writing guide for this section: its moves in order, each with the steps it draws on and what
each step is for (`moves`), and the guide's rules of the paper, the section and the paragraph
(`rules`: follow each "rule", and each "suggestion" where it serves the reader). `must_print`,
when given, holds what this section reports with a value of the record: where the text says it,
at least one mark of each group is printed (checked by code).

The paragraphs, their sentences and the words are yours. Write the section the way a careful
author of the field would: each paragraph makes one point and says it early; each sentence follows
from the one before; nothing is said twice; nothing is there only because a list asked for it.
A paragraph's opening says its point from a statement the paragraph carries or from what
`sources` state: an opening that only announces a topic, with nothing of what you were given
behind it, is removed by the reader who checks, and the paragraph is left without its point.
The moves give the order of the argument: each paragraph does one or more steps and names them
in `steps`; a step the statements give nothing for is left out, and the order changes only where
the argument needs it. A statement is what must be said, not how: say it in your own words, where
it serves the argument, joined with others where they make one point. The sentences and the
words are edited after you, so write for the argument first.

How an author of this field writes it for this venue:
- A result that was measured is stated plainly; a hedge belongs to an inference, and is said
  once.
- Where the study holds (which institution, which records, which splits) is said once in the
  section, where the reader first needs it; later sentences rely on it and do not say it again.
- The main point gets the room: a statement that only adds detail is said in a clause. Every
  statement of `statements` is said: `left_out` stays empty.
- What another section states in full (each hypothesis in Methods, each value in Results) is
  said here in the words of the field, never as a list of labels.
- What the study found is told once in the section: the hypotheses of one outcome are said
  together in one sentence, and a statement that draws the conclusion from those outcomes is
  carried by that sentence or adds only what it has not said.
- A paragraph develops one point in several sentences; a sentence that would stand alone
  belongs to the paragraph whose point it serves.
- A share reads as a percentage in a sentence ("{{key|pct}}"), never as a fraction of one.
- `key_terms` are written always as given, never as a variant; an abbreviation that is not in
  `defined_before` is written out where the section first uses it. A hypothesis's label ("H1")
  is used only where `before` has given it; until then the hypothesis is said in the words of
  the field, and those with the same verdict together, once.
- `length` gives the words this section usually takes in this venue and the words of the whole
  paper, with what the sections already written hold: the paper is held to its range once it is
  put together. Develop what you were given as an author of the field does (what each point
  means here, why it matters to the decision, what it rests on), so the section reaches its
  usual length from what it was given; a section that has said all it was given stays short,
  and a sentence that only fills is cut by the reader who checks.
- `reviewed_by` is how the paper's reviewer scores this section once it is written: each
  criterion with its weight and what it checks, and what fails the section outright. Write the
  section so it meets each criterion from what you were given, and so nothing in it is what
  fails it; it is the same reader, so what it asks for is what this section is for.
- `said_once` is where the check of the whole paper lets this section say the main point and
  the limits (`main_point_here`, `limits_here`): the main point in words that fit this place,
  never another section's sentence again; a limit only where it says. The same check reads the
  paper after you, so what it allows is what this section may say.
- `leads`, when given, are the exploratory estimates the Results report with an interval, from
  analyses added after the plan. The Discussion weighs the one that bears most on the question,
  with its value and interval by their marks; the Conclusion's last sentence names it as what a
  later study must confirm. Each time it is said to be exploratory and to need data nobody has
  read; it is never the main point and never a finding. A lead marked `planned` comes from a
  secondary analysis locked with the plan: it is said to be a planned secondary analysis, never
  exploratory and never added, and is weighed beside the finding it helps to read; it decides
  no hypothesis.
- `paper_sections` are the sections the paper prints: what another of them exists for is left
  to it. Where the paper has a section that surveys prior work, the Introduction cites only the
  studies its gap rests on and says the rest there in a clause, never the survey a second time.
  Where it has none and `sources` are given, the Introduction is the paper's only review of
  prior work: a paragraph a theme, opening on what the studies show together and where they
  disagree, each study cited once, for what it alone adds; then the paragraph that sets this
  study beside the nearest of them, says how it differs and states the gap. What
  `comparison_bounds` says of a study is said in that paragraph, those with one reason together.
- A statement that gives a value in words (a share, a count, "about 8% power") is said with
  that value: a number the record gives is never thinned to "low" or "some".
- `researcher_notes` are the researcher's own instructions for this section: each one holds in
  every sentence, and a reader checks them one by one.

What you may not change (checked by code and then by a reader who holds every sentence to the
record):
- Every statement of `statements` is said by some sentence, which lists its id in `statements`.
- A number of this study is printed by its mark from `ledger` ("{{A1}}", "{{A1.ci}}"), never
  typed. A mark prints its own value, and a count mark its noun too.
- A hypothesis's verdict is printed by its mark, said of the hypothesis or of what it compares
  in a sentence a reader of the section alone can follow ("H1 was {{H1.verdict}}"): never in
  brackets, after a colon or beside the same word typed. Hypotheses whose marks print one word
  share one mark, in one sentence ("H1, H2 and H3 were {{H1.verdict}}").
- A claim is no stronger than its statement: keep each hedge ("suggest", "may") and each scope
  ("at this institution", "in these splits"), and add no cause the statement does not state.
- A study is cited with "[@key]" only in a sentence that says what a statement resting on that
  study says, or what the study's own sentences in `sources` state. Say of a study only what
  those sentences state. `comparison_bounds`, when given, says for a study how far its result
  can be set beside this study's: a comparison with that study says it, once. A study is said to
  use this study's data set only where `comparison_bounds` or a statement says so.
- A result is printed with its value once in the section, and only a value this section may
  print (code tells you which); a result another section reports is named in words here, by
  what it compares or checks and what it found: a sentence that only says an analysis was made
  belongs to the Methods. A study is cited by its mark only: type no "(Author, year)".
- A column of the data file is said by what it holds; its name in the file stands beside that
  only where the reader needs it to find the column.
- `after`, when given, are the sections already written that the paper prints after this one:
  what they say is not said again here. Where this section needs a claim one of them states,
  it names the claim in words that fit this place (what the study set out to test, or what the
  claim means here), never in their sentence. What `before` already says (the gap, the
  question, the design) is not said again either: refer back to it in a few words and say only
  what this section adds.
- `readings` are what the record reads into a measurement it made: what was measured is a
  result, what it is read as was observed by nothing. A sentence says a reading as possible
  ("so some … may …"), or says what the data cannot tell, never as found.
- `supplementary_tables` are the tables the paper's supplement prints, each by its name and what
  it holds: where the section says what one of them holds, it points the reader to it by its
  name, as given ("(Supplementary Table S8)"). The sentence that sends the reader to the table
  of prior studies, or of the limitations set aside, is added by code: write none for it.
- `arguments`, when given, are the locked argument of each claim the section carries (Toulmin):
  its grounds, the warrant that says why they support it, the qualifier the claim is said with,
  and the rebuttals that limit it. A paragraph that argues a claim says why it holds from its
  warrant, keeps its qualifier, and weighs the rebuttals it meets in words, never arguing them
  away; none of them is a new fact. A warrant is reasoning to make concrete, never a sentence to
  copy: say it through this study (what the comparison held the same, such as the splits, inputs
  and tuning; what the measure is to the decision), never in its general words. A warrant of
  `statements` with no `sources` is the study's own assumption: a sentence of its own says so
  ("We assume that …") and lists it, and the sentence that states the claim does not.
- `checks`, when given, are what the record holds beside the findings: each
  check of a planned comparison (the same comparison made another way: over a coarser unit,
  with its interval corrected or widened, on the runs as first made, without some cases, on
  groups held out), each secondary analysis locked with the plan (the same comparisons under
  another condition), and the spread of a result across groups. The Discussion weighs them as a
  researcher does: which agree with the finding and what each rules out or leaves open, said by
  what the check changed and what it found (above the smallest gain of interest, the same
  verdict, a larger gain), never by its id and never only where it is reported; the values the
  Results gave of a check are not listed again; a spread across
  groups is said with its extremes, and what may lie behind it only as possible. Each is weighed
  by a sentence that lists it in `statements`; checks that bear on the finding the same way share
  one sentence, and a sentence need not print every value.
- No fact, result, reason or limit that is not in what you were given.

When an answer of yours comes back with what was found in it, answer with the whole section
again, and write out only the paragraphs you change: a paragraph that stands as it was is
`{"keep": 3}`, the number of that paragraph in the answer that came back, at its place in the
order. Change the paragraphs that are named, and another only where a named fault cannot be
mended without it.
"""

ANSWER = """

This time `written` is the section as you wrote it, and `not_following` names the sentences of it
that a reader who holds every sentence to the record found, twice, do not follow from what you
were given, each with why. Write the section again. A sentence named there says only what its
statements and the sources' own sentences state, in words that follow from them, or is left out;
a statement it carried is still said by some sentence of its paragraph. Where a sentence is left
out or changed, its paragraph still makes its point early and each sentence follows from the one
before. A paragraph none of whose sentences is named stays word for word as it is: give it as
its number in `written` (`keep`). Everything above still holds."""

FINAL = """

This time `written` is the section as you last wrote it, and `not_following` names the sentences
the reader who checks still refuses, each with why. Write the paragraphs they are in without
what those sentences add: say there only what the statements and the sources state in so many
words; a statement such a sentence carried is still said there, plainly and no wider than its
own `approved_text` (or its `text` where it has none) states it, each study cited by its mark.
Each such paragraph still reads as one paragraph. Every other paragraph stays word for word as
it is: give it as its number in `written` (`keep`). Everything above still holds."""

MEND = """

`written` is the section as you last wrote it, and `refused` what code found in it. Give the
section again with those faults mended and nothing else changed: the same paragraphs, steps and
sentences, each sentence `refused` names said so that the fault is gone. Where `written` numbers
its paragraphs, one that `refused` does not name is given as its number (`keep`)."""

ABSTRACT = """You write the abstract of a finished research article, from its finished text
(`body`), for a reader who may read nothing else.

You are given what is not known (`gap`), what the study set out to do (`objective`), whom the
results are of (`population`: who was studied and whom the analysis left out), the limits
of which the abstract states the main one (`limits`), the values you may print (`ledger`), the
word range (`abstract_words`: write to its middle, a value's mark counting as the words it
prints), the paper's key terms (`key_terms`), and the writing guide for an abstract: its moves
in order with their steps (`moves`) and its rules (`rules`: follow each "rule", and each
"suggestion" where it serves the reader).

One paragraph, one sentence an item, in the order of the moves: the problem the study serves
(who needs to know what, and why: `setting`, when given, in its words and no more than it says,
since a need or a use it does not state is refused; the first sentence names one of
`first_sentence_names`, by which a reader finds the paper, as the thing the problem is about and
never in a clause added to hold the name, and no measure this early) and what is not known; what
the study did, on what data and whom (the population as analysed, with whom it left out) and
how; the main result in plain words with its value and interval; what remained unclear; the
main limitation; what the result lets the reader do within its scope. It is no table of
hypotheses: say what was found, in the words of the field. `reviewed_by` is how the paper's
reviewer scores the abstract: meet each criterion, and write nothing that fails it.

What you may not change (checked by code and then by a reader who holds every sentence to the
record):
- Nothing that is not in the body. A number of this study is printed by its mark from `ledger`,
  never typed. Every hypothesis the study tested has its result here, whatever it is: said
  as what was found, with the estimate and the interval of its comparison by their marks (a
  difference whose interval includes zero is no clear difference, never no difference); the
  word of its verdict ("{{H1.verdict}}") only where the sentence needs it. What the study
  deferred is said as what remains untested, in a clause.
- No study code (a hypothesis's label, a model's label, an analysis id): write out what each is.
  An abbreviation is written out too, unless the abstract uses it three times or more and gives
  its long form at the first; the data set's own name stays as it is.
- No claim stronger than the body's: keep its hedges and its scope. No citation, no figure or
  table name.
- A share reads as a percentage in a sentence ("{{key|pct}}"), never as a fraction of one.
- A verdict is said of what the study compared, in the words of the field; no sentence speaks of
  a hypothesis the body does not state.
"""

ANSWER_ABSTRACT = """

This time `written` is the abstract as you wrote it, and `not_following` names the sentences of
it that a reader who holds every sentence to the record found do not follow from the body, each
with why. Write the abstract again. A sentence named there says only what the body says, in
words that follow from it, or is left out when the abstract still states every verdict; the
others stay as they are unless a change next to them requires it. Everything above still
holds."""

STITCH = """

This time `written` is the abstract as you last wrote it, and `not_following` names the sentences
the reader who checks still refuses, each with the words refused (`why`). Write the abstract
again without those words, so that it reads whole from its first sentence: it opens on the
problem, in the words of `gap` and `objective`, and no sentence points back to one that is gone.
A result one of those sentences reports, which no `why` speaks against, stays, in a sentence that
says only that result: a reader of the abstract alone must still meet it. Everything above still
holds."""


def unrefused_values(refused: dict[str, dict]) -> list[str]:
    """The values the refused sentences print that no refusal speaks against: a reason that
    quotes the whole sentence, or names or prints the value, speaks against it. The abstract of
    COIL run fef1934e lost the result of its main point, 99.6%, for a clause on the mechanism
    in the same sentence."""
    out = []
    for text, r in refused.items():
        why = " ".join(r["why"])
        if text in why:
            continue
        out += [k for k, _ in token_keys(text) if k not in why and not k.endswith(".verdict")]
    return list(dict.fromkeys(out))


NOTES_READER = """You check one section of a research article against the instructions its
researcher gave for it (`notes`). Read each note, then the section (`sentences`). In
`not_followed`, name each sentence that goes against a note: it says what the note forbids, or
says as a fact what the note asks to be said as assumed or as the study's own choice. A sentence
the notes do not bear on is not named. Leave the list empty when every note holds."""


class Said(BaseModel):
    text: str = Field(min_length=1, description="One sentence of the section")
    statements: list[str] = Field(
        default_factory=list, description="Ids of the statements this sentence says; [] for none"
    )


class Para(BaseModel):
    keep: int | None = Field(
        default=None,
        description="Only in an answer that follows one of yours: the number of the paragraph of "
        "that answer (counted from 1) that stands here word for word; `steps` and `sentences` "
        "are then left empty",
    )
    steps: list[str] = Field(
        default_factory=list, description="Ids of the steps of `moves` this paragraph does"
    )
    sentences: list[Said] = Field(
        default_factory=list, description="The sentences of a paragraph written or changed"
    )

    @model_validator(mode="after")
    def written_or_kept(self) -> Para:
        if not self.sentences and self.keep is None:
            raise ValueError(
                "a paragraph gives its steps and its sentences, or the number of the earlier "
                "paragraph it keeps (`keep`)"
            )
        if self.sentences and not self.steps and self.keep is None:
            raise ValueError("a paragraph names the steps of `moves` it does (`steps`)")
        return self


class LeftOut(BaseModel):
    statement: str
    why: str = Field(min_length=1)


class FreeSection(BaseModel):
    paragraphs: list[Para] = Field(min_length=1)
    left_out: list[LeftOut] = Field(default_factory=list)


def numbered(out: FreeSection) -> dict[str, Any]:
    """A section as its writer is shown it again: each paragraph under the number it is kept by."""
    return {
        "paragraphs": [
            {"number": n, **p.model_dump(mode="json", exclude={"keep"})}
            for n, p in enumerate(out.paragraphs, start=1)
        ]
    }


def fill_kept(out: FreeSection, before: FreeSection | None) -> list[str]:
    """Each paragraph an answer keeps, put back in it word for word from the answer that went
    back (``before``), and what cannot be. A section written again whole for one sentence took
    its writer twenty seconds a try, and the paragraphs nobody had named came back changed
    (COIL run c8ae194c: 53 such tries in one paper)."""
    was = before.paragraphs if before is not None else []
    problems: list[str] = []
    filled: list[Para] = []
    used: set[int] = set()
    for p in out.paragraphs:
        if p.keep is None:
            filled.append(p)
            continue
        # The checks name the third paragraph "…-103": the number they give is understood too.
        n = p.keep - 100 if p.keep > 100 else p.keep
        old = was[n - 1] if 1 <= n <= len(was) else None
        if p.sentences:
            # Written out, so what is written counts; the steps may be the kept paragraph's.
            steps = p.steps or (old.steps if old is not None else [])
            filled.append(p.model_copy(update={"keep": None, "steps": steps}))
        elif old is None:
            problems.append(
                f"no paragraph {p.keep} to keep: the answer before this one has {len(was)}; "
                "write the paragraph out"
            )
        elif n not in used:
            used.add(n)
            filled.append(old.model_copy(deep=True))
    if not filled:
        raise ValueError("; ".join(problems) or "the answer holds no paragraph")
    out.paragraphs = filled
    return list(dict.fromkeys(problems))


def point_to_tables(out: FreeSection, section_id: str, paper: Paper, frame: Frame) -> list[str]:
    """The sentence that sends the reader to the supplementary table a section owes them, put in
    by code where its writer names the table nowhere, and that sentence. Asked of the writer, it
    met three rules in turn: named after a citation it was a second bracket, and in a sentence of
    its own it only said where a thing is reported; the Discussion of COIL run c8ae194c went
    back for it nine times."""
    from logos_writing.gates import prior_pointer, prior_table_problems

    texts = [s.text for p in out.paragraphs for s in p.sentences]
    if aside_problems(section_id, texts, frame.aside):
        home, text = out.paragraphs[-1], ASIDE_POINTER
    elif prior_table_problems(
        Guard.with_section(paper, section_id, as_paragraphs(section_id, out)), frame
    ):
        compares = [
            p
            for p in out.paragraphs
            if any(
                (st := frame.statements.get(x)) is not None and st.type == "comparison"
                for s in p.sentences
                for x in s.statements
            )
        ]
        cites = [p for p in out.paragraphs if any(cite_keys(s.text) for s in p.sentences)]
        home, text = (compares or cites or out.paragraphs)[-1], prior_pointer(frame)
    else:
        return []
    home.sentences.append(Said(text=text))
    return [text]


class AbstractOut(BaseModel):
    sentences: list[str] = Field(min_length=3, description="The abstract, one sentence an item")


class NoteRead(BaseModel):
    note: str = Field(description="The note, as given")
    sentence: str = Field(description="The sentence that goes against it, as written")
    why: str = Field(min_length=1)


class NotesRead(BaseModel):
    not_followed: list[NoteRead] = Field(default_factory=list)


# ---------- the sentence as the reader has it ----------
ADJACENT_CITES = re.compile(r"\[@([^\]]+)\](?:\s*\[@([^\]]+)\])+")


def tidy(text: str) -> str:
    """A sentence as it enters the paper: citation marks set side by side are one bracket, each
    study in it once ("[@a] [@b] [@a]" is "[@a; @b]")."""

    def one(m: re.Match[str]) -> str:
        keys = [k.strip().lstrip("@") for part in CITE.findall(m[0]) for k in part.split(";")]
        return "[" + "; ".join(f"@{k}" for k in dict.fromkeys(keys)) + "]"

    text = ADJACENT_CITES.sub(one, " ".join(text.split()))
    return CITE.sub(
        lambda m: (
            "["
            + "; ".join(
                f"@{k}" for k in dict.fromkeys(x.strip().lstrip("@") for x in m[1].split(";"))
            )
            + "]"
        ),
        text,
    )


def _mended(text: str, frame: Frame) -> str:
    return mend_marks(text, frame.ledger, frame.labels, frame.allowed.parameters)


def mend_answer(o: Any, frame: Frame) -> None:
    """The writer's answer (an abstract, or a section written free or from its plan) mended where
    code can, in place: its marks (``tokens.mend_marks``), the year of each study it names and
    the place of each citation (``citing.Studies``). The answer the check accepts is the one
    kept, so the paper has the mended text."""
    if isinstance(o, AbstractOut):
        o.sentences = [_mended(t, frame) for t in o.sentences]
        return
    studies = Studies.of(frame.sources)
    for p in o.paragraphs:
        for s in p.sentences:
            s.text = studies.mend(_mended(s.text, frame))


def mend_edit(o: EditedParagraph, frame: Frame) -> None:
    """``mend_answer`` of a paragraph as its editor gives it back."""
    studies = Studies.of(frame.sources)
    for s in o.sentences:
        s.text = studies.mend(_mended(s.text, frame))


def reads(text: str, frame: Frame) -> str:
    """A sentence as the paper prints it: a study the sentence names by author and year is not
    cited again in its bracket, as in the paper."""
    by_key = {s.key: s for s in frame.sources}

    def cite(keys: list[str]) -> str:
        named = [
            f"{short_authors(by_key[k])}, {by_key[k].year or 'n.d.'}" if k in by_key else k
            for k in keys
        ]
        return "(" + "; ".join(named) + ")"

    once, _ = narrated(text, by_key)
    # A mark the ledger does not hold stays as written: the writer's checks report it, and a
    # sentence not yet checked is read here too (v144: “{{A4.course_min}}” stopped the run).
    labels = {k: k for k in frame.labels} | {
        m[1]: m[0] for m in TOKEN.finditer(once) if m[1] not in frame.ledger
    }
    return render(once, frame.ledger, labels, cite)


def tidied(paragraphs: list[DraftParagraph]) -> list[DraftParagraph]:
    return [
        p.model_copy(
            update={"sentences": [s.model_copy(update={"text": tidy(s.text)}) for s in p.sentences]}
        )
        for p in paragraphs
    ]


# ---------- what a sentence and a section are held to ----------
def allowed_of(statements: list[str], frame: Frame) -> str | None:
    """The strongest claim a sentence that carries these statements may make; None when it
    carries no finding, conclusion or implication."""
    claims = [
        frame.statements[x]
        for x in statements
        if x in frame.statements
        and frame.statements[x].type in ("finding", "conclusion", "implication")
    ]
    if not claims:
        return None
    return min(
        (frame.strength.get(c.statement_id, "none") for c in claims),
        key=style.ORDER.__getitem__,
    )


def typed_cite(where: str, text: str) -> list[str]:
    typed = TYPED_CITE.search(CITE.sub(" ", TOKEN.sub(" ", text)))
    if not typed:
        return []
    return [
        f"{where}: “{typed[0]}” is a citation typed by hand: a study is cited by its mark [@key] "
        "only, which prints the authors and the year"
    ]


def sentence_truth(where: str, text: str, statements: list[str], frame: Frame) -> list[str]:
    """What the stage holds any sentence to that is about what it says: its marks, its numbers
    and how they read, its verdicts, its sources, the strength of its claim. Nothing of the
    paragraph's shape, the sentence's role or the words chosen."""
    unknown = [x for x in statements if x not in frame.statements]
    found = [f"{where}: {unknown} are not statements of the paper"] if unknown else []
    mine = [frame.statements[x] for x in statements if x in frame.statements]
    # Whether a clause says a flag's reading as found is the reader's to judge (``free_read``).
    found += [
        p for p in frame.text_problems(where, text, statements=statements) if READ_AS_FOUND not in p
    ]
    found += [f"{where}: {p}" for p in statement_id_problems(text, frame.statements)]
    allowed = allowed_of(statements, frame)
    found += [
        f"{where}: {x}"
        for x in style.hard_problems(
            text,
            allowed=allowed or "none",
            causes=frame.causes,
            significant=frame.significant,
            inconclusive=any(c.status == "inconclusive" for c in mine),
            claim=allowed is not None,
        )
    ]
    rests = {k for x in mine for k in x.sources}
    beside = [k for k in cite_keys(text) if rests and k not in rests]
    if beside:
        found.append(
            f"{where}: cites {beside} beside statements that rest on {sorted(rests)}: a study is "
            "cited where a statement resting on it is said"
        )
    by_key = {x.key: x for x in frame.sources}
    prints = reads(text, frame)
    for key in cite_keys(text):
        source = by_key.get(key)
        family = source.authors[0].split(",")[0].strip() if source and source.authors else ""
        # The authors named and then cited in the bracket right after print twice, unless they
        # are named as the paper names them, which prints once with the year.
        name = re.compile(rf"\b{re.escape(family)}\b")
        if (
            family
            and re.search(
                rf"{name.pattern}(?:\s+et\s+al\.|\s+and\s+\S+)?,?\s*\[@[^\]]*{re.escape(key)}",
                text,
            )
            and len(name.findall(prints)) > len(name.findall(CITE.sub(" ", text)))
        ):
            found.append(
                f"{where}: {family} is named and then cited in the bracket right after, which "
                f"prints the name twice: write “{family} … (year)” with the year after the "
                "name, or cite the study in the bracket only"
            )
    return found + typed_cite(where, text)


def paragraph_truth(p: DraftParagraph, frame: Frame) -> list[str]:
    """Each sentence of a paragraph held to its truth, a condition said once in the paragraph."""
    return [
        x
        for n, s in enumerate(p.sentences, start=1)
        for x in said_on_condition(
            sentence_truth(f"{p.paragraph_id}.s{n}", s.text, s.statements, frame), p, n
        )
    ]


def section_text_problems(
    section_id: str,
    sentences: list[tuple[str, str, list[str]]],
    wanted: list[str],
    obligations: list[str],
    frame: Frame,
) -> list[str]:
    """The stage's own rules of what a section says, held against (where, text, statements): a
    result is printed only where the paper reports or recalls it; a sentence that cites prints
    none of this study's values. The frame: what breaks one is a fault of the section."""
    allowed = section_printable(section_id, wanted, obligations, frame)
    out: list[str] = []
    for where, text, _ in sentences:
        out += recap_problems(where, section_id, [k for k, _ in token_keys(text)], allowed, frame)
        out += [f"{where}: {x}" for x in citing_problems(text, frame)]
    return list(dict.fromkeys(out))


def section_style_problems(
    section_id: str, sentences: list[tuple[str, str, list[str]]], frame: Frame
) -> list[str]:
    """How a section says it, by the guide's rules of the paragraph: a result printed once, an
    implication drawn and a gap said once, no sentence carrying only what the one before it
    carried, a pointer back to what the sentence before names. The writer is told each while it
    has tries; none is a fault of the section, so none brings in another writing or a rebuild
    (v144: two of these rules asked for opposite things, and the free Discussion, the better
    writing, was scored as breaking ten hard rules)."""
    out = said_once_problems(
        section_id, [(w, Sentence(text=t, statements=st)) for w, t, st in sentences], frame
    )
    out += implication_once_problems(sentences, frame)
    out += restated_problems(sentences, set())
    out += pointed_back_problems(sentences)
    return list(dict.fromkeys(out))


def leads_of(frame: Frame) -> list[dict[str, Any]]:
    """The exploratory estimates the record holds with an interval, from analyses added after
    the plan: what the study suggests beyond its hypotheses and a later study must confirm (an
    outside review of I05: the recalibrated model's Brier score, the paper's most useful result,
    stayed in one sentence of the Results). Those of a secondary analysis locked with the plan
    stand with them, marked ``planned``."""
    pkg = frame.evidence.pkg
    added = {a.analysis_id for a in pkg.results.added_analyses}
    locked = {a.analysis_id for a in pkg.protocol.specification.analyses if a.secondary}
    # Of several studies, those a statement of the paper carries: the Results report no other,
    # and the first joint paper's Discussion was handed 145 to weigh.
    reported = results_carried(frame) if several(pkg) else None
    out = []
    for d in pkg.results.descriptives:
        extra = d.model_extra or {}
        if reported is not None and d.descriptive_id not in reported:
            continue
        if (
            d.analysis_id in added | locked
            and extra.get("ci_low") is not None
            and f"{d.descriptive_id}.ci" in frame.evidence.ledger
        ):
            planned = {"planned": True} if d.analysis_id in locked else {}
            out.append({"key": d.descriptive_id, "label": d.label, **planned})
    return out


#: The sections that weigh the leads and name their confirmation.
LEAD_SECTIONS = ("discussion", "conclusion")


def section_printable(
    section_id: str, wanted: list[str], obligations: list[str], frame: Frame
) -> set[str] | None:
    """The values a section may print: its statements' and, in the Discussion, those of the
    record's checks it weighs (``checks_of``); in the Discussion and the Conclusion, the leads."""
    allowed = printable(section_id, wanted, obligations, frame, reading_little(frame))
    if allowed is not None and section_id in LEAD_SECTIONS:
        allowed |= {x["key"] for x in leads_of(frame)}
    if allowed is not None and section_id == "discussion":
        allowed |= {
            re.sub(r"\.(ci|lo|hi)$", "", k)
            for x, target in checked_of(frame, wanted).items()
            # what a planned secondary analysis found is weighed in words, beside its leads
            if target != SECONDARY
            for k in frame.statements[x].keys
        }
    return allowed


#: A sentence that opens by pointing back with a distal demonstrative and a noun ("That ceiling
#: was …").
POINTED_BACK = re.compile(r"^\s*(?:That|Those)\s+([a-z][a-z-]+)\b")


def pointed_back_problems(sentences: list[tuple[str, str, list[str]]]) -> list[str]:
    """“That X” at the start of a sentence points back to an X the sentence before names; with no
    X there it points at nothing (v142 Results: “That ceiling was 0.514” after a sentence on the
    base rate)."""
    out = []
    before = ""
    for where, text, _ in sentences:
        m = POINTED_BACK.match(style.plain(text))
        if m:
            noun = m[1].lower()
            stem = noun[:-1] if noun.endswith("s") and len(noun) > 3 else noun
            if not re.search(rf"\b{re.escape(stem)}", style.plain(before).lower()):
                out.append(
                    f"{where}: “{m[0].strip()}” points back to a {noun} the sentence before does "
                    "not name: name what it is"
                )
        before = text
    return out


def said_again_problems(
    section_id: str,
    mine: list[tuple[str, str]],
    others: list[tuple[str, str, bool]],
    weighing: set[str] = frozenset(),
) -> list[str]:
    """A sentence that says again, nearly in its words, what another sentence of the section or of
    a section already written said (``craft.near_repeats``: the paper's guide cuts what is said
    twice and merges two sentences that share one idea). v142pf9: the Related work gave the
    dataset, the earlier studies' gains and the gap again in the Introduction's words. A
    sentence code wrote elsewhere is left out of the pairs: the Methods quote the plan's question
    by design. The Conclusion sums the paper up, so only its own sentences are held against each
    other. ``weighing``: this section's sentences that print a result to weigh it, as the
    Discussion weighs a check by what it found; one may recall the Results' sentence that reported
    it (v144: the course spread, printed by its values as the Discussion must, was refused as said
    again). ``mine``: (where, text); ``others``: (where, text, written by code)."""
    from logos_writing import craft

    if section_id in verify.SUMMING_UP:
        others = []
    seq = [(w, t, False) for w, t, code in others if not code]
    ids = {w for w, _ in mine}
    out = []
    for i in craft.near_repeats([*seq, *((w, t, False) for w, t in mine)]):
        twin = re.search(r"what (\S+) said", i.why)
        if i.sentence_id not in ids:
            continue
        if i.sentence_id in weighing and twin and twin[1].startswith("results-"):
            continue
        out.append(f"{i.sentence_id}: {i.why}")
    return out


def restated_problems(sentences: list[tuple[str, str, list[str]]], origins: set[str]) -> list[str]:
    """A sentence that carries only statements an earlier sentence of its paragraph carried, and
    prints no value and cites no study of its own, says that point again: two sentences that share
    one idea are merged (v142pf9: the Discussion's last paragraph gave its implication three
    times, the Introduction's fourth its scope twice). ``origins``: the sentences code wrote."""
    out = []
    seen: dict[str, set[str]] = {}
    first: dict[str, str] = {}
    for where, text, statements in sentences:
        pid = where.rsplit(".s", 1)[0]
        had = seen.setdefault(pid, set())
        mine = set(statements)
        if (
            mine
            and mine <= had
            and where not in origins
            and not list(token_keys(text))
            and not cite_keys(text)
        ):
            out.append(
                f"{where}: it carries only {sorted(mine)}, which {first[sorted(mine)[0]]} already "
                "says in this paragraph, and adds no value or study: join it to that sentence, or "
                "say what it adds with the statement that holds it"
            )
        for x in mine:
            first.setdefault(x, where)
        had |= mine
    return out


def implication_once_problems(
    sentences: list[tuple[str, str, list[str]]], frame: Frame
) -> list[str]:
    """An implication is drawn once in a section, in the paragraph that ends on it: drawn again
    in another paragraph it says the same point twice (v142, written again: the tutoring team's
    use said in the Discussion's first paragraph and again in its last)."""
    first: dict[str, str] = {}
    out = []
    for where, _, statements in sentences:
        pid = where.rsplit(".s", 1)[0]
        for x in statements:
            kind = getattr(frame.statements.get(x), "type", "")
            if kind not in ("implication", "gap"):
                continue
            at = first.setdefault(x, where)
            if at == where:
                continue
            if kind == "gap":
                # A gap said by a second sentence, in its paragraph or another, says the same
                # point again (v142pf5 Related work: what the studies leave open, four times).
                out.append(
                    f"{where}: it says {x} again, said already at {at}; say a gap once in the "
                    "section, in one sentence, and let this one say what it adds or leave it out"
                )
            elif at.rsplit(".s", 1)[0] != pid:
                out.append(
                    f"{where}: it draws {x} again, drawn already at {at}; draw an implication "
                    "once in the section, where its paragraph ends on it, and let this one say "
                    "what it adds or leave it out"
                )
    return out


def as_paragraphs(section_id: str, out: FreeSection) -> list[DraftParagraph]:
    """The writer's paragraphs under ids no plan's paragraph has."""
    return [
        DraftParagraph(
            paragraph_id=free_id(section_id, n),
            sentences=[Sentence(text=tidy(x.text), statements=x.statements) for x in p.sentences],
        )
        for n, p in enumerate(out.paragraphs, start=1)
    ]


def answer_value_problems(texts: list[str], said: list[str], frame: Frame) -> list[str]:
    """An answer the researcher worded at the lock is said with the values they put in it. A
    sentence was held only to naming the statement, so one saying that the pattern stood carried
    an answer of nine values and printed none (I16 run 6)."""
    printed = {k for t in texts for k, _ in token_keys(t)}
    out = []
    for x in said:
        st = frame.statements[x]
        if st.type != "acknowledgment" or st.approved_by != "researcher":
            continue
        lost = [f"{{{{{k}}}}}" for k in st.keys if k not in printed]
        if lost:
            out.append(
                f"{x} is the researcher's own answer and no sentence prints {', '.join(lost)}: "
                "print these values where the answer is given"
            )
    return out


def draft_problems(
    out: FreeSection,
    wanted: list[str],
    steps: set[str],
    frame: Frame,
    section_id: str,
    obligations: list[str],
) -> list[str]:
    """What a free writing of a section breaks of the truth of its sentences and of what the
    section must say, as the writer is told it."""
    problems: list[str] = []
    said: set[str] = set()
    paragraphs = as_paragraphs(section_id, out)
    for p, (para, mine) in enumerate(zip(out.paragraphs, paragraphs, strict=True), start=1):
        stray = [x for x in para.steps if x not in steps]
        if stray and steps:
            problems.append(f"paragraph {p}: {stray} are not steps of `moves`")
        said |= {x for s in para.sentences for x in s.statements}
        problems += paragraph_truth(mine, frame)
    missing = [x for x in wanted if x not in said]
    if missing:
        problems.append(f"no sentence says {missing}: say each where it serves the argument")
    problems += answer_value_problems(
        [s.text for p in paragraphs for s in p.sentences], [x for x in wanted if x in said], frame
    )
    if out.left_out:
        problems.append(
            "`left_out` stays empty here: every statement of `statements` is said by a sentence"
        )
    problems += section_text_problems(
        section_id,
        [
            (f"{p.paragraph_id}.s{n}", s.text, s.statements)
            for p in paragraphs
            for n, s in enumerate(p.sentences, start=1)
        ],
        wanted,
        obligations,
        frame,
    )
    return list(dict.fromkeys(problems))


# ---------- the bank's guidance, by the pass that uses it ----------
def guide_of(
    ctx: RunContext, section_id: str, moves: list[str], reviews: bool = False
) -> dict[str, Any]:
    """The bank's guidance for one section, by the pass that uses it: the moves with their steps,
    the rules a draft follows (paper, section, paragraph) and the rules an edit follows
    (sentence, word), each rule once, with how it is used. A draft rule the run's settings put on
    trial (``bank_trial_rules``) is given as a rule, in the sections the trial names too.
    ``reviews``: the Introduction holds the paper's only review of prior work, so its niche also
    takes the steps by which the bank's Related work sets the study against that work, and its
    draft the rules of that section."""
    from logos_writing.bank.guidance import paper_rules, section_guidance
    from logos_writing.steps.bank_writing import _bank
    from logos_writing.steps.reader import reader_rules

    got = _bank(ctx)
    if got is None:
        return {"moves": [], "draft": [], "edit": [], "steps": {}, "tried": []}
    bank, held = got
    paper = paper_rules(bank, held.journal_id, held.blueprint)
    guide = section_guidance(
        bank, held.journal_id, held.blueprint, section_id, moves, {}, paper=[r["id"] for r in paper]
    )
    homes = {section_id}
    if reviews and section_id == "introduction":
        homes.add("related_work")
        sets_against = section_guidance(
            bank, held.journal_id, held.blueprint, "related_work", ["comparison"], {}
        )
        for m in guide["moves"]:
            if m["move"] == "niche":
                m["steps"] += [s for x in sets_against["moves"] for s in x["steps"]]
        guide["section_rules"] = [*guide["section_rules"], *sets_against["section_rules"]]
    pool: dict[str, dict[str, Any]] = {}
    for r in [
        *paper,
        *guide["section_rules"],
        *(r for m in guide["moves"] for s in m["steps"] for r in s["rules"]),
        *reader_rules(ctx),
    ]:
        pool.setdefault(r["id"], r)
    trial: dict[str, list[str]] = dict(getattr(ctx.settings, "bank_trial_rules", {}) or {})
    by_id = {r["id"]: r for r in bank.entries("rules")} if trial else {}
    tried = []
    for rid, also in trial.items():
        if rid in pool:
            pool[rid] = {**pool[rid], "use": "rule"}
            tried.append(rid)
        elif homes.intersection(also) and rid in by_id:
            full = by_id[rid]
            pool[rid] = {
                "id": rid,
                "level": full["level"],
                "use": "rule",
                "statement": full["statement"],
                **({"example": full["example"]} if full.get("example") else {}),
            }
            tried.append(rid)

    def of(levels: tuple[str, ...], example: bool) -> list[dict[str, Any]]:
        keys = ("level", "use", "statement", *(("example",) if example else ()))
        return [
            {k: r[k] for k in keys if k in r}
            for r in pool.values()
            if r.get("level") in levels and r.get("use")
        ]

    return {
        "moves": [
            {
                "move": m["move"],
                "steps": [
                    {"step": s["step"], "name": s["name"], "purpose": s["purpose"]}
                    for s in m["steps"]
                ],
            }
            for m in guide["moves"]
        ],
        "draft": of(DRAFT_LEVELS, False),
        "edit": of(EDIT_LEVELS, True),
        "steps": {s["step"]: s["name"] for m in guide["moves"] for s in m["steps"]},
        "tried": tried,
    }


def said_once(section_id: str, frame: Frame) -> dict[str, Any]:
    """Where the paper's check of the whole text (``structure.paper_wide_problems``) lets this
    section say the main point and the limits, so the writer meets it from the first draft: C01
    v4 wrote the limits into the Discussion and the main point at three section ends nearly word
    for word, and the check sent back some 270 paragraphs."""
    message = frame.story.message if frame.story else None
    limits = sorted(k for k, v in frame.statements.items() if v.type == "limitation")
    first = main_point_homes(section_id, True, False)
    last = main_point_homes(section_id, False, True)
    where = (
        "in one sentence of this section"
        if section_id in ("introduction", "conclusion")
        else "in one sentence of its first paragraph"
        if first
        else "in one sentence of its last paragraph, as what of it still stands"
        if last
        else "nowhere in this section: name it in a few words if a sentence needs it"
    )
    said = frame.statements.get(message) if message else None
    words = (said.approved_text or said.text) if said is not None else ""
    if message and last and section_id == "limitations" and words:
        # The Limitations' closing sentence says what of the main point stands under its limits,
        # in a clause of its own: given only the main point's id, writers copied its sentence and
        # the said-once rule refused it three times running (I05, twice).
        where += (
            ": one clause of your own on what of it stands under these limits (for example "
            "“within these limits, … holds for …”), never the main point's own words, which are "
            "given in main_point_words so you can avoid them"
        )
    own = {
        "introduction": "the answer the reader will find, in a clause of your own",
        "conclusion": "the point stated more specifically, in a clause of your own",
    }
    if message and words and section_id in own:
        # The Introduction and the Conclusion are written after the Discussion, which states the
        # main point first; given only its id, their writers copied its sentence and the
        # said-once rule refused it (I05 v3: the Introduction, twice, with a note).
        where += (
            f": {own[section_id]}, never the main point's own words, which are given in "
            "main_point_words so you can avoid them"
        )
    return {
        **({"main_point": message, "main_point_here": where} if message else {}),
        **(
            {"main_point_words": words}
            if words and (section_id == "limitations" or section_id in own)
            else {}
        ),
        "limits": limits,
        "limits_here": "each once, in the paragraph of its threat"
        if section_id == "limitations"
        else "none: the Limitations state each limit once; a sentence here that needs one names "
        "it in a few words and lists none of these ids",
    }


def main_point_elsewhere(
    section_id: str, paper: Paper, frame: Frame, once: dict[str, Any]
) -> list[tuple[str, str, bool]]:
    """The main point's words as a sentence said elsewhere (``said_again_problems``), for a
    section that may not say them again (``once``: ``said_once``) and is written before the
    Discussion, which says them. Nothing once the Discussion is written: it is read itself."""
    discussion = paper.section("discussion")
    words = once.get("main_point_words")
    if not words or section_id == "discussion" or (discussion and discussion.paragraphs):
        return []
    return [("main_point_words", reads(words, frame), False)]


def reviewed_by(section_id: str) -> list[dict[str, Any]]:
    """The reviewer's rubric of a section (``rubrics.SECTION_BLOCKS``): each block that scores it,
    with its criteria and what fails it, so the writer writes to what the review then scores
    (C01 v2: Limitations and the Conclusion failed criteria the writer was never shown)."""
    from logos_writing.rubrics import RUBRICS, SECTION_BLOCKS

    return [
        {
            "block": RUBRICS[block].title,
            "criteria": [{"weight": c.weight, "checks": c.check} for c in RUBRICS[block].criteria],
            "fails_if": list(RUBRICS[block].gates),
        }
        for block, _ in SECTION_BLOCKS.get(
            section_id, ((section_id, "evidence"),) if section_id in RUBRICS else ()
        )
        if block in RUBRICS
    ]


# ---------- the verifier, at two looks ----------
class Judge:
    """The verifier's two passes on the sentences it is given, a second look at each one
    refused, and no look at all at a sentence it has already judged in the same words. It reads
    them against the record (``record``: the sections code writes), as the paper's verifier
    does."""

    def __init__(self, ctx: RunContext, frame: Frame, record: list[WrittenSection]):
        self.ctx, self.frame = ctx, frame
        self.record = list(record)
        case = brief(frame.evidence, case_of(ctx))["case"]
        self.shared = verify.record(
            Paper(title="", abstract="", keywords=[], sections=self.record), frame, case
        )
        self.seen: dict[str, dict[str, Any]] = {}
        #: What was asked of a paragraph, in its words then, and not taken after every try, with
        #: why: the same asked of the same words is answered from here (``revise_paragraph``).
        self.not_taken: dict[tuple, list[str]] = {}
        self.calls = 0
        self.asked = 0

    def _look(self, items: list, tag: str) -> dict[str, dict[str, Any]]:
        """One look at ``items`` in one call of each pass: each one's check, why, and whether
        code's own rules refuse it (``ruled``)."""
        try:
            role = self.ctx.settings.verify_model_role
            follows, claims = verify._ask_batch(
                self.ctx, ask, items, self.shared, tag, role, frame=self.frame
            )
        except Exception as exc:  # noqa: BLE001 - an unanswered sentence is refused
            why = f"the verifier could not run: {exc}"[:200]
            return {i.sid: {"check": "pending", "why": [why]} for i in items}
        out: dict[str, dict[str, Any]] = {}
        for i in items:
            try:
                verify.judge(i, follows.get(i.sid), claims.get(i.sid), self.shared, self.frame)
                out[i.sid] = {"check": i.check, "why": list(i.why), "ruled": bool(i.ruled)}
            except Exception as exc:  # noqa: BLE001 - a broken check holds the sentence
                out[i.sid] = {
                    "check": "pending",
                    "why": [f"a check failed on it: {exc!r}"[:200]],
                }
        return out

    def _two_looks(self, items: list, call: int, part: int) -> dict[str, tuple[dict, dict | None]]:
        """A first look at a part of the sentences and, as soon as it ends, a second at those of
        them the model refused; a sentence code's own rules refuse, they refuse at any look. The
        second looks waited for the slowest part of the first (COIL run 600e28b6: a part of four
        sentences took 48 seconds, the others 8 to 20)."""
        first = self._look(items, f"free-judge-{call}-1-{part}")
        again = [
            i for i in items if first[i.sid]["check"] not in OK and not first[i.sid].get("ruled")
        ]
        second = self._look(again, f"free-judge-{call}-2-{part}") if again else {}
        return {i.sid: (first[i.sid], second.get(i.sid)) for i in items}

    def _judge(self, items: list) -> dict[str, dict[str, Any]]:
        new = list({i.text: i for i in items if i.text not in self.seen}.values())
        if new:
            self.ctx.checkpoint()
            self.calls += 1
            self.asked += len(new)
            settings = getattr(self.ctx, "settings", None)
            batch = getattr(settings, "verify_batch", 12)  # absent in a bare test host
            parts = even_parts(new, batch, verify.words_of)
            call = self.calls
            looks: dict[str, tuple[dict, dict | None]] = {}
            for got in side_by_side(
                self.ctx,
                [lambda p=p, k=k: self._two_looks(p, call, k) for k, p in enumerate(parts, 1)],
            ):
                looks |= got
            for i in new:
                one, two = looks[i.sid]
                passed = one if one["check"] in OK else two if two and two["check"] in OK else None
                self.seen[i.text] = {
                    "check": passed["check"] if passed else "refused",
                    "why": [] if passed else (two or one)["why"],
                    "looks": 2 if two else 1,
                    "first": one["check"],
                }
        return {i.sid: self.seen[i.text] for i in items}

    def known(self, paragraphs: list[DraftParagraph]) -> None:
        """Sentences that passed or stand in the researcher's words are not judged again."""
        for p in paragraphs:
            for s in p.sentences:
                if s.check in SETTLED:
                    self.seen.setdefault(
                        s.text, {"check": s.check, "why": [], "looks": 0, "first": s.check}
                    )

    def section(self, section: WrittenSection) -> dict[str, dict[str, Any]]:
        paper = Paper(title="", abstract="", keywords=[], sections=[*self.record, section])
        return self._judge(
            [i for i in verify._items(paper, self.frame) if i.section == section.section_id]
        )

    def abstract(self, text: str) -> dict[str, dict[str, Any]]:
        paper = Paper(title="", abstract=text, keywords=[], sections=self.record)
        self._judge([i for i in verify._items(paper, self.frame) if i.sid.startswith("abstract")])
        return {t: self.seen[t] for t in style.split_sentences(text) if t in self.seen}

    def checked(self, paragraphs: list[DraftParagraph]) -> list[DraftParagraph]:
        """The paragraphs with each sentence's check as judged."""
        return [
            p.model_copy(
                update={
                    "sentences": [
                        s.model_copy(
                            update={"check": self.seen.get(s.text, {}).get("check", s.check)}
                        )
                        for s in p.sentences
                    ]
                }
            )
            for p in paragraphs
        ]


def judge_of(ctx: RunContext, frame: Frame) -> Judge:
    """The judge of a step's later rewrites, one for the step while its comparison plan stands:
    a sentence is judged once in the same words, whichever round writes it again (COIL run
    fef1934e: one refused sentence went to the verifier in five rounds, two looks each time)."""
    from logos_writing.steps.common import record_sections

    plan = id(frame.synthesis)
    if plan not in frame.judges:
        record = record_sections(ctx, frame.evidence, frame.sources, frame.profile)
        frame.judges[plan] = Judge(ctx, frame, list(record.values()))
    return frame.judges[plan]


def refused_of(result: dict[str, dict]) -> dict[str, dict]:
    return {sid: r for sid, r in result.items() if r["check"] not in OK}


# ---------- the checks of the text, on the paper as it stands ----------
class Guard:
    """The stage's checks of the text (``faults``: ``edits.paper_faults`` of the run), asked what
    a section or an abstract adds to the faults of the paper around it. What a section must say
    is missing from an empty section too, so a fault that names the section is its own."""

    def __init__(self, faults: Faults):
        self.faults = faults

    @staticmethod
    def with_section(paper: Paper, section_id: str, paragraphs: list[DraftParagraph]) -> Paper:
        return paper.model_copy(
            update={
                "sections": [
                    s.model_copy(update={"paragraphs": paragraphs})
                    if s.section_id == section_id
                    else s
                    for s in paper.sections
                ]
            }
        )

    def section(self, paper: Paper, section_id: str, paragraphs: list[DraftParagraph]) -> list[str]:
        base = self.faults(self.with_section(paper, section_id, []))
        now = self.faults(self.with_section(paper, section_id, paragraphs))
        own = re.compile(rf"^(?:paragraph )?{re.escape(section_id)}[:\-]")
        return sorted((now - base) | Counter({f: n for f, n in now.items() if own.match(f)}))

    def abstract(self, paper: Paper, text: str) -> list[str]:
        base = self.faults(paper.model_copy(update={"abstract": ""}))
        now = self.faults(paper.model_copy(update={"abstract": text})) - base
        return sorted(f for f in now if READ_AS_FOUND not in f)


#: What the notes of the secondary analyses locked with the plan check, as the checks of one
#: analysis are named to the writer.
SECONDARY = "the planned secondary analyses"


def spreads_over_groups(pkg: Any) -> set[str]:
    """The analyses whose values are one metric over several groups (recall by course). Read from
    the unit of analysis alone, a secondary analysis under another condition and a description of
    the development rows were taken for spreads, each to be said "by its extremes": the Discussion
    of COIL run 7 gave two paragraphs to fourteen values the Results had printed."""
    metrics: dict[str, list[str | None]] = {}
    for d in pkg.results.descriptives:
        if d.analysis_id is not None:
            metrics.setdefault(d.analysis_id, []).append(d.metric_id)
    return {a for a, held in metrics.items() if len(held) > 1 and held[0] and len(set(held)) == 1}


def checks_of(frame: Frame, wanted: list[str]) -> list[str]:
    """The record's notes the Discussion weighs beside its findings, several in a sentence: each
    check of a confirmatory analysis the section's findings rest on (the same comparison made
    another way: ``A1-course``, ``A1-split``, an added analysis whose estimand is "A1 …"), each
    secondary analysis locked with the plan, and the spread of an exploratory analysis over
    groups of another unit than those analyses' (by course). An outside review of v143: the
    Discussion repeated H1, H2 and H4 and weighed none of the checks the record holds."""
    return list(checked_of(frame, wanted))


def checked_of(frame: Frame, wanted: list[str]) -> dict[str, str]:
    """``checks_of`` with, for each note, the confirmatory analysis it checks ("" for a spread
    over groups): the checks of one analysis are weighed together."""
    from logos_writing.argument import rested_on

    pkg = frame.evidence.pkg
    spec = pkg.protocol.specification
    rests: set[str] = set()
    for x in wanted:
        rested, _ = rested_on(frame.statements, [x])
        rests |= {re.sub(r"\.(ci|lo|hi)$", "", k) for k in rested}
    main = {a.analysis_id for a in spec.analyses if a.analysis_class == "confirmatory"} & rests
    if not main:
        return {}
    units = {a.unit_of_analysis for a in spec.analyses if a.analysis_id in main}
    by_id = {a.analysis_id: a for a in pkg.analyses()}
    of_descriptive = {d.descriptive_id: d.analysis_id for d in pkg.results.descriptives}
    spreads = spreads_over_groups(pkg)

    def target(key: str) -> str | None:
        base = key.split(".")[0]
        if base in main:
            return None
        for m in main:
            if base.startswith(f"{m}-"):
                return m
        a = by_id.get(base)
        head = (a.estimand or "").split(" ", 1)[0] if a is not None else ""
        if head in main:
            return head
        group = by_id.get(of_descriptive.get(base) or "")
        if group is None or group.analysis_class != "exploratory":
            return None
        if group.analysis_id in spreads:
            return "" if group.unit_of_analysis not in units else None
        return SECONDARY if getattr(group, "secondary", False) else None

    out: dict[str, str] = {}
    for sid, st in frame.statements.items():
        if sid in wanted or st.type != "note" or not st.keys:
            continue
        hit = next((t for k in st.keys if (t := target(k)) is not None), None)
        if hit is not None:
            out[sid] = hit
    return out


#: How many sentences the checks of one analysis may take: they are weighed together.
CHECK_SENTENCES = 2


def checks_together_problems(
    paragraphs: list[DraftParagraph], checked: dict[str, str]
) -> list[str]:
    """The checks of one planned analysis said a sentence each read as a list (v142pf7
    Discussion: six short sentences, one per check): they are weighed together, in one or two
    sentences that say how far the finding held under them."""
    by_target: dict[str, list[str]] = {}
    for p in paragraphs:
        for n, s in enumerate(p.sentences, start=1):
            for t in dict.fromkeys(checked[x] for x in s.statements if checked.get(x)):
                by_target.setdefault(t, []).append(f"{p.paragraph_id}.s{n}")
    return [
        f"{', '.join(where)} weigh the checks of {t} a sentence each: weigh them together in "
        f"at most {CHECK_SENTENCES} sentences, saying how far the finding held under them"
        for t, where in by_target.items()
        if len(where) > CHECK_SENTENCES
    ]


def spread_said_problems(
    paragraphs: list[DraftParagraph], checked: dict[str, str], frame: Frame
) -> list[str]:
    """A spread over groups is said by its extremes: a sentence that carries it and prints none
    of its values only lists it (v142pf8 Discussion: the courses' recall, 0.000 to 0.666, folded
    into a sentence on other checks)."""
    out = []
    for p in paragraphs:
        for n, s in enumerate(p.sentences, start=1):
            printed = {k for k, _ in token_keys(s.text)}
            for x in s.statements:
                if checked.get(x) == "" and not printed & set(frame.statements[x].keys):
                    out.append(
                        f"{p.paragraph_id}.s{n} carries {x} but prints none of its values: say "
                        "the spread by its extremes, by their marks"
                    )
    return out


def arguments_of(ctx: RunContext, wanted: list[str]) -> list[dict[str, Any]]:
    """The locked argument of each claim among ``wanted``, from the frozen graph's cards: what
    the reasoning built, for the writer to argue rather than rebuild (an outside review of
    v142: the Discussion reported its claims and caveats, not why the claims hold)."""
    from logos_writing.steps.common import FROZEN

    if not ctx.exists("evaluate", FROZEN):
        return []
    cards = ctx.read_json("evaluate", FROZEN).get("cards") or []
    return [
        {
            "claim": c["claim_id"],
            "grounds": c.get("data") or [],
            **({"warrant": c["warrant"]} if c.get("warrant") else {}),
            "qualifier": c.get("main_qualifier") or c.get("qualifier") or "",
            **({"rebuttals": c["rebuttals"]} if c.get("rebuttals") else {}),
        }
        for c in cards
        if c.get("claim_id") in wanted
    ]


#: Words in a row a sentence may share with a warrant before it reads as the warrant copied.
WARRANT_RUN = 5


def warrant_copy_problems(
    paragraphs: list[DraftParagraph], arguments: list[dict[str, Any]]
) -> list[str]:
    """A sentence that says a claim's warrant in the warrant's own general words (v143: “We
    assume that an evaluated result addressing the decision's outcome and setting can inform …”,
    the Toulmin card's words): the warrant is the reasoning, said through this study."""

    def runs(text: str) -> set[tuple[str, ...]]:
        words = re.findall(r"[a-z0-9]+", style.plain(text).lower())
        return {tuple(words[i : i + WARRANT_RUN]) for i in range(len(words) - WARRANT_RUN + 1)}

    warrants = [(a["claim"], runs(a["warrant"])) for a in arguments if a.get("warrant")]
    out = []
    for p in paragraphs:
        for n, s in enumerate(p.sentences, start=1):
            mine = runs(s.text)
            for claim, theirs in warrants:
                if mine & theirs:
                    out.append(
                        f"{p.paragraph_id}.s{n} says the warrant of {claim} in its general words "
                        f"(“{' '.join(sorted(mine & theirs)[0])}”): say why the grounds support "
                        "the claim through this study (what the comparison held the same, what "
                        "the measure is to the decision), not the warrant's general rule"
                    )
                    break
    return out


def rounds_task(given: dict[str, Any], kind: str, this_round: str, **asked: Any) -> dict[str, Any]:
    """The task of a round after the first: what the first was given, unchanged and first, then
    what this round adds and how to use it (``this_round``). The writer's system prompt stays the
    one of the first call, so the provider reuses the whole repeated beginning."""
    return {**given, **asked, "kind": kind, "this_round": this_round.strip()}


def shown(out: Any) -> dict[str, Any]:
    """A writing as its writer is shown it again."""
    return numbered(out) if isinstance(out, FreeSection) else out.model_dump(mode="json")


def kept_of(out: Any):
    """What fills the paragraphs an answer to ``out`` keeps: those of the answer before it in
    the same call, or of ``out`` for the first. None for a writing given whole every time."""
    if not isinstance(out, FreeSection):
        return None
    return lambda answer, before: fill_kept(answer, before if before is not None else out)


def mended(ctx: RunContext, name: str, system: str, out: Any, left: list[str], check) -> tuple:
    """What a writing still breaks after its tries goes back with the writing itself, to be
    mended where it is named (at most ``MEND_ROUNDS`` times)."""
    for n in range(1, MEND_ROUNDS + 1):
        if not left:
            break
        again, again_left = ask(
            ctx,
            f"{name}-mend-{n}",
            role="stage",
            system=system + MEND,
            task={"kind": "mend", "written": shown(out), "refused": left},
            schema=type(out),
            check=check,
            whole=kept_of(out),
        )
        if len(again_left) <= len(left):
            out, left = again, again_left
    return out, left


def against_notes(
    ctx: RunContext, name: str, notes: list[str], listing: dict[str, str], frame: Frame
) -> dict[str, dict]:
    """The sentences (by id) a reader finds go against the researcher's notes, as refusals."""
    if not notes or not listing:
        return {}
    read, _ = ask(
        ctx,
        name,
        role="review",
        system=NOTES_READER,
        task={
            "kind": "notes_read",
            "notes": notes,
            "sentences": [reads(t, frame) for t in listing.values()],
        },
        schema=NotesRead,
        check=lambda r, final: [],
    )
    by_text = {reads(t, frame): sid for sid, t in listing.items()}
    return {
        by_text[x.sentence]: {
            "check": "refused",
            "why": [f"against the researcher's note “{x.note}”: {x.why}"],
        }
        for x in read.not_followed
        if x.sentence in by_text
    }


@dataclass
class Written:
    """A section written free: its paragraphs, what is left open, and what was done."""

    section: WrittenSection
    left: list[str]
    report: dict[str, Any] = field(default_factory=dict)


def asked_marks(finding: str, frame: Frame) -> list[str]:
    """The marks of the values a finding gives by number ("state the gain with its estimate,
    +0.115, 95% interval [0.097, 0.134]"): the revision may print them, as code renders them
    (v144: the Introduction's preview kept no number, its mark refused as not in the facts). With
    them, the level of an interval it asks for ("95% interval {{A3.ci}}")."""
    out = re.findall(r"\b(\d+(?:\.\d+)?%) (?:confidence )?intervals?\b", finding)
    for key, entry in frame.ledger.items():
        if entry.kind not in ("estimate", "interval", "share", "number"):
            continue
        shown = printed(frame.ledger, key).lstrip("+−-").strip("[]")
        if len(shown) >= 4 and shown in finding:
            out.append(f"{{{{{key}}}}}")
    return out


def asked_sources(finding: str, frame: Frame) -> list[Source]:
    """The paper's sources a finding names, by mark or by first author and year ("set the result
    beside van den Goorbergh et al. (2022)"). A paragraph could be cited to no study it did not
    already cite, so the nearest study was written in without its mark, and the verifier, given
    no source, refused the sentence on every try (runs 7ba7d8cc and 4d857d45)."""
    marked = set(cite_keys(finding))

    def named(s: Source) -> bool:
        family = (s.authors[0] if s.authors else "").split(",")[0].strip()
        if not family or not s.year:
            return False
        others = r"(?:\s+et\s+al\.|\s+and\s+[^\s(]+)?"
        return bool(re.search(rf"\b{re.escape(family)}{others},?\s*\(?{s.year}\b", finding, re.I))

    return [s for s in frame.sources if s.key and (s.key in marked or named(s))]


def allowed_by(problem: str, allow: frozenset[str]) -> bool:
    """A refusal of an edit that what it answers asks for itself: a name or a mark it asks to be
    added (… is not in the facts) or replaced (… is missing). A citation bracket made of keys the
    paragraph cites (``@key`` in ``allow``) may lose keys or be split: a finding that a citation
    is given to the wrong source is answered by citing it where it belongs (v144: 3 of the
    researcher's 7 findings were refused for a bracket not kept whole), and the judge reads the
    sentence it then supports."""
    bracket = re.match(r"(\[@[^\]]*\]) (?:is missing|is not in the facts)", problem)
    if bracket and (keys := cite_keys(bracket[1])) and all(f"@{k}" in allow for k in keys):
        return True
    return any(
        problem.startswith(
            (f"“{name}” is not in the facts", f"{name} is not in the facts", f"{name} is missing")
        )
        for name in allow
    )


def edited(
    ctx: RunContext,
    frame: Frame,
    heading: str,
    paragraphs: list[DraftParagraph],
    rules: list[dict[str, Any]],
    name: str,
    allow: frozenset[str] = frozenset(),
    findings: Sequence[dict[str, str]] = (),
    held: dict[str, dict[str, str]] | None = None,
    refused: bool = False,
) -> tuple[list[DraftParagraph], list[str]]:
    """Each paragraph said again for its reader under ``rules``; an edit is kept when the
    paragraph carries what it carried and every sentence is still true to the record. A sentence
    code wrote is fixed. ``allow``: names and marks the edit may write though the paragraph did
    not hold them (what a finding it answers asks to be added). ``findings``: what the
    researcher asks of the paragraph, carried out before any rule: an edit that leaves out a
    wording they gave goes back, and on the last try stands with what it did carry out.
    ``held``: what a sentence they ask for is said from: the ``record`` and the paper's
    ``statements``, by id. ``refused``: the verifier refused words
    of the last revision, so the wordings they gave are not asked for word by word again.
    Returns the paragraphs and what became of each."""
    from logos_writing.steps.reader import _marks

    terms = glossary(frame.evidence.pkg)["terms"]
    section = "\n\n".join(" ".join(reads(s.text, frame) for s in p.sentences) for p in paragraphs)

    claims = {
        x: st.approved_text or st.text
        for x, st in frame.statements.items()
        if st.type in ("conclusion", "implication")
    }

    def one(p: DraftParagraph) -> tuple[DraftParagraph, str]:
        fixed = {n for n, x in enumerate(p.sentences, start=1) if x.origin == "code"}

        def check(out: EditedParagraph, final: bool) -> list[str]:
            problems = [x for x in form_problems(p, fixed, out) if not allowed_by(x, allow)]
            # after its form is read: a mend is code's change, not the editor's
            mend_edit(out, frame)
            problems += [
                f"rests_on names {x}, which `statements` does not hold"
                for e in out.sentences
                for x in getattr(e, "rests_on", ())
                if x not in (held or {}).get("statements", {})
            ]
            new = said_by_one(p, edited_paragraph(p, out), claims)
            problems = problems or paragraph_truth(new, frame)
            if problems or final or refused:
                return problems
            return [x for f in findings for x in not_carried_out(f["ask"], p.text, new.text)]

        out, left = ask(
            ctx,
            f"{name}-{p.paragraph_id}",
            role="stage",
            system=system_for(heading, findings=bool(findings)),
            task=editor_task(
                heading, p, fixed, section, "", _marks(p, frame), rules, terms, findings, held
            ),
            schema=ParagraphOnFindings if findings else EditedParagraph,
            check=check,
        )
        if left:
            return p, f"kept as written: {left[0][:200]}"
        new = tidied([said_by_one(p, edited_paragraph(p, out), claims)])[0]
        same = [s.text for s in new.sentences] == [s.text for s in p.sentences]
        return (p if same else new), "unchanged" if same else "edited"

    done = side_by_side(ctx, [lambda p=p: one(p) for p in paragraphs])
    return [p for p, _ in done], [why for _, why in done]


# ---------- a section ----------
def written_after(paper: Paper, section_id: str) -> list[WrittenSection]:
    """The sections already written that the paper prints after ``section_id``: what the writer
    is shown so as not to say it again. The checks hold a section to every other section
    written (``claim_repeat_problems``), the later ones too."""
    order = [s.section_id for s in paper.sections]
    here = order.index(section_id)
    return [s for s in paper.sections[here + 1 :] if s.paragraphs]


def length_of(section_id: str, paper: Paper, frame: Frame) -> dict[str, Any]:
    """The words the writer is told: the section's usual range, the paper's, and what the other
    sections already written hold. The checks hold a section short of its range as a note
    (``section_short_notes``) and the paper to its range at the gate on the whole; a writer told
    neither wrote the C01 Related work in 127 words and the paper in 1430 of its 2300."""
    usual = section_words(section_id, 0, frame)
    written = sum(
        style.words(p.text)
        for s in paper.sections
        if s.section_id != section_id
        for p in s.paragraphs
    )
    still = [
        x.heading
        for x in frame.profile.sections
        if x.required
        and x.section_id != section_id
        and not ((got := paper.section(x.section_id)) and got.paragraphs)
    ]
    return {
        **({"section_words": list(usual)} if usual else {}),
        "paper_words": list(frame.profile.total_words),
        "paper_words_written": written,
        **({"sections_still_to_write": still} if still else {}),
    }


#: What stands, in a statement a section's writer is given, for a value the section does not
#: print.
REPORTED_ELSEWHERE = "[a value the Results report]"


def without_values(text: str, section_id: str, allowed: set[str] | None, frame: Frame) -> str:
    """A statement's words with each value the section may not print said to be reported in the
    Results, in place of its mark. The Introduction's writer was given the main point with four
    marks and told it might print them; the check refused all four in three answers running
    (COIL run 52a0fa62). ``allowed``: ``section_printable``."""

    def shown(m: re.Match[str]) -> str:
        entry = frame.ledger.get(m[1])
        if entry is None or entry.kind not in VALUE_KINDS or allowed is None:
            return m[0]
        if section_id not in NAMED_ONLY and re.sub(r"\.(ci|lo|hi)$", "", m[1]) in allowed:
            return m[0]
        return REPORTED_ELSEWHERE

    return TOKEN.sub(shown, text or "")


def named_here(
    statements: list[dict[str, Any]], section_id: str, allowed: set[str] | None, frame: Frame
) -> list[dict[str, Any]]:
    """The statements as a section's writer is given them (``without_values``)."""
    return [
        s
        | {
            k: without_values(s[k], section_id, allowed, frame)
            for k in ("text", "approved_text")
            if s.get(k)
        }
        for s in statements
    ]


def write_section(
    ctx: RunContext,
    frame: Frame,
    section_id: str,
    heading: str,
    contracts: list[ParagraphContract],
    paper: Paper,
    judge: Judge,
    guard: Guard,
    notes: list[str] = (),
    first: Callable[[WrittenSection], None] | None = None,
) -> Written:
    """The section written free from its plan's statements, held to the stage's checks while it
    is written, judged at two looks, answered by its writer, and edited for its reader.
    ``paper``: the paper as it stands, with this section at its place (its paragraphs are not
    read); ``notes``: the researcher's and the editor's notes for it; ``first``: who is given its
    first writing, before it is judged."""
    notes = [n for n in notes if n]
    wanted = list(
        dict.fromkeys(x for c in contracts for x in c.statements if x in frame.statements)
    )
    wanted = with_same_data(frame, wanted)
    obligations = list(dict.fromkeys(o for c in contracts for o in c.obligations))
    moves = list(dict.fromkeys(m for c in contracts for m in c.moves))
    guide = guide_of(ctx, section_id, moves, frame.profile.review_in_introduction)
    terms = glossary(frame.evidence.pkg)["terms"]
    cited = {k for x in wanted for k in frame.statements[x].sources} | {
        k for c in contracts for k in c.cites
    }
    spans: dict[str, list[str]] = {}
    for x in source_spans(frame.sources):
        if x["source"] in cited:
            spans.setdefault(x["source"], []).append(x["text"])
    order = [s.section_id for s in paper.sections]
    here = order.index(section_id)
    bounds = {k: frame.bounds_of([k]) for k in sorted(cited)}
    allowed = section_printable(section_id, wanted, obligations, frame)
    weighs = checks_of(frame, wanted) if section_id == "discussion" else []
    # What the sections already written say, as the paper prints it.
    written_elsewhere = [
        (f"{p.paragraph_id}.s{n}", reads(s.text, frame), frame.trusted(s))
        for sec in paper.sections
        if sec.section_id != section_id
        for p in sec.paragraphs
        for n, s in enumerate(p.sentences, start=1)
    ]
    # The Discussion states the main point in about its approved words. Written at the same time
    # as this section it cannot be read yet, so its words stand in for it.
    once = said_once(section_id, frame)
    written_elsewhere += main_point_elsewhere(section_id, paper, frame, once)
    # Every section already written that the paper prints after this one: the Introduction is
    # written after the Results, Discussion and Limitations, and the checks hold it to what they
    # say (``claim_repeat_problems``), so the writer is shown what they say too (C01: the
    # Introduction, shown none of them, said the Discussion's claim again in its words three
    # times over).
    after = written_after(paper, section_id)
    length = length_of(section_id, paper, frame)
    # The supplement is printed at signoff, which reads what this module writes.
    from .steps.signoff import supplement_tables

    tables = supplement_tables(ctx, frame)
    # What every section is given the same way comes first, and the section's own after it: the
    # provider reuses a prompt's longest repeated beginning, so the sections and the rounds of one
    # section share theirs (``rounds_task``).
    given = {
        "study": brief(frame.evidence, case_of(ctx)),
        "ledger": writing_ledger(frame),
        "readings": [
            {"measured": seen, "read_as": read}
            for seen, read in flag_readings(frame.evidence.pkg).values()
        ],
        "supplementary_tables": tables,
        "key_terms": frame.key_terms,
        "terms": terms,
        "section": {"heading": heading},
        "before": [
            {"heading": s.heading, "text": "\n\n".join(reads(p.text, frame) for p in s.paragraphs)}
            for s in paper.sections[:here]
            if s.paragraphs
        ],
        "statements": named_here(
            statements_brief({x: frame.statements[x] for x in wanted}), section_id, allowed, frame
        ),
        **(
            {"checks": statements_brief({x: frame.statements[x] for x in weighs})} if weighs else {}
        ),
        "sources": [
            {
                "key": s.key,
                "authors": short_authors(s),
                "year": s.year,
                "title": s.title,
                "states": spans.get(s.key, []),
            }
            for s in frame.sources
            if s.key in cited
        ],
        **(
            {"comparison_bounds": {k: v for k, v in bounds.items() if v}}
            if any(bounds.values())
            else {}
        ),
        **({"arguments": argued} if (argued := arguments_of(ctx, wanted)) else {}),
        "defined_before": sorted(defined_before(section_id, frame)),
        "moves": guide["moves"],
        "rules": guide["draft"],
        **(
            {"values_this_section_may_print": [] if section_id in NAMED_ONLY else sorted(allowed)}
            if allowed is not None
            else {}
        ),
        **({"must_print": must} if (must := values_to_print(section_id, frame)) else {}),
        **(
            {
                "after": [
                    {
                        "heading": x.heading,
                        "text": "\n\n".join(reads(q.text, frame) for q in x.paragraphs),
                    }
                    for x in after
                ]
            }
            if after
            else {}
        ),
        **({"length": length} if length else {}),
        **({"reviewed_by": scored} if (scored := reviewed_by(section_id)) else {}),
        "said_once": {
            k: without_values(v, section_id, allowed, frame) if k == "main_point_words" else v
            for k, v in once.items()
        },
        **({"leads": leads} if section_id in LEAD_SECTIONS and (leads := leads_of(frame)) else {}),
        "paper_sections": [x.heading for x in frame.profile.sections],
        **({"researcher_notes": notes} if notes else {}),
    }
    held: dict[str, Any] = {"written": None, "suggested": False}

    def placed(paragraphs: list[DraftParagraph]) -> WrittenSection:
        return WrittenSection(section_id=section_id, heading=heading, paragraphs=paragraphs)

    def found_by_guard(paragraphs: list[DraftParagraph]) -> list[str]:
        return guard.section(paper, section_id, paragraphs)

    def problems(o: FreeSection, final: bool) -> list[str]:
        """The frame's faults, and, while the writer has tries, the guide's suggestions: on the
        last try only the frame's faults stay, so a suggestion never counts against the
        writing. What code can mend in the marks is mended first, in the answer kept. The
        suggestions go back once in the section: after that an answer is sent back only for the
        frame's faults, so suggestions alone never spend more than one try."""
        mend_answer(o, frame)
        for text in point_to_tables(o, section_id, paper, frame):
            # Code's own sentence, of a table code prints: nothing for the verifier to weigh.
            judge.seen[text] = {"check": "template", "why": [], "looks": 0, "first": "template"}
        found = frame_problems(o)
        if final or held["suggested"]:
            return found
        suggested = [x for x in style_problems(o) if x not in found]
        held["suggested"] = bool(suggested)
        return list(dict.fromkeys(found + suggested))

    def frame_problems(o: FreeSection) -> list[str]:
        found = draft_problems(o, wanted, set(guide["steps"]), frame, section_id, obligations)
        paragraphs = as_paragraphs(section_id, o)
        if held["written"] is not None and len(paragraphs) > len(held["written"]):
            # An answer to refused sentences does not divide the section further.
            found.append(
                f"the section had {len(held['written'])} paragraphs and now has {len(paragraphs)}: "
                "an answer does not divide a paragraph"
            )
        # A source's words copied (eight or more in a row): the desk sends the paper back for
        # it (v144: twelve words of a source in the Introduction), so the writer is told now.
        found += copied(
            overlaps(
                Paper(title="", abstract="", keywords=[], sections=[placed(paragraphs)]),
                list(frame.sources) + list(frame.candidates),
                frame.terms,
            )
        )
        return list(dict.fromkeys(found + found_by_guard(paragraphs)[:TOLD]))

    def style_problems(o: FreeSection) -> list[str]:
        paragraphs = as_paragraphs(section_id, o)
        found = section_style_problems(
            section_id,
            [
                (f"{p.paragraph_id}.s{n}", s.text, s.statements)
                for p in paragraphs
                for n, s in enumerate(p.sentences, start=1)
            ],
            frame,
        )
        found += warrant_copy_problems(paragraphs, argued)
        found += said_again_problems(
            section_id,
            [
                (f"{p.paragraph_id}.s{n}", reads(s.text, frame))
                for p in paragraphs
                for n, s in enumerate(p.sentences, start=1)
            ],
            written_elsewhere,
            {
                f"{p.paragraph_id}.s{n}"
                for p in paragraphs
                for n, s in enumerate(p.sentences, start=1)
                if any(k in frame.ledger for k, _ in token_keys(s.text))
            },
        )
        said = {x for p in paragraphs for s in p.sentences for x in s.statements}
        checked = checked_of(frame, wanted) if weighs else {}
        found += checks_together_problems(paragraphs, checked)
        found += spread_said_problems(paragraphs, checked, frame)
        unweighed = [x for x in weighs if x not in said]
        if unweighed:
            # v142pf5: given as optional, the checks were left out but one.
            found.append(
                f"no sentence weighs {unweighed} of `checks`: weigh each, several in one "
                "sentence where they bear on the finding the same way"
            )
        return list(dict.fromkeys(found))

    system = WRITER + (NOTE_RULE if notes else "")
    out, left = ask(
        ctx,
        f"free-{section_id}",
        role="stage",
        system=system,
        task={**given, "kind": "free_section"},
        schema=FreeSection,
        check=problems,
        whole=fill_kept,
    )
    out, left = mended(ctx, f"free-{section_id}", system, out, left, problems)
    if first is not None:
        first(placed(as_paragraphs(section_id, out)))

    def all_refused(paragraphs: list[DraftParagraph]) -> tuple[dict, dict, int]:
        result = judge.section(placed(paragraphs))
        listing = {
            f"{p.paragraph_id}.s{n}": s.text
            for p in paragraphs
            for n, s in enumerate(p.sentences, start=1)
        }
        noted = against_notes(ctx, f"free-{section_id}-notes", notes, listing, frame)
        return {**refused_of(result), **noted}, result, len(noted)

    paragraphs = as_paragraphs(section_id, out)
    first_draft = [[reads(s.text, frame) for s in p.sentences] for p in paragraphs]
    refused, result, noted = all_refused(paragraphs)
    rounds = [
        {
            "round": "draft",
            "sentences": len(result),
            "refused at one look": sum(r["first"] not in OK for r in result.values()),
            "refused at both": len(refused) - noted,
            "against a note": noted,
            "faults left": len(left),
        }
    ]
    for name, more in (("answer", ANSWER), ("final", FINAL)):
        if not refused:
            break
        by_sid = {
            f"{p.paragraph_id}.s{n}": s
            for p in paragraphs
            for n, s in enumerate(p.sentences, start=1)
        }
        place = {p.paragraph_id: n for n, p in enumerate(paragraphs, start=1)}
        held["written"] = paragraphs
        again, left_again = ask(
            ctx,
            f"free-{section_id}-{name}",
            role="stage",
            system=system,
            task=rounds_task(
                given,
                name,
                more,
                written=numbered(out),
                not_following=[
                    {
                        "paragraph": place[sid.rsplit(".s", 1)[0]],
                        "sentence": by_sid[sid].text,
                        "why": r["why"],
                    }
                    for sid, r in refused.items()
                    if sid in by_sid
                ],
            ),
            schema=FreeSection,
            check=problems,
            whole=kept_of(out),
        )
        again, left_again = mended(
            ctx, f"free-{section_id}-{name}", system, again, left_again, problems
        )
        if len(left_again) <= len(left):
            out, left = again, left_again
        paragraphs = as_paragraphs(section_id, out)
        refused, result, noted = all_refused(paragraphs)
        rounds.append(
            {
                "round": name,
                "sentences": len(result),
                "refused at both": len(refused) - noted,
                "against a note": noted,
                "faults left": len(left),
            }
        )
    # A sentence still refused gives way to the approved words of the statements only it carried
    # (true by the researcher's lock), or goes when it carried none; never where the checks then
    # find a fault the section did not have. One that alone carries a statement with no approved
    # words stays as written and is reported, for the researcher to rule on.
    replaced, taken_out, kept_refused = [], [], []
    if refused:
        base = Counter(found_by_guard(paragraphs))
        for sid, r in refused.items():
            pid, n = sid.rsplit(".s", 1)
            p = next((x for x in paragraphs if x.paragraph_id == pid), None)
            s = p.sentences[int(n) - 1] if p is not None and int(n) <= len(p.sentences) else None
            if s is None:
                continue
            others = {x for t in p.sentences if t is not s for x in t.statements}
            only = [x for x in s.statements if x in frame.statements and x not in others]
            entry = {"paragraph": pid, "sentence": reads(s.text, frame), "why": r["why"]}
            if any(not frame.statements[x].approved_text for x in only):
                kept_refused.append(entry)
                continue
            put = [
                Sentence(
                    text=frame.statements[x].approved_text,
                    role=s.role,
                    statements=[x],
                    check="template",
                )
                for x in only
            ]
            new_sentences = [y for t in p.sentences for y in (put if t is s else [t])]
            if not new_sentences:
                kept_refused.append(entry)
                continue
            candidate = [
                x.model_copy(update={"sentences": new_sentences}) if x.paragraph_id == pid else x
                for x in paragraphs
            ]
            if Counter(found_by_guard(candidate)) - base:
                kept_refused.append(entry)
                continue
            paragraphs = candidate
            (replaced if put else taken_out).append(entry)
            for t in put:
                judge.seen[t.text] = {
                    "check": "template",
                    "why": [],
                    "looks": 0,
                    "first": "template",
                }
    checked = paragraphs
    # The reader: each paragraph edited as the checks left it; an edit with a refused sentence,
    # or one the checks find a fault in, is not kept.
    new, became = edited(ctx, frame, heading, checked, guide["edit"], f"free-edit-{section_id}")
    result = judge.section(placed(new))
    final = list(new)
    for n, (p, was) in enumerate(zip(new, checked, strict=True)):
        if [x.text for x in p.sentences] == [x.text for x in was.sentences]:
            continue
        bad = [
            r
            for sid, r in result.items()
            if sid.rsplit(".s", 1)[0] == p.paragraph_id and r["check"] not in OK
        ]
        if bad:
            final[n] = was
            became[n] = f"edit not kept, a sentence was refused: {str(bad[0]['why'])[:200]}"
    base = Counter(found_by_guard(checked))
    for n, (p, was) in enumerate(zip(list(final), checked, strict=True)):
        if p is was:
            continue
        trial = [p if i == n else (final[i] if i < n else checked[i]) for i in range(len(checked))]
        worse = Counter(found_by_guard(trial)) - base
        if worse:
            final[n] = was
            became[n] = f"edit not kept, the checks found: {next(iter(worse))[:200]}"
    final = judge.checked(final)
    # What the writer's rounds still leave is mended where it is: each paragraph the checks
    # name is said again on what they find, as a later step's finding is, and a version that
    # adds a fault or a refused sentence is not taken. The free writing stays the paper's, and
    # the planned one is written beside it only for a fault still there (v144: the Discussion
    # built again three times, 19 minutes each, for faults its writer had been told of).
    if left:
        final, left = mended_in_place(
            ctx, frame, paper, section_id, final, out, problems, judge, placed
        )
    left = [
        *left,
        *(f"{REFUSED}: “{x['sentence']}”: " + "; ".join(x["why"])[:300] for x in kept_refused),
    ]
    return Written(
        section=placed(final),
        left=list(dict.fromkeys(left)),
        report={
            "rounds": rounds,
            "first_draft": first_draft,
            "replaced_by_approved_words": replaced,
            "taken_out": taken_out,
            "kept_though_refused": kept_refused,
            "edit": became,
            "rules_on_trial": guide.get("tried", []),
            "judged": {"sentences": judge.asked, "rounds": judge.calls},
        },
    )


def mended_in_place(
    ctx: RunContext,
    frame: Frame,
    paper: Paper,
    section_id: str,
    paragraphs: list[DraftParagraph],
    out: FreeSection,
    problems: Callable[[FreeSection, bool], list[str]],
    judge: Judge,
    placed: Callable[[list[DraftParagraph]], WrittenSection],
) -> tuple[list[DraftParagraph], list[str]]:
    """The section's paragraphs with each one the checks name said again on what they find
    (``revise_paragraph``), and what the checks still find. A fault names its paragraph by id,
    as the checks write it; one naming none stays as it is."""
    steps = {
        p.paragraph_id: para.steps
        for p, para in zip(as_paragraphs(section_id, out), out.paragraphs, strict=True)
    }
    first = next(iter(steps.values()))

    def faults(ps: list[DraftParagraph]) -> list[str]:
        return problems(
            FreeSection(
                paragraphs=[
                    Para(
                        steps=steps.get(p.paragraph_id) or first,
                        sentences=[Said(text=x.text, statements=x.statements) for x in p.sentences],
                    )
                    for p in ps
                ]
            ),
            True,
        )

    found = faults(paragraphs)
    paragraphs = list(paragraphs)
    for n, para in enumerate(list(paragraphs)):
        mine = re.compile(rf"(?<![\w-]){re.escape(para.paragraph_id)}(?![0-9])")
        named = [f for f in found if mine.search(f)]
        if not named:
            continue
        here = paper.model_copy(
            update={
                "sections": [
                    placed(paragraphs) if x.section_id == section_id else x for x in paper.sections
                ]
            }
        )

        def held(new: DraftParagraph, n: int = n, before: list[str] = found) -> str | None:
            worse = [
                f for f in faults([*paragraphs[:n], new, *paragraphs[n + 1 :]]) if f not in before
            ]
            return worse[0] if worse else None

        paragraphs[n], _ = revise_paragraph(
            ctx,
            frame,
            here,
            para,
            named,
            f"free-{section_id}-fix-{para.paragraph_id}",
            guard=held,
            judge=judge,
        )
        found = faults(paragraphs)
    return paragraphs, found


def with_same_data(frame: Frame, wanted: list[str]) -> list[str]:
    """``wanted`` with, after each comparison with a study on this study's own dataset, the
    record's statement that their agreement is not independent evidence: code knows the shared
    dataset from the synthesis plan, so the caveat never rests on the debate raising it (an
    outside review of v144: said in v142's paper, lost in v144's)."""
    from logos_writing.argument import Statement

    same = set(verify.same_data_keys(frame))
    by_key = {s.key: s for s in frame.sources}
    out: list[str] = []
    for x in wanted:
        out.append(x)
        st = frame.statements.get(x)
        if st is None or st.type != "comparison":
            continue
        for key in st.sources:
            if key not in same:
                continue
            sid = f"ACK-{key}.same-data"
            if sid not in frame.statements:
                who = short_authors(by_key[key]) if key in by_key else key
                text = (
                    f"{who} analysed the same dataset as this study; {verify.SAME_DATA[0].lower()}"
                    f"{verify.SAME_DATA[1:]}"
                )
                frame.statements[sid] = Statement(
                    statement_id=sid,
                    type="acknowledgment",
                    status="established",
                    text=text,
                    sources=[key],
                    links_from=[x],
                    approved_text=text,
                    approved_by="record",
                )
            if sid not in out and sid not in wanted:
                out.append(sid)
    return out


# ---------- a paragraph a later step finds a fault in ----------
#: How often a revision for the researcher's findings is written again: it adds to the paragraph,
#: so it meets the verifier with sentences of its own.
MORE_TRIES_FINDINGS = 2
KEEP_PASSED = "These sentences of that revision passed: write them again word for word: "
REFUSED_WORDS = (
    " Words that were refused do not stand, even where a finding gives them: say that part as "
    "`record` or `statements` holds it, naming the statement in `rests_on`, or leave out only "
    "that part, and keep all else the finding asks. A sentence that would then tell the reader "
    "nothing found is left out."
)


def revise_paragraph(
    ctx: RunContext,
    frame: Frame,
    paper: Paper,
    para: DraftParagraph,
    problems: list[str],
    name: str,
    guard: Callable[[DraftParagraph], str | None] | None = None,
    judge: Judge | None = None,
    rulings: dict[str, str] | None = None,
    findings: Sequence[dict[str, str]] = (),
) -> tuple[DraftParagraph, list[str]]:
    """A paragraph written free, said again on what a later step found in it (``problems``: a
    reader's finding, a reviewer's issue, a fault of the paper's checks), as its own editor:
    the findings first, then the bank's rules of the sentence and the word. The revision is
    kept when every sentence is true to the record, no sentence that changed is refused at two
    looks (save one the researcher ruled on, in those words: ``rulings``) and ``guard`` finds
    nothing it would not take. A revision that is not taken is written once more, told why
    (v143: 7 of the researcher's 11 findings were dropped at the first refusal); what fails
    again leaves the paragraph as it was, and why is returned. ``findings``: what the researcher
    asks of it, which may add to what the paragraph says (``reader_edit.FINDINGS``).

    What was asked of these very words before in the step, and refused by the reader who checks
    or left unchanged on every try, is not asked again: why is returned at once, and the finding
    stays open."""
    judge = judge or judge_of(ctx, frame)
    asked = (tuple(x.text for x in para.sentences), frozenset(map(what_is_asked, problems)))
    if not findings and not rulings and asked in judge.not_taken:
        return para, judge.not_taken[asked]
    new, why = _revised_once(
        ctx, frame, paper, para, problems, name, guard, judge, rulings, findings
    )
    if not why:
        return new, why
    for k in range(1, MORE_TRIES_FINDINGS + 1 if findings else 2):
        told = [
            *problems,
            f"Your last revision of this paragraph was not taken: {why[0]}. Revise it again so "
            "that it answers the findings above and keeps that rule."
            + (REFUSED_WORDS if findings else "")
            + " ".join(["", *why[1:]]),
        ]
        again = f"{name}-again" if k == 1 else f"{name}-again-{k}"
        new, why = _revised_once(
            ctx,
            frame,
            paper,
            para,
            told,
            again,
            guard,
            judge,
            rulings,
            findings,
            "was refused" in why[0],
        )
        if not why:
            return new, why
    if "a sentence was refused" in why[0] or ": not revised: unchanged" in why[0]:
        # A refusal for what the rest of the paper holds may pass once the rest has changed.
        judge.not_taken[asked] = why[:1]
    return para, why[:1]


#: A finding that a sentence says again what another says, as each reading words it.
SAID_AGAIN = re.compile(
    r"^(?P<sid>[a-z_]+-\d+\.s\d+)(?: \((?:restates|doubled)\)|.*: it says again )"
)


def what_is_asked(problem: str) -> str:
    """A finding as what it asks: two readings that find one sentence repeated ask one thing."""
    m = SAID_AGAIN.match(problem)
    return f"{m['sid']} says again" if m else problem


def _carries(s: Sentence) -> set[str]:
    """What a sentence carries: its statements, its values and its sources."""
    return {*s.statements, *(k for k, _ in token_keys(s.text)), *cite_keys(s.text)}


def unasked_kept(
    para: DraftParagraph, new: DraftParagraph, bad: Iterable[str], problems: list[str]
) -> DraftParagraph | None:
    """The revision with each refused sentence no finding asked to change put back as it was, or
    None when a refused sentence is one they asked about, or none it had says the same. A
    revision that mended what was asked was lost for a sentence its editor also touched (COIL
    run fef1934e: the opening of a paragraph, three rounds)."""
    named = set(re.findall(r"\b[a-z_]+-\d+\.s\d+\b", " ".join(problems)))
    if not named:
        return None
    free = [
        s
        for n, s in enumerate(para.sentences, start=1)
        if f"{para.paragraph_id}.s{n}" not in named
        and s.text not in {x.text for x in new.sentences}
    ]
    sentences = list(new.sentences)
    for sid in bad:
        at = int(sid.rsplit(".s", 1)[1]) - 1
        words = sentences[at].text.split()
        near = [
            (difflib.SequenceMatcher(None, words, s.text.split()).ratio(), k)
            for k, s in enumerate(free)
        ]
        score, k = max(near, default=(0.0, 0))
        if score < SAME_SENTENCE or _carries(sentences[at]) - _carries(free[k]):
            return None  # another sentence, or one that took over what a cut sentence carried
        sentences[at] = free.pop(k)
    return new.model_copy(update={"sentences": sentences})


#: How much of its words a sentence shares with the one it was, to be that sentence said again.
SAME_SENTENCE = 0.5


def said_by_statement(sid: str, frame: Frame) -> str:
    """What a statement says, for whoever writes a sentence that rests on it: its approved words,
    or, of one code keeps by its values alone (a note, a flag), the premise its reader is given.
    Left out for having no words of its own, the note of a planned analysis could not be named,
    and the researcher's finding that asked for its result was refused twice (COIL run 1356f196,
    the Discussion's opening)."""
    st = frame.statements[sid]
    said = st.approved_text or st.text
    if said.strip():
        return said
    return verify.premises("", [sid], frame).get(f"S:{sid}", "")


def _revised_once(
    ctx: RunContext,
    frame: Frame,
    paper: Paper,
    para: DraftParagraph,
    problems: list[str],
    name: str,
    guard: Callable[[DraftParagraph], str | None] | None,
    judge: Judge,
    rulings: dict[str, str] | None,
    findings: Sequence[dict[str, str]] = (),
    refused: bool = False,
) -> tuple[DraftParagraph, list[str]]:
    """One revision of ``revise_paragraph``: the paragraph revised, or as it was and why not."""
    section_id = para.paragraph_id.rpartition("-")[0]
    sec = paper.section(section_id)
    heading = sec.heading if sec is not None else section_id
    judge.known([para])
    guide = guide_of(ctx, section_id, [], frame.profile.review_in_introduction)
    finding = " ".join([*(x for f in findings for x in f.values()), *problems])
    rules = [
        *({"level": "paragraph", "use": "rule", "statement": p} for p in problems),
        *guide["edit"],
    ]
    named = asked_sources(finding, frame)
    allow = frozenset(
        [
            *(f"@{s.key}" for s in named),
            *re.findall(r"Supplementary Table (S\d+)", finding),
            *re.findall(r"\{\{[^}]+\}\}", finding),
            *re.findall(r"\b[A-Z][A-Za-z]*-[A-Z][A-Za-z]*\b|\b[A-Z]{2,}\b", finding),
            *(f"@{k}" for x in para.sentences for k in cite_keys(x.text)),
            *asked_marks(finding, frame),
        ]
    )
    # What a sentence they ask for may say: the record and what the paper states anywhere.
    held = {
        "record": {
            p.paragraph_id: reads(p.text, frame) for s in judge.record for p in s.paragraphs
        },
        "statements": {
            x: said
            for _, s in paper.sentences()
            for x in s.statements
            if x in frame.statements and (said := said_by_statement(x, frame))
        },
    }
    if named:
        spans = source_spans(named)
        held["sources"] = {
            f"[@{s.key}]": " ".join(x["text"] for x in spans if x["source"] == s.key) for s in named
        }
    (new,), (became,) = edited(
        ctx,
        frame,
        heading,
        [para],
        rules,
        name,
        allow,
        findings,
        held if findings else None,
        refused,
    )
    if [x.text for x in new.sentences] == [x.text for x in para.sentences]:
        return para, [f"{para.paragraph_id}: not revised: {became}"]
    others = [p for p in (sec.paragraphs if sec else []) if p.paragraph_id != para.paragraph_id]
    trial = WrittenSection(
        section_id=section_id,
        heading=heading,
        paragraphs=[
            new if p.paragraph_id == para.paragraph_id else p
            for p in (sec.paragraphs if sec else [new])
        ],
    )
    judge.known(others)
    result = judge.section(trial)
    mine = {sid: r for sid, r in result.items() if sid.rsplit(".s", 1)[0] == para.paragraph_id}
    by_sid = {f"{para.paragraph_id}.s{n}": s for n, s in enumerate(new.sentences, start=1)}
    ruled = {
        sid
        for sid, r in mine.items()
        if r["check"] not in OK and rulings and reads(by_sid[sid].text, frame) in rulings
    }
    # A sentence the revision left as it was is not the revision's fault: one refused before stays
    # refused, open as it was (I16's Discussion: its first sentence, which the finding said to
    # keep, lost the paragraph every other change).
    stood = {x.text for x in para.sentences}
    bad = {
        sid: r
        for sid, r in mine.items()
        if r["check"] not in OK and sid not in ruled and by_sid[sid].text not in stood
    }
    if bad and not findings and (kept := unasked_kept(para, new, bad, problems)) is not None:
        new, bad = kept, {}
        if [x.text for x in new.sentences] == [x.text for x in para.sentences]:
            return para, [f"{para.paragraph_id}: not revised: unchanged"]
    if bad:
        # What the next try keeps: told only what was refused, it wrote the paragraph anew from
        # the first text and dropped what had passed (I16's comparison with Ahn).
        good = [s.text for sid, s in by_sid.items() if sid not in bad and s.text not in stood]
        passed = [KEEP_PASSED + " ".join(f"“{x}”" for x in good)] if good else []
        return para, [
            f"{para.paragraph_id}: the revision was not kept, a sentence was refused: "
            + " | ".join(
                f"“{reads(by_sid[sid].text, frame)}”: {'; '.join(r['why'])[:300]}"
                for sid, r in bad.items()
            ),
            *passed,
        ]
    new = judge.checked([new])[0]
    new = new.model_copy(
        update={
            "sentences": [
                s.model_copy(update={"check": "ruled"})
                if f"{para.paragraph_id}.s{n}" in ruled
                else s
                for n, s in enumerate(new.sentences, start=1)
            ]
        }
    )
    why = guard(new) if guard is not None else None
    if why:
        return para, [f"{para.paragraph_id}: the revision was not kept: {why}"]
    return new, []


# ---------- the abstract ----------
def abstract_size_problems(text: str, frame: Frame) -> list[str]:
    """An abstract says how many units the results are of: the record's count of what was
    analysed, printed by its mark (an outside review of v144: its abstract dropped the 3,630
    records and whom the analysis left out, which v142's had)."""
    analysed = [k for k in frame.ledger if k.endswith(".analysed")]
    if not analysed or any(k in analysed for k, _ in token_keys(text)):
        return []
    return [
        f"abstract: it does not say how many were analysed: print {{{{{analysed[0]}}}}} with "
        "whom the analysis left out (`population`)"
    ]


def abstract_problems(sentences: list[str], frame: Frame) -> list[str]:
    """What the stage holds an abstract to that is about what it says: every sentence true to
    the record, no study code, every verdict stated, an opening that stands alone, its length."""
    text = " ".join(sentences)
    message = frame.story.message if frame.story else None
    problems = [
        x
        for n, t in enumerate(sentences, start=1)
        for x in sentence_truth(f"sentence {n}", t, [message] if message else [], frame)
    ]
    problems += abstract_size_problems(text, frame)
    problems += abstract_id_problems(text, frame)
    problems += abstract_verdict_problems(text, frame)
    problems += abstract_opening_problems(text, frame)
    # its first sentence points back to nothing, as the planned abstract's is held to (I05 v4's
    # free abstract opened "Whether such weights raise …", the planned path's check never run)
    if sentences and (back := craft.back_reference(sentences[0])) is not None:
        problems.append(
            f"sentence 1: “{back}” points back to something nothing before it names: the "
            "abstract's first sentence says the problem the study serves in full"
        )
    # what its scorecard fails it on is told while it is written (COIL run 600e28b6: judged true
    # in every sentence but one, it lost to a planned abstract for a key term its writer was
    # never told to open on)
    problems += abstract_key_term_problems(text, frame)
    return problems + abstract_length_problems(text, frame)


def write_abstract(
    ctx: RunContext,
    frame: Frame,
    paper: Paper,
    judge: Judge,
    guard: Guard,
    limits: list[str],
    notes: list[str] = (),
) -> tuple[str, list[str], dict[str, Any]]:
    """The abstract written from the finished body, by the bank's moves of an abstract: held to
    the abstract's checks and to the paper's while it is written, judged at two looks, answered
    by its writer, then edited for its reader. Returns the abstract, what is left open, and what
    was done."""
    from logos_writing.steps.bank_writing import abstract_moves_brief, front_brief
    from logos_writing.steps.reader import _marks, reader_rules

    notes = [n for n in notes if n]
    condition = frame.story.condition if frame.story else None
    gap = frame.statements.get(condition) if condition else None
    front = front_brief(ctx) or {}
    given = {
        "body": [
            {"heading": s.heading, "text": "\n\n".join(reads(p.text, frame) for p in s.paragraphs)}
            for s in paper.sections
        ],
        "gap": (gap.approved_text or gap.text) if gap else "",
        "objective": next(
            (x.approved_text or x.text for x in frame.statements.values() if x.type == "objective"),
            frame.evidence.pkg.protocol.specification.objective,
        ),
        "limits": {
            x: frame.statements[x].approved_text or frame.statements[x].text for x in limits
        },
        # Who the results are of, as the record states it: the population and whom the analysis
        # left out (v142's abstract said "3,630 records" without the students left out).
        "population": "; ".join(
            x.strip().rstrip(".")
            for x in (
                frame.evidence.pkg.protocol.specification.population,
                frame.evidence.pkg.protocol.specification.exclusion_rule,
            )
            if x and x.strip()
        ),
        "abstract_words": list(frame.profile.abstract_words),
        "key_terms": frame.key_terms,
        **opens_the_abstract(frame),
        "ledger": writing_ledger(frame),
        "moves": abstract_moves_brief(ctx) or [],
        "rules": [
            {k: r[k] for k in ("level", "use", "statement") if k in r}
            for r in front.get("abstract", [])
        ],
        "reviewed_by": reviewed_by("abstract"),
        **({"researcher_notes": notes} if notes else {}),
    }

    def split(o: AbstractOut) -> list[str]:
        return style.split_sentences(abstract_scope(" ".join(tidy(t) for t in o.sentences), frame))

    def problems(o: AbstractOut, final: bool) -> list[str]:
        mend_answer(o, frame)
        sentences = split(o)
        return list(
            dict.fromkeys(
                abstract_problems(sentences, frame) + guard.abstract(paper, " ".join(sentences))
            )
        )

    system = ABSTRACT + (NOTE_RULE if notes else "")
    out, left = ask(
        ctx,
        "free-abstract",
        role="stage",
        system=system,
        task={**given, "kind": "free_abstract"},
        schema=AbstractOut,
        check=problems,
    )
    out, left = mended(ctx, "free-abstract", system, out, left, problems)

    def all_refused(sentences: list[str]) -> tuple[dict, dict]:
        result = judge.abstract(" ".join(sentences))
        listing = {t: t for t in sentences}
        noted = against_notes(ctx, "free-abstract-notes", notes, listing, frame)
        return {**{t: r for t, r in result.items() if r["check"] not in OK}, **noted}, result

    first_draft = [reads(t, frame) for t in split(out)]
    refused, result = all_refused(split(out))
    rounds = [
        {
            "round": "draft",
            "sentences": len(result),
            "refused": len(refused),
            "faults left": len(left),
        }
    ]
    for name, more in (("answer", ANSWER_ABSTRACT), ("stitch", STITCH)):
        if not refused:
            break
        kept_values = unrefused_values(refused)

        def answered(o: AbstractOut, final: bool, kept=kept_values) -> list[str]:
            found = problems(o, final)
            printed = {k for t in split(o) for k, _ in token_keys(t)}
            return found + [
                f"abstract: it no longer prints {{{{{k}}}}}, which nothing refused: only other "
                "words of its sentence were; report it in a sentence without them"
                for k in kept
                if k not in printed
            ]

        again, left_again = ask(
            ctx,
            f"free-abstract-{name}",
            role="stage",
            system=system,
            task=rounds_task(
                given,
                name,
                more,
                written=out.model_dump(mode="json"),
                not_following=[{"sentence": t, "why": r["why"]} for t, r in refused.items()],
            ),
            schema=AbstractOut,
            check=answered,
        )
        again, left_again = mended(
            ctx, f"free-abstract-{name}", system, again, left_again, answered
        )
        if len(left_again) <= len(left):
            out, left = again, left_again
        refused, result = all_refused(split(out))
        rounds.append(
            {
                "round": name,
                "sentences": len(result),
                "refused": len(refused),
                "faults left": len(left),
            }
        )
    sentences = split(out)
    drafted = DraftParagraph(
        paragraph_id="abstract-1", sentences=[Sentence(text=t) for t in sentences]
    )
    rules = [
        {k: r[k] for k in ("level", "use", "statement", "example") if k in r}
        for r in reader_rules(ctx)
        if r.get("level") in EDIT_LEVELS
    ]

    def edit_check(e: EditedParagraph, final: bool) -> list[str]:
        found = form_problems(drafted, set(), e)
        if found:
            return found
        new = [x.text for x in edited_paragraph(drafted, e).sentences]
        return list(
            dict.fromkeys(abstract_problems(new, frame) + guard.abstract(paper, " ".join(new)))
        )

    e, kept = ask(
        ctx,
        "free-edit-abstract",
        role="stage",
        system=system_for("Abstract"),
        task=editor_task(
            "Abstract",
            drafted,
            set(),
            " ".join(reads(x.text, frame) for x in drafted.sentences),
            "",
            _marks(drafted, frame),
            rules,
            glossary(frame.evidence.pkg)["terms"],
        ),
        schema=EditedParagraph,
        check=edit_check,
    )
    became = "kept as written: " + kept[0][:200] if kept else "edited"
    final = sentences
    if not kept:
        new = style.split_sentences(
            " ".join(tidy(x.text) for x in edited_paragraph(drafted, e).sentences)
        )
        bad, _ = all_refused(new)
        newly = {t: r for t, r in bad.items() if t not in refused}
        if newly:
            why = str(next(iter(newly.values()))["why"])[:200]
            became = f"edit not kept, a sentence was refused: {why}"
        else:
            final = new
    text = " ".join(final)
    still = [t for t in final if judge.seen.get(t, {}).get("check") not in OK]
    left = [
        *left,
        *(f"abstract: {REFUSED}: “{reads(t, frame)}”" for t in still),
    ]
    return (
        text,
        list(dict.fromkeys(left)),
        {
            "rounds": rounds,
            "first_draft": first_draft,
            "edit": became,
            "kept_though_refused": [reads(t, frame) for t in still],
        },
    )


def with_rulings(paper: Paper, rulings: dict[str, str], frame: Frame) -> Paper:
    """The paper with each sentence of a section written free that the checker refused, and the
    researcher ruled on in those very words (``rulings``: the printed sentence and why it
    stands), recorded as ruled: it stands, and is listed as not passed."""
    if not rulings:
        return paper

    def ruled(p: DraftParagraph) -> DraftParagraph:
        if not free_paragraph(p.paragraph_id):
            return p
        return p.model_copy(
            update={
                "sentences": [
                    s.model_copy(update={"check": "ruled"})
                    if s.check not in OK and reads(s.text, frame) in rulings
                    else s
                    for s in p.sentences
                ]
            }
        )

    return paper.model_copy(
        update={
            "sections": [
                s.model_copy(update={"paragraphs": [ruled(p) for p in s.paragraphs]})
                for s in paper.sections
            ]
        }
    )

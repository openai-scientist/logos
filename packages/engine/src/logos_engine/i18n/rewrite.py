"""A question rewritten in the researcher's language, from the student's side, in one call.

Code shows the rewrite only when it keeps the option ids and their order, every number of the
question (S1) and each sentence the researcher is bound to (S4); code puts the recommended mark
on the option it recommends. Otherwise a second, short call translates only the sentences on the
lines of the frame and the options, under the same rules, and leaves the data block as code wrote
it. When that gives nothing either, the gate shows the catalog's frame and the stage's words as
written (the catalog's templates translate the lines code wrote). A rerun shows the words shown
the first time: the call replays by the digest of the question.
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from dataclasses import replace
from typing import Any

from logos_contract.artifacts import DATASET_DATA_CARD
from logos_contract.handoff import HANDOFF_SCHEMAS, DatasetSnapshot
from logos_contract.language import NAMES, numbers
from pydantic import BaseModel

from logos_engine.agent import Finish
from logos_engine.ask_text import ASK_MAX_CHARS
from logos_engine.context import OTHER_OPTION as OTHER
from logos_engine.context import AskOption, Shown
from logos_engine.framing import RULE as OUTSIDE
from logos_engine.harness.calls import CallSpec, call
from logos_engine.harness.checkpoint import FRAME_LABELS, RISK_LABEL
from logos_engine.harness.questions import HEADER_MAX
from logos_engine.harness.stage_review import RECOMMENDED_MARK
from logos_engine.harness.tool_rules import ToolRule, describe
from logos_engine.typed_words import KEYS, SHOWN_KEYS

from .catalog import Catalog

__all__ = ["Rewriting"]


class _Option(BaseModel):
    id: str
    label: str
    description: str = ""


class _Said(BaseModel):
    header: str
    question: str
    options: list[_Option]


class _Frame(BaseModel):
    """The sentences the stage wrote on the lines of a frame, translated; the data block is not."""

    header: str
    lines: list[str]
    options: list[_Option]


class _Pair:
    """A rewrite beside the question it rewrites, for the rules to read."""

    def __init__(self, source: dict[str, Any], said: _Said, catalog: Catalog) -> None:
        # an option the model was not asked about (the catalog holds it) is not read
        ids = {o["id"] for o in source["options"]}
        kept = [o for o in said.options if o.id in ids]
        self.source, self.said, self.catalog = (
            source,
            said.model_copy(update={"options": kept}),
            catalog,
        )

    def texts(self) -> tuple[list[str], list[str]]:
        s, r = self.source, self.said
        options = [f"{o['label']} {o['description']}" for o in s["options"]]
        before = [s["question"], *options]
        after = [r.question, *(f"{o.label} {o.description}" for o in r.options)]
        return before, after

    def options(self) -> list[tuple[dict[str, Any], _Option]]:
        return list(zip(self.source["options"], self.said.options, strict=False))


def _as_said(frame: _Frame) -> _Said:
    return _Said(header=frame.header, question="\n".join(frame.lines), options=frame.options)


def _ids(p: _Pair) -> str | None:
    if [o.id for o in p.said.options] == [o["id"] for o in p.source["options"]]:
        return None
    return "the options must keep their ids, in the order given"


def _numbers(p: _Pair) -> str | None:
    before, after = p.texts()
    # the set of numbers, not how often each stands: a count of "0" in a source that says it six
    # times may be said in words or once in the rewrite, while a number that is lost or new fails.
    # The background may lend a number to the text; the text keeps every number it was given.
    kept, said = set(numbers(*before)), set(numbers(*after))
    lent = set(numbers(str(p.source.get("background", "")), str(p.source.get("student", ""))))
    lost, added = sorted(kept - said), sorted(said - kept - lent)
    if not lost and not added:
        return None
    return f"the numbers must be the ones of the original (missing {lost}, not in it {added})"


def _short(p: _Pair) -> str | None:
    """The prompt stays within the limit of a gate, with room for the mark and the pointer."""
    room = ASK_MAX_CHARS - 120
    if len(p.said.question) <= room:
        return None
    return f"the question has {len(p.said.question)} characters; write at most {room}"


def _filled(p: _Pair) -> str | None:
    if not p.said.question.strip():
        return "the question has no words"
    if any(not said.label.strip() for _, said in p.options()):
        return "an option has no label"
    if any(o["description"].strip() and not s.description.strip() for o, s in p.options()):
        return "an option lost the words that say what picking it does"
    return None


def _header(p: _Pair) -> str | None:
    if 1 <= len(p.said.header.strip()) <= HEADER_MAX:
        return None
    return f"the topic label must have 1 to {HEADER_MAX} characters"


def _binding(p: _Pair) -> str | None:
    before, after = p.texts()
    said = "\n".join(after)
    for source, shown in p.catalog.binding.items():
        if any(source in text for text in before) and shown not in said:
            return f"this sentence must stand word for word: {shown}"
    return None


def _marked(options: list[AskOption], said: list[_Option], catalog: Catalog) -> list[AskOption]:
    """The options with the labels the rewrite wrote, and the recommended mark on the one option
    code knows is recommended (its source label ends with the mark), whatever the rewrite
    marked: any mark the rewrite wrote is taken off first."""
    given = {o.id: o for o in options}
    shown = []
    for o in said:
        label = o.label.strip().removesuffix(catalog.recommended_mark.strip()).strip()
        label = label.removesuffix(RECOMMENDED_MARK.strip()).strip()
        if given[o.id].label.endswith(RECOMMENDED_MARK):
            label += catalog.recommended_mark
        shown.append(given[o.id].model_copy(update={**o.model_dump(), "label": label}))
    return shown


#: A line the researcher types (``margin H1: 0.3``), inside quotes or alone on a line: code reads
#: it by its words, so no rewrite may touch it. It is replaced by a marker before the call and put
#: back after.
#: The key of a line, with the hypothesis it may name; a key the researcher is shown in Vietnamese
#: (``SHOWN_KEYS``) may name any subject (a hypothesis or a column: ``cột sàn G3: G1``).
_KEYS = "|".join(map(re.escape, KEYS))
_SHOWN = "|".join(map(re.escape, SHOWN_KEYS))
_KEYED = rf"(?:(?:{_KEYS})(?:[ ]+H\d+)?|(?:{_SHOWN})(?:[ ]+\w+)?)"
_TYPED_IN_QUOTES = re.compile(
    rf"(?<=['\"“‘])({_KEYED}[ ]*:[^'\"”’\n]*)(?=['\"”’])",
    re.IGNORECASE,
)
_TYPED_ALONE = re.compile(
    rf"^({_KEYED}[ ]*:[ ]*(?:<[^>\n]*>|[\w. -]{{1,30}}))[ ]*$",
    re.IGNORECASE | re.MULTILINE,
)
_MARK = re.compile(r"\[\[key\d+\]\]")


def _student(ctx: Any) -> dict[str, Any]:
    """What the student already told the run: their goal in their own words (from the run's
    inputs) and the answers they typed at earlier gates of this step; empty parts are left out."""
    params = getattr(getattr(getattr(ctx, "request", None), "inputs", None), "params", None) or {}
    goal = next((" ".join(str(params[k]).split()) for k in _GOAL_KEYS if params.get(k)), "")
    read = getattr(ctx, "researcher_said", None)
    said = read() if callable(read) else []
    return {
        **({"goal": goal[:400]} if goal else {}),
        **({"already_answered": said} if said else {}),
    }


#: The inputs of a run that hold the student's goal in their words.
_GOAL_KEYS = ("objective", "goal", "research_goal", "problem", "question")


def _columns(ctx: Any) -> list[str]:
    """The column names of the run's data, from the data card and the snapshot the run holds as
    inputs, and the ones the stage holds in its own workspace (the stage that describes the data
    produces them); empty when it holds none."""
    own = getattr(ctx, "own_columns", None)
    names: list[str] = own() if callable(own) else []
    for schema, read in (
        (DATASET_DATA_CARD, lambda d: [v.get("name") for v in d.get("variables") or []]),
        (HANDOFF_SCHEMAS[DatasetSnapshot], lambda d: [r.get("column") for r in d["dictionary"]]),
    ):
        file = getattr(ctx, "input", lambda _: None)(schema)
        if file is None:
            continue
        try:
            names += [n for n in read(json.loads(file.path.read_bytes())) if isinstance(n, str)]
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            continue
    return list(dict.fromkeys(n for n in names if len(n) > 1))


def _fix(text: str, held: list[str], fixed: dict[str, str]) -> str:
    """``text`` with each fixed phrase replaced by a marker that holds its words in the language."""
    for source in sorted(fixed, key=len, reverse=True):
        while source in text:
            held.append(fixed[source])
            text = text.replace(source, f"[[key{len(held) - 1}]]", 1)
    return text


def _protect(
    question: str,
    columns: tuple[str, ...] | list[str] = (),
    held: list[str] | None = None,
    fixed: dict[str, str] | None = None,
) -> tuple[str, list[str]]:
    """``question`` with each typed line, each whole-word occurrence of a column name and each
    fixed phrase of the catalog (``fixed``: its words in the language) replaced by a marker, and
    the held texts in marker order. ``held`` carries the markers of the other texts of the same
    question, so the numbers stay unique."""
    held = [] if held is None else held

    def mark(found: re.Match[str]) -> str:
        held.append(found.group(1))
        return f"[[key{len(held) - 1}]]"

    question = _fix(question, held, fixed or {})
    text = _TYPED_ALONE.sub(mark, _TYPED_IN_QUOTES.sub(mark, question))
    present = sorted((c for c in columns if c in text), key=len, reverse=True)
    if present:
        names = "|".join(map(re.escape, present))
        word = re.compile(rf"{_MARK.pattern}|(?<!\w)({names})(?!\w)")
        text = word.sub(lambda m: mark(m) if m.group(1) else m.group(0), text)
    return text, held


def _restore(text: str, held: list[str]) -> str:
    return _MARK.sub(lambda m: held[int(m.group(0)[5:-2])], text)


def _restored(shown: Shown, held: list[str]) -> Shown:
    """``shown`` with every marker, in the prompt and in the options, put back."""
    options = [
        o.model_copy(
            update={"label": _restore(o.label, held), "description": _restore(o.description, held)}
        )
        for o in shown.options
    ]
    return replace(shown, prompt=_restore(shown.prompt, held), options=options)


def _markers(p: _Pair) -> str | None:
    pairs = [(p.source["question"], p.said.question)]
    for o, said in p.options():
        pairs += [(o["label"], said.label), (o["description"], said.description)]
    for before, after in pairs:
        for mark in _MARK.findall(before):
            if after.count(mark) != before.count(mark):
                return f"the marker {mark} must stay once, as written"
    return None


def _foreign(text: str) -> set[str]:
    """The letters of ``text`` outside the Latin script (Cyrillic, CJK, Thai, Arabic...)."""
    return {c for c in text if c.isalpha() and not unicodedata.name(c, "LATIN").startswith("LATIN")}


def _script(p: _Pair) -> str | None:
    """The languages here are written in Latin letters: a letter of another script that the
    original does not hold (a column name, a title) is a word that slipped into the rewrite."""
    before, after = p.texts()
    strange = _foreign("\n".join(after)) - _foreign("\n".join(before))
    if not strange:
        return None
    shown = "".join(sorted(strange)[:8])
    return f"write only in {NAMES[p.catalog.language]}, with no letters of another script ({shown})"


def _line_ok(source: dict[str, Any], before: str, after: str, catalog: Catalog) -> bool:
    """Whether one translated text keeps what its own source holds (every number, each marker, the
    binding sentence, the script): a text that fails is shown as the source, the others are kept."""
    if not before.strip():
        return True
    pair = _Pair(
        {**source, "question": before, "options": []},
        _Said(header="h", question=after, options=[]),
        catalog,
    )
    return bool(after.strip()) and not any(
        rule(pair) for rule in (_script, _numbers, _markers, _binding, _short)
    )


def _cut(header: str, source: str) -> str:
    """The topic label cut at a word boundary when it is over the limit; the source label when it
    is empty or has no boundary to cut at."""
    said = " ".join(header.split())
    if 1 <= len(said) <= HEADER_MAX:
        return said
    head = said[: HEADER_MAX + 1]
    return head.rsplit(" ", 1)[0].strip() if " " in head else source


def _said_word(catalog: Catalog, text: str) -> str:
    return catalog.phrases.get(text, text)


def _known(catalog: Catalog, text: str) -> bool:
    """A text the catalog holds, as a source phrase or already in the run's language."""
    return not text.strip() or text in catalog.phrases or text in catalog.phrases.values()


def _built(
    source: dict[str, Any],
    options: list[AskOption],
    said: list[_Option],
    skipped: set[str],
    catalog: Catalog,
) -> list[AskOption]:
    """The options with, for each text, the rewrite when it keeps its numbers and markers and the
    source (in the catalog's words) when it does not or when the model was never asked."""
    given = {o.id: o for o in said}
    words = {w["id"]: w for w in source["options"]}
    built = []
    for o in options:
        label = o.label.removesuffix(RECOMMENDED_MARK)
        own = _Option(
            id=o.id,
            label=_said_word(catalog, label),
            description=_said_word(catalog, o.description),
        )
        if o.id in skipped or o.id not in given or o.id not in words:
            built.append(own)
            continue
        s, w = given[o.id], words[o.id]
        built.append(
            _Option(
                id=o.id,
                label=s.label if _line_ok(source, w["label"], s.label, catalog) else own.label,
                description=(
                    s.description
                    if _line_ok(source, w["description"], s.description, catalog)
                    else own.description
                ),
            )
        )
    return _marked(options, built, catalog)


def _rules(catalog: Catalog) -> tuple[ToolRule, ...]:
    return (
        ToolRule("Write only in the student's language, in Latin letters: no Cyrillic, Chinese, "
                 "Thai, Arabic or other script, unless the original holds it.", _script,
                 "rewrite the foreign words in the student's language"),
        ToolRule("Keep the ids of the options and their order exactly as given.", _ids,
                 "copy the ids in the order given"),
        ToolRule("Keep every number exactly as written, with the same decimal point; add none and "
                 "drop none.", _numbers, "write the same numbers as the original"),
        ToolRule("Every option keeps a label, and a description when it had one.", _filled,
                 "give each option its label and description"),
        ToolRule(f"The topic label has 1 to {HEADER_MAX} characters.", _header,
                 "shorten the topic label"),
        ToolRule(f"The question has at most {ASK_MAX_CHARS - 120} characters.", _short,
                 "say it shorter: the decision, then the facts it needs"),
        ToolRule('Keep word for word each sentence given in "binding".', _binding,
                 "copy the binding sentence exactly"),
        ToolRule("Keep each marker like [[key0]] exactly as written: it stands for a line the "
                 "student types, a column of the data or a phrase fixed in the language, so never "
                 "translate, move or drop it.",
                 _markers, "copy each marker exactly, once"),
    )  # fmt: skip


_PROSE = """\
You rewrite a question that a research system puts to a researcher who reads {name}. \
Write it in natural, plain {name}, in a professional, neutral tone. Call the \
researcher "{address}" everywhere, and nothing else.
- Say the same thing: the same decision, the same facts, the same consequences of each option. \
Leave nothing out that changes what picking an option means.
- Speak from the researcher's side. Replace the name of a tool, a field, a status value, a file \
or an \
internal id (a candidate "C1", a hypothesis "H2") with what it means for their study \
("fit_with_limits" becomes "it fits, with limits", in {name}). Put every other word in {name}, \
a note in brackets too; keep as written only the names of the data's columns, citations, licence \
names and dataset titles.
- A column's name is followed by its meaning in brackets. Keep the name as written and the \
meaning beside it, in {name}. A meaning marked "suggested, not confirmed" is a model's guess: keep \
that mark in {name}, never state the meaning as a fact, and never put a meaning of your own in \
place of the column's name.
- Explain a statistical term in a few words the first time it appears.
- Name the role of a variable in the words of the researcher's own field, not of epidemiology: an \
"exposure" is the factor the study looks at, an "outcome" what it explains.
- Write a SHORT question, not a translation of every block: the decision in one sentence, then at \
most three short lines of the facts the decision needs, nothing else. "background" holds why it \
matters, the risk and what approving does: it is not shown, so put a line of it in an option's \
description only when it changes the choice, and never print it in the question.
- "student" holds the researcher's goal in their words and what they already answered. Never \
ask what \
it already holds: propose it in the researcher's own words and ask only to confirm or adjust. \
Do not \
print again a list the researcher gave or has seen (the columns, the problem text).
- A claim the researcher states before any result is a hypothesis (the glossary term), never a \
conclusion. Explain a statistical term once, in a few words, then use it plainly.
- When the options are real alternatives, word each as the choice it is, with its consequence in \
a few words; do not turn them into approve and reject.
- Give a topic label of a few words.
- Mark no option as recommended: code adds that mark itself.
A sentence the researcher is bound to by approving, when the question has one, is in "binding" \
with \
its {name}."""

_FRAME_PROSE = """\
You translate some sentences of a question that a research system puts to a university student \
who reads {name}. Write each in natural, plain {name}, in a professional, neutral tone. Call \
the researcher "{address}" everywhere, and nothing else.
- "lines" holds one sentence for each line of the question that states a decision, a suggestion, \
a consequence, a reason or a risk. Return the same number of lines, in the same order, each \
translated on its own; never merge, split or add one.
- Say the same thing: the same facts and consequences, nothing left out. Replace the name of a \
tool, a field, a status value or an internal id with what it means for their study. Keep as \
written only the names of the data's columns, citations, licence names and dataset titles.
- Translate "header" (a topic label of a few words) and each option's label and description too; \
"background" is only for you to read. Mark no option as recommended: code adds that mark itself.
A sentence the researcher is bound to by approving, when the question has one, is in "binding" \
with \
its {name}."""

CALL = CallSpec(
    "localized_question",
    (),  # the rules read the rewrite beside its source, so ``check`` applies them
    "the question goes out with the harness's frame translated, the rest as code wrote it",
    timeout_s=60,  # the base; ``Rewriting`` scales it by the settings ``localize_timeout_*``
)

CALL_FRAME = CallSpec(
    "localized_frame",
    (),
    "the question goes out with the harness's frame translated, the rest as code wrote it",
    timeout_s=30,  # half of the settings ``localize_timeout_s``
)

_FRAME_LINE = re.compile(rf"^({'|'.join(map(re.escape, (*FRAME_LABELS, RISK_LABEL)))}): ?(.*)$")


def _seconds(ctx: Any, name: str) -> float:
    """The setting ``name`` of the run, or its default when the engine has no such setting."""
    from logos_engine.harness.spec import HarnessSettings  # noqa: PLC0415 - spec imports i18n

    value = getattr(getattr(ctx, "settings", None), name, None)
    return float(HarnessSettings.model_fields[name].default if value is None else value)


def _timeout(ctx: Any, question: str) -> float:
    base = _seconds(ctx, "localize_timeout_s")
    more = _seconds(ctx, "localize_timeout_per_kchar_s") * len(question) / 1000
    return min(base + more, max(base, _seconds(ctx, "localize_timeout_max_s")))


def _terms(catalog: Catalog) -> str:
    """The fixed terms of the language, as a block of the prompt; empty when it has none."""
    if not catalog.glossary:
        return ""
    pairs = "\n".join(f'- "{term}": {said}' for term, said in catalog.glossary.items())
    name = NAMES[catalog.language]
    return (
        f"\n\nWrite these terms in {name} always as given, never with another word, in every "
        f"question:\n{pairs}"
    )


class Rewriting:
    """A ``Presenter`` that rewrites every question in the catalog's language."""

    def __init__(self, catalog: Catalog) -> None:
        self.catalog = catalog
        self.rules = _rules(catalog)
        terms = _terms(catalog)
        prose = _PROSE.format(name=NAMES[catalog.language], address=catalog.address)
        self.system = f"{describe(prose, self.rules)}{terms}\n\n{OUTSIDE}"
        frame = _FRAME_PROSE.format(name=NAMES[catalog.language], address=catalog.address)
        self.frame_system = f"{describe(frame, self.rules)}{terms}\n\n{OUTSIDE}"

    def gate(self, prompt: str) -> str:
        """An artifact-review prompt has no options and carries code's numbers and ids, so only
        the fixed phrases and templates the catalog holds are translated: no model call."""
        return self.catalog.text(prompt)

    async def present(
        self, ctx: Any, question: str, options: list[AskOption], why: str, header: str
    ) -> Shown:
        columns = _columns(ctx)
        fixed = self.catalog.fixed
        protected, held = _protect(question, columns, fixed=fixed)
        background, _ = _protect(why, columns, held, fixed)
        # an option the catalog already holds in the run's language is not sent to the model
        skipped = {
            o.id
            for o in options
            if _known(self.catalog, o.label.removesuffix(RECOMMENDED_MARK))
            and _known(self.catalog, o.description)
        }
        words = [
            {
                "id": o.id,
                # the recommended mark is code's: the model never sees it or places it
                "label": _protect(o.label.removesuffix(RECOMMENDED_MARK), columns, held, fixed)[0],
                "description": _protect(o.description, columns, held, fixed)[0],
            }
            for o in options
            if o.id not in skipped
        ]
        source: dict[str, Any] = {
            "header": header,
            "question": protected,
            # what the question is built from and the reasons behind it: the writer reads it, the
            # student is not shown it, and it lends numbers to the text
            "background": background,
            # who the student is and what they already said: never asked again
            "student": _student(ctx),
            # Only the words go to the model; facts, refs and strategy are copied back by id.
            "options": words,
        }
        binding = {s: t for s, t in self.catalog.binding.items() if s in question}
        if binding:
            source["binding"] = binding
        digest = hashlib.sha256(json.dumps(source, sort_keys=True).encode()).hexdigest()[:16]

        last: list[_Said] = []

        def check(said: _Said, trace: Any) -> list[str]:
            pair = _Pair(source, said, self.catalog)
            last[:] = [said]
            found = ((rule, rule.check(pair)) for rule in self.rules)
            return [f"{problem} ({rule.fix})" for rule, problem in found if problem]

        result = await call(
            ctx,
            replace(CALL, timeout_s=_timeout(ctx, question)),
            system=self.system,
            role="stage",
            task=source,
            finish=Finish(_Said, check),
            repairs=2,
            key=f"ask-{self.catalog.language}:{digest}",
        )
        # The rules read the rewrite as a whole while the call repairs it; when it never passes,
        # the last try is read line by line: a line that keeps its numbers and markers is used and
        # a line that does not stays as the source, so one bad line never costs the others.
        said = result.output if result is not None else (last[0] if last else None)
        if said is not None and _ids(_Pair(source, said, self.catalog)):
            said = None
        if said is None:
            framed = await self._framed(ctx, source, options, digest, skipped)
            if framed is not None:
                return _restored(framed, held)
            return self.catalog.shown(question, options, why, header)
        other = self.catalog.option(OTHER)
        built = _built(source, options, said.options, skipped, self.catalog)
        said_header = _cut(said.header, header)
        title = self.catalog.headers.get(header) or said_header
        if _line_ok(source, source["question"], said.question, self.catalog):
            return _restored(Shown(said.question.strip(), [*built, other], title), held)
        framed = await self._framed(ctx, source, options, digest, skipped)
        if framed is not None:
            return _restored(framed, held)
        shown = Shown(self.catalog.text(source["question"]), [*built, other], title)
        return _restored(shown, held)

    async def _framed(
        self,
        ctx: Any,
        source: dict[str, Any],
        options: list[AskOption],
        digest: str,
        skipped: set[str],
    ) -> Shown | None:
        """The second try, when the whole rewrite gave nothing: only the sentences on the lines of
        the frame, and the options, are translated; the data block stays as code wrote it. The
        same rules read it (every number, the ids, the binding), so a translation never changes a
        number. ``None`` when the question has no frame line or this call gives nothing either."""
        rows = source["question"].split("\n")
        matches = [(i, _FRAME_LINE.match(row)) for i, row in enumerate(rows)]
        found = [(i, m.group(1), m.group(2)) for i, m in matches if m]
        if not found:
            return None
        texts = [text for _, _, text in found]
        task: dict[str, Any] = {
            "header": source["header"],
            "lines": texts,
            "background": source["background"],
            "options": source["options"],
            **({"binding": source["binding"]} if "binding" in source else {}),
        }
        joined = {**source, "question": "\n".join(texts)}

        last: list[_Frame] = []

        def check(said: _Frame, trace: Any) -> list[str]:
            if len(said.lines) != len(texts) or any("\n" in line for line in said.lines):
                return ["write each line on its own, the same number of lines as given"]
            last[:] = [said]
            pair = _Pair(joined, _as_said(said), self.catalog)
            checked = ((rule, rule.check(pair)) for rule in self.rules)
            return [f"{problem} ({rule.fix})" for rule, problem in checked if problem]

        result = await call(
            ctx,
            replace(CALL_FRAME, timeout_s=_seconds(ctx, "localize_timeout_s") / 2),
            system=self.frame_system,
            role="stage",
            task=task,
            finish=Finish(_Frame, check),
            repairs=2,
            key=f"ask-{self.catalog.language}:frame:{digest}",
        )
        said = result.output if result is not None else (last[0] if last else None)
        if said is None or _ids(_Pair(joined, _as_said(said), self.catalog)):
            return None
        for (i, label, text), line in zip(found, said.lines, strict=True):
            if _line_ok(source, text, line, self.catalog):
                rows[i] = f"{label}: {line.strip()}"
        shown = _built(source, options, said.options, skipped, self.catalog)
        title = self.catalog.headers.get(source["header"]) or _cut(said.header, source["header"])
        return self.catalog.shown("\n".join(rows), shown, "", title)

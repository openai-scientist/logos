"""The provenance tool: the one question about where the data came from. It carries a prefill that
code builds from what the documentation says (the quoted method notes), the source attributes the
agent stated and the confirmed key; the researcher approves it or corrects it, and their answer is
what stands: one record of each part (``ORIGIN_PART``), and the source attributes confirmed with it.
The parts are who made the data, when, where and how it was collected, how the people were sampled,
what one row is, whether the people consented, the licence and the citation if any, and how each
group of columns was measured and over what period. A model cannot know these and must not guess,
so only a recorded reply of the researcher fills them. Every
part is optional: a part they did not say reads "not stated by the researcher" and the snapshot
states it as a limit. Nothing here blocks a run."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from logos_contract.actions import ActionGroup, ActionType, Level, Presence
from logos_contract.artifacts import carried_from
from logos_contract.handoff_decisions import ORIGIN_PART
from logos_engine import Tool
from logos_engine.answering import under_answer
from logos_engine.context import AskOption, RunContext
from logos_engine.harness import (
    Actor,
    HarnessTool,
    answer_ref,
    answer_text,
    answered_by,
    bound_workspace,
    current_workspace,
    owed,
)
from logos_engine.harness.permissions import policy_for
from logos_engine.harness.tool_rules import ToolRule, accepted, describe, observation, violations
from pydantic import BaseModel, Field

from logos_dataset import ledger, method_notes, record
from logos_dataset.record import (
    DATA_KINDS,
    FIELDS,
    NO_VALUE_OWN,
    NO_VALUE_UNPUBLISHED,
    NONE_BY_NATURE,
    NOT_STATED,
    STATE_PREFIX,
)
from logos_dataset.tools.common import on
from logos_dataset.tools.data_source import DATA_SOURCE, typed_words
from logos_dataset.tools.dictionary import attributes_question, confirm_attributes
from logos_dataset.workspace import (
    PRIMARY,
    agent_question,
    agent_words,
    dictionary_of,
    put,
    short_list,
    sources_of,
)

SET_PROVENANCE = ActionType(
    name="dataset.set_provenance", group=ActionGroup.content_judgment, floor=Level.must_ask
)
_FIELD_MAX = 500
#: What code read of the researcher's typed words (``provenance_words``): the parts with their
#: quotes, a proposal until the researcher approves the screen that shows it.
PROPOSED = "provenance_proposed"
#: What code read of the uploaded documentation: the parts it states, each with its quote. These
#: are the agent's proposals, never the researcher's answers.
DOCS_READ = "provenance_read_documents"
#: How many times a typed correction is read again and shown on a screen of its own.
READ_ROUNDS = 2

_SUMMARY = (
    "Ask the researcher once, in one question, where the data came from: who collected it, when, "
    "where and how; how the people were sampled; what one row is; whether the people consented; "
    "the licence and the citation if any; how each group of columns was measured and over what "
    "period. Code prefills what the quoted method notes, the source attributes and the confirmed "
    "key say, for a part you leave out, and shows it in the question; the researcher approves it "
    "or corrects it, and their approval also confirms the source attributes. Only their reply "
    "fills these and you never fill them from the data card or a guess: a part with no prefill "
    f"that they leave out is recorded as '{NOT_STATED}' and stands as a limit. Every part is "
    "optional."
)
_EXAMPLE = (
    'set_provenance(created_by="Department of Sociology", collected_when="Spring 2024", '
    'collected_where="Four clinics in one city", collected_how="Clinic records")'
)


class ProvenanceArgs(BaseModel):
    created_by: str = Field(
        NOT_STATED, description="Who made or collected the dataset, in the researcher's words."
    )
    collected_when: str = Field(
        NOT_STATED, description="When the data was collected, in the researcher's words."
    )
    collected_where: str = Field(
        NOT_STATED,
        description="The setting and region the data was collected in, in the researcher's words.",
    )
    collected_how: str = Field(
        NOT_STATED,
        description="How the rows were collected (a survey, records, a register, a trial), in the "
        "researcher's words.",
    )
    sampling: str = Field(
        NOT_STATED,
        description="How the people were chosen (a draw by chance, everyone, volunteers, those "
        "within reach), in the researcher's words.",
    )
    unit: str = Field(
        NOT_STATED,
        description="What one row is (a student, a visit, a household), in the researcher's words.",
    )
    consent: str = Field(
        NOT_STATED,
        description="Whether the people agreed to take part and to this use, in the "
        "researcher's words.",
    )
    licence: str = Field(
        NOT_STATED, description="The licence of the data, if it has one, in the researcher's words."
    )
    citation: str = Field(
        NOT_STATED,
        description="How to cite the data, if there is a reference, as the researcher gave it.",
    )
    source_url: str = Field(
        NOT_STATED,
        description="The web address where the data is published, if it has one, as the "
        "documentation gives it.",
    )
    doi: str = Field(
        NOT_STATED,
        description="The DOI of the published data, if it has one, as the documents give it.",
    )
    release: str = Field(
        NOT_STATED,
        description="The release or version of the published data that was used, if it has one.",
    )
    data_kind: str = Field(
        NOT_STATED,
        description="published, own_unpublished (the researcher's own, not published), "
        "third_party_unpublished (held by someone else, not published), or unknown when the "
        "researcher cannot say where the data came from.",
    )
    availability: str = Field(
        NOT_STATED,
        description="Unpublished data only: where it can be obtained, or why it cannot be shared, "
        "in the researcher's words.",
    )
    ethics: str = Field(
        NOT_STATED,
        description="Unpublished data only: the ethics approval or the consent basis, in the "
        "researcher's words.",
    )
    measured_how: str = Field(
        NOT_STATED,
        description="How each group of columns was measured (for example grades from school "
        "records, the other columns from a questionnaire), in the researcher's words.",
    )
    measured_period: str = Field(
        NOT_STATED,
        description="Over what period the exposure and the outcome were measured, in the "
        "researcher's words.",
    )


@dataclass(frozen=True)
class _Call:
    parts: dict[str, str]


def _short(call: _Call) -> str | None:
    long = [name for name, text in call.parts.items() if len(text) > _FIELD_MAX]
    if not long:
        return None
    return f"{', '.join(long)} longer than {_FIELD_MAX} characters"


def _placeholder(call: _Call) -> str | None:
    said = [
        name
        for name, text in call.parts.items()
        if name != "data_kind" and record.is_placeholder(text)  # its words are a fixed list
    ]
    return f"{', '.join(said)} say nothing was said" if said else None


def _kind(call: _Call) -> str | None:
    kind = call.parts["data_kind"]
    if kind == NOT_STATED or kind in DATA_KINDS:
        return None
    return f"data_kind '{kind}' is none of {', '.join(DATA_KINDS)}"


RULES = (
    ToolRule(
        f"Each part is at most {_FIELD_MAX} characters.",
        _short,
        "state the part in fewer characters, in the researcher's words",
    ),
    ToolRule(
        "A part that nobody said is left out; text such as 'not stated' or 'unknown' is not an "
        "answer.",
        _placeholder,
        "leave the part out, and for a researcher who cannot say where the data came from set "
        "data_kind to unknown",
    ),
    ToolRule(
        f"data_kind is one of {', '.join(DATA_KINDS)}.",
        _kind,
        "choose one of the kinds, or leave it out",
    ),
)


def _statement(note: dict[str, Any] | None) -> str:
    return "" if not note or note.get("silent") else str(note.get("statement") or "")


def _measured(ws: Any, notes: dict[str, Any], attributes: dict[str, Any]) -> str:
    """How each group of columns was measured: the groups the agent stated, each with what the
    documentation says of its columns (else the way of measuring), then the columns the
    documentation describes outside any group, then the rest of the table."""
    scales = {
        topic.removeprefix(method_notes.SCALE): _statement(note).rstrip(".")
        for topic, note in notes.items()
        if topic.startswith(method_notes.SCALE) and _statement(note)
    }
    groups = attributes.get("measurement_groups") or []
    lines, covered = [], set()
    for group in groups:
        columns = group["columns"]
        covered |= set(columns)
        said = " ".join(dict.fromkeys(scales[c] for c in columns if c in scales))
        lines.append(
            f"{', '.join(columns)}: {said or record.attribute_words(group['measurement'])}"
        )
    lines += [f"{column}: {text}" for column, text in scales.items() if column not in covered]
    overall = attributes.get("measurement")
    if overall and groups:
        lines.append(f"the other columns: {record.attribute_words(overall)}")
    elif overall and not lines:
        lines.append(record.attribute_words(overall))
    return "; ".join(lines)


def _sampling(attributes: dict[str, Any]) -> str:
    sampling = attributes.get("sampling")
    if not sampling:
        return ""
    text = f"{sampling} ({record.attribute_words(sampling)})"
    if larger := attributes.get("larger_set"):
        text += f"; drawn from {larger}"
    if represents := attributes.get("represents"):
        text += f"; stands for that group: {record.attribute_words(represents)}"
    return text


def _unit(ws: Any) -> str:
    for row in dictionary_of(ws):
        if row.get("role") == "key" and row.get("key_confirmed") and row.get("meaning"):
            return f"each row is identified by {row['column']}: {row['meaning']}"
    return ""


def proposals(ws: Any) -> dict[str, tuple[str, str]]:
    """What a catalogue or the documentation states of who published the data: per part its text
    and where it came from. The import record of the file first, then a DOI the documentation
    names with what DataCite holds of it, which wins where both say a part."""
    primary = next((s for s in sources_of(ws) if s["id"] == PRIMARY), {})
    found = {
        part: (text, "the import record of the file")
        for part in ("licence", "citation", "source_url", "doi")
        if (text := primary.get(part))
    }
    if primary.get("origin") == "public" or primary.get("doi"):
        found["data_kind"] = ("published", "the file came from a public repository")
    for part, said in ((ws.get(DOCS_READ) or {}).get("parts") or {}).items():
        found[part] = (said["value"], f'your documentation: "{said["quote"]}"')
    held = ws.get(DATA_SOURCE) or {}
    for part, text in (held.get("fields") or {}).items():
        found[part] = (text, held["sources"][part])
    if "data_kind" not in found:  # a published source stated in a document makes it published
        stated = next((p for p in record.PUBLISHED_PARTS if p in found), None)
        if stated is not None:
            found["data_kind"] = ("published", found[stated][1])
    return found


def prefill(ws: Any) -> dict[str, str]:
    """What the run read of where the data came from, for the parts the researcher has not said:
    the quoted method notes (recruitment, period, the scale of each column), the source attributes
    the agent stated, the key the researcher confirmed, and what a catalogue or the documentation
    states of who published the data. A proposal until they approve it."""
    notes = method_notes.notes(ws)
    attributes = ws.get("source_attributes") or {}
    found = {
        **{part: text for part, (text, _) in proposals(ws).items()},
        "collected_how": _statement(notes.get(method_notes.RECRUITMENT)),
        "collected_when": _statement(notes.get(method_notes.PERIOD)),
        "sampling": _sampling(attributes),
        "unit": _unit(ws),
        "measured_how": _measured(ws, notes, attributes),
    }
    return {name: text for name, text in found.items() if text}


def _plain(text: str) -> str:
    return " ".join(text.split()).lower()


def _merged(ws: Any, args: ProvenanceArgs) -> dict[str, str]:
    """The parts of the question: what was given, else what code read of the researcher's typed
    words, else what they confirmed, else the prefill, else not stated. Where a DOI is held, what
    DataCite states of it beats what the agent gives, and the agent's citation is never the
    data's (a related paper is another record); only words the researcher typed beat them."""
    proposed = prefill(ws)
    read = {p: said["value"] for p, said in ((ws.get(PROPOSED) or {}).get("parts") or {}).items()}
    stored = ws.get("provenance") or {}
    held = ws.get(DATA_SOURCE)
    ruled = {*held["fields"], "citation"} if held else set()
    typed = " ".join(_plain(words) for words in (*typed_words(ws), answer_text()))
    parts = {}
    for name in FIELDS:
        given = getattr(args, name).strip()
        if name in ruled and _plain(given) not in typed:
            given = ""
        if given and given != NOT_STATED:
            parts[name] = given
        elif name in read:
            parts[name] = read[name]  # their latest words stand over what they confirmed before
        elif stored.get(STATE_PREFIX + name) == "confirmed":
            parts[name] = stored[name]  # what the researcher confirmed stands over a new prefill
        else:
            parts[name] = proposed.get(name, NOT_STATED)
    return parts


def _describe(args: ProvenanceArgs) -> str:
    """The one question: each part as it will stand, the passages the prefill rests on, and the
    statements about the source that the approval confirms."""
    ws = current_workspace()
    lines = [
        "Where the data came from. Approve to confirm all of this, or answer no and type what "
        "is wrong; a part marked not stated stays a limit.",
        *record.provenance_lines(_merged(ws, args)),
    ]
    for part, said in ((ws.get(PROPOSED) or {}).get("parts") or {}).items():
        lines.append(f'Read from your words: {record.label(part)}: you wrote "{said["quote"]}"')
    for topic, note in method_notes.notes(ws).items():
        if _statement(note):
            found = note["evidence"]
            lines.append(f'Documentation, {method_notes.label(topic)}: "{found["quote"]}"')
    lines += [
        f"Proposed, not yet yours: {record.label(part)}: {text} (from {source})"
        for part, (text, source) in proposals(ws).items()
    ]
    lines.append(
        "How to answer about the source: approve it as shown; or say the data is your own "
        "unpublished data, or held by someone else (then give where it can be obtained and the "
        "ethics or consent basis); or say you do not know where it came from (the report then "
        "states that as a limit)."
    )
    if ws.get("source_attributes"):
        lines += ["", "Your approval also confirms what is stated of the source:", ""]
        lines.append(attributes_question())
    return "\n".join(lines)


def _stored(parts: dict[str, str]) -> dict[str, str]:
    """The researcher's answer as it stands: each part with who stands behind it. A part they left
    out is unknown, never a confirmed absence; a part that cannot exist for unpublished data says
    so in words and is none by nature, never empty."""
    stored = {name: text.strip() or NOT_STATED for name, text in parts.items()}
    kind = stored["data_kind"] if stored["data_kind"] in DATA_KINDS else "unknown"
    states = {
        name: "unknown" if text == NOT_STATED else "confirmed" for name, text in stored.items()
    }
    # an unknown kind is the researcher's only when they said so; a kind nobody gave is a gap
    typed = stored["data_kind"] in DATA_KINDS
    stored["data_kind"] = kind
    states["data_kind"] = "confirmed" if typed else "unknown"
    if kind in NONE_BY_NATURE:
        cannot = NO_VALUE_UNPUBLISHED + (NO_VALUE_OWN if kind == "own_unpublished" else ())
        for name in cannot:
            if stored[name] == NOT_STATED:
                stored[name], states[name] = NONE_BY_NATURE[kind], "none_by_nature"
    return {**stored, **{STATE_PREFIX + name: state for name, state in states.items()}}


def carry_provenance(ws: Any) -> None:
    """Take the parts of where the data came from that the researcher stated in an earlier run
    (their records, carried in, each with its quote) as the answer that stands, so the question is
    not put again for them. A part they did not state stays a gap."""
    records = ledger.held(ws)
    said = {}
    for part in FIELDS:
        found = ledger.in_force(records, ORIGIN_PART, part)
        if found is not None and found.by == "researcher" and carried_from(found) is not None:
            said[part] = str(found.value)
    if said and ws.get("provenance") is None:
        parts = {name: said.get(name, NOT_STATED) for name in FIELDS}
        put(ws, "provenance", _stored(parts), Actor.code)


def _has_part(stored: dict[str, str]) -> bool:
    """Whether the researcher stated anything: a part left out is not an answer, and an answer
    made only of those would stand in the record as theirs."""
    return any(stored.get(STATE_PREFIX + name) == "confirmed" for name in FIELDS)


def _record(ws: Any, stored: dict[str, str], **given: Any) -> set[str]:
    """Write the researcher's answer, given as ``given`` (``Workspace.put``); the same approval
    confirms the statements about the source the question showed. Returns the attribute
    statements still not known."""
    put(ws, "provenance", stored, Actor.user, **given)
    read = ws.get(PROPOSED) or {}
    if read.get("parts"):  # approved with this screen: what code read stays, as what was read
        put(ws, PROPOSED, {**read, "read": read["parts"], "parts": {}, "shown": True}, Actor.code)
    attributes = ws.get("source_attributes")
    # the researcher saw these statements in this question: code asks again only for new wording
    put(ws, PROVENANCE_ASKED, {"asked": True, "attributes": _stamp(attributes)}, Actor.code)
    return confirm_attributes(ws, attributes, **given)[1] if attributes else set()


PROVENANCE_ASKED = "provenance_asked"
PROVENANCE_ACCEPT = "provenance_accept"
PROVENANCE_LEAVE = "provenance_leave"


def _stamp(attributes: dict[str, Any] | None) -> str | None:
    """The statements about the source as stated, without whether they are confirmed: a code ask is
    made once for each wording of them."""
    if not attributes:
        return None
    said = {k: v for k, v in attributes.items() if k not in ("confirmed", "source_marks")}
    return json.dumps(said, sort_keys=True, default=str)


def _unshown(ws: Any) -> bool:
    """Whether code read the researcher's words into parts that no screen has shown them yet."""
    read = ws.get(PROPOSED) or {}
    return bool(read.get("parts")) and not read.get("shown")


def ask_provenance(ctx: Any, ws: Any, said: str = "") -> bool:
    """Ask where the data came from in the first pass, by code, when the agent did not: the same
    question set_provenance puts, with the same prefill, asked once and uncounted. Only the
    researcher's approval of it as shown records it; a researcher who is away and an agent's
    answer record nothing, and the agent may ask again. Words the researcher typed at it (or at
    any other provenance question) are read into parts by code and shown back on a screen of
    their own, with the quote of each part; a typed correction there is read again. Returns whether
    a question was put to the researcher: a run that asks only what it owes does not put this one,
    and the stage's decision is recorded so the question counts as met, not as asked."""
    attributes = ws.get("source_attributes")
    stamp = _stamp(attributes)
    asked = ws.get(PROVENANCE_ASKED)
    open_attributes = bool(attributes) and not attributes.get("confirmed")
    if not _unshown(ws):
        if asked and asked.get("attributes") == stamp:
            return False  # asked about these statements already
        # a recorded answer is asked again only for statements about the source nobody confirmed
        if ws.get("provenance") is not None and not open_attributes:
            return False
    if owed(ctx):
        _decide(ws)
        put(ws, PROVENANCE_ASKED, {"asked": False, "attributes": stamp}, Actor.code)
        return False
    if policy_for(ctx.request).presence is Presence.away:
        return False
    question, options, answer = _present(ctx, ws, said)
    put(ws, PROVENANCE_ASKED, {"asked": True, "attributes": stamp}, Actor.code)
    for _ in range(READ_ROUNDS):
        said = (answer.text or "").strip()
        if answer.by != "researcher" or answer.option_id == PROVENANCE_LEAVE or not said:
            break
        from logos_dataset.tools import provenance_words  # it imports this module

        if not provenance_words.read(ctx, ws, said):
            break
        question, options, answer = _present(ctx, ws)
    if answer.by == "researcher" and answer.option_id == PROVENANCE_ACCEPT:
        with under_answer(answer.ref("provenance")):
            _record(ws, _stored(_merged(ws, ProvenanceArgs())), answer=answer)
    elif answer.by == "researcher" and answer.option_id != PROVENANCE_LEAVE:
        why = "a typed answer that states no part of the record is not an approval of it"
        ctx.assume(question, [o.label for o in options], options[1].label, why)
    return True


def _decide(ws: Any) -> None:
    """Only the researcher's owed answers are asked, and where the data came from is not put to
    them again. The parts code read from their own words (each with the quote) are recorded as
    theirs, with no screen; what the documents state stays a proposal, not confirmed, and a part
    nobody said stays a limit. One line says so."""
    read = ws.get(PROPOSED) or {}
    said = read.get("parts") or {}
    stored = ws.get("provenance") or {}
    if said:
        parts = {
            name: said[name]["value"]
            if name in said
            else (stored[name] if stored.get(STATE_PREFIX + name) == "confirmed" else NOT_STATED)
            for name in FIELDS
        }
        with under_answer("quote:provenance"):  # each part is the researcher's words, quoted
            put(
                ws,
                "provenance",
                _stored(parts),
                Actor.user,
                answer_ref="quote:provenance",
                said=str(read.get("words") or ""),
                quote=next((str(p.get("quote") or "") for p in said.values()), ""),
            )
        put(ws, PROPOSED, {**read, "read": said, "parts": {}, "shown": True}, Actor.code)
    stored = ws.get("provenance") or {}
    open_ = [part for part in prefill(ws) if stored.get(STATE_PREFIX + part) != "confirmed"]
    # a part is read from a document or a catalogue only when it is quoted or proposed from one;
    # the others are what the agent assumed, with no document behind them
    quoted = {*proposals(ws), "collected_how", "collected_when"}
    said = []
    if documented := [record.label(p) for p in open_ if p in quoted]:
        said.append(f"a document or catalogue states {short_list(documented)}")
    if assumed := [record.label(p) for p in open_ if p not in quoted]:
        said.append(f"the stage assumed {short_list(assumed)} with no document behind it")
    if said:
        ws.note_decided(
            f"Where the data came from: {'; '.join(said)}; these stay proposals, not confirmed by "
            "you, and a part nobody stated stays a limit. To confirm or correct one, say it in "
            "your note."
        )


def _present(ctx: Any, ws: Any, said: str = "") -> tuple[str, list[AskOption], Any]:
    """Put the question with the parts as they stand now; the question, its options and the
    answer. ``said`` is the agent's own question: the parts follow it as the facts they approve."""
    read = ws.get(PROPOSED)
    if read:
        put(ws, PROPOSED, {**read, "shown": True}, Actor.code)
    with bound_workspace(ws):
        parts = _describe(ProvenanceArgs())
    question = agent_question(said, parts) if said else parts
    options = [
        AskOption(
            id=PROVENANCE_ACCEPT,
            label="Approve as shown (recommended)",
            description="Everything shown is confirmed as yours; a part marked not stated stays "
            "a limit.",
        ),
        AskOption(
            id=PROVENANCE_LEAVE,
            label="Leave it for now",
            description="Nothing is confirmed; the data card says not stated by the researcher.",
        ),
    ]
    answer = ctx.ask(
        question,
        options,
        PROVENANCE_ACCEPT,
        "only you know where the data came from; a model must not guess it",
        header="Where the data came from",
        action="dataset.confirm_provenance",
        counted=False,  # code asks it, not the agent, so it spends none of the agent's questions
        **agent_words(ws, said, parts),
    )
    return question, options, answer


def _read_words(ctx: Any, args: Any, typed: str) -> dict[str, Any] | None:
    """The researcher refused the agent's question and typed words: code reads them into parts,
    which the next provenance question shows them to confirm."""
    from logos_dataset.tools import provenance_words  # it imports this module

    kept = provenance_words.read(ctx, current_workspace(), typed)
    if not kept:
        return None
    return {
        "read_by_code": sorted(kept),
        "next": "code read these parts from the researcher's words and shows them back to confirm; "
        "do not fill them yourself",
    }


def _set_provenance(ctx: RunContext, args: ProvenanceArgs) -> dict[str, Any]:
    ws = current_workspace()
    parts = _merged(ws, args)
    # the rules check what the agent gave; the prefill and the researcher's words are code's
    given = {name: getattr(args, name).strip() or NOT_STATED for name in FIELDS}
    if found := violations(RULES, _Call(given)):
        return observation(found)
    if answered_by() != "researcher":
        # a default or an assumed answer is not the researcher saying where the data came from
        return {
            "ok": True,
            "recorded": False,
            "note": "the researcher did not answer, so nothing is recorded and the data card "
            "says not stated by the researcher",
        }
    stored = _stored(parts)
    if not _has_part(stored):
        # nothing was stated: a placeholder is not the researcher's answer
        return {
            "ok": True,
            "recorded": False,
            "note": "no part of where the data came from is stated, so nothing is recorded and "
            "the data card says not stated by the researcher",
        }
    open_ = _record(ws, stored, answer_ref=answer_ref())
    return accepted(
        recorded=True,
        **{name: stored[name] for name in FIELDS},
        **({"attributes_not_known": sorted(open_)} if open_ else {}),
    )


def provenance_tools() -> list[HarnessTool]:
    return [
        HarnessTool(
            Tool(
                "set_provenance",
                describe(_SUMMARY, RULES, [_EXAMPLE]),
                ProvenanceArgs,
                _set_provenance,
                mutates=True,
            ),
            SET_PROVENANCE.name,
            describe=on(ProvenanceArgs, _describe),
            on_words=_read_words,
        )
    ]

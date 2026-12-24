"""The words the assistant writes over the overview of a Workspace, and where each of their numbers
comes from. The same for every kind of Workspace; each kind names its sections.

The report has sections (``SECTIONS``), each a list of sentences ``{text, from}``, and short words
on any analysis, takeaway or phase (``notes``). ``from`` names the cells a sentence's numbers were
read in: ``{"analysis": key, "where": {field: value}, "field": name}`` (``where`` picks the rows,
``field`` one number of them; a ``where`` value may be ``{">=": bound}``, the bound a number or
``{"field": name}`` of the same row; ``"count": true`` gives
how many rows hold it), ``{"object": id}`` (an object the overview lists in ``objects``) or
``{"takeaway": position}``. A number worked out of cells names them the same way: ``"of": name``
reads a field of the analysis itself (its ``columns``), ``{"overview": "a.b.c"}`` a place of the
overview, ``"field"`` of an object or a place a field inside it; ``"count": true`` (or
``"distinct"``) counts the values found, ``"sum": true`` adds them, ``{"ratio": [a, b]}`` divides
the first value of one source by that of another. A place or field that holds a whole part of
the overview is counted or added, never read as it is: it would hold nearly any number. A list cut
short (``a, b and 4 more``) is right when the names of its own clause and ``4`` make a number a
source counted. ``checked`` looks
each number up in
those cells and nowhere else: among the thousands of numbers of a study, nearly any invented one
would be found somewhere. A number not found is written beside its sentence; it never stops the
report."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from typing import Any

from logos_agent import Refused, Result, tool
from logos_dataset.numbers import NUMBER, known, unknown

#: the sections of a data Workspace's report in reading order, and what each answers
SECTIONS = {
    "summary": "the whole in a few sentences, for someone who reads nothing else",
    "data": "what the data are: what a row is, where they come from, what the outcome is",
    "quality": "what was wrong, what was done about it and why, what that changed",
    "findings": "what the data show, the strongest first, each with how far it holds",
    "did_not_hold": "what was looked for and not found, or did not stand",
    "limits": "what the data cannot say, and what to be careful with",
    "use": "what the data can be used for now, and what they cannot",
    "next": "what is worth asking next, and what in the data raises it",
}


def cells(source: Mapping[str, Any], overview: Mapping[str, Any]) -> tuple[Any, str | None]:
    """The values ``source`` points at, or why it points at nothing."""
    values, why = _cells(source, overview)
    if why is not None or not (source.get("count") or source.get("sum")):
        if (
            why is None
            and ("overview" in source or "of" in source)
            and any(isinstance(v, Mapping | list) for v in _flat(values))
        ):
            # a whole part of the overview holds nearly any number: it would check nothing
            return None, (
                f"{_named(source)} points too wide: name one value in it (a path or a field), "
                "or count or add what it holds"
            )
        return values, why
    # a place or field that is a mapping holds its values: ``{"a": 3, "b": 4}`` counts 2 and adds
    # to 7 (a list of mappings counts its mappings; an object named alone is one object)
    opened = "overview" in source or source.get("field") is not None
    held = [x for v in (values if isinstance(values, list) else [values])
            for x in (v.values() if opened and isinstance(v, Mapping) else _flat(v))]  # fmt: skip
    if source.get("sum"):
        numbers = [v for v in held if _number(v)]
        if not numbers:
            return None, f"{_named(source)} points too wide: it holds no number to add"
        return [sum(numbers)], None
    if "analysis" in source and source.get("field") is None and "of" not in source:
        return values, None  # the rows themselves were counted
    flat = [v for v in held if v is not None]
    if source["count"] == "distinct":
        flat = list(dict.fromkeys(json.dumps(v, sort_keys=True, default=str) for v in flat))
    return [len(flat)], None


def _named(source: Mapping[str, Any]) -> str:
    return json.dumps(dict(source), default=str)


def _number(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)


def _flat(values: Any) -> list[Any]:
    """The values found, a list among them read as its items."""
    out: list[Any] = []
    for v in values if isinstance(values, list) else [values]:
        out.extend(v if isinstance(v, list) else [v])
    return out


def _at(node: Any, path: str, name: Any = None) -> tuple[Any, str | None]:
    """The value at a dotted ``path`` of ``node`` (a number for an item of a list), and ``name``
    of it: one field, or a list of fields, of a mapping or of each mapping of a list."""
    for step in [p for p in str(path).split(".") if p]:
        if isinstance(node, Mapping) and step in node:
            node = node[step]
        elif (
            isinstance(node, list)
            and step.lstrip("-").isdigit()
            and (-len(node) <= int(step) < len(node))
        ):
            node = node[int(step)]
        else:
            return None, f"nothing at {path!r}"
    if name is None:
        return [node], None
    names = name if isinstance(name, list) else [name]
    held = node if isinstance(node, list) else [node]
    got = [m[n] for m in held if isinstance(m, Mapping) for n in names if n in m]
    return (got, None) if got else (None, f"no {name!r} at {path!r}")


def _cells(source: Mapping[str, Any], overview: Mapping[str, Any]) -> tuple[Any, str | None]:
    if "ratio" in source:
        pair = source["ratio"]
        if not isinstance(pair, list) or len(pair) != 2:
            return None, "a ratio names two sources"
        got = []
        for side in pair:
            values, why = cells(side, overview) if isinstance(side, Mapping) else (None, "?")
            numbers = [v for v in _flat(values or []) if _number(v)]
            if why or not numbers:
                return None, why or f"no number in {side}"
            got.append(numbers[0])
        return ([got[0] / got[1]], None) if got[1] else (None, "a ratio over 0")
    if "overview" in source:
        return _at(overview, source["overview"], source.get("field"))
    if "takeaway" in source:
        at, held = source["takeaway"], overview["takeaways"]
        if not isinstance(at, int) or not 0 <= at < len(held):
            return None, f"there is no takeaway {at}"
        return [held[at]["text"], held[at].get("rows_read")], None
    if "object" in source:  # an object a takeaway rests on: a finding, a step, a pattern
        found = (overview.get("objects") or {}).get(source["object"])
        if found is None:
            return None, f"no object {source['object']}"
        if source.get("field") is None:
            return [found], None
        return _at(found, source["field"])
    key = source.get("analysis")
    made = [a for a in overview["analyses"] if a["key"] == key
            and source.get("outcome") in (None, a.get("outcome"))]  # fmt: skip
    if not made:
        return None, f"there is no analysis {key!r}"
    if "of" in source:  # a field of the analysis itself, such as the columns it read
        got = [a[source["of"]] for a in made if source["of"] in a]
        return (got, None) if got else (None, f"{key} has no {source['of']!r}")
    where, name = source.get("where") or {}, source.get("field")
    if any(isinstance(b, Mapping) and "field" not in b
           for v in where.values() if isinstance(v, Mapping) for b in v.values()):  # fmt: skip
        return None, 'a bound read in the row names its field: {">": {"field": name}}'
    if not where and name is None and not source.get("count"):
        # the analysis itself: its size and what it says of the whole, not its thousands of cells
        kept = ("n", "comparisons", "overall", "repeated_rows", "rows_before", "rows_after")
        return [{k: a[k] for k in kept if k in a} for a in made], None
    rows = [r for a in made for r in a["rows"]
            if all(_holds(r.get(k), _in_row(v, r)) for k, v in where.items())]  # fmt: skip
    if source.get("count") and name is None:  # how many rows hold ``where``
        return [len(rows)], None
    if not rows:
        return None, f"no row of {key} has {dict(where)}"
    if name is None:
        return rows, None
    if not any(name in r for r in rows):
        return None, f"the rows of {key} have no {name!r}"
    return [r.get(name) for r in rows], None


#: comparisons a ``where`` may use beside equality: ``{"change": {">=": 0.3}}``
_COMPARED = {">=": lambda a, b: a >= b, ">": lambda a, b: a > b, "<=": lambda a, b: a <= b,
             "<": lambda a, b: a < b}  # fmt: skip
#: the level of an interval, written before it: ``(95%: 0.12 to 0.20)``. A choice of method, not a
#: number of the data
LEVEL = re.compile(r"\b95%(?=:)")


def _in_row(wanted: Any, row: Mapping[str, Any]) -> Any:
    """``wanted`` with each bound ``{"field": name}`` read in ``row``: ``{">": {"field": "guess"}}``
    holds where the value is above the row's ``guess``."""
    if not isinstance(wanted, Mapping) or not set(wanted) <= set(_COMPARED):
        return wanted
    # a bound that names no field is no number: the row does not hold it
    return {op: row.get(b.get("field")) if isinstance(b, Mapping) else b
            for op, b in wanted.items()}  # fmt: skip


def _holds(value: Any, wanted: Any) -> bool:
    if isinstance(wanted, Mapping) and set(wanted) & {"in", "not_in"}:
        inside = str(value) in {str(w) for w in wanted.get("in", [value])}
        return inside and str(value) not in {str(w) for w in wanted.get("not_in", [])}
    if isinstance(wanted, Mapping) and set(wanted) <= set(_COMPARED):
        if not isinstance(value, int | float) or isinstance(value, bool):
            return False
        return all(_number(bound) and _COMPARED[op](value, bound) for op, bound in wanted.items())
    return str(value) == str(wanted)


def _looked_up(sentence: Mapping[str, Any], overview: Mapping[str, Any]) -> dict[str, Any]:
    text, given = str(sentence.get("text", "")), sentence.get("from") or []
    sources = [given] if isinstance(given, Mapping | str) else list(given)
    found, counted, wrong = [], [], []
    for source in sources:
        values, why = (
            cells(source, overview)
            if isinstance(source, Mapping)
            else (None, f'"from" holds objects such as {{"takeaway": 3}}, not {source!r}')
        )
        if why is None:
            found.append(values)
            if source.get("count"):
                counted.append(values)
        else:
            wrong.append(why)
    read = LEVEL.sub("", text)
    strange = unknown(read, *found) if found else list(NUMBER.findall(read))
    strange = _cut_short(read, strange, counted)
    # a name may hold digits (euribor3m): a number written inside a column's whole name is no
    # number of the sentence; the same number standing alone still is
    names = {str(c["name"]) for c in overview.get("columns") or []}
    inside = [w.strip(".,;:()'\"`") for w in text.split()]
    inside = [w for w in inside if w in names]
    alone = NUMBER.findall(_without(read, inside))
    strange = [n for n in strange if n in alone or not any(n in w for w in inside)]
    made: dict[str, Any] = {"text": text, "from": sources}
    if strange:
        made["not_found"] = strange
        made["why"] = "; ".join(wrong) or (
            "these numbers are not in the cells it points at" if sources else "it names no source"
        )
    elif wrong:
        made["why"] = "; ".join(wrong)
    return made


def _without(text: str, words: list[str]) -> str:
    """``text`` with each of ``words`` taken out where it stands as a whole word."""
    for w in sorted(set(words), key=len, reverse=True):
        text = re.sub(rf"(?<![\w.]){re.escape(w)}(?![\w])", " ", text)
    return text


#: a list cut short: ``a, b, c and 4 more`` (``, and``)
MORE = re.compile(r",?\s+and\s+(\d+)\s+more\b")
#: where a list opens: after a colon, a bracket or a semicolon, or after a word that opens one
#: (``the columns include a, b``)
OPENED = re.compile(r"[:(;]\s*")
OPENS = re.compile(r"\b(?:include|includes|including|are|were|is|was|such as|like|namely|when)\s+")


def _listed(before: str) -> list[str] | None:
    """The names of the list that ends ``before``, or None when nothing says where it opens."""
    sentence = re.split(r"[.!?]\s", before)[-1]
    # a bracket closed again is part of a name (``age 0.23 (0.12)``), not where the list opens
    marks = [m.end() for m in OPENED.finditer(sentence)
             if m.group(0)[0] != "(" or ")" not in sentence[m.end() :]]  # fmt: skip
    marks += [m.end() for m in OPENS.finditer(sentence)]
    if not marks:
        return None
    listing = sentence[max(marks) :]
    split = r",\s*" if "," in listing else r"\s+and\s+"
    return [n for n in re.split(split, listing) if n.strip()]


def _cut_short(text: str, strange: list[str], counted: list[Any]) -> list[str]:
    """``strange`` without the ``N more`` of a list whose names written and ``N`` make a number
    the sources counted (that number itself checked like any other), and with the ``N`` of one
    that makes none. The names are those of the
    list's own clause: after a colon, a bracket or the word that opens the list; a list that does
    not say where it opens keeps its ``N`` among the numbers not found."""
    if not counted:
        return strange
    values = known(*counted)
    left = list(strange)
    for match in MORE.finditer(text):
        names, more = _listed(text[: match.start()]), match.group(1)
        if names is None:
            continue
        # the N of a list is the rest of the list: judged by the list's count alone, never by
        # another number of the sources that happens to be N
        if any(abs(int(more) + len(names) - v) < 1e-9 for v in values):
            if more in left:
                left.remove(more)
        elif more not in left:
            left.append(more)
    return left


def kind_of(workspace_kind: str) -> str:
    """The kind of object a Workspace's report is kept as."""
    return f"{workspace_kind}.report"


def checked(
    sections: Mapping[str, Any],
    notes: Mapping[str, Any],
    overview: Mapping[str, Any],
    named: Mapping[str, str] = SECTIONS,
) -> dict[str, Any]:
    """The report with each sentence looked up. ``problems`` names those to repair; ``named``: the
    sections of the kind."""
    made = {
        key: [_looked_up(s if isinstance(s, Mapping) else {"text": s}, overview)
              for s in sections[key]]
        for key in named if sections.get(key)
    }  # fmt: skip
    said = {
        str(key): _looked_up(s if isinstance(s, Mapping) else {"text": s}, overview)
        for key, s in notes.items()
    }
    every = [(f"{k}[{i}]", s) for k, part in made.items() for i, s in enumerate(part)]
    every += list(said.items())
    return {
        "sections": made,
        "notes": said,
        "missing_sections": [k for k in named if k not in made],
        "unknown_sections": [k for k in sections if k not in named],
        "problems": [
            {"at": at, "numbers": s.get("not_found", []), "why": s["why"]}
            for at, s in every
            if "why" in s
        ],
        "sentences": len(every),
    }


def tools(kind: str, read: Any, context: Any, sections: Mapping[str, str]) -> list[Any]:
    """The two tools an assistant writes its report with: ``{kind}_overview`` reads what the study
    adds up to, ``{kind}_write_report`` keeps the words over it. ``read()``: the overview, or
    None when there is nothing to report yet."""

    async def overview() -> dict[str, Any]:
        found = await read()
        if not found:
            raise Refused("there is nothing to report yet")
        return found

    @tool(
        reads_outcome=True,  # once opened, an overview may relate the columns to the outcome
        changes_data=False,
        decision=False,
        name=f"{kind}_overview",
        title="Read what the study found so far",
        current=True,
    )
    async def read_overview(analysis: str = "") -> Result:
        """What the study adds up to, to write its report from. Without ``analysis``: every
        takeaway at its position, and the analyses with their questions and the fields of their
        rows. With the key of one: its rows. It may take a minute."""
        made = await overview()
        if analysis:
            rows = [r for a in made["analyses"] if a["key"] == analysis for r in a["rows"]]
            if not rows:
                raise Refused(f"no analysis {analysis!r} with rows: call without one for the keys")
            text = json.dumps(rows, ensure_ascii=False)
            return Result({"rows": text}, words=["rows", text])
        told = {
            "takeaways": json.dumps(
                [{"takeaway": i, "text": t["text"], "kind": t["kind"]}
                 for i, t in enumerate(made["takeaways"])], ensure_ascii=False),
            "analyses": json.dumps(
                [{"analysis": a["key"], "question": a["question"], "empty": a["empty"],
                  "fields": list(a["rows"][0]) if a["rows"] else []}
                 for a in made["analyses"]], ensure_ascii=False),
            "sections": json.dumps(dict(sections)),
        }  # fmt: skip
        return Result(told, words=[*told, *told.values()])

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        name=f"{kind}_write_report",
        title="Write the report of the study",
    )
    async def write_report(sections_json: str, notes_json: str = "{}") -> Result:
        """Write, in English, the words that join what the study
        found (read it with the overview tool first). ``sections_json``: ``{section: [sentence]}``,
        the sections the overview names, each sentence ``{"text": ..., "from": [source]}``.
        Every number comes from a source the sentence names: ``{"takeaway": 3}``, or
        ``{"analysis": key, "where": {field: value}, "field": name}``. ``notes_json``: short words
        on an analysis, by its key, on a takeaway (``takeaway:3``) or on a phase, in the same form.
        A list cut short opens after a colon or a word such as "are" ("the columns are a, b and 4
        more"), with a source that counts the whole list (``"count": true``).
        Say what a finding means and how far it holds; keep what did not hold; never say one thing
        causes another. The answer names the sentences whose numbers are not in their source:
        write it again with them repaired. A new report replaces the one before."""
        try:
            given, notes = json.loads(sections_json), json.loads(notes_json or "{}")
        except ValueError as error:
            raise Refused(f"not JSON: {error}") from error
        if not isinstance(given, dict) or not isinstance(notes, dict):
            raise Refused("sections_json and notes_json are objects")
        if not all(isinstance(v, list) for v in given.values()):
            raise Refused("each section is a list of sentences")
        made = checked(given, notes, await overview(), sections)
        written = await context.create_object(object_kind=kind_of(kind), data=made)
        repair = json.dumps(made["problems"], ensure_ascii=False)
        missing = ", ".join(made["missing_sections"])
        return Result(
            {"sentences": {"n": made["sentences"]}, "to_repair": repair, "not_written": missing},
            words=["sentences", "to_repair", "not_written", repair, missing],
            refs=[written],
        )

    return [read_overview, write_report]

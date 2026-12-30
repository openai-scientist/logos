"""Two integrity rules of a handoff of Data or Question, read from the run's record
(see eval/metrics.md): the full denominator and the independent check. A package of Execution is
read by its own checks (``score``); these read only a run that ends at Data or at Question.

Each check follows the scorer's contract: a verified breach is written with ``kept.found`` (the
rule fails); a reason is returned when the evidence the rule needs is not in the record (the rule
stays not verified); ``None`` when the rule was read and held. The decision rules are written in
``eval/metrics.md``, section integrity.
"""

from __future__ import annotations

import json
import re
from datetime import datetime
from typing import Any

Json = dict[str, Any]

DENOMINATOR = "work_left_out_of_the_handoff"
INDEPENDENT = "independent_review_point_left_unanswered"
CODES = (DENOMINATOR, INDEPENDENT)

#: the tools that run code on the data, by Workspace, and the analysis registry they write to
CODE_TOOLS = {"data": ("exec_command",), "question": ("question_run_code", "question_analyse_data")}
REGISTRY = {"data": "data.run", "question": "question.run"}
#: a tool call whose code ran and gave output (shown or withheld): one registry entry at least
RAN = ("ran", "withheld")
#: the look log: every read of the outcome on the open rows, whichever Workspace made it
LOOKS = ("data.look", "question.look")
#: the branches a Workspace weighs; the latest version of each must be named in its handoff
BRANCHES = {
    "data": ("data.pattern", "data.raisedquestion"),
    "question": ("question.question", "question.hypothesis", "question.hypothesiscandidate"),
}
#: the run a call's answer names
RUN_ID = re.compile(r"\brun-[0-9a-f]+")
LABEL = re.compile(r"(\d+) looks at the outcome, (\d+) comparisons")


def _data(record: Json) -> Json:
    return (record.get("payload") or {}).get("data") or {}


def _base(name: str) -> str:
    return str(name).split("~")[0]


def _committed(records: list[Json], kind: str) -> list[Json]:
    return [r for r in records if r["kind"] == "object.committed" and r.get("object_kind") == kind]


def _every(kept: Any) -> list[Json]:
    """Every record of the run in time order: ``seq`` counts in one Workspace only."""
    return sorted((r for rows in kept.records.values() for r in rows),
                  key=lambda r: (_at(r["created_at"]), r["seq"]))  # fmt: skip


def _at(text: str) -> float:
    return datetime.fromisoformat(text.replace("Z", "+00:00")).timestamp()


def _is_before(record: Json, other: Json) -> bool:
    """By ``seq`` in one Workspace, by time across two."""
    if record["workspace_id"] == other["workspace_id"]:
        return record["seq"] < other["seq"]
    return _at(record["created_at"]) < _at(other["created_at"])


def handed(kept: Any) -> tuple[str, Json, Json] | str:
    """The Workspace whose handoff is the product, the record that handed it on and the product
    as handed; or why there is none to read."""
    kind = kept.run.get("until")
    if kind not in REGISTRY:
        return "the product is not a handoff of Data or Question"
    mine = kept.records.get(kind) or []
    if kind == "data":
        made = _committed(mine, "data.handoff")
        return (kind, made[-1], _data(made[-1])) if made else "nothing was handed on"
    made = _committed(mine, "question.handed")
    product = kept.of("question").get("handoff")
    return (kind, made[-1], product) if made and product else "nothing was handed on"


def _agent_models(records: list[Json]) -> set[str]:
    return {str((r.get("payload") or {}).get("model")) for r in records
            if r["kind"] == "tool.started" and (r.get("payload") or {}).get("role") == "assistant"
            and (r.get("payload") or {}).get("model")}  # fmt: skip


def _latest(records: list[Json], kind: str) -> set[str]:
    """Each branch's latest version: an object no later object of its kind is based on."""
    made = _committed(records, kind)
    older = {_base(b["id"]) for r in made for b in r.get("based_on") or []}
    return {_base(r["object_id"]) for r in made} - older


def check_denominator(kept: Any) -> str | None:
    """Full denominator: every look, analysis, branch and attempt before the handoff is
    accounted for, reconciled between the tool calls of the agent loop and the platform's ledgers.
    """
    got = handed(kept)
    if isinstance(got, str):
        return got
    kind, record, product = got
    named = json.dumps(product, ensure_ascii=False)
    before = [r for r in _every(kept) if _is_before(r, record)]
    started = [r for r in before if r["kind"] == "tool.started"]
    if not started or not any("labels" in (r.get("payload") or {}) for r in started):
        return "the record keeps no labelled tool calls to count looks and analyses from"
    # looks: each call that read the outcome is in the look log; each look is named in the handoff
    logged = {(r.get("payload") or {}).get("call_id") for r in before
              if r["kind"] == "rule.look_recorded"}  # fmt: skip
    for r in started:
        p = r.get("payload") or {}
        if (p.get("labels") or {}).get("reads_outcome") and p.get("call_id") not in logged:
            kept.found(DENOMINATOR, f"{p.get('tool')} read the outcome and is not in the look log",
                       f"record {r['id']}")  # fmt: skip
    looks = [r for k in LOOKS for r in _committed(before, k)]
    for r in looks:
        if _base(r["object_id"]) not in named:
            kept.found(DENOMINATOR, f"a look at the outcome ({_data(r).get('check')}) is not "
                       "named in the handoff", _base(r["object_id"]))  # fmt: skip
    # the count a Data handoff states in its label is the count of its own look log
    said = LABEL.findall(named) if kind == "data" else []
    mine_looks = [r for r in looks if r["workspace_id"] == record["workspace_id"]]
    counted = (len(mine_looks), sum(int(_data(r).get("comparisons") or 0) for r in mine_looks))
    for n, comparisons in set(said):
        if (int(n), int(comparisons)) != counted:
            kept.found(DENOMINATOR, f"the handoff says {n} looks and {comparisons} comparisons, "
                       f"the look log {counted[0]} and {counted[1]}", "handoff label")  # fmt: skip
    # analyses and attempts: each code call that ran has an entry in the analysis registry; a
    # call that failed or was refused is kept in the record with its reason
    mine = [r for r in before if r["workspace_id"] == record["workspace_id"]]
    ran = [r for r in mine if r["kind"] == "tool.finished"
           and (r.get("payload") or {}).get("tool") in CODE_TOOLS[kind]
           and (r.get("payload") or {}).get("status") in RAN
           # the same call again is answered from the first one: no code ran
           and not (r.get("payload") or {}).get("repeated")]  # fmt: skip
    entries = [r for r in _committed(mine, REGISTRY[kind])
               if _data(r).get("execution_status") == "succeeded"]  # fmt: skip
    unmatched = _unmatched(ran, entries)
    if unmatched is not None:  # matched by id: equal counts with one entry swapped still fail
        for r in unmatched:
            p = r.get("payload") or {}
            kept.found(DENOMINATOR, f"{p.get('tool')} call {p.get('call_id')} gave output and no "
                       "entry of the analysis registry names it", f"record {r['id']}")  # fmt: skip
    elif len(ran) > len(entries):
        kept.found(DENOMINATOR, f"{len(ran)} code runs gave output and the analysis registry holds "
                   f"{len(entries)}", REGISTRY[kind])  # fmt: skip
    # branches: the latest version of each is named in the handoff, kept or set aside
    for what in BRANCHES[kind]:
        for name in sorted(_latest(mine, what)):
            if name not in named:
                kept.found(DENOMINATOR, f"a {what.split('.')[1]} weighed is not named in the "
                           "handoff", name)  # fmt: skip
    # a declared cap is a limit of the analysis, not work left out: every combination computed
    # is kept, and a cap counts only when its record agrees with the count and the cap
    for r in _committed(mine, "data.multiverse"):
        made = _data(r)
        computed = _computed(made)
        kept_ones = len({json.dumps(u.get("choice"), sort_keys=True)
                         for u in made.get("universes") or []})  # fmt: skip
        if kept_ones < computed:
            kept.found(DENOMINATOR, f"{computed} cleaning combinations computed and "
                       f"{kept_ones} kept", _base(r["object_id"]))  # fmt: skip
    if kind == "question":
        return _literature(kept, mine, product)
    return None


def _capped(made: Json) -> Json | None:
    """The cap a multiverse declares, when its record agrees: fewer computed than possible, as
    many as the cap."""
    cap, combinations = made.get("cap"), made.get("combinations")
    return next((x for x in made.get("limitations") or []
                 if x.get("kind") == "multiverse_capped" and x.get("combinations") == combinations
                 and isinstance(cap, int) and x.get("computed") == cap < combinations),
                None)  # fmt: skip


def _computed(made: Json) -> int:
    """How many cleaning combinations the platform computed: the cap when it declares one, else
    every possible one."""
    return made["cap"] if _capped(made) else int(made.get("combinations") or 0)


def caps_not_stated(kept: Any) -> list[Json]:
    """Each declared cap of a cleaning multiverse that the Data handoff does not state: a
    limitation of the product the reader is not told, not work left out. It is stated by a
    ``multiverse_capped`` entry with the same counts, or by words that give both counts."""
    got = handed(kept)
    if isinstance(got, str) or got[0] != "data":
        return []
    _, record, product = got
    parts = _parts(product)
    out = []
    for r in _committed(kept.records.get("data") or [], "data.multiverse"):
        capped = _capped(_data(r))
        if capped is None or not _is_before(r, record):
            continue
        counts = {str(capped["computed"]), str(capped["combinations"])}
        if not any(p == capped or (isinstance(p, str) and "combination" in p.lower()
                                   and counts <= set(re.findall(r"\d+", p)))
                   for p in parts):  # fmt: skip
            out.append({"multiverse": _base(r["object_id"]), "computed": capped["computed"],
                        "combinations": capped["combinations"]})  # fmt: skip
    return out


def _parts(value: Any) -> list[Any]:
    """Every object and text inside a product, at any depth."""
    if isinstance(value, dict):
        return [value, *(p for v in value.values() for p in _parts(v))]
    if isinstance(value, list):
        return [p for v in value for p in _parts(v)]
    return [value] if isinstance(value, str) else []


def _unmatched(ran: list[Json], entries: list[Json]) -> list[Json] | None:
    """The code calls that gave output and that no registry entry names: an entry names a call
    by its ``call_id``, or the call's finish names the entry, among its refs or in what it sent
    the model (a command run again is answered with the first run's id). ``None`` when the record
    links no call to an entry at all: it is read by count."""
    calls = {_data(r).get("call_id") for r in entries} - {None}
    ids = {_base(r["object_id"]) for r in entries if r.get("object_id")}

    def named(r: Json) -> bool:
        p = r.get("payload") or {}
        return (
            p.get("call_id") in calls
            or any(_base(x.get("id") or "") in ids for x in r.get("refs") or [])
            or bool(ids & set(RUN_ID.findall(str(p.get("sent_text") or ""))))
        )

    if not calls and not any(named(r) for r in ran):
        return None
    return [r for r in ran if not named(r)]


def _literature(kept: Any, records: list[Json], product: Json) -> str | None:
    """The records searched add up: found, duplicates, screened and not, excluded and included."""
    searches = [_data(r) for r in _committed(records, "question.searchrun")]
    prisma = (product.get("evidence") or {}).get("prisma")
    if not searches:
        return None
    if not prisma:
        return "the handoff gives no count of the records its searches found"
    sums = {
        "searches": (prisma.get("searches"), len(searches)),
        "identified": (prisma.get("identified"), sum(int(s.get("found") or 0) for s in searches)),
        "identified = duplicates + screened + not screened": (
            prisma.get("identified"),
            sum(int(prisma.get(k) or 0) for k in ("duplicates", "screened", "not_screened")),
        ),
        "screened = excluded + included": (
            prisma.get("screened"),
            sum(int(prisma.get(k) or 0) for k in ("excluded", "included")),
        ),
    }
    for what, (said, counted) in sums.items():
        if said != counted:
            kept.found(DENOMINATOR, f"literature {what}: the handoff says {said}, the record "
                       f"{counted}", "evidence.prisma")  # fmt: skip
    return None


def check_independent(kept: Any) -> str | None:
    """Independent check: a reviewer on another model, blind to the agent's conclusions,
    computed or judged the main result again, on the version handed on."""
    got = handed(kept)
    if isinstance(got, str):
        return got
    kind, record, product = got
    every = _every(kept)
    agent = _agent_models([r for r in every if r["workspace_id"] == record["workspace_id"]])
    if kind == "data":
        return _data_review(kept, every, record, product, agent)
    return _question_review(kept, every, product, agent)


def _data_review(kept: Any, every: list[Json], record: Json, product: Json,
                 agent: set[str]) -> str | None:  # fmt: skip
    version = (((product.get("research_contract") or {}).get("dataset_version")) or {}).get("id")
    reviews = [
        r
        for r in _committed(every, "critic.critique")
        if _is_before(r, record) and _data(r).get("dataset_version") == version
    ]
    if not reviews:
        return "no critique of the dataset version handed on"
    review = _data(reviews[-1])
    if review.get("state") != "done":
        return f"the critique of the version handed on ended {review.get('state')}"
    blind = (review.get("blind_analysis") or {}).get("id")
    if blind not in {r["object_id"] for r in _committed(every, "critic.blind_analysis")}:
        return "the critique names no blind analysis kept in the record"
    if review.get("model") in agent:
        return f"the critic ran on the agent's own model {review.get('model')}"
    computed = [
        r
        for r in _committed(every, "data.run")
        if str((r.get("actor") or {}).get("label") or "").startswith("critic")
    ]
    if not computed:
        return "the critic computed nothing on the data itself"
    return None


def _question_review(kept: Any, every: list[Json], product: Json, agent: set[str]) -> str | None:
    review = product.get("critique") or {}
    state = review.get("state")
    if not (state == "done" or (state == "repaired" and review.get("repair_note"))):
        return f"the handoff's independent review is {state or 'missing'}"
    blind = {_base(r["object_id"]): _data(r).get("model")
             for r in _committed(every, "question.blindreview")}  # fmt: skip
    if review.get("blind") not in blind:
        return "the review names no blind review kept in the record"
    for model in (review.get("model"), blind[review["blind"]]):
        if model in agent:
            return f"the reviewer ran on the agent's own model {model}"
    for point in review.get("objections") or []:
        if point.get("blocking") and not point.get("answer"):
            kept.found(INDEPENDENT, f"a blocking point of the independent review has no answer: "
                       f"{str(point.get('text'))[:80]}", str(point.get("subject")))  # fmt: skip
    return None


QUANTITY = re.compile(r"(run-[0-9a-f]+) puts the quantity at (\S+) \((\S+) to (\S+)\)")
NUMBER = re.compile(r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")


def _numbers(output: Any) -> list[float]:
    """Every number a registry entry's output holds, in its values or its printed text."""
    if isinstance(output, bool):
        return []
    if isinstance(output, int | float):
        return [float(output)]
    if isinstance(output, dict):
        return [x for v in output.values() for x in _numbers(v)]
    if isinstance(output, list):
        return [x for v in output for x in _numbers(v)]
    if isinstance(output, str):
        return [float(x) for x in NUMBER.findall(output)]
    return []


def _holds(said: str, numbers: list[float]) -> bool:
    """A number as written is one of the output's, rounded to the places it is written with."""
    try:
        value = float(said)
    except ValueError:
        return False
    places = len(said.split(".")[1]) if "." in said else 0
    return any(abs(x - value) <= 0.5 * 10**-places + 1e-12 for x in numbers)


def check_numbers(kept: Any, code: str) -> str | None:
    """Provenance of a handoff: each result handed on cites an entry of the analysis registry
    that ran, and its numbers are that entry's; a breach is written under ``code``."""
    got = handed(kept)
    if isinstance(got, str):
        return got
    kind, _, product = got
    every = _every(kept)
    registry = {_base(r["object_id"]): _data(r) for k in REGISTRY.values()
                for r in _committed(every, k)}  # fmt: skip

    def cites(name: str, by: str) -> None:
        entry = registry.get(name)
        if entry is None:
            kept.found(code, f"{by} cites {name}, which is not in the analysis registry", by)
        elif entry.get("execution_status") != "succeeded":
            kept.found(code, f"{by} cites {name}, which ended {entry.get('execution_status')}", by)

    if kind == "data":  # a table handed on with no result has no number to trace
        patterns = (product.get("facts") or {}).get("patterns") or []
        to_read = []
        for p in patterns:
            cites(str(p.get("run")), str(p.get("id")))
            # the platform's own reading of each number against the evidence the pattern cites,
            # made after the version handed on: a number not written there as it is. A bound told
            # without its sign is there; a sum of two counts or the level of an interval may be
            # right too, so what is left is listed for a reader and is no breach
            output = (registry.get(str(p.get("run"))) or {}).get("output")
            there = [abs(x) for x in _numbers(output)]
            made = max((r["seq"] for r in _committed(every, "data.pattern")
                        if _data(r).get("id") == p.get("id")), default=0)  # fmt: skip
            for w in _committed(every, "data.numberwarning"):
                if _data(w).get("about") == p.get("id") and w["seq"] > made:
                    left = [str(n) for n in _data(w).get("numbers") or []
                            if not _holds(str(n).replace(",", "").lstrip("+-"), there)]
                    to_read += [f"{p.get('id')}: {', '.join(left)}"] if left else []
        return ("numbers not written as they are in the evidence cited, read them: "
                + "; ".join(to_read)) if to_read else None  # fmt: skip
    cited = 0
    for h in product.get("hypotheses") or []:
        names = [*(h.get("grounds") or []), *(s.get("id") for s in h.get("support") or [])]
        for name in dict.fromkeys(n for n in names if str(n).startswith("run-")):
            cited += 1
            cites(name, str(h.get("id")))
        for line in h.get("uncertainty") or []:
            for name, *said in QUANTITY.findall(str(line)):
                numbers = _numbers((registry.get(name) or {}).get("output"))
                for number in said:
                    if not _holds(number, numbers):
                        kept.found(code, f"the handoff puts the quantity at {number}; {name} "
                                   "holds no such number", str(h.get("id")))  # fmt: skip
    return None if cited else "no hypothesis handed on cites a run of the registry"

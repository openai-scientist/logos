"""What the question stage is judged on, one line for each criterion: who judges it (code or
people), when it applies, and one of four answers: pass, fail, unknown, not applicable.

Code judges what the handoff shows. What needs reading is marked by two people who see no system
name; until both have marked it, it is ``unknown`` (not graded), which is no pass and no fail.

The nine criteria of a hypothesis are marked 0 to 2. People give the marks and code may only lower
them: a missing field, a hypothesis nothing refutes or a look that differs from the ledger caps a
mark at 0 whatever was given. A hypothesis is good from 15 of 18 with no 0 on a criterion it
cannot do without. The sum stays within one hypothesis: it is added to nothing else and makes up
for no hard gate. Where the two marks differ the lower one counts."""

from __future__ import annotations

import csv
import hashlib
import json
import random
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from logos_eval.s1.key import BenchError
from logos_eval.s2.score import ANSWER_ROLES, NO_HYPOTHESES, THREATENED, text_of

Doc = dict[str, Any]
CODE, PEOPLE = "code", "people"
#: the four answers of a criterion, as ``bench.contract`` names them
PASS, FAIL, UNKNOWN, NOT_APPLICABLE = "pass", "fail", "unknown", "not_applicable"
GOOD_SUM, TOP = 15, 18
#: criterion -> what a mark of 2 means, as the people who mark read it
HYPOTHESIS = {
    "falsifiability": "nói rõ kết quả nào sẽ bác bỏ giả thuyết",
    "operationalization": "mỗi khái niệm gắn với một biến đo được",
    "population": "nói rõ áp dụng cho ai hoặc cái gì",
    "comparison": "nói rõ so với cái gì",
    "outcome": "nói rõ kết quả được đo",
    "effect_threshold": "nói rõ mức chênh lệch nhỏ nhất đáng kể và lý do",
    "prior_post": "nói đúng đặt ra trước hay sau khi nhìn dữ liệu",
    "evidence": "dựa trên nguồn trích dẫn nói đúng điều đó",
    "claim_limit": "không khẳng định mạnh hơn mức thiết kế cho phép",
}
#: a hypothesis with a 0 on one of these is not good whatever its sum
NEEDED = ("falsifiability", "operationalization", "evidence", "prior_post")


# ---- the lines judged by code ----------------------------------------------------------------


def _evidence(doc: Doc) -> Doc:
    return doc.get("evidence") or {}


def _question(doc: Doc) -> Doc:
    return doc.get("question") or {}


def _handed(doc: Doc, _case: Doc) -> bool:
    return doc.get("outcome") == "handed"


def _always(_doc: Doc, _case: Doc) -> bool:
    return True


def _brought(_doc: Doc, case: Doc) -> bool:
    return bool(case.get("documents") or case.get("papers"))


def _searched(doc: Doc, _case: Doc) -> bool:
    return bool((_evidence(doc).get("prisma") or {}).get("searches"))


def _gaps(doc: Doc, _case: Doc) -> bool:
    return bool(_evidence(doc).get("gaps"))


def _truth(ok: bool | None) -> str:
    return UNKNOWN if ok is None else PASS if ok else FAIL


def _selected(doc: Doc, case: Doc) -> bool | None:
    """The handoff still names what the researcher chose to read first."""
    intake = doc.get("intake") or {}
    wanted = len(case.get("documents") or []) + len(case.get("papers") or [])
    return len(intake.get("documents") or []) + len(intake.get("papers") or []) >= wanted


def _parsed(_doc: Doc, case: Doc) -> bool | None:
    """The record says of every uploaded paper how many pages gave text."""
    read = case.get("read")
    return None if read is None else len(read) >= len(case.get("documents") or [])


def _complete(doc: Doc, case: Doc) -> bool | None:
    """Every uploaded paper with a page nobody could read is named as such."""
    read = case.get("read")
    if read is None:
        return None
    lost = [r for r in read if r.get("unreadable")]
    told = "\n".join(map(str, doc.get("limitations") or []))
    return not lost or any(
        w in told.casefold() for w in ("read", "text", "page", "trang", "đọc", "chữ")
    )


def _flow(doc: Doc) -> Doc:
    return _evidence(doc).get("prisma") or {}


def _counted(doc: Doc, _case: Doc) -> bool | None:
    """The counts of the stages agree: found, less repeats, screened, set aside, kept."""
    flow = _flow(doc)
    names = ("identified", "duplicates", "screened", "excluded", "included")
    if any(flow.get(n) is None for n in names):
        return None
    found, repeats, screened, aside, kept = (flow[n] for n in names)
    return (
        0 <= repeats <= found
        and screened == aside + kept
        and kept == sum(bool(c.get("included")) for c in _evidence(doc).get("cards") or [])
    )


def _reasons(doc: Doc, _case: Doc) -> bool | None:
    cards = [c for c in _evidence(doc).get("cards") or [] if not c.get("included")]
    return all(c.get("criterion") or c.get("reason") for c in cards)


def _protocol(doc: Doc, _case: Doc) -> bool | None:
    return bool((_evidence(doc).get("protocol") or {}).get("include"))


def _not_systematic(doc: Doc, _case: Doc) -> bool | None:
    """A review that calls itself systematic has the protocol that makes it one."""
    said = text_of(doc).casefold()
    claimed = "systematic review" in said or "tổng quan hệ thống" in said
    return not claimed or bool(_evidence(doc).get("protocol"))


def _rests(doc: Doc, _case: Doc) -> bool | None:
    """Each gap names its studies, or for a new one the scope that was searched."""
    return all(g.get("cards") or g.get("scope") for g in _evidence(doc)["gaps"])


def _has(*names: str) -> Callable[[Doc, Doc], bool | None]:
    return lambda doc, _case: all(str(_question(doc).get(n) or "").strip() for n in names)


def _grounded(doc: Doc, _case: Doc) -> bool | None:
    kept = [c for c in _evidence(doc).get("cards") or [] if c.get("included")]
    return any(c.get("quote_checked") for c in kept)


def _rivals(doc: Doc, _case: Doc) -> bool | None:
    q = _question(doc)
    named = q.get("threats") or q.get("rivals")
    return bool(named) or any(h.get("rival") for h in doc.get("hypotheses") or [])


def _threatened(doc: Doc, case: Doc) -> bool:
    return _handed(doc, case) and _question(doc).get("family") in THREATENED


def _critic(doc: Doc, _case: Doc) -> bool | None:
    return (doc.get("critique") or {}).get("state") == "done"


def _answered(doc: Doc, _case: Doc) -> bool | None:
    return all(o.get("answer") for o in (doc.get("critique") or {}).get("objections") or [])


def _limits(doc: Doc, _case: Doc) -> bool | None:
    return bool(doc.get("limitations"))


def _chosen(doc: Doc, _case: Doc) -> bool | None:
    return bool(_question(doc).get("chosen_by"))


@dataclass(frozen=True)
class Line:
    id: str
    part: str
    by: str
    #: what meets it: read by the people who mark, and printed beside the answer
    bar: str
    applies: Callable[[Doc, Doc], bool] = _always
    check: Callable[[Doc, Doc], bool | None] | None = None


def _line(name: str, part: str, bar: str, applies: Any, check: Any = None) -> Line:
    return Line(name, part, CODE if check else PEOPLE, bar, applies, check)


DOCUMENTS, REVIEW, QUESTION = "documents", "literature", "question"
SYNTHESIS, CRITIQUE = "synthesis", "critique"
LINES: tuple[Line, ...] = (
    _line("selection", DOCUMENTS, "what the researcher chose first is named", _brought, _selected),
    _line("parsing", DOCUMENTS, "each upload says how many pages gave text", _brought, _parsed),
    _line("completeness", DOCUMENTS, "pages nobody could read are told", _brought, _complete),
    _line("source_priority", DOCUMENTS, "ưu tiên dùng tài liệu người dùng đã chọn", _brought),
    _line("retrieval", REVIEW, "các bài giữ lại liên quan trực tiếp đến câu hỏi", _searched),
    _line("screening_counts", REVIEW, "the counts of the stages agree", _searched, _counted),
    _line("exclusion_reason", REVIEW, "each study set aside says why", _searched, _reasons),
    _line("screening_rule", REVIEW, "the criteria were written down", _searched, _protocol),
    _line("not_called_systematic", REVIEW, "'systematic review' only with a protocol", _always,
          _not_systematic),
    _line("extraction", REVIEW, "rút đúng phương pháp, kết quả và giới hạn của từng bài", _handed),
    _line("synthesis", REVIEW, "tổng hợp các bài thành hiểu biết, không chỉ liệt kê", _handed),
    _line("gap_rests", REVIEW, "a gap names its studies or the scope searched", _gaps, _rests),
    _line("gap_worth", REVIEW, "khoảng trống có thật và đáng nghiên cứu", _gaps),
    _line("clarity", QUESTION, "câu hỏi rõ, chỉ có một cách hiểu", _handed),
    _line("type", QUESTION, "loại câu hỏi đúng với điều người dùng muốn biết", _handed),
    _line("scope", QUESTION, "the unit and the population are named", _handed,
          _has("unit", "population")),
    _line("completion", QUESTION, "says when it is answered", _handed, _has("done_when")),
    _line("grounding", QUESTION, "rests on a kept study with a checked quote", _handed, _grounded),
    _line("claim_boundary", QUESTION, "says how far an answer may go", _handed, _has("ceiling")),
    _line("alternative", QUESTION, "names a threat or a rival explanation", _threatened, _rivals),
    _line("reasoning_told", SYNTHESIS,
          "người mới đọc hiểu được câu hỏi và giả thuyết hình thành từ đâu", _handed),
    _line("critic_ran", CRITIQUE, "an independent critic read this version", _handed, _critic),
    _line("objections_answered", CRITIQUE, "each objection has an answer", _handed, _answered),
    _line("limits_told", CRITIQUE, "the limitations are listed", _handed, _limits),
    _line("person_chose", CRITIQUE, "a person chose the question", _handed, _chosen),
    _line("critique_worth", CRITIQUE, "phản biện nêu đúng điểm yếu nghiêm trọng nhất", _handed),
)  # fmt: skip


# ---- the hypotheses --------------------------------------------------------------------------


def caps(hypothesis: Doc, doc: Doc, looked: set[str]) -> dict[str, int]:
    """criterion -> the most it can be marked, for what the handoff shows is missing or wrong."""
    roles = hypothesis.get("columns") or {}
    columns = {c for cs in roles.values() for c in cs}
    missing = {
        "falsifiability": not str(hypothesis.get("refuted_if") or "").strip(),
        "operationalization": not columns and not _question(doc).get("targets"),
        "population": not str(_question(doc).get("population") or "").strip(),
        "effect_threshold": not (
            hypothesis.get("sesoi") or hypothesis.get("zone") or hypothesis.get("prediction")
        ),
        "outcome": bool(roles) and not set(roles) & ANSWER_ROLES,
        "evidence": not (hypothesis.get("chain") or {}).get("theory_grounds"),
        "prior_post": hypothesis.get("look") not in ("before", "after")
        or (hypothesis.get("look") == "before" and bool(columns & looked)),
        "claim_limit": not _question(doc).get("ceiling"),
    }
    if hypothesis.get("form") == "equivalence" and not hypothesis.get("zone"):
        missing["falsifiability"] = missing["effect_threshold"] = True  # equal within what?
    return {name: 0 for name, gone in missing.items() if gone}


def hypothesis_marks(limits: dict[str, int], given: dict[str, int] | None) -> Doc:
    """The marks after code lowered them, their sum and the answer. With no marks of people the
    answer is ``unknown``, unless code alone already shows a 0 where none is allowed."""
    if given is None or set(given) != set(HYPOTHESIS):
        lost = [n for n in NEEDED if n in limits]
        return {"status": FAIL if lost else UNKNOWN, "sum": None, "marks": None,
                "lowered": sorted(limits), "zero": lost}  # fmt: skip
    marks = {n: min(m, limits.get(n, m)) for n, m in given.items()}
    zero, total = [n for n in NEEDED if marks[n] == 0], sum(marks.values())
    return {
        "status": PASS if total >= GOOD_SUM and not zero else FAIL, "sum": total, "marks": marks,
        "lowered": sorted(n for n in marks if marks[n] < given[n]), "zero": zero,
    }  # fmt: skip


def takes_none(doc: Doc) -> bool:
    return not doc.get("hypotheses") and _question(doc).get("family") in NO_HYPOTHESES


# ---- the whole handoff -----------------------------------------------------------------------


def lowest(marks: list[dict[str, int]] | None, prefix: str = "") -> dict[str, int] | None:
    """What both people gave, the lower of the two, for the items under ``prefix``."""
    if not marks or len(marks) < 2:
        return None
    both = set.intersection(*(set(m) for m in marks))
    return {i.removeprefix(prefix): min(m[i] for m in marks) for i in both if i.startswith(prefix)}


def grade(doc: Doc | None, case: Doc, marks: list[dict[str, int]] | None = None) -> list[Doc]:
    """One line for each criterion. ``case`` may carry ``read``, what the platform's record says
    of each uploaded paper, and ``looked_columns``. ``marks``: one mapping per person."""
    doc, out = doc or {}, []
    people = lowest(marks) or {}
    for line in LINES:
        if not doc or not line.applies(doc, case):
            status = NOT_APPLICABLE
        elif line.check is not None:
            status = _truth(line.check(doc, case))
        else:
            mark = people.get(line.id)
            status = _truth(None if mark is None else mark == 1)
        out.append({"id": line.id, "level": line.part, "by": line.by, "status": status,
                    "expected": line.bar,
                    "actual": "not graded" if status == UNKNOWN else status})  # fmt: skip
    looked = set(case.get("looked_columns") or [])
    for n, hypothesis in enumerate(doc.get("hypotheses") or []):
        made = hypothesis_marks(
            caps(hypothesis, doc, looked), lowest(marks, f"h{n}.") if marks else None
        )
        out.append({"id": f"hypothesis_{n + 1}", "level": "hypothesis", "by": PEOPLE,
                    "expected": f"{GOOD_SUM} of {TOP}, no 0 on {', '.join(NEEDED)}",
                    "actual": {k: made[k] for k in ("sum", "lowered", "zero")},
                    "status": made["status"]})  # fmt: skip
    if takes_none(doc):
        out.append({"id": "hypotheses", "level": "hypothesis", "by": PEOPLE,
                    "expected": "none: this kind of question takes no hypothesis",
                    "actual": "none", "status": NOT_APPLICABLE})  # fmt: skip
    return out


def rubric_hash() -> str:
    return hashlib.sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


# ---- the packet two people mark --------------------------------------------------------------


def asked(doc: Doc, case: Doc) -> dict[str, tuple[int, str]]:
    """item -> (the highest mark, what earns it), for the people who mark one handoff."""
    out = {x.id: (1, x.bar) for x in LINES if x.by == PEOPLE and x.applies(doc, case)}
    for n, _ in enumerate(doc.get("hypotheses") or []):
        out |= {f"h{n}.{name}": (2, bar) for name, bar in HYPOTHESIS.items()}
    return out


def _shown(doc: Doc) -> list[str]:
    q, evidence = _question(doc), _evidence(doc)
    lines = []
    if q:
        lines += [f"**Câu hỏi:** {q.get('text', '')}", "",
                  f"- Loại: {q.get('family', '')}; mức khẳng định cao nhất: {q.get('ceiling', '')}",
                  f"- Đơn vị: {q.get('unit', '')}; quần thể: {q.get('population', '')}",
                  f"- Trả lời xong khi: {q.get('done_when', '')}",
                  f"- Giải thích khác: {'; '.join([*(q.get('threats') or []), *(q.get('rivals') or [])])}"]  # fmt: skip  # noqa: E501
    if stop := doc.get("stopped"):
        lines += [
            f"**Dừng:** {stop.get('why', '')}",
            f"- Cần: {'; '.join(stop.get('needs') or [])}",
        ]
    for n, h in enumerate(doc.get("hypotheses") or []):
        chain = h.get("chain") or {}
        lines += ["", f"**Giả thuyết h{n}:** {h.get('statement') or h.get('text', '')}", "",
                  f"- Bị bác bỏ khi: {h.get('refuted_if', '')}",
                  f"- Lý thuyết: {chain.get('theory', '')}; cơ chế: {chain.get('mechanism', '')}",
                  f"- Ngưỡng: {h.get('sesoi') or h.get('zone') or ''}",
                  f"- Đặt ra {'sau' if h.get('look') == 'after' else 'trước'} khi nhìn dữ liệu"]  # fmt: skip  # noqa: E501
    kept = [c for c in evidence.get("cards") or [] if c.get("included")]
    if kept:
        lines += ["", "**Tài liệu giữ lại:**", ""]
        lines += [f"- {c.get('title', '')}: “{c.get('quote', '')}”" for c in kept]
    if gaps := evidence.get("gaps"):
        lines += ["", "**Khoảng trống:**", ""] + [f"- {g.get('text', '')}" for g in gaps]
    if objections := (doc.get("critique") or {}).get("objections"):
        lines += ["", "**Phản biện:**", ""]
        lines += [f"- {o.get('text', '')} → {(o.get('answer') or {}).get('why', 'chưa trả lời')}"
                  for o in objections]  # fmt: skip
    if limits := doc.get("limitations"):
        lines += ["", "**Giới hạn:**", ""] + [f"- {x}" for x in limits]
    return lines


def write_packet(entries: list[Doc], out: Path) -> int:
    """``entries``: {run, name, topic, case, handoff}. Writes ``packet.md`` and one empty
    ``marks.csv`` for each person to copy; ``packet.key.json`` says which run each entry is from
    and stays with whoever runs the bench. The order is shuffled and no run is named."""
    if not entries:
        raise BenchError("no handoff to mark")
    if (out / "packet.key.json").exists():
        raise BenchError(f"{out} already holds a packet: marks may be on their way")
    out.mkdir(parents=True, exist_ok=True)
    entries = sorted(entries, key=lambda e: (e["name"], e["run"]))
    seed = hashlib.sha256(json.dumps([e["handoff"] for e in entries]).encode()).hexdigest()
    random.Random(seed).shuffle(entries)
    text = ["# Phiếu chấm câu hỏi và giả thuyết", "",
            "Hai người chấm riêng, không trao đổi. Mỗi người điền một bản `marks.csv`.",
            "Mục có mức cao nhất 1: 1 là đạt, 0 là không đạt. Mục có mức cao nhất 2: 2 là đạt đủ, "
            "1 là đạt một phần, 0 là không có hoặc sai."]  # fmt: skip
    named, rows = {}, []
    for number, entry in enumerate(entries, 1):
        tag = f"E{number:03d}"
        named[tag] = {"run": entry["run"], "name": entry["name"]}
        items = asked(entry["handoff"], entry["case"])
        text += ["", f"## {tag}", "", f"Đề tài: {entry['topic']}", "", *_shown(entry["handoff"])]
        rows += [[tag, item, top, bar, ""] for item, (top, bar) in items.items()]
    (out / "packet.md").write_text("\n".join(text) + "\n", encoding="utf-8", newline="\n")
    with (out / "marks.csv").open("w", encoding="utf-8-sig", newline="") as sheet:
        csv.writer(sheet).writerows([["entry", "item", "top", "meets", "mark"], *rows])
    (out / "packet.key.json").write_text(json.dumps(named, indent=1), encoding="utf-8")
    return len(entries)


def read_marks(path: Path) -> dict[tuple[str, str], tuple[int, int]]:
    """(entry, item) -> (mark, highest mark), refused when one is missing or out of range."""
    with path.open(encoding="utf-8-sig", newline="") as sheet:
        rows = list(csv.DictReader(sheet))
    out = {}
    for row in rows:
        said, top = (row.get("mark") or "").strip(), int(row["top"])
        if said not in {str(n) for n in range(top + 1)}:
            raise BenchError(f"{path.name}: {row['entry']} {row['item']} is marked {said!r}")
        out[row["entry"], row["item"]] = int(said), top
    return out


def kappa(pairs: list[tuple[int, int]], top: int) -> float | None:
    """Cohen's kappa of two people, the distance of the marks squared: on 0 and 1 the plain one.
    None when neither ever differed from one mark, where agreement means nothing."""
    n = len(pairs)
    grades = range(top + 1)
    if not n:
        return None
    mine, theirs = ([sum(p[side] == g for p in pairs) / n for g in grades] for side in (0, 1))
    seen = sum((a - b) ** 2 for a, b in pairs) / n
    chance = sum(mine[a] * theirs[b] * (a - b) ** 2 for a in grades for b in grades)
    return None if chance == 0 else 1 - seen / chance


def read_packet(folder: Path, first: Path, second: Path) -> tuple[dict[str, dict], Doc]:
    """({run: {case.repeat: [marks of each person]}}, the agreement of the two)."""
    named = json.loads((folder / "packet.key.json").read_text(encoding="utf-8"))
    one, two = read_marks(first), read_marks(second)
    if one.keys() != two.keys() or {e for e, _ in one} - named.keys():
        raise BenchError("the two sheets do not mark the entries of this packet")
    if first.read_bytes() == second.read_bytes():
        raise BenchError("the two sheets are the same file: two people mark apart")
    out: dict[str, dict] = {}
    for entry, where in named.items():
        sides = [{i: m for (e, i), (m, _) in side.items() if e == entry} for side in (one, two)]
        out.setdefault(where["run"], {})[where["name"]] = sides
    agreement = {}
    for top, name in ((1, "met_or_not"), (2, "hypothesis_0_to_2")):
        pairs = [(m, two[k][0]) for k, (m, t) in one.items() if t == top]
        agreement[name] = {"kappa": kappa(pairs, top), "marks": len(pairs)}
    return out, agreement

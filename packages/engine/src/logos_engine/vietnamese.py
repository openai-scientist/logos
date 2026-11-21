"""What the researcher reads, in Vietnamese, when the project is read in Vietnamese.

Three parts, one per way words reach the researcher:

- ``language.LANGUAGE_RULE`` goes into the system prompt of every agent of a Vietnamese run: the
  agent writes what the researcher reads in Vietnamese, from the student's side, and keeps in
  English what the code reads back. A manuscript stays English.
- ``localize`` rewrites a question at the gate (its words, labels, reason and topic label) in
  Vietnamese, in one declared model call. Code accepts the rewrite only when it keeps the options,
  their order, every number and every sentence that must stand word for word (S1, S4). Every
  question of every stage goes through ``RunContext.ask_async``, so this one place covers them all.
- ``FRAME`` is the fixed Vietnamese of the words the harness itself writes. It stands in when no
  rewrite passes, so the frame of a question is Vietnamese even when the model is out.

What the run stores (the asked file, the events, the decision log) keeps the words of code: an
answer is bound to the option ids, never to the words shown.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from typing import Any

from pydantic import BaseModel

from logos_engine.agent import Finish
from logos_engine.framing import RULE as OUTSIDE
from logos_engine.harness.calls import CallSpec, call
from logos_engine.harness.tool_rules import ToolRule, describe

__all__ = ["WHY_LABEL", "frame_only", "localize"]

#: The label of the reason under a question.
WHY_LABEL = {"en": "Why you are asked", "vi": "Vì sao hỏi bạn"}

#: The Vietnamese of the words the harness writes, kept apart so a failed rewrite still shows a
#: Vietnamese frame. Each key is the English exactly as code writes it.
FRAME: dict[str, str] = {
    # the option the run adds to every question
    "None of these: type the answer": "Không chọn cái nào: tự gõ câu trả lời",
    "Write your own answer in your own words.": "Viết câu trả lời bằng lời của bạn.",
    # a question at a checkpoint
    "Approve (recommended)": "Đồng ý (khuyến nghị)",
    "Approve": "Đồng ý",
    "Reject": "Từ chối",
    "The agent goes ahead with what is described above.": "Agent làm tiếp đúng như mô tả ở trên.",
    "Nothing is run; type what you want changed and the agent tries again.": (
        "Không có gì được chạy; hãy gõ điều bạn muốn đổi, agent sẽ thử lại."
    ),
    "Nothing is saved or run. Type what you want changed and the agent revises its call.": (
        "Không có gì được lưu hay chạy. Hãy gõ điều bạn muốn đổi, agent sẽ cân nhắc lại."
    ),
    "Approve if you accept what is shown above.": "Chọn Đồng ý nếu bạn chấp nhận những gì ở trên.",
    "This decision is yours, so the run does not take it for you.": (
        "Đây là quyết định của bạn, nên hệ thống không quyết thay."
    ),
    "this decision is yours, so the run does not take it for you.": (
        "đây là quyết định của bạn, nên hệ thống không quyết thay."
    ),
    # the question at the end of a stage
    "Accept the stage as it is (recommended)": "Chấp nhận stage như hiện tại (khuyến nghị)",
    "Accept the stage as it is": "Chấp nhận stage như hiện tại",
    "Send it back: I will type a note": "Gửi lại: tôi sẽ gõ ghi chú",
    "Keep my note as an open gap": "Giữ ghi chú của tôi như một khoảng trống còn mở",
    "The stage ends with the work as it is and what code decided is kept.": (
        "Stage kết thúc với kết quả hiện có; những gì code đã quyết được giữ lại."
    ),
    "The agent works on your note, then the question comes again.": (
        "Agent làm theo ghi chú của bạn, rồi câu hỏi sẽ quay lại."
    ),
    "Your note stays as an open gap of the stage.": (
        "Ghi chú của bạn được giữ như một khoảng trống còn mở của stage."
    ),
}
#: The labels at the start of a line of a framed question.
LINE_LABELS: dict[str, str] = {
    "Decision": "Quyết định",
    "Review": "Xem lại",
    "The data shows": "Dữ liệu cho thấy",
    "Suggested": "Đề xuất",
    "If you choose otherwise": "Nếu bạn chọn khác",
    "Why it matters": "Vì sao quan trọng",
    "Risk": "Rủi ro",
    "The idea": "Ý tưởng",
}
#: Topic labels (at most 12 characters, as the gate allows).
HEADERS: dict[str, str] = {
    "Import": "Nhập dữ liệu",
    "Outcome": "Kết quả đo",
    "Exposure": "Yếu tố",
    "Source": "Nguồn dữ liệu",
    "Stage review": "Duyệt stage",
    "Review": "Xem lại",
    "Population": "Tổng thể",
    "Licence": "Giấy phép",
    "Hypothesis": "Giả thuyết",
    "Plan": "Kế hoạch",
    "Lock": "Khóa kế hoạch",
}
#: Sentences that bind the researcher to a statement: a rewrite keeps the Vietnamese word for word
#: whenever the English is in the question, because approving makes it theirs.
VERBATIM: dict[str, str] = {
    "Approving records that you read these terms and that they allow the Platform to keep a copy "
    "of the file.": (
        "Khi chọn Đồng ý, bạn xác nhận rằng mình đã đọc các điều khoản này và chúng cho phép "
        "Platform giữ một bản sao của tệp."
    ),
}
RECOMMENDED = {"en": " (recommended)", "vi": " (khuyến nghị)"}
HEADER_MAX = 12

_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
_LINE_LABEL = re.compile(r"^(" + "|".join(map(re.escape, LINE_LABELS)) + r"):\s?", re.MULTILINE)


def _numbers(*texts: str) -> Counter[str]:
    return Counter(n.rstrip(".,") for text in texts for n in _NUMBER.findall(text))


def _frame_text(text: str) -> str:
    """``text`` with the labels and fixed sentences of the harness in Vietnamese."""
    for english, vietnamese in sorted(FRAME.items(), key=lambda kv: -len(kv[0])):
        text = text.replace(english, vietnamese)
    for english, vietnamese in VERBATIM.items():
        text = text.replace(english, vietnamese)
    return _LINE_LABEL.sub(lambda m: f"{LINE_LABELS[m.group(1)]}: ", text)


def frame_only(
    question: str, options: list[Any], why: str, header: str
) -> tuple[str, list[dict[str, str]], str, str]:
    """The question with only the words the harness writes in Vietnamese: what goes out when no
    rewrite passes. The words a stage wrote stay as they are."""
    shown = [
        {
            "id": o.id,
            "label": FRAME.get(o.label, o.label),
            "description": FRAME.get(o.description, o.description),
        }
        for o in options
    ]
    return _frame_text(question), shown, _frame_text(why), HEADERS.get(header, header)


class LocalOption(BaseModel):
    id: str
    label: str
    description: str = ""


class LocalAsk(BaseModel):
    header: str
    question: str
    why: str
    options: list[LocalOption]


class _Rewrite:
    """A rewrite next to the question it rewrites, for the rules to read."""

    def __init__(self, source: dict[str, Any], said: LocalAsk) -> None:
        self.source, self.said = source, said

    def source_text(self) -> list[str]:
        s = self.source
        options = [f"{o['label']} {o['description']}" for o in s["options"]]
        return [s["question"], s["why"], *options]

    def said_text(self) -> list[str]:
        s = self.said
        return [s.question, s.why, *(f"{o.label} {o.description}" for o in s.options)]


def _ids(r: _Rewrite) -> str | None:
    if [o.id for o in r.said.options] == [o["id"] for o in r.source["options"]]:
        return None
    return "the options must keep their ids, in the order given"


def _numbers_kept(r: _Rewrite) -> str | None:
    before, after = _numbers(*r.source_text()), _numbers(*r.said_text())
    if before == after:
        return None
    lost = sorted((before - after).elements())
    added = sorted((after - before).elements())
    return f"the numbers must be the ones of the original (missing {lost}, not in it {added})"


def _filled(r: _Rewrite) -> str | None:
    if not r.said.question.strip():
        return "the question has no words"
    if any(not o.label.strip() for o in r.said.options):
        return "an option has no label"
    if any(o["description"].strip() and not s.description.strip() for o, s in _pairs(r)):
        return "an option lost the words that say what picking it does"
    return None


def _pairs(r: _Rewrite) -> list[tuple[dict[str, Any], LocalOption]]:
    return list(zip(r.source["options"], r.said.options, strict=False))


def _header(r: _Rewrite) -> str | None:
    if 1 <= len(r.said.header.strip()) <= HEADER_MAX:
        return None
    return f"the topic label must have 1 to {HEADER_MAX} characters"


def _verbatim(r: _Rewrite) -> str | None:
    said = "\n".join(r.said_text())
    for english, vietnamese in VERBATIM.items():
        if any(english in text for text in r.source_text()) and vietnamese not in said:
            return f"this sentence must stand word for word: {vietnamese}"
    return None


def _marked(r: _Rewrite) -> str | None:
    for source, said in _pairs(r):
        recommended = source["label"].endswith(RECOMMENDED["en"])
        if recommended != said.label.endswith(RECOMMENDED["vi"]):
            return f'only the option marked recommended ends with "{RECOMMENDED["vi"]}"'
    return None


RULES = (
    ToolRule("Keep the ids of the options and their order exactly as given.", _ids,
             "copy the ids in the order given"),
    ToolRule("Keep every number exactly as written, with the same decimal point; add none and "
             "drop none.", _numbers_kept, "write the same numbers as the original"),
    ToolRule("Every option keeps a label, and a description when it had one.", _filled,
             "give each option its label and description"),
    ToolRule(f"The topic label has 1 to {HEADER_MAX} characters.", _header,
             "shorten the topic label"),
    ToolRule("Keep word for word, in Vietnamese, each sentence given as binding.", _verbatim,
             "copy the binding sentence exactly"),
    ToolRule(f'The label of the recommended option, and only that one, ends with '
             f'"{RECOMMENDED["vi"]}".', _marked, "mark only the recommended option"),
)  # fmt: skip

# The rules read the rewrite beside its source, so the call checks them itself (``check``).
CALL = CallSpec(
    "vietnamese_question",
    (),
    "the question goes out with the harness's frame in Vietnamese, the rest as code wrote it",
    timeout_s=60,
)

PROSE = """\
You rewrite a question that a research system puts to a Vietnamese university student. Write it \
in natural, plain Vietnamese, as a patient supervisor would say it to the student.
- Say the same thing: the same decision, the same facts, the same consequences of each option. \
Leave nothing out that changes what picking an option means.
- Speak from the student's side. Replace the name of a tool, a field, a status value, a file or an \
internal id with what it means for their study ("fit_with_limits" becomes "phù hợp nhưng còn giới \
hạn"). Keep the names of the data's columns as written, and keep citations, licence names and \
dataset titles as written.
- Explain a statistical term in a few words the first time it appears.
- Write "why" as one or two sentences on why the decision is the student's.
- Give a topic label of a few words.
The binding sentences, when the question has one, and their Vietnamese, are in "binding"."""


def digest_of(source: dict[str, Any]) -> str:
    """The digest of a question as code wrote it: a rerun shows the words shown the first time."""
    return hashlib.sha256(json.dumps(source, sort_keys=True).encode()).hexdigest()[:16]


def _task(question: str, options: list[Any], why: str, header: str) -> dict[str, Any]:
    binding = {en: vi for en, vi in VERBATIM.items() if en in question}
    return {
        "header": header,
        "question": question,
        "why": why,
        "options": [{"id": o.id, "label": o.label, "description": o.description} for o in options],
        **({"binding": binding} if binding else {}),
    }


async def localize(
    ctx: Any, question: str, options: list[Any], why: str, header: str
) -> tuple[str, list[dict[str, str]], str, str]:
    """The question in Vietnamese: (question, options as id/label/description, why, header).
    The model's rewrite when it passes every rule, else ``frame_only``."""
    source = _task(question, options, why, header)

    def check(output: LocalAsk, trace: Any) -> list[str]:
        r = _Rewrite(source, output)
        return [f"{problem} ({rule.fix})" for rule in RULES if (problem := rule.check(r))]

    result = await call(
        ctx,
        CALL,
        system=f"{describe(PROSE, RULES)}\n\n{OUTSIDE}",
        role="stage",
        task=source,
        finish=Finish(LocalAsk, check),
        repairs=2,
        key=f"vietnamese:{digest_of(source)}",
    )
    said = None if result is None else result.output
    if said is None:
        return frame_only(question, options, why, header)
    shown = [o.model_dump() for o in said.options]
    return said.question.strip(), shown, said.why.strip(), said.header.strip()

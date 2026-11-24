"""The fixed words of the harness in each language a researcher can read.

A catalog maps the words code writes (the option every question gets, the options and frame of a
checkpoint, the question at the end of a stage) to the researcher's language. Its keys are the
constants of the modules that write them, so a change of those words carries its key along. It is
what the gate shows when no rewrite of a question passes; then the words a stage wrote itself stay
as written.

A stage that writes a sentence the researcher is bound to when they approve (the dataset stage's
statement on a licence) registers its translation with ``bind_sentence``: a rewrite must then keep
that translation word for word.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field

from logos_contract.handoff_decisions import CLAIM_PART
from logos_contract.words import DECISION_KIND_WORDS, DIRECTION_WORDS

from logos_engine import rival_records, typed_words
from logos_engine.ask_text import IN_REPORT, YOURS_TAG
from logos_engine.challenges import FULL_IN_CARD
from logos_engine.context import (
    ANSWER_LABEL,
    ASKED_LABEL,
    OTHER_OPTION,
    TYPE_OR_ASK_DOES,
    TYPE_OR_ASK_LABEL,
    AskOption,
    Shown,
)
from logos_engine.harness import requests, stage_review
from logos_engine.harness.actions import FRAMED_OPTIONS
from logos_engine.harness.checkpoint import (
    ACCEPT_TAIL,
    CHOOSE_OPEN,
    CHOOSE_TAIL,
    FRAME_LABELS,
    NOT_APPROVED_DEFAULT,
    REVIEWED_OTHERWISE,
    RISK_LABEL,
)
from logos_engine.harness.questions import (
    DECIDED_LABEL,
    DECIDED_TOOK,
    DECIDED_TOPIC,
    DECIDED_UNDO,
    DECIDED_WHY,
    WHY,
)
from logos_engine.harness.stage_review import CHANGED_FROM_NOTE, CHANGED_UNDO, RECOMMENDED_MARK
from logos_engine.quotes import QUOTED_ABOVE, QUOTED_REST
from logos_engine.researcher_additions import UNPLACED_LINE, UNPLACED_TAIL

__all__ = ["CATALOGS", "Catalog", "bind_sentence"]


@dataclass
class Catalog:
    language: str
    address: str  # how every question calls the student, so the fixed words and a rewrite agree
    why_label: str
    recommended_mark: str
    phrases: dict[str, str]  # a sentence or label code writes -> its words in ``language``
    line_labels: dict[str, str]  # a label that opens a line of a framed question
    headers: dict[str, str]  # topic labels, at most 12 characters
    binding: dict[str, str] = field(default_factory=dict)  # see ``bind_sentence``
    #: the one term of ``language`` for each core term of the gates, so a word does not drift from
    #: one question to the next; the rewrite prompt carries it
    glossary: dict[str, str] = field(default_factory=dict)
    #: words that are translated only where code writes them (the start of a line, the end of a
    #: request line), so a stage's own sentence with the same words is left as written
    anchored: list[tuple[re.Pattern[str], Callable[[re.Match[str]], str]]] = field(
        default_factory=list
    )
    #: what a request was done by, in ``language``, keyed by the English words the harness gives
    #: (``requests.checkpoint_words``); a label with no entry here shows no English
    labels: dict[str, str] = field(default_factory=dict)
    #: whole phrases that code writes and a rewrite must not word again (a direction as "higher
    #: exposure, higher outcome"): the rewrite is given a marker, and the words here are put back
    fixed: dict[str, str] = field(default_factory=dict)

    def done_by(self, label: str) -> str:
        """``đã xong`` with the label of what did the request, when ``language`` has one."""
        shown = self.labels.get(label.rstrip("."))
        return f"đã xong bởi {shown}" if shown else "đã xong"

    def text(self, text: str) -> str:
        """``text`` with every fixed phrase and line label of the harness translated."""
        for pattern, said in self.anchored:
            text = pattern.sub(said, text)
        for source, shown in sorted(
            {**self.phrases, **self.binding}.items(), key=lambda kv: -len(kv[0])
        ):
            text = text.replace(source, shown)
        if not self.line_labels:
            return text
        labels = "|".join(map(re.escape, self.line_labels))
        return re.sub(
            rf"^({labels}):\s?", lambda m: f"{self.line_labels[m.group(1)]}: ", text, flags=re.M
        )

    def option(self, option: AskOption) -> AskOption:
        return option.model_copy(
            update={
                "label": self.phrases.get(option.label, option.label),
                "description": self.phrases.get(option.description, option.description),
            }
        )

    def shown(self, question: str, options: list[AskOption], why: str, header: str) -> Shown:
        """The question with only the harness's own words translated."""
        return Shown(
            self.text(question),
            [*(self.option(o) for o in options), self.option(OTHER_OPTION)],
            self.headers.get(header, header),
        )


def _line(source: str, shown: str) -> tuple[re.Pattern[str], Callable[[re.Match[str]], str]]:
    """``source`` where it opens a line (after any indent)."""
    return re.compile(rf"^(\s*){re.escape(source)}", re.M), lambda m: f"{m[1]}{shown}"


def _tail(pattern: str, shown: str) -> tuple[re.Pattern[str], Callable[[re.Match[str]], str]]:
    """What ``pattern`` matches, replaced by ``shown``."""
    return re.compile(pattern, re.M), lambda m: shown


_TIME_WORDS_VI = {
    "before": "trước",
    "concurrent": "đồng thời",
    "after": "sau",
    "unknown": "chưa rõ",
}
_TIME_REASONS_VI = {
    typed_words.NOT_A_TIME_LINE: 'không phải dòng "cột: thời điểm"',
    typed_words.NOT_A_TIME_COLUMN: "không có cột nào tên như vậy trong dòng thời gian",
    typed_words.NOT_A_TIME_WORD: "không có thời điểm nào (trước, đồng thời, sau hoặc chưa rõ)",
}


#: The parts of the claim the researcher stated, as a record's words name them.
_CLAIM_PARTS_VI = {
    "question": "câu hỏi trong khẳng định của bạn",
    "exposure": "yếu tố nghiên cứu trong khẳng định của bạn",
    "outcome": "kết quả trong khẳng định của bạn",
}
#: The stages as a researcher calls them, in a line about what an earlier stage left.
_STEP_VI = {
    "dataset": "dữ liệu",
    "hypothesis": "giả thuyết",
    "experiment_design": "thiết kế thí nghiệm",
}
NOT_DONE_BUDGET_VI = "chưa làm: hết ngân sách của lượt sửa"

#: How code says the table tells a rival from a hypothesis (``rivals.distinguish``), in Vietnamese;
#: a note with no entry stays as written.
_HOW_VI = [
    (r"adjusting for (.+) tells it apart", r"điều chỉnh theo \1 để phân biệt hai giải thích"),
    (
        r"a confirmed time order puts the exposure before the outcome",
        "thứ tự thời gian đã xác nhận đặt yếu tố trước kết quả",
    ),
    (
        r"a sensitivity analysis on (.+) bounds it",
        r"phân tích độ nhạy trên \1 để chặn giới hạn của nó",
    ),
    (r"(.+) measures the concept a second way", r"\1 đo khái niệm đó theo cách thứ hai"),
    (
        r"the table cannot tell them apart(.*)",
        r"bảng dữ liệu không phân biệt được hai giải thích\1",
    ),
]


def _how_vi(note: str) -> str:
    for source, said in _HOW_VI:
        if re.fullmatch(source, note):
            return re.sub(source, said, note)
    return note


def _request_state(reply: str, done_by: Callable[[str], str]) -> str:
    """The reply of a request line when it says only where the request stands (``done by X.``,
    ``still open.`` or not done for lack of budget); any other reply is the agent's own words and
    stays as written."""
    if reply == f"{requests.STILL_OPEN}.":
        return "vẫn còn mở."
    if reply == f"{requests.NOT_DONE_BUDGET}.":
        return f"{NOT_DONE_BUDGET_VI}."
    if reply.startswith(requests.DONE_BY) and reply.endswith(".") and "\n" not in reply:
        return f"{done_by(reply[len(requests.DONE_BY) :])}."
    return reply


#: The line shown while the researcher has not locked the plan and the stage stays at the lock.
NOT_LOCKED = "You have not locked: the plan stays as it is; lock it when you are ready"


#: What the lock question says when nothing in the plan changed since the last ask.
NO_CHANGE = "No change since your last answer"


def _vietnamese() -> Catalog:
    approve, reject = FRAMED_OPTIONS
    accept, send_back = stage_review._options(last=False, framed=True)
    _, keep_gap = stage_review._options(last=True, framed=True)
    mark = RECOMMENDED_MARK
    phrases = {
        OTHER_OPTION.label: "Không chọn cái nào: tự gõ câu trả lời",
        OTHER_OPTION.description: "Viết câu trả lời bằng lời của bạn.",
        TYPE_OR_ASK_LABEL: "Tự gõ câu trả lời hoặc hỏi thêm",
        TYPE_OR_ASK_DOES: "Gõ câu trả lời; một câu hỏi được agent trả lời rồi hỏi lại quyết định.",
        YOURS_TAG: "(quyết định của bạn)",
        IN_REPORT: "Phần còn lại nằm trong báo cáo của bước này.",
        ASKED_LABEL: "Bạn hỏi: ",
        ANSWER_LABEL: "Agent trả lời: ",
        approve.label: "Đồng ý (khuyến nghị)",
        approve.label.removesuffix(mark): "Đồng ý",
        approve.description: "Agent làm tiếp đúng như mô tả ở trên.",
        reject.label: "Từ chối",
        reject.description: "Không có gì được chạy; hãy gõ điều bạn muốn đổi, agent sẽ thử lại.",
        NOT_APPROVED_DEFAULT: (
            "Không có gì được lưu hay chạy. Hãy gõ điều bạn muốn đổi, agent sẽ cân nhắc lại."
        ),
        REVIEWED_OTHERWISE: (
            "Việc này đã được làm và được giữ nguyên. Muốn đổi, hãy gửi stage lại kèm ghi chú ở "
            "cuối stage."
        ),
        **{
            DECISION_KIND_WORDS[CLAIM_PART].format(subject=part): said
            for part, said in _CLAIM_PARTS_VI.items()
        },
        WHY: "Đây là quyết định của bạn, nên hệ thống không quyết thay.",
        WHY[0].lower() + WHY[1:]: "đây là quyết định của bạn, nên hệ thống không quyết thay.",
        accept.label: "Chấp nhận bước này (khuyến nghị)",
        "Accept the stage as it is, or send it back with a note that says what to change.": (
            "Chấp nhận bước này như hiện có, hoặc gửi lại kèm ghi chú nói rõ cần đổi gì."
        ),
        "The agent did this for you without asking first:": (
            "Agent đã làm những việc này thay bạn mà không hỏi trước:"
        ),
        "These are not finished:": "Những việc này chưa xong:",
        "Accepting leaves them as gaps. To settle one, send the stage back with a note.": (
            "Chấp nhận thì chúng còn là khoảng trống. Muốn xử lý một việc, hãy gửi bước này lại "
            "kèm ghi chú."
        ),
        "The independent review left these problems open:": (
            "Phần rà soát độc lập để lại những vấn đề còn mở sau:"
        ),
        "A reviewer can be wrong, so check each point against your data and sources, then "
        "decide whether it changes your answer, and say why if you send it back.": (
            "Người rà soát có thể sai, nên hãy đối chiếu từng điểm với dữ liệu và nguồn của bạn, "
            "rồi quyết định điểm đó có đổi câu trả lời của bạn không, và nêu lý do nếu bạn gửi "
            "lại."
        ),
        "The stage is not sent back again. A note you write now is kept as an open gap in the "
        "result.": (
            "Bước này không được gửi lại nữa. Ghi chú bạn viết bây giờ được giữ như một khoảng "
            "trống còn mở trong kết quả."
        ),
        "Your permission settings let the agent act on its own on this kind of work. This is "
        "where you can answer it.": (
            "Cài đặt quyền của bạn cho phép agent tự làm loại việc này. Đây là nơi bạn có thể "
            "trả lời nó."
        ),
        "The agent did this work on its own, and this is where you can answer it.": (
            "Agent đã tự làm việc này, và đây là nơi bạn có thể trả lời nó."
        ),
        accept.label.removesuffix(mark): "Chấp nhận bước này",
        accept.description: (
            "Bước kết thúc với kết quả hiện có; phần còn mở được ghi như khoảng trống đã nêu và "
            "kết quả các kiểm tra tự động được giữ lại."
        ),
        send_back.label: "Gửi lại kèm ghi chú",
        send_back.description: "Agent làm theo ghi chú của bạn, rồi câu hỏi sẽ quay lại.",
        keep_gap.label: "Giữ ghi chú như khoảng trống",
        keep_gap.description: "Ghi chú của bạn được giữ như một khoảng trống còn mở của stage.",
        stage_review.REPLY_LABEL: "Agent trả lời ghi chú của bạn:",
        stage_review.VERDICT_READY: "Bước này sẵn sàng để bạn chấp nhận.",
        "Not finished: ": "Chưa xong: ",
        "Open problem: ": "Vấn đề còn mở: ",
        DECIDED_LABEL: "Agent đã quyết:",
        NO_CHANGE: "không có thay đổi",
        NOT_LOCKED: "Bạn chưa khóa — kế hoạch giữ nguyên; khóa khi bạn sẵn sàng",
        # whole constants; the reply is cut to one line, so they do not start a line there
        stage_review.NOTHING_DONE: "- các công cụ chưa làm gì",
        stage_review.AGENT_SAYS: "Agent nói:",
        "Review: ": "Xem lại: ",
        " The idea: ": " Ý tưởng: ",
        QUOTED_ABOVE: "lời bạn đã được trích ở trên",
        QUOTED_REST: " (phần còn lại đã được trích ở trên)",
        FULL_IN_CARD: "(xem đầy đủ trong thẻ)",
    }
    words = ("Quyết định", "Dữ liệu cho thấy", "Đề xuất", "Nếu bạn chọn khác", "Vì sao quan trọng")
    line_labels = {**dict(zip(FRAME_LABELS, words, strict=True)), RISK_LABEL: "Rủi ro"}
    # these match only where code writes them, so a stage's own sentence of the same words stays
    labels = "|".join(map(re.escape, line_labels))
    head = re.escape(CHOOSE_OPEN)

    def choose(tail: str, said: str) -> tuple[re.Pattern[str], Callable[[re.Match[str]], str]]:
        pattern = re.compile(rf'^((?:{labels}): )?{head}([^"\n]*){re.escape(tail)}', re.M)
        return pattern, lambda m: f'{m[1] or ""}Chọn "{m[2]}{said}'

    state = r'(?<=": )'

    def decided(m: re.Match[str]) -> str:
        what = f" ({m[4]})" if m[4] else ""
        return (
            f'{m[1]}Với "{m[2]}", agent đã chọn "{m[3]}"{what}. Vì sao quan trọng cho kết luận: '
            f"{m[5]} Muốn đổi, hãy nói trong ghi chú ở bước duyệt này."
        )

    def left_of_step(m: re.Match[str]) -> str:
        step = _STEP_VI.get(m[3], m[3])
        said = m[4]
        for source, vi in step_parts:
            said = source.sub(vi, said)
        return f"{m[1]}{m[2]} yêu cầu ở bước {step}: {said}"

    def part(template: str) -> re.Pattern[str]:
        return re.compile(re.escape(template).replace(r"\{n\}", r"(\d+)"))

    why = re.escape(stage_review.STEP_WHY).replace(r"\{why\}", r"([^)]*)")
    step_parts = [
        (part(stage_review.STEP_DONE), r"\1 đã xong"),
        (re.compile(part(stage_review.STEP_DECLINED).pattern + why), r"\1 đã từ chối (\2)"),
        (part(stage_review.STEP_DECLINED), r"\1 đã từ chối"),
        (part(stage_review.STEP_RECORDED), r"\1 đã có sẵn"),
        (part(stage_review.STEP_LEFT), r"\1 chưa làm"),
        (part(stage_review.STEP_WORDS), r"\1 đã trả lời bằng lời của agent"),
        (part(stage_review.STEP_OTHER), r"\1 khác"),
    ]
    step_line = (
        re.escape(stage_review.STEP_LINE)
        .replace(r"\{n\}", r"(\d+)")
        .replace(r"\{stage\}", r"(\S+)")
        .replace(r"\{parts\}", r"(.+)")
    )

    open_head = re.escape(stage_review.VERDICT_OPEN).replace(r"\{n\}", r"(\d+)")
    open_head = open_head.replace(r"\{s\}", "s?")
    more_in_report = re.escape(stage_review.MORE_IN_REPORT).replace(r"\{n\}", r"(\d+)")

    anchored = [
        (
            re.compile(rf"^{open_head}$", re.M),
            lambda m: f"{m[1]} điều cần biết trước khi bạn chấp nhận bước này:",
        ),
        (
            re.compile(rf"^{more_in_report}$", re.M),
            lambda m: f"- và {m[1]} mục nữa trong báo cáo của bước này",
        ),
        (re.compile(rf"^((?:- )?){step_line}$", re.M), left_of_step),
        (
            re.compile(r"^You have sent this stage back (\d+) times?\.$", re.M),
            lambda m: f"Bạn đã gửi bước này lại {m[1]} lần.",
        ),
        (
            re.compile(r"^- and (\d+) more kinds? of action$", re.M),
            lambda m: f"- và {m[1]} loại việc khác",
        ),
        (
            re.compile(r"^- and (\d+) more, in the result of this stage$", re.M),
            lambda m: f"- và {m[1]} mục nữa, trong kết quả của bước này",
        ),
        (
            re.compile(r"^- and (\d+) more, in (.+), open now$", re.M),
            lambda m: f"- và {m[1]} mục nữa, trong {m[2]}, đang mở sẵn",
        ),
        (re.compile(r"^- and (\d+) more$", re.M), lambda m: f"- và {m[1]} mục nữa"),
        (
            re.compile(
                rf"^((?:- )?){re.escape(DECIDED_TOPIC)}(.*?){re.escape(DECIDED_TOOK)}(.*?)\""
                rf"(?: \((.*?)\))?{re.escape(DECIDED_WHY)}(.*?){re.escape(DECIDED_UNDO)}$",
                re.M,
            ),
            decided,
        ),
        (
            re.compile(
                rf"^((?:- )?){re.escape(CHANGED_FROM_NOTE)}(.*?)\": (.*?)"
                rf"{re.escape(CHANGED_UNDO)}$",
                re.M | re.S,
            ),
            lambda m: (
                f'{m[1]}Từ ghi chú của bạn "{m[2]}": '
                f"{_request_state(m[3], catalog.done_by)} Muốn đổi, hãy trả "
                "lời ở câu hỏi kế tiếp hoặc trong ghi chú review của stage sau."
            ),
        ),
        (
            re.compile(
                rf"^((?:- )?){re.escape(UNPLACED_LINE)}(.*?){re.escape(UNPLACED_TAIL)}$",
                re.M | re.S,
            ),
            lambda m: (
                f'{m[1]}Chưa xếp được, đã ghi lại nguyên văn: "{m[2]}" — nếu cần, viết lại '
                "trong ghi chú"
            ),
        ),
        (
            re.compile(
                rf"^((?:- )?)(\S+){re.escape(rival_records.SAME_PAIR_OF)}(.*?)"
                rf"{re.escape(rival_records.SAME_PAIR_AS)}(\S+)"
                rf"{re.escape(rival_records.SAME_PAIR_SO)}(\S+)"
                rf"{re.escape(rival_records.SAME_PAIR_BY)}(.*)\.$",
                re.M,
            ),
            lambda m: (
                f"{m[1]}{m[2]} của bạn dùng cùng cặp {m[3].replace('->', '→')}, nên được ghi là "
                f"giả thuyết đối lập của {m[5]}; nó được kiểm bằng: {_how_vi(m[6])}."
            ),
        ),
        (
            re.compile(
                rf"^((?:- )?){re.escape(requests.RECORDED_HEAD)}(.*?)"
                rf"{re.escape(requests.DECLINED_MID)}{re.escape(requests.ALREADY_RECORDED)}"
                rf"(.*?){re.escape(requests.RECORDED_UNDO)}$",
                re.M | re.S,
            ),
            lambda m: (
                f'{m[1]}Yêu cầu "{m[2]}" của bạn: đã có ({m[3]} Nếu bản ghi đó chưa đúng, hãy nói '
                "trong ghi chú ở bước duyệt này."
            ),
        ),
        (
            re.compile(
                rf"^((?:- )?){re.escape(requests.DECLINED_HEAD)}(.*?)"
                rf"{re.escape(requests.DECLINED_MID)}(.*?){re.escape(requests.DECLINED_UNDO)}$",
                re.M | re.S,
            ),
            lambda m: (
                f'{m[1]}Agent đã từ chối yêu cầu "{m[2]}" của bạn: {m[3]} Muốn làm việc đó, hãy '
                "nói trong ghi chú ở bước duyệt này."
            ),
        ),
        (
            re.compile(
                rf'^((?:- )?){re.escape(typed_words.ECHO_HEAD)}(.*?)"(?: \((.*?)\))?'
                rf"{re.escape(typed_words.ECHO_APPLIED)}$",
                re.M,
            ),
            lambda m: (
                f'{m[1]}Dòng "{m[2]}"{f" ({m[3]})" if m[3] else ""} trong câu trả lời khóa: '
                "đã áp dụng."
            ),
        ),
        (
            re.compile(
                rf'^((?:- )?){re.escape(typed_words.ECHO_HEAD)}(.*?)"(?: \((.*?)\))?'
                rf"{re.escape(typed_words.ECHO_NOT_READ)}"
                rf"{re.escape(typed_words.NOT_A_LOCK_LINE)}\.$",
                re.M,
            ),
            lambda m: (
                f'{m[1]}Dòng "{m[2]}"{f" ({m[3]})" if m[3] else ""} trong câu trả lời khóa: '
                "không đọc được, không phải dòng khóa; trả lời ở câu hỏi thời điểm."
            ),
        ),
        (
            re.compile(
                rf'^((?:- )?){re.escape(typed_words.ECHO_HEAD)}(.*?)"'
                rf"{re.escape(typed_words.ECHO_TIME_APPLIED)}(.*) (\w+)\.$",
                re.M,
            ),
            lambda m: (
                f'{m[1]}Dòng "{m[2]}" trong câu trả lời thời điểm: đã áp dụng, {m[3]} '
                f"{_TIME_WORDS_VI.get(m[4], m[4])} so với yếu tố."
            ),
        ),
        (
            re.compile(
                rf'^((?:- )?){re.escape(typed_words.ECHO_HEAD)}(.*?)"'
                rf"{re.escape(typed_words.ECHO_TIME_NOT_READ)}(.*)\.$",
                re.M,
            ),
            lambda m: (
                f'{m[1]}Dòng "{m[2]}" trong câu trả lời thời điểm: không đọc được, '
                f"{_TIME_REASONS_VI.get(m[3], m[3])}."
            ),
        ),
        choose(ACCEPT_TAIL, '" nếu bạn chấp nhận những gì ở trên.'),
        choose(CHOOSE_TAIL, '".'),
        _line(requests.LABEL, "Các yêu cầu của bạn và tình trạng từng yêu cầu:"),
        _line(
            requests.BIND_LABEL,
            "Tôi hiểu yêu cầu của bạn là các bản ghi sau (nếu sai, hãy nói với tôi):",
        ),
        _tail(state + re.escape(requests.STILL_OPEN) + "$", "vẫn còn mở"),
        _tail(state + re.escape(requests.NOT_DONE_BUDGET) + "$", NOT_DONE_BUDGET_VI),
        (
            re.compile(state + re.escape(requests.DONE_BY) + "(.+)$", re.M),
            lambda m: catalog.done_by(m[1]),
        ),
        _tail(state + re.escape(requests.DECLINED_WORDS), "đã từ chối: "),
        _tail(state + re.escape(requests.ALREADY_RECORDED), "đã có ("),
        (
            re.compile(
                state + re.escape(requests.PARTLY_DONE) + r"(\d+/\d+)"
                + re.escape(requests.CONFIRMED_BY_YOU) + "$",
                re.M,
            ),
            lambda m: f"xong một phần ({m[1]} bạn đã xác nhận)",
        ),
    ]  # fmt: skip
    headers = {
        "Import": "Nhập dữ liệu",
        "Outcome": "Kết quả đo",
        "Exposure": "Yếu tố",
        "Source": "Nguồn",
        "Stage review": "Duyệt stage",
        "Open results": "Mở kết quả",
        "Review": "Xem lại",
        "Population": "Tổng thể",
        "Licence": "Giấy phép",
        "Hypothesis": "Giả thuyết",
        "Plan": "Kế hoạch",
        "Lock": "Khóa",
    }
    glossary = {
        "exploration part": "phần khám phá",
        "confirmation part": "phần xác nhận",
        "reserve part": "phần dự trữ",
        "exposure": "yếu tố nghiên cứu",
        "outcome": "kết quả",
        "split": "chia dữ liệu",
        "covariate": "biến điều chỉnh",
        "hypothesis": "giả thuyết",
        "row": "dòng",
        "column": "cột",
        "missing value": "giá trị thiếu",
        "lock": "khóa",
        "sealed": "niêm phong",
        # a claim the student states before any result is a hypothesis; only the one the results
        # support or reject is a conclusion
        "claim": "giả thuyết",
        "final claim": "kết luận cuối",
        "confounder": "yếu tố gây nhiễu",
        "sample": "mẫu",
    }
    catalog = Catalog(
        "vi", "bạn", "Vì sao hỏi bạn", " (khuyến nghị)", phrases, line_labels, headers,
        glossary=glossary, anchored=anchored,
        labels={"your own answer": "chính câu trả lời của bạn"},
    )  # fmt: skip
    # the whole phrase, never its words one by one: "higher" has no place of its own in Vietnamese
    directions = {
        "> 0": "yếu tố nghiên cứu cao hơn thì kết quả cao hơn",
        "< 0": "yếu tố nghiên cứu cao hơn thì kết quả thấp hơn",
        "!= 0": "có khác biệt theo một trong hai chiều",
        "≈ 0": "không có khác biệt đáng kể",
    }
    for key, said in directions.items():
        catalog.fixed[DIRECTION_WORDS[key]] = said
    catalog.phrases.update(catalog.fixed)
    return catalog


#: The catalog of each language other than English, which code writes.
CATALOGS: dict[str, Catalog] = {"vi": _vietnamese()}


def add_words(
    language: str,
    *,
    phrases: dict[str, str] | None = None,
    anchored: list[tuple[re.Pattern[str], Callable[[re.Match[str]], str]]] | None = None,
    headers: dict[str, str] | None = None,
    labels: dict[str, str] | None = None,
    fixed: dict[str, str] | None = None,
) -> None:
    """Register the words a stage writes itself (its question, its options, its topic label) in
    ``language``, so the gate shows them translated when no rewrite of the question passes.
    ``labels`` give what a request was done by, keyed by the English words of the checkpoint.
    ``fixed`` are whole phrases, also kept out of the rewrite: the gate shows these words."""
    catalog = CATALOGS[language]
    catalog.labels.update(labels or {})
    catalog.fixed.update(fixed or {})
    catalog.phrases.update(fixed or {})
    catalog.phrases.update(phrases or {})
    catalog.anchored.extend(anchored or [])
    catalog.headers.update(headers or {})


_SLOT = re.compile(r"\{(\w+)\}")
#: What a slot matches by the end of its name: a number (``{rows_n}``; ``_c`` is a count that a text
#: may also give as the word "some"), a word (``{level_w}``), or one item of a list that ``; ``
#: joins (``{columns_item}``).
_SLOT_BODY = {
    "_n": r"\d[\d,.]*",
    "_c": r"\d[\d,.]*",
    "_w": r"[^\s,;()]+",
    "_item": r"[^;\n]+",
}


def _template_rule(
    english: str, shown: str
) -> tuple[re.Pattern[str], Callable[[re.Match[str]], str]]:
    """The rule that finds ``english`` (its ``{name}`` slots filled with anything) and writes
    ``shown`` with the same slots. A slot called ``hid`` is one word; a slot that ends the text
    runs to the end of the line; a name used twice must repeat the same words. A name that ends in
    ``_n``, ``_c`` or ``_w`` holds a number or a word, and one that ends in ``_item`` stops at the
    next ``;`` (see ``_SLOT_BODY``)."""
    # a text that opens with the ``hid`` id may be shown without it where its line names the id
    lead = english.startswith("{hid}: ") and shown.startswith("{hid}: ")
    if lead:
        english, bare = english.removeprefix("{hid}: "), shown.removeprefix("{hid}: ")
    parts = _SLOT.split(english)
    seen: set[str] = {"hid"} if lead else set()
    # the id counts only where the text opens a line (or a bullet), not as the field of ``kind at``
    out = [r"(?:(?:(?<![^\n])|(?<=- ))(?P<hid>\w+): )?"] if lead else []
    for index, part in enumerate(parts):
        if index % 2 == 0:
            out.append(re.escape(part.replace("{{", "{").replace("}}", "}")))
        elif part in seen:
            out.append(f"(?P={part})")
        else:
            seen.add(part)
            ends = index == len(parts) - 2 and not parts[-1]
            body = _SLOT_BODY.get(part[part.rfind("_") :], "")
            body = body or (r"[^\n]+" if ends else r"\w+" if part == "hid" else ".+?")
            out.append(f"(?P<{part}>{body})")
    if lead:
        return re.compile("".join(out)), lambda m: (shown if m["hid"] else bare).format_map(
            m.groupdict()
        )
    return re.compile("".join(out)), lambda m: shown.format_map(m.groupdict())


def add_templates(language: str, pairs: Iterable[tuple[str, str]]) -> None:
    """Register ``(english, shown)`` templates: a text a stage built from its English template is
    shown in ``language`` through its ``shown`` form, whatever it was filled with. The longer
    template is tried first, so a general one does not take a specific one's text."""
    rules = sorted(pairs, key=lambda p: -len(p[0]))
    CATALOGS[language].anchored.extend(_template_rule(english, shown) for english, shown in rules)


def bind_sentence(language: str, source: str, translation: str) -> None:
    """Register the translation of a sentence the researcher is bound to by approving."""
    CATALOGS[language].binding[source] = translation

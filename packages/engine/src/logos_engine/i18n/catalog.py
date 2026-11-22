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
from dataclasses import dataclass, field

from logos_engine.context import OTHER_OPTION, AskOption, Shown
from logos_engine.harness import stage_review
from logos_engine.harness.actions import FRAMED_OPTIONS
from logos_engine.harness.checkpoint import (
    FRAME_LABELS,
    NOT_APPROVED_DEFAULT,
    REVIEWED_OTHERWISE,
)
from logos_engine.harness.questions import WHY
from logos_engine.harness.stage_review import RECOMMENDED_MARK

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

    def text(self, text: str) -> str:
        """``text`` with every fixed phrase and line label of the harness translated."""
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
            f"{self.text(question)}\n\n{self.why_label}: {self.text(why)}",
            [*(self.option(o) for o in options), self.option(OTHER_OPTION)],
            self.headers.get(header, header),
        )


def _vietnamese() -> Catalog:
    approve, reject = FRAMED_OPTIONS
    accept, send_back = stage_review._options(last=False, framed=True)
    _, keep_gap = stage_review._options(last=True, framed=True)
    mark = RECOMMENDED_MARK
    phrases = {
        OTHER_OPTION.label: "Không chọn cái nào: tự gõ câu trả lời",
        OTHER_OPTION.description: "Viết câu trả lời bằng lời của bạn.",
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
        WHY: "Đây là quyết định của bạn, nên hệ thống không quyết thay.",
        WHY[0].lower() + WHY[1:]: "đây là quyết định của bạn, nên hệ thống không quyết thay.",
        accept.label: "Chấp nhận stage như hiện tại (khuyến nghị)",
        accept.label.removesuffix(mark): "Chấp nhận stage như hiện tại",
        accept.description: (
            "Stage kết thúc với kết quả hiện có; kết quả của các kiểm tra tự động được giữ lại."
        ),
        send_back.label: "Gửi lại: tôi sẽ gõ ghi chú",
        send_back.description: "Agent làm theo ghi chú của bạn, rồi câu hỏi sẽ quay lại.",
        keep_gap.label: "Giữ ghi chú của tôi như một khoảng trống còn mở",
        keep_gap.description: "Ghi chú của bạn được giữ như một khoảng trống còn mở của stage.",
        # written inline by ``checkpoint.render``
        "Approve if you accept what is shown above.": (
            "Chọn Đồng ý nếu bạn chấp nhận những gì ở trên."
        ),
        stage_review.REPLY_LABEL: "Agent trả lời ghi chú của bạn:",
        "Review: ": "Xem lại: ",
        " The idea: ": " Ý tưởng: ",
    }
    words = ("Quyết định", "Dữ liệu cho thấy", "Đề xuất", "Nếu bạn chọn khác", "Vì sao quan trọng")
    line_labels = {**dict(zip(FRAME_LABELS, words, strict=True)), "Risk": "Rủi ro"}
    headers = {
        "Import": "Nhập dữ liệu",
        "Outcome": "Kết quả đo",
        "Exposure": "Yếu tố",
        "Source": "Nguồn",
        "Stage review": "Duyệt stage",
        "Review": "Xem lại",
        "Population": "Tổng thể",
        "Licence": "Giấy phép",
        "Hypothesis": "Giả thuyết",
        "Plan": "Kế hoạch",
        "Lock": "Khóa",
    }
    return Catalog("vi", "bạn", "Vì sao hỏi bạn", " (khuyến nghị)", phrases, line_labels, headers)


#: The catalog of each language other than English, which code writes.
CATALOGS: dict[str, Catalog] = {"vi": _vietnamese()}


def bind_sentence(language: str, source: str, translation: str) -> None:
    """Register the translation of a sentence the researcher is bound to by approving."""
    CATALOGS[language].binding[source] = translation

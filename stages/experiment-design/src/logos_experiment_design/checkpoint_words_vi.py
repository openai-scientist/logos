"""The words of the checkpoint questions of this stage, in Vietnamese.

Each entry is keyed by the English the checkpoint holds, so the gate shows the Vietnamese through
``CATALOGS["vi"].text`` when no rewrite of the gate passes. Importing the module registers them."""

from __future__ import annotations

import re

from logos_engine.i18n import add_words

from logos_experiment_design.checkpoints import CHECKPOINTS
from logos_experiment_design.tools.lock import LOCK_NOTE, TEACH_BACK_ASK


def _checkpoint(key: str, **fields: str) -> dict[str, str]:
    found = dict.__getitem__(CHECKPOINTS, key)
    return {getattr(found, name): said for name, said in fields.items()}


_WORDS: dict[str, str] = {
    **_checkpoint(
        "experiment_design.lock_plan",
        decides="Khóa phép kiểm của kết quả đã chọn trên các dòng xác nhận.",
        why="Khi đã khóa, kế hoạch được cố định trước khi thấy bất kỳ kết quả xác nhận nào.",
        if_approved="Kế hoạch và các chương trình được ghim lại; thay đổi về sau là một sai "
        "lệch được ghi nhận.",
        risk="Một lỗi trong kế hoạch sẽ nằm trong mọi kết quả.",
        otherwise="Chưa khóa gì. Trả lời không và gõ điều cần đổi.",
    ),
    **_checkpoint(
        "experiment_design.confirm_timing",
        idea="Một cột mà yếu tố nghiên cứu đã làm thay đổi là một phần tác động của nó, không "
        "phải yếu tố gây nhiễu. Điều chỉnh theo nó sẽ che mất tác động đó (Hernan và Robins, "
        "2020).",
        decides="Cho biết, với một vài cột, yếu tố nghiên cứu có thể đã làm chúng thay đổi hay "
        "không.",
        why="Dữ liệu không phân biệt được cột có trước với cột do yếu tố nghiên cứu làm thay "
        "đổi. Chỉ bạn, tệp dữ liệu hoặc sổ mã hóa mới nói được cột nào có trước.",
        if_approved="Kế hoạch ghi câu trả lời của bạn cho từng cột. Cột mà yếu tố nghiên cứu có "
        "thể đã làm thay đổi bị loại khỏi bộ điều chỉnh; cột có trước được đưa vào.",
        risk="Nếu bạn không biết, code giữ mặc định, thêm một thiết kế so sánh cho cột đó và "
        "kế hoạch nêu rằng thời điểm chưa được xác nhận. Một cột liên quan đến yếu tố nghiên cứu "
        "mà chưa ai xếp thứ tự giữ kết luận ở mức liên quan nhiều nhất, và so sánh thêm có thể "
        "hạ mức hỗ trợ của kết quả.",
    ),
    **_checkpoint(
        "experiment_design.record_prior_knowledge",
        idea="Bịa hoặc chỉnh một giả thuyết sau khi đã thấy kết quả gọi là HARKing. Nó làm một "
        "kết quả ngẫu nhiên trông như đã được lên kế hoạch (Kerr, 1998). Nói rõ bạn đã thấy gì "
        "giúp người đọc tự đánh giá điều này.",
        decides="Cho biết bạn đã thấy gì về dữ liệu này.",
        why="Điều bạn đã thấy trước kế hoạch có thể ảnh hưởng đến phân tích. Người thẩm định "
        "nghiên cứu cần biết, và chỉ bạn nói được.",
        if_approved="Bạn được hỏi một lần, bằng lời của chính bạn. Câu trả lời được ghi vào "
        "kế hoạch.",
        risk="Nếu bạn bỏ qua, kế hoạch ghi rằng kiến thức trước đó chưa được ghi nhận, và người "
        "đọc không loại trừ được việc phân tích đi theo điều bạn đã thấy.",
    ),
    **_checkpoint(
        "experiment_design.record_student_forecasts",
        decides="Cho biết bạn nghĩ dữ liệu có nhiều khả năng ủng hộ từng giả thuyết đến mức nào.",
        why="Một dự đoán được viết ra trước mọi kết quả có thể so với kết quả sau này. Khoảng "
        "cách giữa dự đoán và kết quả đáng được một câu trong phần thảo luận.",
        if_approved="Bạn được hỏi một lần cho mỗi giả thuyết. Dự đoán của bạn được lưu cùng lúc "
        "khóa. Chúng không đổi kết luận nào và không đổi bước nào.",
        risk="Không có gì ngoài việc một dự đoán hóa ra sai. Bạn có thể bỏ qua, khi đó không có "
        "dự đoán nào của bạn được giữ.",
    ),
    **_checkpoint(
        "experiment_design.ask_margin",
        idea="Một chênh lệch có thể có thật nhưng vẫn quá nhỏ để đáng kể. Tác động nhỏ nhất đáng "
        "quan tâm là mức mà dưới đó người đọc sẽ không hành động (Lakens, 2017).",
        decides="Cho biết tác động nhỏ nhất của một giả thuyết mà bạn coi là đáng kể.",
        why="Dữ liệu không nói được mức nào là đáng kể. Chỉ bạn nói được, và kết quả được đọc "
        "theo mức đó.",
        if_approved="Code ghi quy tắc quyết định với giá trị của bạn và dựng lại thiết kế của "
        "giả thuyết đó.",
        risk="Một giá trị chọn để có kết quả làm kết luận mất ý nghĩa. Không có giá trị, kết "
        "quả chỉ nói một chiều hướng.",
        otherwise="Kế hoạch ghi rằng chưa đặt tác động nhỏ nhất đáng kể.",
    ),
    **_checkpoint(
        "experiment_design.set_comparison",
        idea="Dấu của chênh lệch giữa hai nhóm phụ thuộc vào nhóm nào trừ cho nhóm nào.",
        decides="Cho biết giả thuyết nói về nhóm nào và so với nhóm nào.",
        why="Dấu dự đoán được kiểm định theo thứ tự này: thứ tự sai sẽ đọc một tác động thật "
        "thành điều ngược lại.",
        if_approved="Code dựng lại thiết kế theo thứ tự này.",
        risk="Thứ tự đọc sai từ giả thuyết làm đảo ngược kết luận; kế hoạch nêu thứ tự và lý do.",
        otherwise="Thiết kế giữ nhóm lớn hơn làm nhóm tham chiếu và kế hoạch ghi rằng chưa ai "
        "chọn thứ tự.",
    ),
    **_checkpoint(
        "experiment_design.set_adjustment",
        idea="Các cột được giữ cố định quyết định những cách giải thích khác nào bị loại trừ; "
        "một cột bị bỏ sót để ngỏ cách giải thích của nó.",
        decides="Đặt các cột mà kế hoạch của một giả thuyết điều chỉnh theo, kèm lý do.",
        why="Một thiết kế không tính được thì không cho câu trả lời nào, và một bước trung gian "
        "bị giữ cố định sẽ che một phần tác động.",
        if_approved="Code dựng lại thiết kế với các cột này và ghi lý do vào kế hoạch.",
        risk="Một bộ cột chọn vì ước lượng trông đẹp nhất là một con đường rẽ nhánh; lý do và "
        "mọi thiết kế đã thử đều được liệt kê trong kế hoạch.",
        otherwise="Kế hoạch giữ bộ điều chỉnh mà code đã dựng.",
    ),
    **_checkpoint(
        "experiment_design.set_negative_control",
        idea="Một cột mà yếu tố nghiên cứu không thể làm thay đổi thì không nên có quan hệ với "
        "nó; nếu có thì chỉ ra một thiên lệch mà kết quả chính cũng mắc.",
        decides="Chọn đối chứng âm cho một giả thuyết, hoặc nói vì sao không có.",
        why="Không có nó, một thiên lệch trong thiết kế không có phép kiểm riêng.",
        if_approved="Bước thực thi chạy thiết kế của kế hoạch với đối chứng làm kết quả, trên "
        "cùng các dòng.",
        risk="Một đối chứng mà yếu tố nghiên cứu thật sự làm thay đổi sẽ báo động giả; code từ "
        "chối các cột mà nó biết không phải đối chứng.",
        otherwise="Kế hoạch không có đối chứng âm và nêu rõ điều đó.",
    ),
    **_checkpoint(
        "experiment_design.measure_power",
        idea="Lực kiểm định là khả năng một thiết kế phát hiện một tác động có kích thước đáng "
        "kể, nếu tác động đó có thật; nó thuộc về một thiết kế và một kích thước.",
        decides="Đo mỗi thiết kế có tác động nhỏ nhất đã nêu phát hiện được gì.",
        why="Nhãn của một kết quả dựa trên lực kiểm định của nó, và một thiết kế đã đổi kể từ "
        "lúc đo thì chưa có lực kiểm định.",
        if_approved="Code chạy từng thiết kế trên các bảng mô phỏng, không có tác động và có "
        "tác động, rồi ghi lực kiểm định và nhãn mà nó cho phép.",
        risk="Mỗi thiết kế mất vài phút. Một thiết kế đổi sau đó phải được đo lại.",
        otherwise="Lực kiểm định giữ nguyên là chưa đo, kết quả được gắn nhãn khám phá, và kế "
        "hoạch nêu khoảng trống này.",
    ),
    **_checkpoint(
        "experiment_design.change_family",
        idea="Họ mô hình là phương pháp thống kê biến hai cột thành một tác động. Các họ khác "
        "nhau trả lời cùng một câu hỏi bằng các đơn vị khác nhau.",
        decides="Đổi họ mô hình của một giả thuyết sang họ khác trong danh sách của nó.",
        why="Họ mô hình quyết định tác động có nghĩa gì và liệu có phép tính độc lập thứ hai để "
        "kiểm tra nó hay không.",
        if_approved="Code dựng lại thiết kế và câu trả lời đầu tiên của giả thuyết đó với họ mới.",
        risk="Một họ thiếu phép tính độc lập thứ hai cho ra con số chỉ tính một lần, không thể "
        "ủng hộ một kết luận.",
        otherwise="Họ mô hình giữ nguyên và không có gì khác đổi.",
    ),
    **_checkpoint(
        "experiment_design.ask_comparison",
        decides="Cho biết, với mỗi giả thuyết, bạn muốn so sánh ai với ai.",
        why="Chỉ bạn biết phép so sánh nào trả lời câu hỏi của bạn. Code biến câu trả lời thành "
        "câu hỏi chính xác mà phân tích trả lời.",
        if_approved="Câu trả lời được lưu. Nếu bạn không biết, đề xuất của agent được giữ.",
        risk="Nếu bạn không biết, đề xuất của agent quyết định so ai với ai.",
    ),
}
_LOCK = {
    LOCK_NOTE: (
        "Khóa là ghi lại kế hoạch trước mọi kết quả. Nó không làm kế hoạch đúng: một lỗi trong "
        "kế hoạch sẽ nằm trong mọi kết quả."
    ),
    TEACH_BACK_ASK: (
        "Trước khi đồng ý, hãy gõ một câu bằng lời của bạn nói thiết kế này cho biết được gì và "
        "không cho biết được gì. Phép khóa ghi câu đó cùng kế hoạch."
    ),
    "You decide: lock this test, and type one sentence in your own words that says what it "
    "can tell and what it cannot. Gaps and review points are in the stage report.": (
        "Bạn quyết định: khóa phép kiểm này, và gõ một câu bằng lời của bạn nói nó cho biết được "
        "gì và không cho biết được gì. Các khoảng trống và điểm cần xem lại nằm trong báo cáo "
        "của bước này."
    ),
    "; power is not measured": "; lực kiểm định chưa được đo",
    "smallest effect that matters ": "tác động nhỏ nhất đáng kể ",
    "smallest effect that matters is not set": "tác động nhỏ nhất đáng kể chưa được đặt",
    "; smallest effect the design detects at power ": (
        "; tác động nhỏ nhất thiết kế phát hiện được với lực kiểm định "
    ),
    "no smallest effect that matters is set, so the result gives a direction only and no power "
    "is measured": (
        "chưa đặt tác động nhỏ nhất đáng kể, nên kết quả chỉ cho một chiều hướng và không đo "
        "lực kiểm định"
    ),
    " The test accounts for that choice: it runs only on confirmation rows no try has touched.": (
        " Phép kiểm tính đến lựa chọn đó: nó chỉ chạy trên các dòng xác nhận chưa lần thử nào "
        "chạm tới."
    ),
    "Lock the test (recommended)": "Khóa phép kiểm (khuyến nghị)",
    "Lock the test": "Khóa phép kiểm",
    "Type your teach-back sentence with it; the plan and programs are pinned.": (
        "Gõ câu nhắc lại của bạn cùng lúc; kế hoạch và các chương trình được ghim lại."
    ),
    "I object: the plan is not right yet": "Tôi phản đối: kế hoạch chưa đúng",
    "Nothing is locked; choose Other and type what is wrong, and it stays open until the agent "
    "has done it or declined it with a reason.": (
        "Chưa khóa gì; hãy chọn Khác và gõ điều chưa đúng, nó còn mở cho đến khi agent làm xong "
        "hoặc từ chối kèm lý do."
    ),
}
add_words(
    "vi",
    phrases={**_WORDS, **_LOCK},
    anchored=[
        (
            re.compile(r"^  Adjusted for: (.+)\.$", re.M),
            lambda m: f"  Điều chỉnh theo: {'không cột nào' if m[1] == 'nothing' else m[1]}.",
        ),
        (
            re.compile(r"^  Level (\S+); ", re.M),
            lambda m: f"  Mức ý nghĩa {m[1]}; ",
        ),
        (re.compile(r"^Rows: (.+)\.$", re.M), lambda m: f"Dòng dữ liệu: {m[1]}."),
    ],
)

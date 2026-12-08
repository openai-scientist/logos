"""The texts of the design's gaps, each a template with a key.

Code writes a gap with ``say(key, **parameters)``: the text is the template of the run's language
filled with the parameters, so a gap is stored as the researcher reads it. A parameter is a name, a
number or a reason another part of the code gave; those stay as they were written. Nothing here
reads a result."""

from __future__ import annotations

from logos_analysis.finding import DIAGRAM_GAPS
from logos_engine.harness import current_workspace

#: key -> (English, Vietnamese); ``{name}`` marks a parameter, the same names in both forms.
TEMPLATES: dict[str, tuple[str, str]] = {
    "no_family": (
        "{hid}: no registry family that code builds fits its variables",
        "{hid}: không họ mô hình nào trong sổ đăng ký mà code dựng được phù hợp với các biến "
        "của nó",
    ),
    "event_not_chosen": (
        "{hid}: nobody named the event of the outcome, so code took {event}, the less frequent of "
        "its two labels; the sign of the effect reads against that label",
        "{hid}: chưa ai nêu biến cố của kết quả, nên code lấy {event}, nhãn ít gặp hơn trong hai "
        "nhãn; dấu của tác động được đọc theo nhãn đó",
    ),
    "event_not_chosen_many": (
        "{hid}: nobody named which label of the outcome the hypothesis is about among {labels}, "
        "so no design of an event was built",
        "{hid}: chưa ai nêu giả thuyết nói về nhãn nào của kết quả trong số {labels}, nên không "
        "dựng thiết kế nào theo biến cố",
    ),
    "family_not_chosen": (
        "{hid}: no family was chosen, so code took {family}, the first of the menu",
        "{hid}: chưa chọn họ mô hình nào, nên code lấy {family}, họ đầu tiên trong danh sách",
    ),
    "family_replaced": (
        "{hid}: code built {family} instead of the pick {picked}: {picked} does not adjust, and "
        "the exposure is related to {related} that the timeline does not place",
        "{hid}: code dựng {family} thay cho lựa chọn {picked}: {picked} không điều chỉnh, và yếu "
        "tố nghiên cứu có liên quan đến {related} mà dòng thời gian chưa xếp",
    ),
    "comparison_not_set": (
        "{hid}: nobody said which group of {exposure} the hypothesis is about. The design "
        "compares {compared} with {reference}, so a positive estimate means {compared} is "
        "higher; if the hypothesis means the other order, its predicted sign is tested "
        "backwards. The agent sets the order with set_comparison, or the researcher answers "
        "ask_comparison.",
        "{hid}: chưa ai nói giả thuyết nói về nhóm nào của {exposure}. Thiết kế so {compared} "
        "với {reference}, nên ước lượng dương nghĩa là {compared} cao hơn; nếu giả thuyết hiểu "
        "theo thứ tự ngược lại, dấu dự đoán của nó bị kiểm định ngược. Agent đặt thứ tự bằng "
        "set_comparison, hoặc người nghiên cứu trả lời ask_comparison.",
    ),
    "rival_without_column": (
        "{hid}: the rival '{statement}' names no column of the table, so the design cannot "
        "adjust for it and the table cannot tell it from the hypothesis",
        "{hid}: giả thuyết đối thủ '{statement}' không nêu cột nào của bảng, nên thiết kế không "
        "điều chỉnh theo nó được và bảng không phân biệt nó với giả thuyết",
    ),
    "rival_not_tested": (
        "{hid}: the hypothesis stage found that the table can tell the rival '{statement}' from "
        "the hypothesis, and the plan holds no design that does, nor a reason that none can; "
        "set_fork makes one",
        "{hid}: giai đoạn giả thuyết thấy bảng phân biệt được giả thuyết đối thủ '{statement}' "
        "với giả thuyết, mà kế hoạch chưa có thiết kế nào làm việc đó, cũng chưa có lý do rằng "
        "không thể; set_fork tạo thiết kế đó",
    ),
    "rival_column_barred": (
        "{hid}: {column} would adjust for the rival '{statement}' but code bars it: {why}",
        "{hid}: {column} sẽ điều chỉnh theo giả thuyết đối thủ '{statement}' nhưng code chặn "
        "nó: {why}",
    ),
    "rival_adjusted": (
        "{hid}: the rival '{statement}' is a {kind}, not a confounder: the design adjusts for "
        "{columns}, which holds part of that path fixed, so the estimate leaves that part out; "
        "this stays a limit",
        "{hid}: giả thuyết đối thủ '{statement}' là {kind}, không phải yếu tố gây nhiễu: thiết "
        "kế điều chỉnh theo {columns}, nên giữ cố định một phần con đường đó và ước lượng bỏ "
        "phần ấy ra; đây vẫn là một giới hạn",
    ),
    "rival_not_adjusted": (
        "{hid}: the rival '{statement}' is a {kind}, not a confounder: the design does not "
        "adjust for {columns}, so the estimate keeps that path",
        "{hid}: giả thuyết đối thủ '{statement}' là {kind}, không phải yếu tố gây nhiễu: thiết "
        "kế không điều chỉnh theo {columns}, nên ước lượng giữ con đường đó",
    ),
    "common_cause_left_out": (
        "{hid}: {column} is recorded as a common cause of {exposure} and {outcome}, and the set "
        "leaves it out ({reason}), so the estimate may carry its confounding; this stays a limit",
        "{hid}: {column} được ghi là nguyên nhân chung của {exposure} và {outcome}, còn bộ điều "
        "chỉnh để nó ra ngoài ({reason}), nên ước lượng có thể mang nhiễu của nó; đây vẫn là một "
        "giới hạn",
    ),
    "common_cause_left_out_unexplained": (
        "{hid}: {column} is recorded as a common cause of {exposure} and {outcome}, and the set "
        "leaves it out with no reason recorded, so the estimate may carry its confounding; this "
        "stays a limit",
        "{hid}: {column} được ghi là nguyên nhân chung của {exposure} và {outcome}, còn bộ điều "
        "chỉnh để nó ra ngoài mà không ghi lý do, nên ước lượng có thể mang nhiễu của nó; đây "
        "vẫn là một giới hạn",
    ),
    "proposed_column_refused": (
        "{hid}: the set proposed {column} and code left it out of the main program: {why}; the "
        "estimate may carry its bias, so this stays a limit",
        "{hid}: bộ điều chỉnh đề xuất {column} nhưng mã để nó ra ngoài chương trình chính: {why}; "
        "ước lượng có thể mang sai lệch do nó, nên đây vẫn là một giới hạn",
    ),
    "diagram_not_built": (
        "{hid}: no causal diagram ({error}), so the claim stays an association",
        "{hid}: chưa có sơ đồ nhân quả ({error}), nên kết luận vẫn chỉ là một mối liên quan",
    ),
    "diagram_not_valid": (
        "{hid}: the causal diagram does not hold ({issue}), so the claim stays an association",
        "{hid}: sơ đồ nhân quả không đứng vững ({issue}), nên kết luận vẫn chỉ là một mối liên "
        "quan",
    ),
    "sesoi_not_set": (
        "{hid}: no smallest effect that matters was set, so the design has no power at it and "
        "the result says a direction, not whether the difference matters",
        "{hid}: chưa đặt ngưỡng tác động nhỏ nhất có ý nghĩa, nên thiết kế không có lực kiểm "
        "định tại ngưỡng đó và kết quả chỉ nói một hướng, không nói chênh lệch có đáng kể hay "
        "không",
    ),
    "twin_not_built": (
        "{hid}: the twin could not be built: {reason}",
        "{hid}: không dựng được bản sao tổng hợp: {reason}",
    ),
    "synthetic_outcome": (
        "{hid}: the twin uses a synthetic outcome ({made}), drawn from its range or labels and "
        "from none of its values, so its golden output and power say little about the data",
        "{hid}: bản sao tổng hợp dùng một kết quả tổng hợp ({made}), vẽ từ khoảng giá trị hoặc "
        "nhãn của nó chứ không từ giá trị thật nào, nên kết quả chuẩn và lực kiểm định của nó "
        "nói rất ít về dữ liệu",
    ),
    "program_not_computed": (
        "{hid}: the program does not compute on the twin ({reason}). {rest}",
        "{hid}: chương trình không chạy được trên bản sao tổng hợp ({reason}). {rest}",
    ),
    "power_not_measured": (
        "{hid}: the power of the design at the stated effect was not measured ({reason}), so "
        "the result is labelled exploratory",
        "{hid}: chưa đo lực kiểm định của thiết kế tại mức tác động đã nêu ({reason}), nên kết "
        "quả được gắn nhãn thăm dò",
    ),
    "diagnosis_light": (
        "the diagnosis of {who} is light: the twin and the golden output exist, and power, "
        "false positives, coverage and bias were not measured; {why}",
        "chẩn đoán thiết kế của {who} ở mức nhẹ: đã có bản sao tổng hợp và kết quả chuẩn, còn "
        "lực kiểm định, dương tính giả, độ phủ và độ lệch chưa được đo; {why}",
    ),
    "diagnosis_light_all": (
        "the diagnosis of every hypothesis is light: the twin and the golden output exist, and "
        "power, false positives, coverage and bias were not measured; {why}",
        "chẩn đoán thiết kế của mọi giả thuyết ở mức nhẹ: đã có bản sao tổng hợp và kết quả "
        "chuẩn, còn lực kiểm định, dương tính giả, độ phủ và độ lệch chưa được đo; {why}",
    ),
    "power_later": (
        "for {hids} the power at the stated effect is not measured yet: code measures it for "
        "the design that is locked, before the lock question",
        "với {hids}, lực kiểm định tại mức tác động đã nêu chưa được đo: code đo nó cho thiết kế "
        "sẽ khóa, trước câu hỏi khóa",
    ),
    "power_unstated": (
        "for {hids} no power was measured: no smallest effect was stated",
        "với {hids}, chưa đo lực kiểm định: chưa nêu ngưỡng tác động nhỏ nhất",
    ),
    "power_none_stated": (
        "no smallest effect that matters was stated",
        "chưa nêu ngưỡng tác động nhỏ nhất có ý nghĩa",
    ),
    "no_split": (
        "{hid}: the table has no split, so no row is set apart to explore and no first answer "
        "was computed",
        "{hid}: bảng không được chia, nên không có dòng nào để dành khám phá và chưa tính câu "
        "trả lời đầu tiên",
    ),
    "first_answer_failed": (
        "{hid}: the first answer failed: {error}",
        "{hid}: câu trả lời đầu tiên bị lỗi: {error}",
    ),
    "no_first_answer": (
        "{hid}: no first answer on the exploration rows ({reason})",
        "{hid}: chưa có câu trả lời đầu tiên trên các dòng khám phá ({reason})",
    ),
    "first_answer_tail": (
        ". The design computes on the twin and not on real rows, so the confirmation run is "
        "likely to fail the same way and the test would be spent with no result. {rest}",
        ". Thiết kế chạy được trên bản sao tổng hợp chứ không chạy được trên dòng thật, nên lần "
        "chạy xác nhận nhiều khả năng cũng lỗi như vậy và phép kiểm định sẽ mất mà không có kết "
        "quả. {rest}",
    ),
    "design_multi_ends": (
        "{hid}: the hypothesis names more than one exposure or outcome",
        "{hid}: giả thuyết nêu nhiều hơn một yếu tố nghiên cứu hoặc kết quả",
    ),
    "design_groups_unlisted": (
        "{hid}: the groups of {exposure} could not be listed",
        "{hid}: không liệt kê được các nhóm của {exposure}",
    ),
    "family_ignores_covariates": (
        "{hid}: {family} does not adjust, so the estimate is not adjusted for {columns}",
        "{hid}: {family} không điều chỉnh, nên ước lượng không được điều chỉnh theo {columns}",
    ),
    "choice_population": (
        "{hid}: the rows the agent chose do not hold on the design as it now stands ({why}), so "
        "the design reads every row; set_population chooses again",
        "{hid}: các dòng agent đã chọn không còn đúng với thiết kế hiện tại ({why}), nên thiết "
        "kế đọc mọi dòng; set_population sẽ chọn lại",
    ),
    "population_after_exposure": (
        "{hid}: the rows are chosen by {column}, which the timeline places after {exposure}; "
        "{exposure} may have changed who is kept, so choosing rows by it can bias the estimate; "
        "this stays a limit",
        "{hid}: các dòng được chọn theo {column}, cột mà dòng thời gian xếp sau {exposure}; "
        "{exposure} có thể đã làm thay đổi ai được giữ lại, nên chọn dòng theo cột này có thể "
        "làm lệch ước lượng; đây vẫn là một giới hạn",
    ),
    "population_not_filtered": (
        "{problem}; in this run set_population sets it. Left as it is, the plan locks and says "
        "that the result speaks for every row",
        "{problem}; trong lượt chạy này set_population đặt nó. Để nguyên, kế hoạch vẫn khóa và "
        "nói rằng kết quả nói cho mọi dòng",
    ),
    "choice_fork": (
        "{hid}: the comparison design '{name}' the agent chose does not hold on the design as "
        "it now stands ({why}), so the plan leaves it out; it applies again once it holds, and "
        "set_fork changes or removes it",
        "{hid}: thiết kế so sánh '{name}' agent đã chọn không còn đúng với thiết kế hiện tại "
        "({why}), nên kế hoạch bỏ nó ra; nó được áp dụng lại khi đúng trở lại, và set_fork đổi "
        "hoặc xóa nó",
    ),
    "choice_control": (
        "{hid}: the negative control the agent chose does not hold on the design as it now "
        "stands ({why}), so the plan has none; set_negative_control chooses again",
        "{hid}: đối chứng âm agent đã chọn không còn đúng với thiết kế hiện tại ({why}), nên "
        "kế hoạch không có đối chứng nào; set_negative_control sẽ chọn lại",
    ),
    "protocol_missing": (
        "{hid}: no protocol is written, so the plan names no time zero or eligibility for the "
        "claim",
        "{hid}: chưa viết quy trình, nên kế hoạch không nêu thời điểm gốc hay tiêu chí đủ điều "
        "kiện cho kết luận",
    ),
    "negative_control_none": (
        "{hid}: 0 negative controls: {reason}, so nothing in the result checks the design "
        "against a column the exposure should not change",
        "{hid}: 0 đối chứng âm: {reason}, nên kết quả không có gì kiểm tra thiết kế bằng một "
        "cột mà yếu tố nghiên cứu không nên làm đổi",
    ),
    "external_validation_none": (
        "0 validation sources were supplied, so no second source checks the result on the same "
        "columns",
        "0 nguồn kiểm chứng được cung cấp, nên không có nguồn thứ hai kiểm tra kết quả trên "
        "cùng các cột",
    ),
    "student_forecast_missing": (
        "{hid}: no forecast from the researcher before the lock",
        "{hid}: nhà nghiên cứu chưa dự đoán trước khi khóa",
    ),
    "comparison_not_asked": (
        "nobody asked the researcher whom to compare with whom, so the comparison is the "
        "agent's proposal",
        "chưa ai hỏi người nghiên cứu so nhóm nào với nhóm nào, nên phép so sánh là đề xuất của "
        "agent",
    ),
    "prior_look_not_asked": (
        "the researcher has not said whether they saw results before the plan",
        "người nghiên cứu chưa khai báo đã xem kết quả trước hay chưa",
    ),
    "robustness_not_done": (
        "code added its comparison designs to each plan (the same design with no "
        "adjustment, with every column that may adjust, and with a column of unconfirmed timing "
        "moved); no negative control and no comparison of the agent's own was made before the "
        "lock (set_negative_control and set_fork make them)",
        "code đã thêm các thiết kế so sánh của nó vào mỗi kế hoạch (cùng thiết kế không "
        "điều chỉnh, điều chỉnh theo mọi cột có thể điều chỉnh, và dời một cột chưa xác nhận "
        "thời điểm); chưa có đối chứng âm hay phép so sánh riêng của agent trước khi khóa "
        "(set_negative_control và set_fork tạo chúng)",
    ),
    "diagnosis_default": (
        "the diagnosis is light: the twin and the golden output exist, and "
        "power, false positives, coverage and bias were not measured",
        "chẩn đoán thiết kế ở mức nhẹ: đã có bản sao tổng hợp và kết quả chuẩn, còn lực kiểm "
        "định, dương tính giả, độ phủ và độ lệch chưa được đo",
    ),
    "forecasts_not_done": (
        "no forecast of the verdicts was recorded before the lock "
        "(record_student_forecasts asks the researcher)",
        "chưa ghi dự đoán về các kết luận trước khi khóa (record_student_forecasts "
        "hỏi người nghiên cứu)",
    ),
    "reviewer_risk": (
        "Risk the reviewer raised: {anchor}: {scenario}",
        "Rủi ro người thẩm định nêu: {anchor}: {scenario}",
    ),
    "few_rows_per_parameter": (
        "{hid}: the smaller arm of the exposure has about {thin} complete rows for each "
        "parameter of the main program, fewer than {floor}; the set is kept, the estimate is "
        "imprecise, and the plan adds the comparison {name}",
        "{hid}: nhóm nhỏ hơn của yếu tố có khoảng {thin} dòng đủ dữ liệu cho mỗi tham số của "
        "chương trình chính, ít hơn {floor}; bộ được giữ, ước lượng kém chính xác, và kế hoạch "
        "thêm phép so sánh {name}",
    ),
    "teach_back_not_compared": (
        "the researcher's sentence was not set against the plan: the comparison did not run, so "
        "nothing says whether it states what the design can tell",
        "câu của người nghiên cứu chưa được đối chiếu với kế hoạch: phép so sánh không chạy được, "
        "nên chưa có gì cho biết câu đó có nói đúng những gì thiết kế cho biết được hay không",
    ),
    "timing_not_asked": (
        "the researcher has not placed {columns} relative to the exposure, so the design "
        "adjusts only for the columns the timeline or their own answers place before it",
        "người nghiên cứu chưa xếp {columns} so với yếu tố nghiên cứu, nên thiết kế "
        "chỉ điều chỉnh theo các cột mà dòng thời gian hoặc câu trả lời của họ đã xếp "
        "trước nó",
    ),
    "facts_head": (
        "What code computed before you start:\n",
        "Những gì code đã tính trước khi bạn bắt đầu:\n",
    ),
    "facts_estimates": (
        "Estimates on the exploration rows, one for each adjustment tried",
        "Ước lượng trên các dòng khám phá, mỗi cách điều chỉnh đã thử một ước lượng",
    ),
    "facts_support": (
        "Support the dataset stage found against this comparison",
        "Điều bước dữ liệu tìm thấy chống lại phép so sánh này",
    ),
    "facts_rivals": (
        "Rivals, each with its own prediction",
        "Các giả thuyết đối thủ, mỗi giả thuyết có dự đoán riêng",
    ),
    "facts_limits": ("Limits of the table:", "Giới hạn của bảng dữ liệu:"),
    "facts_own": (
        "adjusting for {covs} (the plan's own)",
        "điều chỉnh theo {covs} (của chính kế hoạch)",
    ),
    "facts_tried": ("adjusting for {covs}", "điều chỉnh theo {covs}"),
    "facts_nothing": ("nothing", "không cột nào"),
    "facts_estimate": (
        "{who}: {value} [{low}, {high}], {n} rows",
        "{who}: {value} [{low}, {high}], {n} dòng",
    ),
    "facts_not_computed": ("not computed", "chưa tính"),
    "facts_rival": (
        "{statement} (it predicts: {said}; {tested})",
        "{statement} (dự đoán: {said}; {tested})",
    ),
    "facts_no_prediction": ("no prediction stated", "chưa nêu dự đoán"),
    "facts_tested": (
        "a test or a reason is in the plan",
        "kế hoạch có phép thử hoặc lý do",
    ),
    "facts_untested": ("no test and no reason yet", "chưa có phép thử và chưa có lý do"),
    "facts_tail": (
        "\nA jump between two estimates asks which adjustment makes it (try_adjustment fits any "
        "set on these rows). A rival is told from the hypothesis by a fit whose result differs "
        "from the plan's own, or by a reason none can (set_fork gives either). "
        "run_diagnosis rehearses the design on the twin before the lock.\n\n",
        "\nMột bước nhảy giữa hai ước lượng đặt câu hỏi cách điều chỉnh nào gây ra nó "
        "(try_adjustment khớp bất kỳ bộ nào trên các dòng này). Một giả thuyết đối thủ được phân "
        "biệt với giả thuyết bằng một mô hình cho kết quả khác với của kế hoạch, hoặc bằng lý do "
        "không mô hình nào phân biệt được (set_fork cho cả hai). run_diagnosis chạy thử thiết kế "
        "trên bản sao trước khi khóa.\n\n",
    ),
}


#: The name of each kind of gap as the plan lists it (``kind at field: text``), in Vietnamese.
KIND_LABELS = {
    "no_family": "không có họ mô hình",
    "event_level_not_chosen": "chưa chọn biến cố",
    "family_not_chosen": "chưa chọn họ mô hình",
    "family_replaced": "họ mô hình bị thay",
    "comparison_not_set": "chưa đặt phép so sánh",
    "rival_without_column": "giả thuyết đối thủ không có cột",
    "rival_not_tested": "giả thuyết đối thủ chưa có kiểm định",
    "rival_column_barred": "cột của giả thuyết đối thủ bị chặn",
    "rival_not_adjusted": "giả thuyết đối thủ chưa điều chỉnh",
    "common_cause_left_out": "nguyên nhân chung bị để ngoài bộ điều chỉnh",
    "proposed_column_refused": "cột được đề xuất bị mã từ chối",
    DIAGRAM_GAPS[0]: "chưa có sơ đồ nhân quả",
    DIAGRAM_GAPS[1]: "sơ đồ nhân quả không đứng vững",
    "sesoi_not_set": "chưa đặt ngưỡng tác động",
    "diagnosis_not_done": "chưa chẩn đoán đầy đủ",
    "synthetic_outcome": "kết quả tổng hợp",
    "power_not_measured": "chưa đo lực kiểm định",
    "no_exploration_rows": "chưa có dòng khám phá",
    "first_answer_not_computed": "chưa tính câu trả lời đầu tiên",
    "design_not_built": "chưa dựng được thiết kế",
    "protocol_not_built": "chưa dựng được quy trình",
    "family_ignores_covariates": "họ mô hình không điều chỉnh",
    "choice_not_applied": "lựa chọn chưa áp dụng được",
    "population_not_filtered": "chưa lọc dòng",
    "population_after_exposure": "chọn dòng theo cột sau yếu tố nghiên cứu",
    "few_rows_per_parameter": "ít dòng cho mỗi tham số",
    "protocol_missing": "thiếu quy trình",
    "negative_control_none": "không có đối chứng âm",
    "external_validation_none": "không có nguồn kiểm chứng",
    "student_forecast_missing": "thiếu dự đoán của nhà nghiên cứu",
    "question_not_asked": "câu hỏi chưa được hỏi",
    "robustness_not_done": "chưa làm độ vững",
    "forecasts_not_done": "chưa ghi dự đoán",
    "timing_not_asked": "chưa hỏi thời điểm",
    "teach_back_not_compared": "câu tự diễn đạt chưa được đối chiếu",
    "review_finding_open": "phát hiện của bước xem xét còn mở",
    "adjusts_after_exposure": "điều chỉnh theo cột có thể do yếu tố nghiên cứu gây ra",
    "mediator_not_decided": "chưa quyết định về biến trung gian",
    "adjustment_described_differs": "bộ điều chỉnh mô tả khác với chương trình",
}


def run_language() -> str:
    """The language of the run whose tool is being called; English where no run is bound."""
    try:
        return current_workspace().ctx.language
    except RuntimeError:
        return "en"


def say(key: str, language: str | None = None, **parameters: object) -> str:
    """The text of the gap ``key`` in ``language`` (the run's when none is given: ``vi``, else
    English) with its ``parameters``."""
    english, vietnamese = TEMPLATES[key]
    return (vietnamese if (language or run_language()) == "vi" else english).format(**parameters)


def kind_label(kind: str, language: str | None = None) -> str:
    """The name of a kind of gap in the language of the run; its id in English."""
    return KIND_LABELS.get(kind, kind) if (language or run_language()) == "vi" else kind


def at_word(language: str | None = None) -> str:
    """The word between the kind of a gap and its field in the plan's list of gaps."""
    return "tại" if (language or run_language()) == "vi" else "at"

"""The labels and fact templates of ``exp_plan.md``, each in the language of the run.

``render_sap`` binds the language once; ``t(key, **fields)`` then renders a label or a template over
fields read from the plan's records. Where the plan states a judgement, it is the agent's own reason
from the records, shown under these labels."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

_LANGUAGE: ContextVar[str] = ContextVar("sap_language", default="en")


@contextmanager
def language(code: str) -> Iterator[None]:
    """Render with ``code`` (``vi``, else English) until the block ends."""
    token = _LANGUAGE.set(code)
    try:
        yield
    finally:
        _LANGUAGE.reset(token)


#: key -> (English, Vietnamese); ``{name}`` marks a field, the same names in both forms.
TEMPLATES: dict[str, tuple[str, str]] = {
    "none": ("none", "không có"),
    "yes": ("yes", "có"),
    "no": ("no", "không"),
    # sections
    "h_plan": ("# Statistical analysis plan", "# Kế hoạch phân tích thống kê"),
    "plan_version": ("Plan {id}, version {version}.", "Kế hoạch {id}, phiên bản {version}."),
    "h_pinned": ("## Pinned inputs", "## Đầu vào đã ghim"),
    "h_data": ("## Data and split", "## Dữ liệu và cách chia"),
    "h_hypotheses": ("## Hypotheses", "## Giả thuyết"),
    "h_estimand": ("#### Estimand", "#### Đại lượng cần ước lượng"),
    "h_protocol": ("#### Protocol", "#### Quy trình"),
    "h_dag": ("#### Causal diagram", "#### Sơ đồ nhân quả"),
    "h_program": ("#### Program", "#### Chương trình"),
    "h_decision": ("#### Decision rule", "#### Quy tắc quyết định"),
    "h_interpretation": ("#### Interpretation", "#### Diễn giải"),
    "h_family": ("## Family structure", "## Cấu trúc họ giả thuyết"),
    "h_robustness": ("## Robustness", "## Độ vững"),
    "h_decided": ("## Code decided for you", "## Code đã quyết thay bạn"),
    "h_diagnosis": ("## Design diagnosis", "## Chẩn đoán thiết kế"),
    "h_external": ("## External validation", "## Kiểm chứng ngoài"),
    "h_figures": ("## Figure slots", "## Vị trí hình"),
    "h_undone": ("## Not done before the lock", "## Chưa làm trước khi khóa"),
    "h_reviewer": ("## Risks the reviewer raised", "## Rủi ro người thẩm định nêu"),
    "h_deviations": ("## Deviations", "## Sai lệch"),
    "deviations": (
        "A change after the lock is a deviation recorded by the execution stage. Declared "
        "fallbacks switch automatically and are logged.",
        "Một thay đổi sau khi khóa là một sai lệch do bước thực thi ghi lại. Các phương án dự "
        "phòng đã khai báo tự chuyển và được ghi nhật ký.",
    ),
    # tables
    "th_hypothesis": ("Hypothesis", "Giả thuyết"),
    "th_rows_used": ("Rows used", "Số dòng dùng"),
    "th_split_kind": ("Split kind", "Kiểu chia"),
    "th_confirmation": ("Confirmation rows", "Dòng xác nhận"),
    "th_target": ("Target trial element", "Thành phần thử nghiệm đích"),
    "th_spec": ("Specification", "Đặc tả"),
    "th_verdict": ("Verdict", "Kết luận"),
    "th_condition": ("Condition", "Điều kiện"),
    "th_statement": ("Statement", "Phát biểu"),
    "th_next": ("Next step", "Bước tiếp theo"),
    "th_fork": ("Fork", "Nhánh"),
    "th_purpose": ("Purpose", "Mục đích"),
    "th_decided_by": ("Decided by", "Ai quyết định"),
    "th_change": ("Change", "Thay đổi"),
    "th_reason": ("Reason", "Lý do"),
    "th_family": ("Family", "Họ mô hình"),
    "th_id": ("Id", "Mã"),
    "th_placement": ("Placement", "Vị trí"),
    "th_chart": ("Chart", "Biểu đồ"),
    "th_question": ("Question", "Câu hỏi"),
    "th_standard": ("Standard", "Chuẩn"),
    "th_source": ("Data source", "Nguồn dữ liệu"),
    "not_diagnosed": ("not diagnosed", "chưa chẩn đoán"),
    # program
    "p_family": ("- Family: {v}", "- Họ mô hình: {v}"),
    "p_outcome": ("- Outcome: {v}", "- Kết quả: {v}"),
    "p_exposure": ("- Exposure: {v}", "- Yếu tố nghiên cứu: {v}"),
    "p_reference": ("- Reference level: {v}", "- Mức tham chiếu: {v}"),
    "p_covariates": ("- Covariates: {v}", "- Biến điều chỉnh: {v}"),
    "p_filters": ("- Population filters: {v}", "- Bộ lọc quần thể: {v}"),
    "p_transforms": ("- Transforms: {v}", "- Phép biến đổi: {v}"),
    "p_missing_codes": (
        "- Values read as missing (the researcher's answer at the data step): {v}",
        "- Giá trị được coi là thiếu (câu trả lời của nhà nghiên cứu ở bước dữ liệu): {v}",
    ),
    "p_fallbacks": ("- Fallbacks: {v}", "- Phương án dự phòng: {v}"),
    "p_alpha": ("- Alpha: {v}", "- Alpha: {v}"),
    "p_sesoi": ("- SESOI: {v}", "- SESOI: {v}"),
    "p_rows": ("- Rows: {v}", "- Dòng: {v}"),
    "fallback_when": ("{use} when {when}", "{use} khi {when}"),
    "filter_levels": ("{variable} is one of {levels}", "{variable} là một trong {levels}"),
    "filter_range": ("{variable} from {low} to {high}", "{variable} từ {low} đến {high}"),
    "filter_min": ("{variable} at least {low}", "{variable} ít nhất {low}"),
    "filter_max": ("{variable} at most {high}", "{variable} nhiều nhất {high}"),
    "transform_of": ("{kind} of {variables}", "{kind} của {variables}"),
    "transform_formula": (
        "{into} = {first} {op} {second}{rule}",
        "{into} = {first} {op} {second}{rule}",
    ),
    "transform_ratio_rule": (
        " (undefined where {second} is 0: those rows are left out and counted)",
        " (không xác định khi {second} bằng 0: các dòng đó bị loại và được đếm)",
    ),
    "transform_levels": (" (levels {levels})", " (các mức {levels})"),
    "transform_into": (" into {into}", " thành {into}"),
    # contrast, dag, protocol, estimand
    "contrast_pair": ("{b} compared with {a}", "{b} so với {a}"),
    "contrast_unit": ("per unit of the exposure", "trên mỗi đơn vị của yếu tố"),
    "dag_none": (
        "No causal diagram: the claim is not causal.",
        "Không có sơ đồ nhân quả: nhận định không mang tính nhân quả.",
    ),
    "dag_measured": ("{name} (measured)", "{name} (đã đo)"),
    "dag_unmeasured": ("{name} (unmeasured)", "{name} (chưa đo)"),
    "dag_nodes": ("- Nodes: {v}", "- Nút: {v}"),
    "dag_edges": ("- Edges: {v}", "- Cạnh: {v}"),
    "dag_set": ("- Adjustment set: {v}", "- Bộ điều chỉnh: {v}"),
    "limitation": ("- Limitation: {text}", "- Giới hạn: {text}"),
    "protocol_none": ("No protocol fields.", "Không có trường quy trình."),
    "e_quote": (
        "- Your question, as you wrote it: {v}",
        "- Câu hỏi của bạn, đúng như bạn viết: {v}",
    ),
    "e_population": ("- Population: {v}", "- Quần thể: {v}"),
    "e_population_described": (
        "- Population as the hypothesis describes it: {v}",
        "- Quần thể theo lời giả thuyết: {v}",
    ),
    "e_exposure": (
        "- Exposure: {v}, contrast {contrast}",
        "- Yếu tố nghiên cứu: {v}, so sánh {contrast}",
    ),
    "e_outcome": ("- Outcome: {v}, transform {transform}", "- Kết quả: {v}, biến đổi {transform}"),
    "e_intercurrent": (
        "- Intercurrent events: {strategy}: {note}",
        "- Sự kiện xen giữa: {strategy}: {note}",
    ),
    "e_measure": ("- Effect measure: {v}", "- Thước đo tác động: {v}"),
    "transform_against": (" against {levels}", " so với {levels}"),
    "e_summary": ("- Summary measure: {v}", "- Thước đo tóm tắt: {v}"),
    "interpretation_none": ("No interpretation table.", "Không có bảng diễn giải."),
    "computed_after_lock": ("(computed after the lock)", "(được tính sau khi khóa)"),
    # the condition of a verdict
    "c_never": ("never", "không bao giờ"),
    "c_otherwise": ("none of the other conditions holds", "không điều kiện nào khác thỏa"),
    "c_no_estimate": (
        "no estimate from the program or its fallbacks",
        "không có ước lượng từ chương trình hay các phương án dự phòng",
    ),
    "c_p_below": ("p value below the adjusted alpha", "giá trị p dưới alpha đã hiệu chỉnh"),
    "c_p_not_below": (
        "p value not below the adjusted alpha",
        "giá trị p không dưới alpha đã hiệu chỉnh",
    ),
    "c_sign_predicted": ("sign as predicted", "dấu đúng như dự đoán"),
    "c_sign_opposite": ("sign opposite to the prediction", "dấu ngược với dự đoán"),
    "c_within": ("interval inside the SESOI margin", "khoảng nằm trong ngưỡng SESOI"),
    "c_not_within": ("interval not inside the SESOI margin", "khoảng không nằm trong ngưỡng SESOI"),
    "c_outside": (
        "interval entirely outside the SESOI margin",
        "khoảng nằm hoàn toàn ngoài ngưỡng SESOI",
    ),
    "c_ruled_out": (
        "predicted size of the SESOI margin ruled out (one-sided test, adjusted)",
        "loại được kích thước dự đoán bằng ngưỡng SESOI (kiểm định một phía, đã hiệu chỉnh)",
    ),
    "c_equivalence": (
        "equivalence shown inside the SESOI margin (two one-sided tests, adjusted)",
        "chứng minh được tương đương trong ngưỡng SESOI (hai kiểm định một phía, đã hiệu chỉnh)",
    ),
    "c_no_equivalence": (
        "equivalence not shown inside the SESOI margin",
        "không chứng minh được tương đương trong ngưỡng SESOI",
    ),
    "c_eq_within": (
        "equivalence interval inside the SESOI margin",
        "khoảng tương đương nằm trong ngưỡng SESOI",
    ),
    "c_eq_outside": (
        "equivalence interval entirely outside the SESOI margin",
        "khoảng tương đương nằm hoàn toàn ngoài ngưỡng SESOI",
    ),
    # decision rule
    "d_none": (
        "- No decision rule: no smallest effect that matters was set before the lock, so the "
        "result is shown as an estimate with its interval and cannot be read against a practical "
        "threshold.",
        "- Không có quy tắc quyết định: chưa đặt tác động nhỏ nhất đáng kể trước khi khóa, nên "
        "kết quả được nêu như một ước lượng kèm khoảng và không đọc được so với một ngưỡng thực "
        "tế.",
    ),
    "d_alpha": ("- Alpha: {v}", "- Alpha: {v}"),
    "d_no_sesoi": (
        "- SESOI: none. No smallest effect that matters was set before the lock, so the result "
        "is judged on its direction and cannot be read against a practical threshold.",
        "- SESOI: không có. Chưa đặt tác động nhỏ nhất đáng kể trước khi khóa, nên kết quả được "
        "xét theo chiều hướng và không đọc được so với một ngưỡng thực tế.",
    ),
    "d_direction": ("- Direction: {v}", "- Chiều: {v}"),
    "d_negative": ("negative (below 0)", "âm (dưới 0)"),
    "d_positive": ("positive (above 0)", "dương (trên 0)"),
    "d_metric": ("- Metric: {v}", "- Thước đo: {v}"),
    "d_sesoi": ("- SESOI: {v} ({source})", "- SESOI: {v} ({source})"),
    "d_unit": ("- SESOI unit: {v}", "- Đơn vị SESOI: {v}"),
    "d_mde": (
        "- Smallest effect the design detects with power {power}: {mde}, in the same unit as the "
        "SESOI",
        "- Tác động nhỏ nhất thiết kế phát hiện được với lực kiểm định {power}: {mde}, cùng đơn "
        "vị với SESOI",
    ),
    "d_mde_smaller": (
        "; the SESOI is smaller than it, so the design is not sure to find an effect as small as "
        "the SESOI.",
        "; SESOI nhỏ hơn mức đó, nên thiết kế không chắc tìm được tác động nhỏ như SESOI.",
    ),
    "d_source_kind": ("- SESOI source kind: {v}", "- Loại nguồn của SESOI: {v}"),
    "d_card": (" (card {v})", " (thẻ {v})"),
    "d_unconfirmed_convention": (
        "- Limitation: nobody confirmed the SESOI {v}; it is a generic small effect, not a value "
        "a researcher chose.",
        "- Giới hạn: chưa ai xác nhận SESOI {v}; đó là một tác động nhỏ chung, không phải giá "
        "trị do nhà nghiên cứu chọn.",
    ),
    "d_unconfirmed_agent": (
        "- Limitation: the agent proposed the SESOI {v}, with its reason, before any confirmation "
        "number; the researcher has not confirmed it. The result is read at the sizes the plan "
        "lists with their power.",
        "- Giới hạn: tác tử đề xuất SESOI {v}, kèm lý do, trước mọi số xác nhận; nhà nghiên cứu "
        "chưa xác nhận. Kết quả được đọc ở các mức kế hoạch liệt kê, kèm power của từng mức.",
    ),
    "d_unconfirmed_scale": (
        "- Limitation: nobody confirmed the SESOI {v}; its source, the scale of the outcome, was "
        "not checked against a reply of the researcher.",
        "- Giới hạn: chưa ai xác nhận SESOI {v}; nguồn của nó, thang của kết quả, chưa được đối "
        "chiếu với câu trả lời của nhà nghiên cứu.",
    ),
    "d_revised": ("- SESOI changed from {a} to {b}", "- SESOI đổi từ {a} sang {b}"),
    "d_revised_seen": (
        " after a design diagnosis showed power {power}",
        " sau khi chẩn đoán thiết kế cho lực kiểm định {power}",
    ),
    "d_revised_blind": (" before any design diagnosis", " trước mọi chẩn đoán thiết kế"),
    # workbench
    "w_computed_once": (
        "- Second path: none for this family. Its result is computed once, so no claim on it can "
        "be assessed as supported.",
        "- Đường thứ hai: không có cho họ này. Kết quả chỉ tính một lần, nên không nhận định "
        "nào dựa trên nó được đánh giá là được ủng hộ.",
    ),
    "w_covered": (
        "- Second path: an independent recomputation covers this family.",
        "- Đường thứ hai: một phép tính lại độc lập bao phủ họ này.",
    ),
    "w_first": (
        "- First answer (exploration rows only, not a test): {metric} {estimate}, interval {low} "
        "to {high}, {used} rows used of {rows}. It is exploration: the confirmation rows were not "
        "read.",
        "- Câu trả lời đầu tiên (chỉ các dòng khám phá, không phải phép kiểm): {metric} "
        "{estimate}, khoảng {low} đến {high}, dùng {used} trên {rows} dòng. Đây là khám phá: các "
        "dòng xác nhận chưa được đọc.",
    ),
    "w_first_none": (
        "- First answer: none ({reason}).",
        "- Câu trả lời đầu tiên: không có ({reason}).",
    ),
    "w_only": ("adjusting only for {columns}", "chỉ điều chỉnh theo {columns}"),
    "w_unadjusted": ("with no adjustment", "không điều chỉnh"),
    "w_tried": (
        "- Tried beside the plan (exploration rows only, not a test): the same design {what} "
        "gives {estimate}, interval {low} to {high}.",
        "- Thử cạnh kế hoạch (chỉ các dòng khám phá, không phải phép kiểm): cùng thiết kế {what} "
        "cho {estimate}, khoảng {low} đến {high}.",
    ),
    # robustness and the rest
    "r_none": ("No robustness checks.", "Không có kiểm tra độ vững."),
    "r_no_forks": ("No forks.", "Không có nhánh."),
    "r_control": ("- Negative control: {v}. {reason}", "- Đối chứng âm: {v}. {reason}"),
    "r_no_control": ("- Negative control: none. {reason}", "- Đối chứng âm: không có. {reason}"),
    "r_no_control_bare": ("- Negative control: none.", "- Đối chứng âm: không có."),
    "r_sensitivity": ("- Sensitivity analysis: {v}", "- Phân tích độ nhạy: {v}"),
    "r_missing": (
        "- Missing data: {strategy}. {note} Anomalies: {anomalies}",
        "- Dữ liệu thiếu: {strategy}. {note} Bất thường: {anomalies}",
    ),
    "r_missing_bare": (
        "- Missing data: complete cases; no anomaly is planned for.",
        "- Dữ liệu thiếu: dùng các dòng đầy đủ; không có bất thường nào cần xử lý.",
    ),
    "r_missing_sensitivity": (
        "- Missing-data sensitivity analysis: the main analysis uses the complete cases; when the "
        "share of incomplete rows passes the limit of the execution stage's missing-data "
        "setting, a sensitivity analysis on the missingness mechanism runs as well.",
        "- Phân tích độ nhạy với dữ liệu thiếu: phân tích chính dùng các dòng đủ dữ liệu; khi tỉ "
        "lệ dòng không đủ vượt giới hạn trong thiết lập dữ liệu thiếu của bước thực thi, một "
        "phân tích độ nhạy về cơ chế thiếu cũng được chạy.",
    ),
    "decided_line": (
        "- {hid}: {decision} Why: {reason} {reopen}",
        "- {hid}: {decision} Vì sao: {reason} {reopen}",
    ),
    "label_scope": (
        "The label speaks of power only: the twin it was measured on holds no confounding and no "
        "relation of the outcome to any variable, so it says nothing about whether the claim is "
        "true.",
        "Nhãn chỉ nói về lực kiểm định: bản sao dùng để đo không chứa nhiễu và không có quan hệ "
        "nào của kết quả với biến nào, nên nó không nói gì về việc nhận định có đúng không.",
    ),
    # diagnosis
    "g_twin": (
        "- Twin: built from releases {releases}, {n} rows, seed {seed}",
        "- Bản sao: dựng từ các bản phát hành {releases}, {n} dòng, hạt giống {seed}",
    ),
    "g_golden_sha": ("- Golden output sha256: {v}", "- sha256 của đầu ra chuẩn: {v}"),
    "g_light": (
        "- Light diagnosis: the twin and the golden output only. Power, false positives, coverage "
        "and bias were not measured before the lock.",
        "- Chẩn đoán nhẹ: chỉ bản sao và đầu ra chuẩn. Lực kiểm định, dương tính giả, độ phủ và "
        "độ lệch chưa được đo trước khi khóa.",
    ),
    "g_fidelity": (
        "- Fidelity: largest marginal total variation {tv}, largest correlation difference "
        "{corr}, largest relative gap of a spread {sd}",
        "- Độ khớp: biến thiên tổng biên lớn nhất {tv}, chênh lệch tương quan lớn nhất {corr}, "
        "độ lệch tương đối lớn nhất của độ trải {sd}",
    ),
    "g_planted": (
        "- Planted effect recovery: planted {theta} (strength {gamma}), mean estimate {mean}, "
        "bias {bias} (Monte Carlo error {mcse}), coverage {coverage}, {reps} repetitions",
        "- Khôi phục tác động đã gài: gài {theta} (độ mạnh {gamma}), ước lượng trung bình "
        "{mean}, độ lệch {bias} (sai số Monte Carlo {mcse}), độ phủ {coverage}, {reps} lần lặp",
    ),
    "g_power": (
        "- Power at the SESOI {sesoi}: {value} (Monte Carlo error {mcse}, {reps} repetitions, "
        "{n} rows)",
        "- Lực kiểm định tại SESOI {sesoi}: {value} (sai số Monte Carlo {mcse}, {reps} lần lặp, "
        "{n} dòng)",
    ),
    "g_closed": (
        "- Closed-form cross-check: {calculator} gives power {power}",
        "- Đối chiếu công thức đóng: {calculator} cho lực kiểm định {power}",
    ),
    "g_sensitivity": (
        "- Sensitivity of the power to the SESOI ({calculator}, outcome spread {sd}): {points}",
        "- Độ nhạy của lực kiểm định theo SESOI ({calculator}, độ trải của kết quả {sd}): {points}",
    ),
    "g_point": (
        "{sesoi} ({std} standard deviations) gives power {power}",
        "{sesoi} ({std} độ lệch chuẩn) cho lực kiểm định {power}",
    ),
    "g_golden_hash": ("- Golden output hash: {v}", "- Mã băm của đầu ra chuẩn: {v}"),
    "g_split": (
        "- Split: {kind}, {n} confirmation rows, agrees with the twin: {agrees}. {reason}",
        "- Cách chia: {kind}, {n} dòng xác nhận, khớp với bản sao: {agrees}. {reason}",
    ),
    "g_capped": (
        "- The diagnosis stopped at its time cap: the repetitions and simulated tables above are "
        "fewer than the stage asks for, so the power and the false-positive rate carry a larger "
        "Monte Carlo error than planned.",
        "- Chẩn đoán dừng ở giới hạn thời gian: số lần lặp và bảng mô phỏng ở trên ít hơn bước "
        "này yêu cầu, nên lực kiểm định và tỉ lệ dương tính giả có sai số Monte Carlo lớn hơn "
        "dự kiến.",
    ),
    "fp_old": (
        "False-positive rate: {rate} over {n} permutations",
        "Tỉ lệ dương tính giả: {rate} trên {n} hoán vị",
    ),
    "fp_sesoi": (
        "False-positive rate: {rate} (Monte Carlo error {error}), the share of {n} simulated "
        "tables with the effect at the SESOI whose interval lies inside the SESOI band",
        "Tỉ lệ dương tính giả: {rate} (sai số Monte Carlo {error}), phần trong {n} bảng mô phỏng "
        "có tác động bằng SESOI mà khoảng của nó nằm trong dải SESOI",
    ),
    "fp_null": (
        "False-positive rate: {rate} (Monte Carlo error {error}), the share of {n} simulated "
        "tables with no effect (fresh twins whose outcome is independent of every other column) "
        "on which the test is significant at the level",
        "Tỉ lệ dương tính giả: {rate} (sai số Monte Carlo {error}), phần trong {n} bảng mô phỏng "
        "không có tác động (bản sao mới có kết quả độc lập với mọi cột khác) mà phép kiểm có ý "
        "nghĩa ở mức đã đặt",
    ),
    # external, figures, family, prior, aside, reasoned
    "x_none": ("No external validation source.", "Không có nguồn kiểm chứng ngoài."),
    "x_line": (
        "- {hid}: source {source}, columns {mapping}, applied {when}",
        "- {hid}: nguồn {source}, cột {mapping}, áp dụng {when}",
    ),
    "x_unadjusted": (
        ", without the covariates {v} (no counterpart)",
        ", không có các biến điều chỉnh {v} (không có cột tương ứng)",
    ),
    "f_none": ("No figure slots.", "Không có vị trí hình."),
    "fam_none": ("No family structure.", "Không có cấu trúc họ giả thuyết."),
    "fam_alpha": ("- Alpha: {v}", "- Alpha: {v}"),
    "fam_secondary_alpha": (
        "- Alpha of the power diagnosis of every hypothesis: {v}",
        "- Alpha của chẩn đoán lực kiểm định mọi giả thuyết: {v}",
    ),
    "fam_primary": ("- Primary hypothesis: {v}", "- Giả thuyết chính: {v}"),
    "fam_order": ("- Order: {v}", "- Thứ tự: {v}"),
    "fam_gate": ("- Gatekeeping: {v}", "- Cổng chặn: {v}"),
    "fam_correction": ("- Correction across the family: {v}", "- Hiệu chỉnh trên cả họ: {v}"),
    "fam_rule": ("- Rule: {v}", "- Quy tắc: {v}"),
    "prior_recorded": (
        "The researcher states what they have already seen of this data: {text}",
        "Nhà nghiên cứu nêu điều họ đã thấy của dữ liệu này: {text}",
    ),
    "prior_none_seen": (
        "The researcher states that they have seen none of the data values.",
        "Nhà nghiên cứu nêu rằng họ chưa thấy giá trị dữ liệu nào.",
    ),
    "prior_not_recorded": (
        "Prior knowledge of the researcher is not recorded: the plan has no statement of what "
        "they have already seen of this data ({why}).",
        "Chưa ghi nhận điều nhà nghiên cứu đã biết trước: kế hoạch không có lời nào về điều họ "
        "đã thấy của dữ liệu này ({why}).",
    ),
    "prior_no_reply": ("no reply exists", "chưa có câu trả lời"),
    "aside_ok": (
        "its test on the stand-in data did not pass",
        "phép kiểm của nó trên dữ liệu thay thế không đạt",
    ),
    "aside_unfinished": (
        "its test on the stand-in data did not finish",
        "phép kiểm của nó trên dữ liệu thay thế không chạy xong",
    ),
    "aside_other": (
        "its program does not compute on the stand-in data ({failure})",
        "chương trình của nó không tính được trên dữ liệu thay thế ({failure})",
    ),
    "aside_line": (
        "- Limitation: {id} is set aside; {how}. {reason}",
        "- Giới hạn: {id} bị gác lại; {how}. {reason}",
    ),
    "aside_primary": (
        " It was the primary; the new primary is {new}.",
        " Nó từng là giả thuyết chính; giả thuyết chính mới là {new}.",
    ),
    "pins_none": ("- none", "- không có"),
    "reasoned": (
        "- Decision on the {kind}: {shown}. Decided by {by} ({status}). Reason: {reason}",
        "- Quyết định về {kind}: {shown}. Do {by} quyết định ({status}). Lý do: {reason}",
    ),
    "reasoned_bare": (
        "- Decision on the {kind}: {shown}. Decided by {by} ({status}); no reason recorded.",
        "- Quyết định về {kind}: {shown}. Do {by} quyết định ({status}); không ghi lý do.",
    ),
    # hypothesis block
    "hy_claim": ("- Claim type: {v}", "- Loại nhận định: {v}"),
    "hy_role": ("- Role: {v}", "- Vai trò: {v}"),
    "hy_label": ("- Label: {label}. {reason} {scope}", "- Nhãn: {label}. {reason} {scope}"),
    "hy_label_limit": ("- Label limit: {v}.", "- Giới hạn của nhãn: {v}."),
    "hy_tail": (
        "- Tail choice: {name} stays on its raw scale: {reason}.",
        "- Lựa chọn đuôi: {name} giữ nguyên thang gốc: {reason}.",
    ),
    "hy_waived": (
        "- Limitation: the researcher asked to leave {name} out of the adjustment ({reason}), so "
        "the estimate is not adjusted for it.",
        "- Giới hạn: nhà nghiên cứu yêu cầu bỏ {name} khỏi phần điều chỉnh ({reason}), nên ước "
        "lượng không được điều chỉnh theo nó.",
    ),
    "hy_added": (
        "- Limitation: the researcher asked to add {name} to the adjustment ({reason}); code did "
        "not choose it, so the estimate is adjusted for it at their request.",
        "- Giới hạn: nhà nghiên cứu yêu cầu thêm {name} vào phần điều chỉnh ({reason}); code "
        "không chọn nó, nên ước lượng được điều chỉnh theo nó theo yêu cầu của họ.",
    ),
    "hy_covariates": ("- Covariates: {v}", "- Biến điều chỉnh: {v}"),
    "hy_unit": (
        "- Limitation: {column} looks recorded in another unit where {by} is {levels}; {how}",
        "- Giới hạn: {column} có vẻ được ghi theo đơn vị khác ở nơi {by} là {levels}; {how}",
    ),
    "hy_unit_excludes": ("the population excludes those rows.", "quần thể loại các dòng đó."),
    "hy_unit_keeps": (
        "the researcher asked to keep those rows ({reason}), so the estimate mixes two units.",
        "nhà nghiên cứu yêu cầu giữ các dòng đó ({reason}), nên ước lượng trộn hai đơn vị.",
    ),
    "hy_unit_nothing": ("nothing in the program handles it.", "chương trình không xử lý điều này."),
    "hy_break": (
        "- Limitation: {column} changes sharply where {by} reaches {cut}, which looks like a unit "
        "change; {how}",
        "- Giới hạn: {column} đổi đột ngột khi {by} đạt {cut}, giống một thay đổi đơn vị; {how}",
    ),
    "hy_break_handled": ("the population filters on {by}.", "quần thể được lọc theo {by}."),
    "hy_break_kept": (
        "the program keeps it, so values on the two sides may be in different units.",
        "chương trình giữ nguyên, nên giá trị hai phía có thể ở các đơn vị khác nhau.",
    ),
    "hy_outcome_req": (
        "- Limitation: the snapshot requires for the outcome {column}: {what}. A filter on an "
        "outcome selects rows by the outcome, so the plan applies no filter for it.",
        "- Giới hạn: ảnh chụp dữ liệu đòi hỏi với kết quả {column}: {what}. Bộ lọc theo kết quả "
        "chọn dòng theo chính kết quả, nên kế hoạch không áp bộ lọc cho nó.",
    ),
    "hy_outcome_req_compared": (
        "- Limitation: the snapshot requires for the outcome {column}: {what}. The plan sets no "
        "filter on the outcome: it reads the event against the labels the hypothesis compares, "
        "and the rows of any other label are left out of that comparison (below).",
        "- Giới hạn: ảnh chụp dữ liệu đòi hỏi với kết quả {column}: {what}. Kế hoạch không lọc "
        "theo kết quả: nó so nhãn sự kiện với các nhãn giả thuyết so sánh, và dòng của nhãn khác "
        "nằm ngoài phép so sánh đó (bên dưới).",
    ),
    "hy_floor": (
        "- Limitation: a share of {share} of the values of the outcome {column} sit at the {end} "
        "of its scale, so a change past that end cannot show and the effect may be understated.",
        "- Giới hạn: tỉ lệ {share} giá trị của kết quả {column} nằm ở {end} của thang, nên thay "
        "đổi vượt quá đầu đó không hiện ra và tác động có thể bị đánh giá thấp.",
    ),
    "hy_outcome_issue": (
        "- Limitation: the dataset stage found in the outcome {column}: {text}",
        "- Giới hạn: bước dữ liệu thấy trong kết quả {column}: {text}",
    ),
    "hy_sensitivity": (
        "- Sensitivity check ({kind}) on {column}: {reason}. Execution runs the analysis both "
        "ways and reports both.",
        "- Kiểm tra độ nhạy ({kind}) trên {column}: {reason}. Bước thực thi chạy phân tích theo "
        "cả hai cách và báo cả hai.",
    ),
    "hy_speaks_for": ("- Speaks for: {v}", "- Nói thay cho: {v}"),
    "hy_pop_unconfirmed": (
        "- Limitation: the question map sets the population ({requirement}) through {column}, but "
        "the researcher has not approved it, so no filter applies it.",
        "- Giới hạn: bản đồ câu hỏi đặt quần thể ({requirement}) qua {column}, nhưng nhà nghiên "
        "cứu chưa duyệt, nên không bộ lọc nào áp nó.",
    ),
    "hy_pop_not_filtered": (
        "- Limitation: the question map sets the population ({requirement}) through {column}, "
        "and no level of it was chosen, so the result speaks for every row of the table.",
        "- Giới hạn: bản đồ câu hỏi đặt quần thể ({requirement}) qua {column}, và chưa chọn mức "
        "nào của nó, nên kết quả nói cho mọi dòng của bảng.",
    ),
    "hy_pop_no_levels": (
        "- Limitation: the question map sets the population ({requirement}) through {column}, a "
        "column with no levels, so no filter applies it.",
        "- Giới hạn: bản đồ câu hỏi đặt quần thể ({requirement}) qua {column}, một cột không có "
        "mức, nên không bộ lọc nào áp nó.",
    ),
}


def t(key: str, **fields: object) -> str:
    """The text of ``key`` in the bound language with its ``fields``."""
    english, vietnamese = TEMPLATES[key]
    return (vietnamese if _LANGUAGE.get() == "vi" else english).format(**fields)


#: The ids the plan's records hold, in the words a researcher reads: id -> (English, Vietnamese).
#: An id with no entry reads with its underscores as spaces.
PLAIN: dict[str, tuple[str, str]] = {
    # decisions and who made them
    "adjustment_set": ("adjustment set", "tập biến điều chỉnh"),
    "family": ("analysis method", "phương pháp phân tích"),
    "exposure_form": ("form of the exposure", "dạng của yếu tố nghiên cứu"),
    "researcher": ("the researcher", "nhà nghiên cứu"),
    "agent": ("the agent", "agent"),
    "code": ("code", "code"),
    "confirmed": ("confirmed", "đã xác nhận"),
    "proposed": ("proposed, not confirmed", "đề xuất, chưa xác nhận"),
    # what a hypothesis is
    "association": ("association", "liên hệ"),
    "causal": ("causal", "nhân quả"),
    "descriptive": ("descriptive", "mô tả"),
    "primary": ("primary", "chính"),
    "secondary": ("secondary", "phụ"),
    "confirmatory": ("confirmatory", "khẳng định"),
    "exploratory": ("exploratory", "thăm dò"),
    # methods and measures
    "log_odds_ratio": ("log odds ratio", "log tỉ số chênh"),
    "linear_regression": ("linear regression", "hồi quy tuyến tính"),
    "logistic_regression": ("logistic regression", "hồi quy logistic"),
    "multinomial_regression": ("multinomial regression", "hồi quy đa thức"),
    "ordinal_regression": ("ordinal regression", "hồi quy thứ bậc"),
    "not_converged": ("the model does not converge", "mô hình không hội tụ"),
    "separation": ("a level separates the outcome", "một mức tách hẳn kết quả"),
    "expected_cell_below_5": ("an expected cell count is below 5", "một ô kỳ vọng dưới 5"),
    "no_event_recorded": ("none recorded", "không ghi nhận"),
    "holm": ("Holm", "Holm"),
    # rows and split
    "three_way": (
        "three parts (exploration, confirmation, reserve)",
        "ba phần (khám phá, xác nhận, dự phòng)",
    ),
    "two_way": ("two parts (exploration, confirmation)", "hai phần (khám phá, xác nhận)"),
    "confirmation": ("the confirmation rows", "các dòng xác nhận"),
    "exploration": ("the exploration rows", "các dòng khám phá"),
    "all": ("every row", "mọi dòng"),
    # verdicts and what follows them
    "supported": ("supported", "được ủng hộ"),
    "trivial": ("too small to matter", "quá nhỏ để có ý nghĩa"),
    "contradicted": ("contradicted", "bị phản bác"),
    "equivalent": ("equivalent to no effect", "tương đương không có tác động"),
    "size_ruled_out": ("predicted size ruled out", "cỡ dự đoán bị loại trừ"),
    "inconclusive": ("inconclusive", "chưa kết luận được"),
    "not_computed": ("not computed", "không tính được"),
    "write_paper": ("report it in the paper", "đưa vào bài viết"),
    "collect_more_data": ("collect more data", "thu thêm dữ liệu"),
    "revise_plan": ("revise the plan", "sửa kế hoạch"),
    # robustness
    "robustness_check": ("robustness check", "kiểm tra độ vững"),
    "reported_only": ("reported only, never the verdict", "chỉ báo cáo, không quyết định kết luận"),
    "trim_exposure": ("extreme exposure values trimmed", "cắt giá trị phơi nhiễm cực trị"),
    "no_adjustment": ("no adjustment", "không điều chỉnh"),
    "wide_adjustment": ("every column that may adjust", "mọi cột có thể điều chỉnh"),
}


def plain(value: object) -> str:
    """An id of the plan's records in the words a researcher reads, in the run's language."""
    text = str(value)
    if text in PLAIN:
        english, vietnamese = PLAIN[text]
        return vietnamese if _LANGUAGE.get() == "vi" else english
    return text.replace("_", " ")

"""The fixed sentences Execution stores in its report objects, each with its Vietnamese form.

Code writes the sentence at the source: ``say(key, language, **slots)`` is the English text for
``en`` and the Vietnamese form for ``vi``, with the same slots filled. A slot holds a name, a level,
an id, a number or a text another part of the code gave; those stay as written."""

from __future__ import annotations

#: key -> (English, Vietnamese); ``{name}`` marks a slot, the same names in both forms.
TEMPLATES: dict[str, tuple[str, str]] = {
    # the specification
    "level_unit_higher": ("{name}, one unit higher", "{name}, cao hơn một đơn vị"),
    "level_reference_value": ("{name}, at the reference value", "{name}, ở giá trị tham chiếu"),
    "row_in_levels": ("{variable} is one of {levels}", "{variable} là một trong {levels}"),
    "population_rows_where": ("rows where {parts}", "các dòng mà {parts}"),
    "population_all_rows": ("all rows", "mọi dòng"),
    "left_out_complete_case": (
        "a row missing a value that the analysis reads is left out (complete case)",
        "một dòng thiếu giá trị mà phân tích đọc thì bị loại (chỉ giữ dòng đầy đủ)",
    ),
    "left_out_handled": (
        "missing values are handled by {mode}",
        "giá trị thiếu được xử lý bằng {mode}",
    ),
    "exclusion_line": ("{hid}: {population}; {left_out}.", "{hid}: {population}; {left_out}."),
    "margin_who_researcher": ("the researcher", "nhà nghiên cứu"),
    "margin_who_other": ("the {by}", "{by}"),
    "margin_source": (
        " The margin {value} was set by {who} ({status}){reason}.",
        " Ngưỡng {value} do {who} đặt ({status}){reason}.",
    ),
    "direction_below": ("below zero", "dưới không"),
    "direction_above": ("above zero", "trên không"),
    "decision_no_direction": (
        "{hid} ({label}): no direction was predicted, so the interval is described and no "
        "verdict of support is given; alpha {alpha}.",
        "{hid} ({label}): không dự đoán chiều của hiệu ứng, nên khoảng được mô tả và không đưa "
        "ra phán quyết ủng hộ; alpha {alpha}.",
    ),
    "decision_margin": (
        " and the estimate lies at least {sesoi} beyond zero",
        " và ước lượng nằm xa không ít nhất {sesoi}",
    ),
    "decision_words": (
        "{hid} ({label}): the effect is predicted {direction}; alpha {alpha}. It is supported "
        "when the {level} confidence interval lies wholly {direction}{margin}; it is "
        "contradicted when the interval lies wholly on the other side of zero; otherwise it is "
        "not shown.",
        "{hid} ({label}): hiệu ứng được dự đoán {direction}; alpha {alpha}. Giả thuyết được ủng "
        "hộ khi khoảng tin cậy {level} nằm hoàn toàn {direction}{margin}; bị bác bỏ khi khoảng "
        "nằm hoàn toàn ở phía bên kia của không; nếu không thì không được chứng minh.",
    ),
    "prior_not_recorded": (
        "no statement of what the researcher had already seen of the data was recorded",
        "không ghi nhận lời nào về những gì nhà nghiên cứu đã thấy của dữ liệu",
    ),
    "prior_recorded": (
        "the researcher recorded what they had already seen of the data",
        "nhà nghiên cứu đã ghi lại những gì họ đã thấy của dữ liệu",
    ),
    "prior_none_seen": (
        "the researcher stated that they had seen none of the data values",
        "nhà nghiên cứu nói rằng họ chưa thấy giá trị dữ liệu nào",
    ),
    "prior_line": ("{hid}: {said}.", "{hid}: {said}."),
    "measure_composed": (
        "{family} estimate of {outcome} on {exposure}",
        "ước lượng {family} của {outcome} theo {exposure}",
    ),
    "learned_zscore": (
        "mean and standard deviation",
        "trung bình và độ lệch chuẩn",
    ),
    "learned_reverse": (
        "observed minimum and maximum",
        "giá trị nhỏ nhất và lớn nhất quan sát được",
    ),
    "preprocessing_step": (
        "{hid}: {kind} of {column} ({learned})",
        "{hid}: {kind} của {column} ({learned})",
    ),
    "preprocessing_fitted_on": (
        "the rows of the estimate itself (an inferential estimate; there is no held-out set)",
        "chính các dòng của ước lượng (một ước lượng suy luận; không có tập để riêng)",
    ),
    "known_range": ("{first} to {last}", "{first} đến {last}"),
    "group_exposure": ("Exposure", "Phơi nhiễm"),
    "group_adjusters": ("Adjusters", "Biến hiệu chỉnh"),
    "group_name": ("{name}: {names}", "{name}: {names}"),
    "outcome_unit": ("; unit: {unit}", "; đơn vị: {unit}"),
    "outcome_made": (" (made as {made})", " (tạo ra như {made})"),
    "outcome_made_one": ("{into} = {kind} of {variables}", "{into} = {kind} của {variables}"),
    "end_zero": ("0", "0"),
    "end_floor": ("lowest observed value", "giá trị thấp nhất quan sát được"),
    "end_ceiling": ("highest observed value", "giá trị cao nhất quan sát được"),
    "end_scored": ("scored {kind}", "đạt điểm {kind}"),
    "end_documented": (
        "at the scale's {end}, {value:g}",
        "ở {end} của thang đo, {value:g}",
    ),
    "end_observed": ("at the {kind}", "ở {kind}"),
    "scale_floor": ("floor", "mức sàn"),
    "scale_ceiling": ("ceiling", "mức trần"),
    "end_said": (
        "{at} of {rows} ({shown}) of {column} {where}",
        "{at} trên {rows} ({shown}) của {column} {where}",
    ),
    "end_share_of_rows": (
        "Share of rows where {column} is {kind} (all table rows)",
        "Tỷ lệ dòng mà {column} là {kind} (mọi dòng của bảng)",
    ),
    "interval_name": ("{level} confidence interval", "khoảng tin cậy {level}"),
    "warn_no_direction": (
        "{hid} predicts no direction ({direction}), so its metric is shown as higher",
        "{hid} không dự đoán chiều ({direction}), nên thước đo của nó được hiển thị theo chiều "
        "cao hơn",
    ),
    "direction_none": ("none", "không có"),
    "metric_name": ("{metric} of {outcome}", "{metric} của {outcome}"),
    "metric_aggregation": (
        "one {family} estimate on the confirmation rows",
        "một ước lượng {family} trên các dòng xác nhận",
    ),
    "rows_analysed": ("the rows analysed", "các dòng được phân tích"),
    "hypothesis_listed_secondary": (
        "the plan's primary hypothesis, listed secondary because it is labelled exploratory",
        "giả thuyết chính của kế hoạch, được xếp là phụ vì nó được gắn nhãn khám phá",
    ),
    "set_aside_statement": (
        "{id} was set aside before the lock; the plan keeps no statement of it",
        "{id} đã bị gác lại trước khi khóa; kế hoạch không giữ phát biểu nào về nó",
    ),
    "set_aside_reason": ("set aside before the lock", "gác lại trước khi khóa"),
    "analysis_comparison": ("{target} versus {reference}", "{target} so với {reference}"),
    "analysis_method": (
        "{family}, adjusted for {covariates}",
        "{family}, hiệu chỉnh theo {covariates}",
    ),
    "nothing": ("nothing", "không có gì"),
    "multiplicity": (
        "{correction} across {count} hypotheses",
        "{correction} trên {count} giả thuyết",
    ),
    "failure_policy": (
        "A failed program is reported with its reason, never dropped.",
        "Một chương trình thất bại được báo cáo cùng lý do, không bao giờ bị bỏ đi.",
    ),
    "rule_secondary_adjusted": (
        "The secondary hypotheses are adjusted by {correction} across {count} hypotheses.",
        "Các giả thuyết phụ được hiệu chỉnh bằng {correction} trên {count} giả thuyết.",
    ),
    "rule_verdict_by_code": (
        "The verdict of each hypothesis is decided by code from the interpretation table that "
        "the plan locked before the results were opened.",
        "Phán quyết của mỗi giả thuyết do mã quyết định từ bảng diễn giải mà kế hoạch đã khóa "
        "trước khi kết quả được mở.",
    ),
    # the observations of the package
    "interval_not_on_estimate": (
        "the interval is not on the estimate",
        "khoảng không chứa ước lượng",
    ),
    "se_not_recorded": ("standard errors not recorded", "chưa ghi sai số chuẩn"),
    "run_no_reason": ("the run record gives no reason", "bản ghi chạy không nêu lý do"),
    "flow_rows_after": ("Rows after: {step}", "Số dòng sau: {step}"),
    "table_one_rows": ("Table 1, rows: {where}", "Bảng 1, số dòng: {where}"),
    "table_one_stat": ("Table 1, {name} {what}: {where}", "Bảng 1, {name} {what}: {where}"),
    "stat_mean": ("mean", "trung bình"),
    "stat_sd": ("sd", "độ lệch chuẩn"),
    "stat_share_of": ("share of {level}", "tỷ lệ {level}"),
    # checks
    "check_value": ("value {value}", "giá trị {value}"),
    "check_hc3": (
        ". Heteroscedasticity check, p {value}: HC3 standard errors were used, so the interval "
        "does not assume equal variance",
        ". Kiểm tra phương sai không đồng nhất, p {value}: đã dùng sai số chuẩn HC3, nên khoảng "
        "không giả định phương sai bằng nhau",
    ),
    "check_negative_control": (
        "the negative control outcome is not associated with the exposure",
        "kết cục đối chứng âm không liên quan đến phơi nhiễm",
    ),
    "check_p": ("p {p}", "p {p}"),
    "check_freedman_lane": (
        "the model's p value and the Freedman-Lane permutation p value of the exposure lie on the "
        "same side of the level alpha",
        "giá trị p của mô hình và giá trị p hoán vị Freedman-Lane của phơi nhiễm nằm cùng một "
        "phía của mức alpha",
    ),
    "check_permutation_evidence": (
        "permutation p {permutation}, model p {model}",
        "p hoán vị {permutation}, p mô hình {model}",
    ),
    "check_nothing_to_compare": ("no estimate to compare with", "không có ước lượng để so sánh"),
    "permutation_metric_name": (
        "Freedman-Lane permutation p of the exposure of {hid}",
        "p hoán vị Freedman-Lane của phơi nhiễm của {hid}",
    ),
    "permutation_metric_definition": (
        "the p value of the exposure from permuting the residuals of the reduced model",
        "giá trị p của phơi nhiễm khi hoán vị phần dư của mô hình rút gọn",
    ),
    "permutation_metric_aggregation": (
        "one permutation p on the confirmation rows",
        "một p hoán vị trên các dòng xác nhận",
    ),
    "unit_probability": ("probability", "xác suất"),
    # verdict reasons
    "verdict_why_prefix": (" Why: {reason}.", " Vì sao: {reason}."),
    "verdict_planned_alone": (
        "{answer}{withheld} {next_step} The planned test alone reads: {why}",
        "{answer}{withheld} {next_step} Riêng phép kiểm định đã lên kế hoạch cho thấy: {why}",
    ),
    "verdict_contribution_missing": (
        "contribution of {hid}: {finding}",
        "đóng góp của {hid}: {finding}",
    ),
    "failure_no_estimate": ("no estimate to compare with", "không có ước lượng để so sánh"),
    "power_below_wanted": (
        "power {power} at the SESOI, below {wanted}",
        "độ mạnh {power} tại SESOI, thấp hơn {wanted}",
    ),
    # conventions, warnings, conditions
    "convention_estimate": (
        "An estimate is target minus reference, as the plan defines the exposure contrast.",
        "Ước lượng là mức đích trừ mức tham chiếu, theo cách kế hoạch định nghĩa đối sánh của "
        "phơi nhiễm.",
    ),
    "convention_interval": (
        "Intervals are {level} confidence intervals.",
        "Các khoảng là khoảng tin cậy {level}.",
    ),
    "warn_no_interval_figure": (
        "no interval figure for {id}: its interval was not computed",
        "không có hình khoảng cho {id}: khoảng của nó chưa được tính",
    ),
    "warn_mark_not_recorded": (
        "a text quotes a fact that is not recorded: {named}",
        "một văn bản trích một dữ kiện chưa được ghi nhận: {named}",
    ),
    "condition_blind_checks": (
        "{n} blind checks ran before the unseal and covered {covered}",
        "{n} kiểm tra mù đã chạy trước khi mở niêm phong và bao phủ {covered}",
    ),
    "condition_no_blind_checks": (
        "0 blind checks ran before unseal",
        "0 kiểm tra mù đã chạy trước khi mở niêm phong",
    ),
    "condition_population": ("{hid} population: {text}", "quần thể của {hid}: {text}"),
    "condition_outcome": ("{hid} outcome: {column}: {what}", "kết cục của {hid}: {column}: {what}"),
    "condition_exploratory": (
        "{hid} is exploratory: {reason}",
        "{hid} mang tính khám phá: {reason}",
    ),
    # added analyses
    "added_estimand_redesign": (
        "{exposure} on {outcome}, redesigned",
        "{exposure} lên {outcome}, thiết kế lại",
    ),
    "added_comparison_redesign": (
        "the main comparison with the covariates or population the redesign set",
        "phép so sánh chính với các biến đồng hành hoặc quần thể mà bản thiết kế lại đặt ra",
    ),
    "added_estimand_screen": (
        "association of {outcome} with {exposure}",
        "mối liên hệ của {outcome} với {exposure}",
    ),
    "added_comparison_one": (
        "{exposure} = {one} versus the other value",
        "{exposure} = {one} so với giá trị còn lại",
    ),
    "added_comparison_per_sd": (
        "{exposure}, per standard deviation",
        "{exposure}, theo mỗi độ lệch chuẩn",
    ),
    "added_estimand_interaction": (
        "interaction of {modifier} with {exposure} on {outcome}",
        "tương tác của {modifier} với {exposure} lên {outcome}",
    ),
    "added_comparison_level": (
        "{modifier} = {level} versus the other levels",
        "{modifier} = {level} so với các mức còn lại",
    ),
    "added_failure_policy": (
        "A candidate that fails its test is kept with its reason and never judged.",
        "Một ứng viên không qua phép kiểm định của nó được giữ lại cùng lý do và không bao giờ "
        "được phán quyết.",
    ),
    "added_reason": (
        "found after the unseal as a post hoc analysis; confirmation tier {tier}",
        "tìm thấy sau khi mở niêm phong như một phân tích hậu nghiệm; bậc xác nhận {tier}",
    ),
    # figures
    "figure_step": ("Step", "Bước"),
    "figure_rows": ("Rows", "Số dòng"),
    # gates
    "gate_QG01": ("Objective and metric", "Mục tiêu và thước đo"),
    "gate_QG02": ("Data and environment provenance", "Nguồn gốc dữ liệu và môi trường"),
    "gate_QG03": ("Experimental design", "Thiết kế thực nghiệm"),
    "gate_QG04": ("Leakage and independence", "Rò rỉ và tính độc lập"),
    "gate_QG05": ("Implementation validity", "Tính đúng đắn của triển khai"),
    "gate_QG06": ("Comparative fairness", "Tính công bằng khi so sánh"),
    "gate_QG07": ("Inference and robustness", "Suy luận và độ vững"),
    "gate_QG08": ("Provenance and reproducibility", "Nguồn gốc và khả năng tái lập"),
    "gate_QG09": ("Evidence completeness", "Tính đầy đủ của bằng chứng"),
    "gate_QG10": ("Package and handoff", "Gói kết quả và bàn giao"),
    "gate_second_not_equal": (
        "{hid}: second computation {status}{reason}",
        "{hid}: lần tính thứ hai {status}{reason}",
    ),
    "gate_1_pass": (
        "every planned hypothesis names its metric",
        "mọi giả thuyết đã lên kế hoạch đều nêu thước đo của nó",
    ),
    "gate_1_fail": ("a planned hypothesis names no metric", "có giả thuyết không nêu thước đo"),
    "gate_2_pass": (
        "the data digest, the environment and the provenance of the data are recorded",
        "mã băm của dữ liệu, môi trường và nguồn gốc của dữ liệu đã được ghi lại",
    ),
    "gate_2_missing": ("missing: {items}", "còn thiếu: {items}"),
    "gate_2_pending": ("not yet confirmed: {items}", "chưa được xác nhận: {items}"),
    "gate_2_fail": (
        "the data digest or the environment is not recorded",
        "mã băm của dữ liệu hoặc môi trường chưa được ghi lại",
    ),
    "gate_3_pass": (
        "the design stage diagnosed every planned hypothesis before the lock",
        "giai đoạn thiết kế đã chẩn đoán mọi giả thuyết đã lên kế hoạch trước khi khóa",
    ),
    "gate_3_fail": (
        "the design diagnosis lacks a planned hypothesis",
        "chẩn đoán thiết kế thiếu một giả thuyết đã lên kế hoạch",
    ),
    "gate_4_pass": (
        "no check of independence or negative control was violated",
        "không có kiểm tra tính độc lập hay đối chứng âm nào bị vi phạm",
    ),
    "gate_4_unchecked": (
        "the negative control {id} was attempted and did not compute ({evidence})",
        "đối chứng âm {id} đã được thử và không tính được ({evidence})",
    ),
    "gate_4_none": (
        "no negative control or check of independence was recorded",
        "không ghi nhận đối chứng âm hay kiểm tra tính độc lập nào",
    ),
    "gate_5_pass": (
        "{count} deviation(s) declared, none that leaves a result out",
        "đã khai báo {count} sai lệch, không sai lệch nào làm mất một kết quả",
    ),
    "gate_5_fail": ("a deviation left a result out", "một sai lệch đã làm mất một kết quả"),
    "gate_5_none": ("no deviation record was kept", "không giữ bản ghi sai lệch nào"),
    "gate_6": (
        "the study estimates associations in one table and compares no models",
        "nghiên cứu ước lượng các mối liên hệ trong một bảng và không so sánh mô hình nào",
    ),
    "gate_7_pass": (
        "a robustness fork was computed and no fork moved the answer",
        "một nhánh độ vững đã được tính và không nhánh nào làm đổi câu trả lời",
    ),
    "gate_7_none": ("no robustness fork gave an estimate", "không nhánh độ vững nào cho ước lượng"),
    "gate_8_pass": (
        "the rerun matched the posted result and the second independent computation agrees",
        "lần chạy lại khớp với kết quả đã đăng và phép tính độc lập thứ hai đồng ý",
    ),
    "gate_8_rerun_differs": (
        "a rerun differs from the posted result",
        "một lần chạy lại khác với kết quả đã đăng",
    ),
    "gate_9_pass": (
        "every planned hypothesis has a verdict",
        "mọi giả thuyết đã lên kế hoạch đều có phán quyết",
    ),
    "gate_9_fail": ("a planned hypothesis has no verdict", "có giả thuyết chưa có phán quyết"),
    "gate_10": ("the package is being checked", "gói kết quả đang được kiểm tra"),
    "gate_10_passed": ("every id of the package resolves", "mọi mã định danh của gói đều tra được"),
    "fork_crosses_zero": (
        "the fork {label} has an interval [{low}, {high}] that holds zero, which the main "
        "interval does not",
        "nhánh {label} có khoảng [{low}, {high}] chứa không, còn khoảng chính thì không",
    ),
    # what the package lacks
    "missing_input_known": (
        "when {names} became known",
        "thời điểm {names} được biết",
    ),
    "missing_input_group": ("input group {hid}-{suffix}", "nhóm đầu vào {hid}-{suffix}"),
    "missing_input_known_action": (
        "confirm the time order of the columns in the dataset stage",
        "xác nhận thứ tự thời gian của các cột ở giai đoạn dữ liệu",
    ),
    "missing_unit": (
        "unit of the outcome of {metric_id}",
        "đơn vị của kết cục của {metric_id}",
    ),
    "missing_metric": ("metric {metric_id}", "thước đo {metric_id}"),
    "missing_unit_action": (
        "add the unit to the data dictionary",
        "thêm đơn vị vào từ điển dữ liệu",
    ),
    "missing_title": ("title and question", "tiêu đề và câu hỏi"),
    "missing_title_action": ("send the research case", "gửi hồ sơ nghiên cứu"),
    "missing_prior_wording": (
        "English wording of what the researcher had seen before {hid}",
        "lời diễn đạt bằng tiếng Anh về những gì nhà nghiên cứu đã thấy trước {hid}",
    ),
    "missing_prior_action": (
        "record the researcher's reply in English",
        "ghi lại câu trả lời của nhà nghiên cứu bằng tiếng Anh",
    ),
    "missing_plan_as_written": ("the plan as written", "kế hoạch như đã viết"),
    "missing_plan_action": (
        "attach the plan as a document",
        "đính kèm kế hoạch dưới dạng tài liệu",
    ),
    "missing_outcome_meaning": ("meaning of {outcome}", "ý nghĩa của {outcome}"),
    "missing_outcome_meaning_action": (
        "add the meaning of the outcome's columns to the data dictionary",
        "thêm ý nghĩa của các cột của kết cục vào từ điển dữ liệu",
    ),
    "missing_contribution": (
        "contribution of {hid}: {finding}",
        "đóng góp của {hid}: {finding}",
    ),
    "missing_contribution_action": (
        "state the prior work of the claim and the margin source in the plan",
        "nêu công trình trước đó của phát biểu và nguồn của ngưỡng trong kế hoạch",
    ),
    "missing_added": (
        "added analyses (candidates found after the unseal)",
        "các phân tích bổ sung (ứng viên tìm thấy sau khi mở niêm phong)",
    ),
    "missing_added_action": (
        "stamp each candidate with the time it was added",
        "đóng dấu thời điểm thêm cho từng ứng viên",
    ),
    "missing_candidate": (
        "analysis of the candidate {claim}",
        "phân tích của ứng viên {claim}",
    ),
    "missing_candidate_action": (
        "name the hypothesis of the candidate",
        "nêu giả thuyết của ứng viên",
    ),
    "missing_digest": ("digest of source {id}", "mã băm của nguồn {id}"),
    "missing_digest_action": ("hash the file of the source", "băm tệp của nguồn"),
    "missing_confirm_field": (
        "confirmation of the {label} of source {id}",
        "xác nhận {label} của nguồn {id}",
    ),
    "missing_confirm_field_action": (
        "the researcher confirms the proposed {label} of the source",
        "nhà nghiên cứu xác nhận {label} được đề xuất của nguồn",
    ),
    "missing_field": ("{label} of source {id}", "{label} của nguồn {id}"),
    "missing_field_action": ("record the {label} of the source", "ghi lại {label} của nguồn"),
    "missing_stated": (
        "the researcher states the {label} of the unpublished data",
        "nhà nghiên cứu nêu {label} của dữ liệu chưa công bố",
    ),
    "label_licence": ("licence", "giấy phép"),
    "label_citation": ("citation", "trích dẫn"),
    "label_address": ("address", "địa chỉ"),
    "label_availability": ("availability", "tình trạng sẵn có"),
    "label_ethics": ("ethics basis", "cơ sở đạo đức"),
    "missing_data_kind": ("kind of data of source {id}", "loại dữ liệu của nguồn {id}"),
    "missing_data_kind_action": (
        "the researcher says whether the data is published, their own or a third party's",
        "nhà nghiên cứu nói dữ liệu đã công bố, của chính họ hay của bên thứ ba",
    ),
    "missing_personal": (
        "personal-data review of source {id}",
        "rà soát dữ liệu cá nhân của nguồn {id}",
    ),
    "missing_personal_action": (
        "record whether the source holds personal data",
        "ghi lại việc nguồn có chứa dữ liệu cá nhân hay không",
    ),
    "missing_method_source": (
        "published source of the method of {hid}",
        "nguồn đã công bố của phương pháp của {hid}",
    ),
    "missing_method_source_by": ("analysis {id}", "phân tích {id}"),
    "missing_method_source_action": (
        "run the main estimate so that its method is known",
        "chạy ước lượng chính để biết phương pháp của nó",
    ),
    "missing_artifacts": ("artifacts", "tệp kết quả"),
    "missing_artifacts_action": (
        "attach the files the stage wrote with their digests",
        "đính kèm các tệp mà giai đoạn đã viết cùng mã băm của chúng",
    ),
    "missing_lockfile": ("environment lockfile digest", "mã băm của tệp khóa môi trường"),
    "missing_lockfile_action": (
        "run the stage from a checkout that holds uv.lock",
        "chạy giai đoạn từ một bản checkout có uv.lock",
    ),
    "missing_environment": ("environment", "môi trường"),
    "missing_environment_action": (
        "record the runtime and the lockfile of the run",
        "ghi lại môi trường chạy và tệp khóa của lần chạy",
    ),
    "missing_start": ("start time of the run", "thời điểm bắt đầu của lần chạy"),
    "missing_start_action": ("record the start of the run", "ghi lại lúc bắt đầu của lần chạy"),
    "missing_attempts": (
        "attempts and exit reasons of the runs",
        "các lần thử và lý do kết thúc của các lần chạy",
    ),
    "missing_attempts_action": (
        "record each execution of a program",
        "ghi lại mỗi lần thực thi một chương trình",
    ),
    "missing_split_rows": ("rows of the confirmation part", "số dòng của phần xác nhận"),
    "missing_split_rows_action": (
        "record the split sizes in the snapshot",
        "ghi lại kích thước các phần chia trong ảnh chụp dữ liệu",
    ),
    "missing_split_method": ("split method", "phương pháp chia"),
    "missing_split_method_action": (
        "record the split method in the snapshot",
        "ghi lại phương pháp chia trong ảnh chụp dữ liệu",
    ),
    # the claim gate: a short question; the details stay in the stage report
    "claim_head": (
        "Accept the final claim of {hid}: {statement}",
        "Chấp nhận kết luận cuối của {hid}: {statement}",
    ),
    "claim_estimate": (
        "Main result: {value} (95% interval {low} to {high}), on {n} rows.",
        "Kết quả chính: {value} (khoảng tin cậy 95% từ {low} đến {high}), trên {n} dòng.",
    ),
    "claim_no_estimate": (
        "The main program gave no estimate.",
        "Chương trình chính không cho ước lượng nào.",
    ),
    "claim_states": (
        "How the program ran: {ran}; the estimate against the margin: {place}; claim "
        "assessment: {assessment}.",
        "Cách chương trình chạy: {ran}; vị trí của ước lượng so với biên: {place}; đánh giá "
        "kết luận: {assessment}.",
    ),
    "claim_s5_equal": (
        "Two independent computations gave the same result.",
        "Hai lần tính độc lập cho cùng kết quả.",
    ),
    "claim_s5_differs": (
        "The second, independent computation gave another number: the result counts as computed "
        "once.",
        "Lần tính độc lập thứ hai cho số khác: kết quả chỉ được coi là tính một lần.",
    ),
    "claim_s5_once": (
        "Computed once: the second, independent computation did not run.",
        "Chỉ tính một lần: lần tính độc lập thứ hai không chạy được.",
    ),
    "claim_more": (
        "The 90% interval, the checks and the review points are in the stage report.",
        "Khoảng 90%, các kiểm tra và các điểm rà soát nằm trong báo cáo của giai đoạn.",
    ),
    "claim_ask": (
        "Say in your own words what this claim means and what it does not mean.",
        "Hãy viết bằng lời của bạn kết luận này nghĩa là gì và không có nghĩa là gì.",
    ),
    "run_computed": ("computed", "đã tính"),
    "run_not_computed": ("no estimate was computed", "không tính được ước lượng"),
    "run_blind_end": (
        "the run ended before the results were unsealed",
        "lần chạy dừng trước khi mở niêm phong kết quả",
    ),
    "run_deviated": (
        "computed, with a deviation from the lock",
        "đã tính, có lệch khỏi bản khóa",
    ),
    "run_control_failed": (
        "the released result did not match its receipt, so it was not used",
        "kết quả được mở không khớp biên nhận nên không được dùng",
    ),
    "place_supported": (
        "clear of the margin in the predicted direction",
        "rõ ràng nằm ngoài biên theo hướng dự đoán",
    ),
    "place_contradicted": (
        "clear of the margin against the prediction",
        "rõ ràng nằm ngoài biên theo hướng ngược dự đoán",
    ),
    "place_equivalent": ("inside the margin", "nằm trong biên"),
    "place_trivial": (
        "clear of zero but inside the margin",
        "khác không nhưng nằm trong biên",
    ),
    "place_size_ruled_out": (
        "short of the margin on the predicted side",
        "chưa tới biên ở phía dự đoán",
    ),
    "place_inconclusive": ("not settled against the margin", "chưa rõ so với biên"),
    "place_not_computed": ("not computed", "chưa tính"),
    "assess_supported": ("Supported", "Được hỗ trợ"),
    "assess_unsupported": ("Not supported", "Không được hỗ trợ"),
    "assess_inconclusive": ("Inconclusive", "Chưa kết luận được"),
    "assess_invalid": ("Withheld as invalid", "Giữ lại vì không hợp lệ"),
    "assess_conditional": ("Conditional", "Có điều kiện"),
    "assess_exploratory": ("Exploratory, not confirmed", "Khám phá, chưa xác nhận"),
    "not_given": ("not given", "không có"),
    # the gate that chooses the findings to confirm
    "choose_decision": (
        "Choose 0-2 findings to confirm on the sealed rows.",
        "Chọn 0-2 phát hiện để xác nhận trên các dòng được niêm phong.",
    ),
    "choose_counts": (
        "The search tried {tried} directions on the exploration rows; {tests} tests were "
        "corrected together (Benjamini-Hochberg).",
        "Quá trình tìm đã thử {tried} hướng trên các dòng khám phá; {tests} phép kiểm định được "
        "hiệu chỉnh chung (Benjamini-Hochberg).",
    ),
    "choose_node": (
        "{i}. {line} (estimate {value}, 95% interval {low} to {high}, n {n}, BH p {p})",
        "{i}. {line} (ước lượng {value}, khoảng tin cậy 95% từ {low} đến {high}, n {n}, "
        "p BH {p})",
    ),
    "choose_node_bare": ("{i}. {line}", "{i}. {line}"),
    "choose_type_hint": (
        "To choose, pick an option or type the numbers, for example 1 or 1,2.",
        "Để chọn, bấm một lựa chọn hoặc gõ số, ví dụ 1 hoặc 1,2.",
    ),
    "choose_retry": (
        "No valid number was typed: type 1 or 2 numbers from the list.",
        "Chưa có số hợp lệ: hãy gõ 1 hoặc 2 số trong danh sách.",
    ),
    "choose_why": (
        "Only you decide which finding is worth testing on rows no try has touched.",
        "Chỉ bạn quyết định phát hiện nào đáng được kiểm tra trên các dòng chưa ai chạm vào.",
    ),
    "choose_none_label": (
        "Do not confirm: take the exploration package",
        "Không xác nhận, nhận gói khám phá",
    ),
    "choose_none_does": (
        "The run ends with the exploration package: the findings stay exploratory.",
        "Lần chạy kết thúc với gói khám phá: các phát hiện vẫn chỉ là khám phá.",
    ),
    "choose_all_label": ("Confirm all of them", "Xác nhận tất cả"),
    "choose_all_does": (
        "The design stage locks them with you and tests them on the sealed rows.",
        "Giai đoạn thiết kế sẽ khóa chúng cùng bạn rồi kiểm tra trên các dòng được niêm phong.",
    ),
    "choose_type_label": (
        "Choose by number: type 1 or 2 numbers",
        "Chọn theo số: gõ 1 hoặc 2 số",
    ),
    "choose_type_does": (
        "Type the numbers in the answer box, for example 2 or 1,3; those findings go to the "
        "design stage.",
        "Gõ số vào ô trả lời, ví dụ 2 hoặc 1,3; các phát hiện đó được chuyển sang giai đoạn "
        "thiết kế.",
    ),
}


def say(key: str, language: str = "en", **slots: object) -> str:
    """The text of the sentence ``key`` in ``language`` (``vi``, else English) with ``slots``."""
    english, vietnamese = TEMPLATES[key]
    return (vietnamese if language == "vi" else english).format(**slots)

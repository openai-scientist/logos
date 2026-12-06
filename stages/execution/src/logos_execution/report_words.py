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
        "hộ khi khoảng tin cậy {level} nằm hoàn toàn {direction}{margin}; đi ngược dự đoán khi "
        "khoảng nằm hoàn toàn ở phía bên kia của không; nếu không thì không được chứng minh.",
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
    "prior_declared": (
        '{hid}: {said}: "{quote}" (the researcher\'s declaration at the {stage} stage; no system '
        "record checks it).",
        '{hid}: {said}: "{quote}" (lời khai của nhà nghiên cứu ở bước {stage}; không có bản '
        "ghi hệ thống nào kiểm chứng).",
    ),
    "prior_stage_unknown": ("an earlier", "trước đó"),
    "data_exposure": (
        "Before the lock, the marginal distribution of every column, the outcome included, was "
        "seen on all rows; no relation between exposure and outcome was computed on the "
        "confirmation rows.",
        "Trước khi khóa, phân bố riêng của mọi cột, kể cả cột kết quả, đã được xem trên mọi dòng; "
        "không có liên hệ nào giữa yếu tố nghiên cứu và kết quả được tính trên các dòng xác nhận.",
    ),
    "measure_composed": (
        "{family} estimate of {outcome} on {exposure}",
        "ước lượng {family} của {outcome} theo {exposure}",
    ),
    "learned_zscore": (
        "mean and standard deviation",
        "trung bình và độ lệch chuẩn",
    ),
    "learned_reverse": (
        "observed minimum and maximum of the analysed rows; the exploration and confirmation "
        "parts may be coded differently",
        "giá trị nhỏ nhất và lớn nhất quan sát được của các dòng phân tích; phần khám phá và "
        "phần xác nhận có thể được mã hoá khác nhau",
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
    "analysis_method_code": (
        "own analysis code of the chosen finding (SHA-256 {sha}, imports {modules}), run once in "
        "the sandbox: computed once, no second computation. It is not the method of the plan's "
        "analysis {main}, which the verdict reads.",
        "mã phân tích tự viết của phát hiện đã chọn (SHA-256 {sha}, dùng {modules}), chạy một "
        "lần trong sandbox: chỉ tính một lần, không có lần tính thứ hai. Đây không phải phương "
        "pháp của phân tích {main} trong kế hoạch, là phân tích mà kết luận dựa vào.",
    ),
    "nothing": ("nothing", "không có gì"),
    "own_code_not_stated": (
        "not stated: the own code of the finding states no estimand of its own",
        "chưa nêu: mã tự viết của phát hiện không nêu đại lượng ước lượng riêng",
    ),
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
    "stat_p5": ("5th percentile", "phân vị thứ 5"),
    "stat_p25": ("25th percentile", "phân vị thứ 25"),
    "stat_median": ("median", "trung vị"),
    "stat_p75": ("75th percentile", "phân vị thứ 75"),
    "stat_p95": ("95th percentile", "phân vị thứ 95"),
    "stat_bin": ("rows in bin {i} of the outcome", "số dòng ở khoảng {i} của kết quả"),
    "stat_ci_low": ("lower 95% limit", "cận dưới 95%"),
    "stat_ci_high": ("upper 95% limit", "cận trên 95%"),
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
        "Claim assessment: {assessment}.{withheld} The planned test alone reads: {why}",
        "Đánh giá claim: {assessment}.{withheld} Riêng phép kiểm định đã lên kế hoạch cho thấy: "
        "{why}",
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
    "condition_design_fixed": (
        "{hid}: the analysis was fixed in the lock before any confirmation outcome was accessed, "
        "and it was tested on the confirmation rows.",
        "{hid}: phân tích đã được cố định trong khóa trước khi truy cập bất kỳ kết cục xác nhận "
        "nào, và được kiểm định trên các dòng xác nhận.",
    ),
    "condition_design_legacy_class": (
        "Its reporting class stays exploratory because {reason}.",
        "Phân loại báo cáo của nó vẫn là khám phá vì {reason}.",
    ),
    "condition_design_second_agreed": (
        "Two independent computations agreed.",
        "Hai phép tính độc lập cho cùng kết quả.",
    ),
    "condition_design_second_differs": (
        "Its two independent computations gave different numbers.",
        "Hai phép tính độc lập của nó cho hai số khác nhau.",
    ),
    "condition_design_second_once": (
        "It was computed once.",
        "Nó chỉ được tính một lần.",
    ),
    "condition_design_not_confirmed": (
        "This says how the analysis was made; it does not show that the claim is confirmed or "
        "that the power was adequate.",
        "Điều này nói cách phân tích được thực hiện; nó không cho thấy tuyên bố đã được xác nhận "
        "hay công suất đã đủ.",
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
    "figure_primary": ("Planned analysis", "Phân tích theo kế hoạch"),
    "figure_yes": ("Yes", "Có"),
    "figure_no": ("No", "Không"),
    "figure_fork_no_adjustment": ("Unadjusted", "Không hiệu chỉnh"),
    "figure_fork_wide_adjustment": ("Broader adjustment", "Hiệu chỉnh rộng hơn"),
    "figure_smd": (
        "Absolute standardised difference between the groups",
        "Chênh lệch chuẩn hóa tuyệt đối giữa các nhóm",
    ),
    "figure_null_x": (
        "t statistic of the exposure under permutation",
        "Thống kê t của phơi nhiễm khi hoán vị",
    ),
    "figure_null_y": ("Permutations", "Số hoán vị"),
    "figure_spec_x": ("Covariate subset", "Tập biến hiệu chỉnh"),
    "figure_estimate": ("Estimate", "Ước lượng"),
    "figure_analysis": ("Analysis", "Phân tích"),
    "figure_direction": ("Direction", "Hướng"),
    "figure_subgroup": ("Subgroup", "Nhóm con"),
    "figure_overall": ("All rows analysed", "Tất cả các dòng được phân tích"),
    "figure_too_few": ("too few rows in a group", "một nhóm có quá ít dòng"),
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
    "gate_5_clean": (
        "the deviation record is empty: nothing departed from the plan",
        "bản ghi sai lệch trống: không có gì lệch khỏi kế hoạch",
    ),
    "gate_5_unread": (
        "the deviation record holds entries that could not be read as deviations",
        "bản ghi sai lệch có mục không đọc được thành sai lệch",
    ),
    "gate_6": (
        "the study estimates associations in one table and compares no models",
        "nghiên cứu ước lượng các mối liên hệ trong một bảng và không so sánh mô hình nào",
    ),
    "gate_7_pass": (
        "a robustness fork was computed; what each fork shows is stated on its hypothesis",
        "một nhánh độ vững đã được tính; điều mỗi nhánh cho thấy được nêu ở giả thuyết của nó",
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
    "gate_10_failed": (
        "the package fails its own check: {problems}",
        "gói kết quả không qua kiểm tra của chính nó: {problems}",
    ),
    "condition_assembly_failed": (
        "assembly failed: {reason}",
        "không dựng được gói kết quả: {reason}",
    ),
    "assembly_no_hypothesis": (
        "the plan has no hypothesis to state results for",
        "kế hoạch không có giả thuyết nào để nêu kết quả",
    ),
    "not_computed": ("not computed", "chưa tính"),
    "condition_stopped": (
        "the run stopped before it finished ({kind}): {reason}",
        "lần chạy dừng trước khi xong ({kind}): {reason}",
    ),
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
    # the unseal gate: the researcher opens the results, the agent never does
    "unseal_ask": (
        "Open the sealed confirmatory results of lock {lock} now? {n} results are released at "
        "once. This cannot be undone: once you have seen them, you cannot go back to not having "
        "seen them.\n{opened}",
        "Mở niêm phong kết quả xác nhận của bản khóa {lock} bây giờ? {n} kết quả được mở cùng "
        "lúc. Không thể hoàn tác: đã xem kết quả thì không thể quay lại như chưa xem.\n{opened}",
    ),
    "unseal_ask_exploratory": (
        "Open the sealed results of lock {lock} now? The plan was locked as exploratory, so none "
        "of them is a confirmatory result. {n} results are released at once. This cannot be "
        "undone: once you have seen them, you cannot go back to not having seen them.\n{opened}",
        "Mở niêm phong kết quả của bản khóa {lock} bây giờ? Kế hoạch được khóa là khám phá, nên "
        "không kết quả nào là kết quả xác nhận. {n} kết quả được mở cùng lúc. Không thể hoàn tác: "
        "đã xem kết quả thì không thể quay lại như chưa xem.\n{opened}",
    ),
    "unseal_line": ("- {hid}: {kind}", "- {hid}: {kind}"),
    "unseal_line_fork": ("- {hid}: fork {entry}", "- {hid}: nhánh {entry}"),
    "unseal_line_search": ("- search result {entry}", "- kết quả tìm kiếm {entry}"),
    "unseal_kind_main": ("main analysis", "phân tích chính"),
    "unseal_kind_negative_control": ("negative control", "đối chứng âm"),
    "unseal_kind_sensitivity": ("missing-data sensitivity check", "kiểm tra độ nhạy dữ liệu thiếu"),
    "unseal_kind_freedman_lane": ("permutation check", "kiểm tra hoán vị"),
    "unseal_kind_data_doubt": ("check of a data doubt", "kiểm tra một điểm nghi ngờ về dữ liệu"),
    "unseal_approve": ("Open the results", "Mở kết quả"),
    "unseal_approve_does": (
        "Code releases every result of the lock; the verdicts are judged by the rules of the plan.",
        "Mã mở mọi kết quả của bản khóa; các phán quyết được xét theo quy tắc của kế hoạch.",
    ),
    "unseal_not_now": ("Not now", "Chưa mở"),
    "unseal_not_now_does": (
        "The results stay sealed and the run does not go on to the verdicts.",
        "Kết quả vẫn được niêm phong và lần chạy không đi tiếp tới các phán quyết.",
    ),
    "unseal_why": (
        "opening the results is your decision, so the run does not take it for you.",
        "mở kết quả là quyết định của bạn, nên lần chạy không tự quyết thay bạn.",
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
    "place_zero_supported": (
        "no margin was stated, so it is read against zero only: on the predicted side of zero",
        "chưa nêu biên nên chỉ so với không: nằm ở phía dự đoán của không",
    ),
    "place_zero_contradicted": (
        "no margin was stated, so it is read against zero only: on the other side of zero",
        "chưa nêu biên nên chỉ so với không: nằm ở phía ngược của không",
    ),
    "place_zero": (
        "no margin was stated, so it is read against zero only",
        "chưa nêu biên nên chỉ so với không",
    ),
    "assess_supported": ("Supported", "Được hỗ trợ"),
    "assess_unsupported": ("Not supported", "Không được hỗ trợ"),
    "assess_inconclusive": ("Inconclusive", "Chưa kết luận được"),
    "assess_invalid": ("Withheld as invalid", "Giữ lại vì không hợp lệ"),
    "assess_conditional": ("Conditional", "Có điều kiện"),
    "assess_exploratory": ("Exploratory, not confirmed", "Khám phá, chưa xác nhận"),
    "not_given": ("not given", "không có"),
    # finding.md
    "f_title": ("# What this study found", "# Nghiên cứu này tìm thấy gì"),
    "f_intro": (
        "Each planned hypothesis was tested once, on the confirmation rows the plan set aside "
        "before any result was seen. The key messages come first; each section then gives the "
        "answer with its number, how sure it is, what it does not show and what it rests on. "
        "Limits that hold for every result are listed once, at the end.",
        "Mỗi giả thuyết trong kế hoạch được kiểm định một lần, trên các dòng xác nhận mà kế hoạch "
        "đã để riêng trước khi thấy bất kỳ kết quả nào. Thông điệp chính đứng đầu; mỗi mục sau đó "
        "nêu câu trả lời kèm con số, mức chắc chắn, điều nó không cho thấy và điều nó dựa vào. "
        "Các giới hạn chung cho mọi kết quả được liệt kê một lần ở cuối.",
    ),
    "f_intro_exploratory": (
        "Each planned hypothesis was tested once, by the analysis the plan locked before this run "
        "computed any result. The rows it read were not fresh for this test, so no answer here is "
        "a confirmation: each is exploratory. The key messages come first; each section then "
        "gives the answer with its number, how sure it is, what it does not show and what it "
        "rests on. Limits that hold for every result are listed once, at the end.",
        "Mỗi giả thuyết trong kế hoạch được kiểm định một lần, bằng phân tích mà kế hoạch đã khóa "
        "trước khi lần chạy này tính bất kỳ kết quả nào. Các dòng được đọc không còn mới cho kiểm "
        "định này, nên không câu trả lời nào ở đây là xác nhận: mỗi câu trả lời đều mang tính "
        "khám phá. Thông điệp chính đứng đầu; mỗi mục sau đó nêu câu trả lời kèm con số, mức chắc "
        "chắn, điều nó không cho thấy và điều nó dựa vào. Các giới hạn chung cho mọi kết quả được "
        "liệt kê một lần ở cuối.",
    ),
    "f_key_head": ("## Key messages", "## Thông điệp chính"),
    "f_key_line": (
        "- **{hid}{role}.** {assessment}: {place}.{size}",
        "- **{hid}{role}.** {assessment}: {place}.{size}",
    ),
    "f_key_size": (
        " Odds ratio {value} from {label} (95% interval {low} to {high}).",
        " Tỷ số odds {value} khi đi từ {label} (khoảng tin cậy 95% từ {low} đến {high}).",
    ),
    "f_role_primary": (" (primary)", " (chính)"),
    "f_section_head": ("## {hid}{role}: {statement}", "## {hid}{role}: {statement}"),
    "f_answer_head": ("**Answer.**", "**Câu trả lời.**"),
    "f_answer_line": (
        "- {assessment}: {place}. The estimate is {estimate} {unit} (95% interval {low} to "
        "{high}{rows}).",
        "- {assessment}: {place}. Ước lượng là {estimate} {unit} (khoảng tin cậy 95% từ {low} "
        "đến {high}{rows}).",
    ),
    "f_size_odds": (
        "- On an easier scale: from {label}, the odds ratio is {value} (95% interval {low} to "
        "{high}).",
        "- Trên thang dễ đọc hơn: khi đi từ {label}, tỷ số odds là {value} (khoảng tin cậy 95% "
        "từ {low} đến {high}).",
    ),
    "f_size_line": (
        "- Across {label}: {value} (95% interval {low} to {high}).",
        "- Qua {label}: {value} (khoảng tin cậy 95% từ {low} đến {high}).",
    ),
    "f_size_probability": (
        "- As a probability: on average {value} per one unit of the exposure (95% interval {low} "
        "to {high}).",
        "- Theo xác suất: trung bình {value} cho mỗi một đơn vị phơi nhiễm (khoảng tin cậy 95% "
        "từ {low} đến {high}).",
    ),
    "f_margin_line": (
        "- The smallest difference that matters, fixed before the results: {scaled} on the scale "
        "of the estimate ({who}).",
        "- Chênh lệch nhỏ nhất có ý nghĩa, cố định trước khi có kết quả: {scaled} trên thang của "
        "ước lượng ({who}).",
    ),
    "f_sure_head": ("**How sure the answer is.**", "**Câu trả lời chắc đến đâu.**"),
    "f_grade_A": (
        "- Grade A: a second, independent computation agreed and no limit bears on the claim.",
        "- Hạng A: một lần tính thứ hai, độc lập, cho cùng kết quả và không giới hạn nào ảnh "
        "hưởng tới kết luận.",
    ),
    "f_grade_B": (
        "- Grade B: a second, independent computation agreed, but a limit bears on the claim.",
        "- Hạng B: một lần tính thứ hai, độc lập, cho cùng kết quả, nhưng có giới hạn ảnh hưởng "
        "tới kết luận.",
    ),
    "f_grade_C": (
        "- Grade C: computed once; no second computation confirms it.",
        "- Hạng C: chỉ tính một lần; chưa có lần tính thứ hai xác nhận.",
    ),
    "f_grade_D": (
        "- Grade D: not computed, or the two computations differ.",
        "- Hạng D: không tính được, hoặc hai lần tính cho kết quả khác nhau.",
    ),
    "f_fields_matched": (
        "- The second computation matched {matched} of {compared} fields of the result.",
        "- Lần tính thứ hai khớp {matched} trên {compared} trường của kết quả.",
    ),
    "f_claim_line": (
        "- This answer is {kind}. {ground}",
        "- Câu trả lời này là {kind}. {ground}",
    ),
    "f_claim_ground": ("Why: {ground}.", "Lý do: {ground}."),
    "f_own_limits_head": (
        "**Limits that bear on this hypothesis.**",
        "**Giới hạn riêng của giả thuyết này.**",
    ),
    "f_shared_head": (
        "## Limits that apply to every result",
        "## Giới hạn áp dụng cho mọi kết quả",
    ),
    "f_shared_intro": (
        "These come from the data and the design, not from one hypothesis, so they hold for every "
        "answer above.",
        "Các giới hạn này đến từ dữ liệu và thiết kế, không riêng giả thuyết nào, nên đúng cho mọi "
        "câu trả lời ở trên.",
    ),
    "f_shared_line": ("- {text}.", "- {text}."),
    "f_next_change": (
        "- What would change it (a model's reading): {text}",
        "- Điều có thể làm nó đổi (cách đọc của một mô hình): {text}",
    ),
    "f_next_study": (
        "- Next study (a model's reading): {text}",
        "- Nghiên cứu tiếp theo (cách đọc của một mô hình): {text}",
    ),
    "f_tree_fixed": (" (failed; fixed by try {node})", " (lỗi; đã sửa ở lần thử {node})"),
    "f_tree_not_fixed": (" (failed; not fixed)", " (lỗi; chưa sửa được)"),
    "f_not_computed": ("not computed", "chưa tính"),
    "f_none": ("none", "không có"),
    "f_or": (" or ", " hoặc "),
    "f_and": (" and ", " và "),
    "f_credit_built": (
        "built by code from your answer that each was fixed before the exposure",
        "do mã dựng từ câu trả lời của bạn rằng mỗi cột được cố định trước phơi nhiễm",
    ),
    "f_who_researcher": ("you", "bạn"),
    "f_who_agent": ("the agent", "trợ lý"),
    "f_who_code": ("a rule of code", "một quy tắc của mã"),
    "f_who_none": ("nobody", "không ai"),
    "f_stand_confirmed": ("confirmed", "đã được xác nhận"),
    "f_stand_standing": (
        "stated with a reason, not confirmed by you",
        "có nêu lý do, bạn chưa xác nhận",
    ),
    "f_stand_proposed": ("proposed; nobody confirmed it", "được đề xuất; chưa ai xác nhận"),
    "f_stand_open": ("open", "còn mở"),
    "f_rows_with": ("rows with {variable} {levels}", "các dòng có {variable} là {levels}"),
    "f_all_confirmation_rows": (
        "all rows of the confirmation part",
        "mọi dòng của phần xác nhận",
    ),
    "f_requirement": (
        'the question asks about "{requirement}" ({column}): {why}',
        'câu hỏi nói về "{requirement}" ({column}): {why}',
    ),
    "f_would_change": ("- What would change it: {text}", "- Điều có thể làm nó đổi: {text}"),
    "f_decided_kind": (
        "the question asks for {words}: {ground}",
        "câu hỏi cần {words}: {ground}",
    ),
    "f_decided_random": (
        "the exposure was assigned at random: {ground}",
        "phơi nhiễm được gán ngẫu nhiên: {ground}",
    ),
    "f_state_open": ("still open", "còn mở"),
    "f_state_closed": ("ruled out", "đã loại trừ"),
    "f_zero_below": (
        "the 95% interval lies wholly below zero",
        "khoảng tin cậy 95% nằm hoàn toàn dưới không",
    ),
    "f_zero_above": (
        "the 95% interval lies wholly above zero",
        "khoảng tin cậy 95% nằm hoàn toàn trên không",
    ),
    "f_zero_reaches": ("the 95% interval reaches zero", "khoảng tin cậy 95% chạm tới không"),
    "f_part_below": ("below minus the margin", "dưới âm biên"),
    "f_part_inside": ("inside the margin", "trong biên"),
    "f_part_above": ("above the margin", "trên biên"),
    "f_wholly": (
        "the 95% interval lies wholly {part}",
        "khoảng tin cậy 95% nằm hoàn toàn {part}",
    ),
    "f_reaches": ("the 95% interval reaches {parts}", "khoảng tin cậy 95% chạm tới {parts}"),
    "f_from_rows": (", from {rows} confirmation rows", ", từ {rows} dòng xác nhận"),
    "f_margin": (
        " The smallest difference that matters is {sesoi} ({who}).",
        " Chênh lệch nhỏ nhất có ý nghĩa là {sesoi} ({who}).",
    ),
    "f_margin_scaled": (
        ", which is {scaled} on the scale of the estimate.",
        ", tức {scaled} trên thang của ước lượng.",
    ),
    "f_answer": (
        "**The result.** Verdict against the locked margin: {verdict}. Claim assessment: "
        "{assessment}. The estimate is {estimate} {unit} (95% interval {low} to "
        "{high}{rows}); {place}.{margin}",
        "**Kết quả.** Phán quyết so với biên đã khóa: {verdict}. Đánh giá claim: "
        "{assessment}. Ước lượng là {estimate} {unit} (khoảng tin cậy 95% từ {low} "
        "đến {high}{rows}); {place}.{margin}",
    ),
    "f_no_interval": ("no interval was computed", "không tính được khoảng tin cậy"),
    "f_shows_head": (
        "**What it shows, and what it does not.**",
        "**Điều nó cho thấy và điều nó không cho thấy.**",
    ),
    "f_claim_kind_describes": ("a description of the data", "một mô tả dữ liệu"),
    "f_claim_kind_compares": ("a comparison of groups", "một phép so sánh các nhóm"),
    "f_claim_kind_associates": (
        "a link between two columns, not proof of cause",
        "một mối liên hệ giữa hai cột, không chứng minh nguyên nhân",
    ),
    "f_claim_kind_effect": (
        "an effect of the exposure on the outcome",
        "một hiệu ứng của phơi nhiễm lên kết quả",
    ),
    "f_claim_is": (
        "- The claim is {kind}. What decided it: {decided}.",
        "- Kết luận là {kind}. Điều quyết định: {decided}.",
    ),
    "f_rival_direct_effect": (
        "another column acts on the outcome directly",
        "một cột khác tác động trực tiếp lên kết quả",
    ),
    "f_rival_confounder": (
        "a cause of both the exposure and the outcome",
        "một nguyên nhân của cả phơi nhiễm lẫn kết quả",
    ),
    "f_rival_reverse_order": (
        "the outcome comes first and shapes the exposure",
        "kết quả xảy ra trước và định hình phơi nhiễm",
    ),
    "f_rival_selection": (
        "who is in the table depends on the exposure and the outcome",
        "ai nằm trong bảng phụ thuộc vào phơi nhiễm và kết quả",
    ),
    "f_rival_measurement_error": (
        "a column measures its concept badly",
        "một cột đo khái niệm của nó không tốt",
    ),
    "f_rival_mediator": (
        "the exposure acts through a third column",
        "phơi nhiễm tác động qua một cột thứ ba",
    ),
    "f_cause_unmeasured": (
        "a cause of both that no column measures: {named}",
        "một nguyên nhân của cả hai mà không cột nào đo: {named}",
    ),
    "f_left_open": ("- Left open: {rival}.", "- Còn để mở: {rival}."),
    "f_not_open_order": (
        "- Not open: the order. {subject} came after {exposure}: {ground}.",
        "- Không còn mở: thứ tự. {subject} xảy ra sau {exposure}: {ground}.",
    ),
    "f_limit": ("- {text}.", "- {text}."),
    "f_rests_head": (
        "**What the answer rests on, and who decided it.**",
        "**Câu trả lời dựa trên điều gì và ai đã quyết định.**",
    ),
    "f_premise_adjustment_set": ("Adjusted for", "Đã hiệu chỉnh theo"),
    "f_premise_exposure_form": ("How the exposure enters", "Cách phơi nhiễm đi vào mô hình"),
    "f_premise_rows_kept": ("Rows kept", "Các dòng được giữ"),
    "f_premise_family": ("Model", "Mô hình"),
    "f_premise_margin": ("Smallest difference that matters", "Chênh lệch nhỏ nhất có ý nghĩa"),
    "f_premise_other": ("{kind} of {subject}", "{kind} của {subject}"),
    "r_claim_accepted": (
        "**The researcher accepted this claim.**",
        "**Nhà nghiên cứu đã chấp nhận kết luận này.**",
    ),
    "r_claim_not_accepted": (
        "**The researcher did not accept this claim; it stays open.**",
        "**Nhà nghiên cứu chưa chấp nhận kết luận này; nó vẫn để ngỏ.**",
    ),
    "r_claim_words": (' In their words: "{words}"', ' Theo lời của họ: "{words}"'),
    "f_rejected_line": (
        '- You did not accept the claim and wrote: "{words}"',
        '- Bạn chưa chấp nhận kết luận và viết: "{words}"',
    ),
    "f_said_head": ("**What you said.**", "**Điều bạn đã nói.**"),
    "f_said_line": (
        '- After the results, in your own words: "{words}"',
        '- Sau khi có kết quả, bằng lời của bạn: "{words}"',
    ),
    "f_next_head": (
        "**What would change the conclusion, and what to do next.**",
        "**Điều gì có thể đổi kết luận và nên làm gì tiếp.**",
    ),
    "f_model_reading": (
        "**How a model reads it.** A reading, not a check: the lines above decide.",
        "**Một mô hình đọc nó thế nào.** Đây là một cách đọc, không phải một phép kiểm tra: các "
        "dòng ở trên mới quyết định.",
    ),
    # results.md
    "r_title": ("# Results", "# Kết quả"),
    "r_answer": (
        "## The answer in short (a model's summary; the table above decides)",
        "## Trả lời ngắn gọn (tóm tắt của một mô hình; bảng ở trên mới quyết định)",
    ),
    "x_found": ("## What this exploration found", "## Phần khám phá đã tìm thấy gì"),
    "x_missing": (
        "## What is still missing, and how to get it",
        "## Còn thiếu gì và cách bổ sung",
    ),
    "x_next_what": ("after this exploration", "sau phần khám phá"),
    "r_bundle_line": (
        "The record of the confirmatory analysis of the locked plan: what was planned, what was "
        "run, what it found and what was changed. Evidence bundle {id}, version {version}.",
        "Bản ghi phân tích xác nhận theo kế hoạch đã khóa: đã lên kế hoạch gì, đã chạy gì, tìm "
        "thấy gì và đã thay đổi gì. Gói bằng chứng {id}, phiên bản {version}.",
    ),
    "r_summary_head": ("## Main results", "## Kết quả chính"),
    "r_summary_note": (
        "One row per planned hypothesis, in the order of the family the plan fixed (the primary "
        "first). The estimate is on the scale of the planned measure; the p value is adjusted "
        "across the family; the verdict reads the 95% interval against the margin set before "
        "the results.",
        "Mỗi giả thuyết trong kế hoạch một dòng, theo thứ tự nhóm kế hoạch đã cố định (giả "
        "thuyết chính trước). Ước lượng ở thang của thước đo đã lên kế hoạch; giá trị p đã hiệu "
        "chỉnh trong cả nhóm; phán quyết đọc khoảng tin cậy 95% so với biên đặt trước khi có "
        "kết quả.",
    ),
    "r_summary_header": (
        "Hypothesis|Role|Measure|Estimate|95% interval|Adjusted p|Rows|Verdict|Grade",
        "Giả thuyết|Vai trò|Thước đo|Ước lượng|Khoảng tin cậy 95%|p đã hiệu chỉnh|Số dòng|Phán "
        "quyết|Hạng",
    ),
    "r_rows_head": ("## Rows analysed", "## Các dòng được phân tích"),
    "r_rows_parts": (
        "The rows were split before any result was computed: {parts}.",
        "Các dòng được chia trước khi tính bất kỳ kết quả nào: {parts}.",
    ),
    "r_rows_part": ("{rows} {part}", "{rows} {part}"),
    "r_rows_program": (
        "- {eid}: {start} rows of the confirmation part, {used} used after {step}{missing}.",
        "- {eid}: {start} dòng của phần xác nhận, dùng {used} sau bước {step}{missing}.",
    ),
    "r_t1_head": (
        "## Characteristics of the rows analysed (Table 1)",
        "## Đặc điểm của các dòng được phân tích (Bảng 1)",
    ),
    "r_t1_note": (
        "Each column is a group of the exposure on the rows the test used. A number reads mean "
        "(SD); a category reads count (share of the group). A group or a level held by too few "
        "rows to show is left out.",
        "Mỗi cột là một nhóm của biến phơi nhiễm trên các dòng mà kiểm định đã dùng. Biến số ghi "
        "trung bình (SD); biến phân loại ghi số dòng (tỉ lệ trong nhóm). Nhóm hoặc mức có quá ít "
        "dòng để hiển thị được bỏ ra.",
    ),
    "r_t1_hypothesis": ("### {hid}, by {exposure}", "### {hid}, theo {exposure}"),
    "r_t1_between": ("{label} ({low} to {high})", "{label} ({low} đến {high})"),
    "r_t1_up_to": ("{label} (up to {high})", "{label} (tới {high})"),
    "r_t1_above": ("{label} (above {low})", "{label} (trên {low})"),
    "r_t1_rows": ("Rows", "Số dòng"),
    "r_t1_low": ("Low", "Thấp"),
    "r_t1_middle": ("Middle", "Giữa"),
    "r_t1_high": ("High", "Cao"),
    "r_t1_same": (
        "The same rows, groups and columns as {hid}; see its table.",
        "Cùng các dòng, nhóm và cột như {hid}; xem bảng của giả thuyết đó.",
    ),
    "r_t1_mean": ("{name}, mean (SD)", "{name}, trung bình (SD)"),
    "r_t1_level": ("{name} = {label}, count (share)", "{name} = {label}, số dòng (tỉ lệ)"),
    "r_t1_gaps": ("Not described: {gaps}.", "Không mô tả được: {gaps}."),
    "r_rows_missing": (
        " (cells missing: {cells})",
        " (ô thiếu: {cells})",
    ),
    "r_deviation_header": (
        "Planned|Done instead|Why|When|Effect on the result",
        "Kế hoạch|Thay bằng|Lý do|Khi nào|Ảnh hưởng tới kết quả",
    ),
    "r_deviation_none": (
        "No deviation from the locked plan was recorded: every planned program ran as locked.",
        "Không ghi nhận điểm lệch nào khỏi kế hoạch đã khóa: mọi chương trình chạy đúng như "
        "đã khóa.",
    ),
    "r_evidence": ("## Evidence state", "## Trạng thái bằng chứng"),
    "r_evidence_line": ("- {hid}: {state} ({code}{facts})", "- {hid}: {state} ({code}{facts})"),
    "evidence_not_tested": ("not tested", "chưa kiểm tra"),
    "evidence_execution_error": ("execution error", "lỗi thực thi"),
    "evidence_diagnostics_failed": ("diagnostics failed", "chẩn đoán không đạt"),
    "evidence_computed_once": ("computed once", "mới tính một lần"),
    "evidence_computations_differ": ("the two computations differ", "hai lần tính khác nhau"),
    "evidence_not_enough_evidence": ("not enough evidence", "chưa đủ bằng chứng"),
    "evidence_not_supported": ("not supported", "chưa được ủng hộ"),
    "evidence_contradicted": ("contradicted", "bị bác bỏ"),
    "evidence_supported": ("supported", "được ủng hộ"),
    "r_deviations": ("## Deviations from the plan", "## Các điểm lệch khỏi kế hoạch"),
    "r_none_recorded": ("None recorded.", "Không ghi nhận điểm nào."),
    "r_robustness": ("## Robustness", "## Độ vững"),
    "r_limits": (
        "## Limits recorded in the plan and the data",
        "## Giới hạn ghi trong kế hoạch và dữ liệu",
    ),
    "r_robust_attempted": (
        "The search on the exploration rows tried {n} sensitivity checks: {failed} failed in code "
        "({reasons}) and {empty} computed no estimate. They are exploratory and are not "
        "robustness forks of the confirmatory result.",
        "Quá trình tìm kiếm trên hàng khám phá đã thử {n} kiểm tra độ nhạy: {failed} lỗi trong "
        "mã ({reasons}) và {empty} không tính được ước lượng. Chúng mang tính thăm dò và không "
        "phải nhánh độ vững của kết quả xác nhận.",
    ),
    "r_road_head": ("## How this study was done", "## Nghiên cứu này được thực hiện thế nào"),
    "r_prior_recorded": (
        "you recorded what you had already seen of the data",
        "bạn đã ghi lại những gì bạn đã thấy của dữ liệu",
    ),
    "r_prior_none_seen": (
        "you stated that you had seen none of the data values",
        "bạn nói rằng bạn chưa thấy giá trị dữ liệu nào",
    ),
    "r_prior_not_recorded": (
        "no statement of what you had already seen of the data was recorded",
        "không ghi nhận lời nào về những gì bạn đã thấy của dữ liệu",
    ),
    "r_prior_not_asked": (
        "the question of what you had already seen of the data was not put to you, so nothing "
        "is recorded",
        "câu hỏi về những gì bạn đã thấy của dữ liệu chưa được đặt ra cho bạn, nên chưa có gì "
        "được ghi lại",
    ),
    "r_prior_step": (
        "- Before the plan was locked, {what}.",
        "- Trước khi kế hoạch được khóa, {what}.",
    ),
    "r_split_by_unit": (
        ", drawn once for each {unit} so no {unit} has rows in two parts",
        ", chia một lần cho mỗi {unit} nên không {unit} nào có dòng ở hai phần",
    ),
    "r_split_all": (
        "- All {used} rows went to the planned analyses and no rows were kept back.",
        "- Cả {used} dòng được dùng cho các phân tích đã lên kế hoạch và không dòng nào được giữ "
        "lại.",
    ),
    "r_split_all_explored": (
        "- The {used} rows of the confirmation part went to the planned analyses; the other "
        "{explored} rows were explored earlier and are not in them. No rows were kept back.",
        "- {used} dòng của phần xác nhận được dùng cho các phân tích đã lên kế hoạch; {explored} "
        "dòng còn lại đã được khám phá trước đó và không nằm trong đó. Không dòng nào được giữ "
        "lại.",
    ),
    "r_split_all_left_out": (
        "- The part held {used} rows; the plan left some out, so the main analysis used {main} "
        "rows. No rows were kept back.",
        "- Phần này có {used} dòng; kế hoạch bỏ một số dòng ra nên phân tích chính dùng {main} "
        "dòng. Không dòng nào được giữ lại.",
    ),
    "r_split_held": (
        "- Before this run computed any result, the rows were split{by_unit}: {explored} rows to "
        "explore and {held} rows held back for confirmation. No planned result was computed, so "
        "no planned analysis has read the {held} rows held back.",
        "- Trước khi lần chạy này tính bất kỳ kết quả nào, các dòng được chia{by_unit}: "
        "{explored} dòng để khám phá và {held} dòng giữ lại để xác nhận. Chưa có kết quả đã lên "
        "kế hoạch nào được tính, nên chưa phân tích đã lên kế hoạch nào đọc {held} dòng giữ lại "
        "này.",
    ),
    "r_split": (
        "- Before this run computed any result, the rows were split{by_unit}: {used} rows for the "
        "planned analyses and {kept} rows kept back to test anything found later.",
        "- Trước khi lần chạy này tính bất kỳ kết quả nào, các dòng được chia{by_unit}: {used} "
        "dòng cho các phân tích đã lên kế hoạch và {kept} dòng giữ lại để kiểm tra điều tìm được "
        "sau này.",
    ),
    "r_split_left_out": (
        "- Before this run computed any result, the rows were split{by_unit}: {used} rows for the "
        "planned analyses (the main analysis used {main} of them, after the plan left some out) "
        "and {kept} rows kept back to test anything found later.",
        "- Trước khi lần chạy này tính bất kỳ kết quả nào, các dòng được chia{by_unit}: {used} "
        "dòng cho các phân tích đã lên kế hoạch (phân tích chính dùng {main} dòng trong số đó, "
        "sau khi kế hoạch bỏ một số) và {kept} dòng giữ lại để kiểm tra điều tìm được sau này.",
    ),
    "r_road_locked": (
        "- The analysis plan was locked before any result was opened, with its hypotheses, "
        "programs and decision rules.",
        "- Kế hoạch phân tích được khóa trước khi mở bất kỳ kết quả nào, cùng các giả thuyết, "
        "chương trình và quy tắc quyết định.",
    ),
    "r_road_locked_seen": (
        "- The analysis plan was locked before this run opened its results, with its hypotheses, "
        "programs and decision rules. Earlier run(s) on this dataset file had already seen these "
        "rows, so this run is a second look; the result notes say which claims.",
        "- Kế hoạch phân tích được khóa trước khi lần chạy này mở kết quả của nó, cùng các giả "
        "thuyết, chương trình và quy tắc quyết định. Các lần chạy trước trên tệp dữ liệu này đã "
        "thấy những dòng này, nên lần chạy này là lần xem lại; ghi chú của từng kết quả nói rõ "
        "claim nào.",
    ),
    "r_road_blind_end": (
        "- No planned result was computed: a check before the unseal stopped the run, and the "
        "stage's gaps say which.",
        "- Không kết quả nào đã lên kế hoạch được tính: một kiểm tra trước khi mở niêm phong đã "
        "dừng lần chạy, và các khoảng trống của giai đoạn nói rõ là kiểm tra nào.",
    ),
    "r_road_exploratory_all": (
        "- A confirmation part was drawn, but the researcher chose to treat the result as "
        "exploratory. Code computed every planned result from the locked plan on the {rows} rows "
        "the planned program reads (the confirmation part of the split); no result is a "
        "confirmation.",
        "- Một phần xác nhận đã được chia, nhưng nhà nghiên cứu chọn coi kết quả là khám phá. Mã "
        "tính mọi kết quả đã lên kế hoạch từ kế hoạch đã khóa trên {rows} dòng mà chương trình "
        "đã lên kế hoạch đọc (phần xác nhận của lần chia); không kết quả nào là xác nhận.",
    ),
    "r_road_no_confirmatory": (
        "- No planned confirmatory result was computed in this run, so no result here was kept "
        "sealed and opened by you; the numbers come from the search on the exploration rows.",
        "- Lần chạy này không tính kết quả xác nhận đã lên kế hoạch nào, nên không kết quả nào ở "
        "đây được giữ niêm phong rồi do bạn mở; các con số đến từ cuộc tìm kiếm trên các dòng "
        "khám phá.",
    ),
    "r_road_blind": (
        "- Code computed every planned result from the locked plan and kept it sealed until you "
        "opened it.",
        "- Mã tính mọi kết quả đã lên kế hoạch từ kế hoạch đã khóa và giữ niêm phong đến khi "
        "bạn mở.",
    ),
    "r_road_family": (
        "- The p values of the family of {family} hypotheses were adjusted together by the "
        "{correction} correction.",
        "- Các giá trị p của nhóm {family} giả thuyết được hiệu chỉnh chung bằng hiệu chỉnh "
        "{correction}.",
    ),
    "r_road_single": (
        "- One planned hypothesis was tested, so no correction across planned hypotheses was "
        "needed.",
        "- Chỉ một giả thuyết đã lên kế hoạch được kiểm định nên không cần hiệu chỉnh giữa các "
        "giả thuyết đã lên kế hoạch.",
    ),
    "r_road_differed": ("the verdict differed for {ids}", "phán quyết khác nhau ở {ids}"),
    "r_road_agreed": ("each verdict agreed", "mọi phán quyết đều khớp"),
    "r_road_validation": (
        "- The planned results were checked on a second data file; {outcome}.",
        "- Các kết quả đã lên kế hoạch được kiểm tra trên một tệp dữ liệu thứ hai; {outcome}.",
    ),
    "r_road_no_validation": (
        "- No check on a second data file ran.",
        "- Không có kiểm tra nào trên tệp dữ liệu thứ hai.",
    ),
    "r_road_forks": (
        "- Each planned result was run again under other reasonable analyses, such as other "
        "sets of adjusted variables.",
        "- Mỗi kết quả đã lên kế hoạch được chạy lại với các phân tích hợp lý khác, chẳng hạn "
        "các tập biến hiệu chỉnh khác.",
    ),
    "r_road_no_replicator": (
        "- The replicator did not run, so no result was recomputed to check it.",
        "- Bộ tái tạo không chạy, nên không kết quả nào được tính lại để kiểm tra.",
    ),
    "r_road_all_equal": ("every result matched exactly", "mọi kết quả đều khớp chính xác"),
    "r_road_not_equal": (
        "at least one result did not match exactly",
        "có ít nhất một kết quả không khớp chính xác",
    ),
    "r_road_replicated": (
        "- The same programs were run again from the saved plan and data, and {reproduced}. "
        "This checks that the results reproduce; the independent second computation is "
        "reported with each result.",
        "- Chính các chương trình đó được chạy lại từ kế hoạch và dữ liệu đã lưu, và "
        "{reproduced}. Việc này kiểm tra kết quả có tái lập được không; phép tính độc lập "
        "thứ hai được nêu ở từng kết quả.",
    ),
    "r_road_post_hoc": (
        "- After the results were opened, code looked for subgroups and other pairs of columns, "
        "and a lead counted only above a noise bar from permuted data. It is labelled post hoc "
        "and is never a verdict.",
        "- Sau khi kết quả được mở, mã tìm các nhóm con và các cặp cột khác, và một manh mối chỉ "
        "được tính khi vượt ngưỡng nhiễu từ dữ liệu hoán vị. Nó được gắn nhãn hậu nghiệm và "
        "không bao giờ là phán quyết.",
    ),
    "r_doubt_head": (
        "- Data doubt fork for {hid} on {named} ({eid})",
        "- Nhánh kiểm tra nghi ngờ về dữ liệu cho {hid} trên {named} ({eid})",
    ),
    "r_doubt_shift": (
        "- The shift moves only the imputed {column}, so a value missing because of itself in "
        "{others} is read here under missing at random only.",
        "- Độ dịch chỉ làm lệch {column} đã điền, nên một giá trị thiếu do chính nó ở {others} "
        "chỉ được đọc ở đây theo giả định thiếu ngẫu nhiên.",
    ),
    "r_doubt_not_needed": (
        "{head}: no row the main program uses has {rule}, so it was not run.",
        "{head}: không dòng nào chương trình chính dùng có {rule}, nên nhánh không chạy.",
    ),
    "r_doubt_gap": (
        "{head}: not available, gap: {gap}.",
        "{head}: không có, khoảng trống: {gap}.",
    ),
    "r_doubt_rows": (", on {n} rows", ", trên {n} dòng"),
    "r_doubt_fallback": (
        "the fallback family {family} answered",
        "họ mô hình dự phòng {family} đã trả lời",
    ),
    "r_doubt_merged": ("rare levels of {levels} merged", "các mức hiếm của {levels} đã gộp"),
    "r_doubt_added": (
        "with the rows with {rule} ({n} added)",
        "có thêm các dòng có {rule} ({n} dòng được thêm)",
    ),
    "r_doubt_left_out": (
        "without the rows with {rule} ({n} left out)",
        "bỏ các dòng có {rule} ({n} dòng bị loại)",
    ),
    "r_doubt_result": (
        "{head}: {read}, the estimate is {value}, {level} CI [{low}, {high}], p {p}{rows}{how}. "
        "The verdict stays that of the main program.",
        "{head}: {read}, ước lượng là {value}, khoảng tin cậy {level} [{low}, {high}], p "
        "{p}{rows}{how}. Phán quyết vẫn là của chương trình chính.",
    ),
    # the research tree section
    "f_tree_head": ("## The search", "## Quá trình tìm kiếm"),
    "f_tree_rows_all": ("all", "tất cả"),
    "f_tree_rows_exploration": ("exploration", "khám phá"),
    "f_tree_counts": (
        "The search tried {tried} directions on the {part} rows ({n} rows): {good} good, {buggy} "
        "failed, {not_computed} not computed, {dropped} dropped, {open} open, {chosen} chosen to "
        "confirm.",
        "Quá trình tìm đã thử {tried} hướng trên các dòng {part} ({n} dòng): {good} tốt, {buggy} "
        "lỗi, {not_computed} chưa tính được, {dropped} bị bỏ, {open} còn mở, {chosen} được chọn để "
        "xác nhận.",
    ),
    "f_tree_multiplicity": (
        "Every test was counted: {tests} tests were corrected together by Benjamini-Hochberg, so "
        "a p-value of a direction already pays for the others.",
        "Mọi phép kiểm định đều được đếm: {tests} phép được hiệu chỉnh chung bằng "
        "Benjamini-Hochberg, nên p của mỗi hướng đã tính cả các hướng còn lại.",
    ),
    "f_tree_kept": ("Kept:", "Được giữ:"),
    "f_tree_lost": ("Dropped or failed, with the reason:", "Bị bỏ hoặc lỗi, kèm lý do:"),
    "f_tree_more": ("- and {more} more", "- và {more} hướng nữa"),
    "f_exploratory": (
        "Every number below is exploratory: it comes from the exploration rows only, after many "
        "tries, and no finding here is confirmed on sealed rows.",
        "Mọi con số bên dưới chỉ là khám phá: chúng đến từ các dòng khám phá sau nhiều lần thử, "
        "và chưa phát hiện nào ở đây được xác nhận trên các dòng được niêm phong.",
    ),
    "f_no_tree_nodes": (
        "The search kept no direction that computed an estimate.",
        "Quá trình tìm không giữ lại hướng nào có ước lượng.",
    ),
    # the gate that chooses the findings to confirm
    "choose_decision": (
        "Choose the findings to confirm on the sealed rows, or none.",
        "Chọn các phát hiện để xác nhận trên các dòng được niêm phong, hoặc không chọn.",
    ),
    "choose_risks": (
        "A reader of the exploration flagged, as a reading and not a computed result: {risks}.",
        "Một người đọc phần khám phá lưu ý, đây là cách đọc chứ không phải kết quả tính: {risks}.",
    ),
    "choose_risks_card": (
        "A reader flagged {n} risks, a reading and not a result ({categories}); in full beside "
        "this question.",
        "Một người đọc lưu ý {n} rủi ro, đây là cách đọc chứ không phải kết quả ({categories}); "
        "đủ nội dung kèm theo câu hỏi này.",
    ),
    "choose_counts": (
        "The search tried {tried} directions on the exploration rows; {tests} tests were "
        "corrected together (Benjamini-Hochberg).",
        "Quá trình tìm đã thử {tried} hướng trên các dòng khám phá; {tests} phép kiểm định được "
        "hiệu chỉnh chung (Benjamini-Hochberg).",
    ),
    "choose_node": (
        "{i}. {line} (estimate {value}, 95% interval {low} to {high}, n {n}, BH p {p})",
        "{i}. {line} (ước lượng {value}, khoảng tin cậy 95% từ {low} đến {high}, n {n}, p BH {p})",
    ),
    "choose_same_estimate": (
        "Same estimate of {hid} by another code path on the exploration rows: {value} (95% "
        "interval {low} to {high}). It is a check, not another finding and not the independent "
        "recompute.",
        "Cùng ước lượng của {hid} bằng một đường mã khác trên các dòng khám phá: {value} (khoảng "
        "tin cậy 95% từ {low} đến {high}). Đây là một phép kiểm tra, không phải một phát hiện "
        "khác và không phải phép tính lại độc lập.",
    ),
    "choose_node_bare": ("{i}. {line}", "{i}. {line}"),
    "choose_also": (
        "Also computed on the exploration rows, not offered to confirm; they check or explain the "
        "findings above:",
        "Cũng đã tính trên các dòng khám phá, không đưa ra để xác nhận; chúng kiểm tra hoặc giải "
        "thích các phát hiện ở trên:",
    ),
    "choose_also_node": ("- {line}", "- {line}"),
    "choose_best_held_out_fit": (
        "Best node of {hid}: {node}, the one with the lowest held-out loss among the nodes whose "
        "held-out fit was computed.",
        "Nút tốt nhất của {hid}: {node}, nút có sai số thấp nhất trên các hàng giữ lại trong số "
        "các nút đã tính được độ khớp.",
    ),
    "choose_best_lowest_error": (
        "Lowest prediction error of {hid}: {node}, the node with the lowest held-out loss among "
        "the nodes whose held-out fit was computed. This ranks prediction only, not the estimate "
        "the question asks about, so every kept node above stays a candidate.",
        "Sai số dự đoán thấp nhất của {hid}: {node}, nút có sai số thấp nhất trên các hàng giữ "
        "lại trong số các nút đã tính được độ khớp. Thứ hạng này chỉ nói về dự đoán, không nói "
        "về ước lượng mà câu hỏi cần, nên mọi nút được giữ ở trên vẫn là ứng viên.",
    ),
    "choose_best_no_held_out_fit": (
        "No node of {hid} has a held-out fit computed inside the locked bounds, so no try is "
        "ranked above the others.",
        "Không nút nào của {hid} tính được độ khớp trên các hàng giữ lại trong giới hạn đã "
        "khóa, nên không hướng thử nào được xếp trên các hướng còn lại.",
    ),
    "choose_fit_gap": (
        "Of its {total} nodes, {runner} were not computed by the runner, {code} failed in code "
        "and {computed} computed an estimate; {baseline} of those is the registry baseline, which "
        "has no held-out fit by design.",
        "Trong {total} nút của nó, {runner} nút không được bộ chạy tính, {code} nút lỗi trong mã "
        "và {computed} nút tính được ước lượng; {baseline} trong số đó là mốc so sánh của sổ "
        "đăng ký, vốn không có độ khớp trên hàng giữ lại theo thiết kế.",
    ),
    "choose_type_hint": (
        "To choose, pick an option or type the numbers, for example 1 or 1,2.",
        "Để chọn, bấm một lựa chọn hoặc gõ số, ví dụ 1 hoặc 1,2.",
    ),
    "choose_risk": (
        "A reader of the exploration raised this risk ({severity}; a reading, not a computed "
        "result): {risk}",
        "Một người đọc phần khám phá nêu rủi ro này ({severity}; là nhận định, không phải kết "
        "quả đã tính): {risk}",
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
    "choose_proposal": (
        "Proposal: confirm {picks}. Reason: {reasons}",
        "Đề xuất: xác nhận {picks}. Lý do: {reasons}",
    ),
    "choose_proposal_none": (
        "Proposal: confirm none. Reason: {reasons}",
        "Đề xuất: không xác nhận phát hiện nào. Lý do: {reasons}",
    ),
    "choose_proposal_label": ("Confirm the proposed ones", "Xác nhận các phát hiện được đề xuất"),
    "choose_all_does": (
        "The design stage locks them with you and tests them on the sealed rows.",
        "Giai đoạn thiết kế sẽ khóa chúng cùng bạn rồi kiểm tra trên các dòng được niêm phong.",
    ),
    "choose_type_label": (
        "Choose by number: type the numbers",
        "Chọn theo số: gõ các số",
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

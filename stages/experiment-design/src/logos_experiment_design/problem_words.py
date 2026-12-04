"""The texts of the checks that say what is wrong with an estimand, a protocol or a program, and the
words that close a gap, each a template with a key (see ``workbench.gap_words``).

Code writes a text with ``say(key, **parameters)``: the template of the run's language filled with
the parameters. A parameter is a name, a number or a phrase that another template wrote."""

from __future__ import annotations

from logos_engine.i18n import add_templates, add_words

from logos_experiment_design.workbench.gap_words import run_language

#: key -> (English, Vietnamese); ``{name}`` marks a parameter, the same names in both forms.
TEMPLATES: dict[str, tuple[str, str]] = {
    "not_a_hypothesis": (
        "{hid}: it is not a hypothesis of the set",
        "{hid}: nó không phải là giả thuyết của bộ này",
    ),
    "estimand_none": ("{hid}: it has no estimand", "{hid}: chưa có đại lượng cần ước lượng"),
    "estimand_empty": (
        "{hid}: estimand.{field} is empty",
        "{hid}: estimand.{field} đang trống",
    ),
    "estimand_note_empty": (
        "{hid}: estimand.intercurrent.note is empty",
        "{hid}: estimand.intercurrent.note đang trống",
    ),
    "estimand_strategy": (
        "{hid}: estimand.intercurrent.strategy {got} is not one of {strategies}, or {no_event} "
        "with the reason in the note",
        "{hid}: estimand.intercurrent.strategy {got} không thuộc {strategies}, hoặc {no_event} "
        "kèm lý do trong ghi chú",
    ),
    "estimand_measure": (
        "{hid}: estimand.effect_measure {got} is not one of {measures}",
        "{hid}: estimand.effect_measure {got} không thuộc {measures}",
    ),
    "estimand_numeric_scale": (
        "{hid}: {variable} is a numeric scale, so estimand.exposure.contrast is 'per unit'",
        "{hid}: {variable} là thang số, nên estimand.exposure.contrast là 'per unit'",
    ),
    "estimand_ordered_scale": (
        "{hid}: {variable} is an ordered scale of numbers, so estimand.exposure.contrast is "
        "'per unit' (one step over every level) or a pair of two different levels "
        "[reference, comparison]",
        "{hid}: {variable} là thang số có thứ tự, nên estimand.exposure.contrast là 'per unit' "
        "(một bước trên mọi mức) hoặc một cặp hai mức khác nhau [reference, comparison]",
    ),
    "estimand_categorical": (
        "{hid}: {variable} is categorical, so estimand.exposure.contrast is a pair of two "
        "different levels [reference, comparison], not 'per unit'",
        "{hid}: {variable} là biến phân loại, nên estimand.exposure.contrast là một cặp hai mức "
        "khác nhau [reference, comparison], không phải 'per unit'",
    ),
    "estimand_contrast": (
        "{hid}: estimand.exposure.contrast is a pair of two different levels or 'per unit'",
        "{hid}: estimand.exposure.contrast là một cặp hai mức khác nhau hoặc 'per unit'",
    ),
    "estimand_variable_empty": (
        "{hid}: estimand.{role}.variable is empty",
        "{hid}: estimand.{role}.variable đang trống",
    ),
    "estimand_variable_unknown": (
        "{hid}: estimand.{role}.variable {variable} is not in the dictionary",
        "{hid}: estimand.{role}.variable {variable} không có trong từ điển dữ liệu",
    ),
    "estimand_variable_other": (
        "{hid}: estimand.{role}.variable {variable} is not the {role} of the hypothesis ({names})",
        "{hid}: estimand.{role}.variable {variable} không phải là {role} của giả thuyết ({names})",
    ),
    "unreachable": (
        "no family{adjusting} that fits the outcome and exposure estimates {measure}; the "
        "measures a program can estimate are: {choices}",
        "không họ mô hình nào{adjusting} phù hợp với kết quả và yếu tố nghiên cứu mà ước lượng "
        "được {measure}; các đại lượng một chương trình ước lượng được là: {choices}",
    ),
    "unreachable_adjusting": (
        " that adjusts for the covariates",
        " điều chỉnh theo các biến điều chỉnh",
    ),
    "protocol_none": ("{hid}: it has no protocol", "{hid}: chưa có quy trình"),
    "protocol_empty": (
        "{hid}: protocol.{name} is empty ({claim} claims need {name})",
        "{hid}: protocol.{name} đang trống (kết luận loại {claim} cần {name})",
    ),
    "protocol_field": (
        "{hid}: protocol.{name} is not a field of a {claim} protocol",
        "{hid}: protocol.{name} không phải là trường của quy trình loại {claim}",
    ),
    "protocol_after": (
        "{hid}: {columns} is measured after the outcome and cannot be an exposure or covariate "
        "of a causal claim",
        "{hid}: {columns} được đo sau kết quả và không thể là yếu tố nghiên cứu hay biến điều "
        "chỉnh của một kết luận nhân quả",
    ),
    "levels_unknown": (
        "{hid}: the levels of {variable} are not known yet; call show_levels with [{quoted}] "
        "first, then name a level of it in {field}",
        "{hid}: chưa biết các mức của {variable}; hãy gọi show_levels với [{quoted}] trước, rồi "
        "nêu một mức của nó trong {field}",
    ),
    "label_absent": (
        "{hid}: {field} {absent} is not a level of {variable}; its levels are {levels}",
        "{hid}: {field} {absent} không phải là một mức của {variable}; các mức của nó là {levels}",
    ),
    "exposure_levels_unknown": (
        "{hid}: family {family} needs a known number of exposure levels; call show_levels with "
        "[{quoted}] first",
        "{hid}: họ {family} cần biết số mức của yếu tố nghiên cứu; hãy gọi show_levels với "
        "[{quoted}] trước",
    ),
    "population_filters_empty": (
        "{hid}: the row filters on {column} keep no row together, because every filter holds at "
        "once; give one filter that lists every level or the range to keep",
        "{hid}: các bộ lọc dòng trên {column} cộng lại không giữ dòng nào, vì mọi bộ lọc cùng "
        "áp dụng; hãy dùng một bộ lọc liệt kê đủ các mức hoặc khoảng cần giữ",
    ),
    "exposure_levels_dropped": (
        "{hid}: the population filter on {exposure} drops {dropped}, which the contrast "
        "compares; keep the reference and comparison levels ({kept} are kept now)",
        "{hid}: bộ lọc dòng theo {exposure} bỏ {dropped}, mà phép so sánh cần; hãy giữ mức "
        "tham chiếu và mức so sánh (hiện giữ {kept})",
    ),
    "exposure_levels_two": (
        "{hid}: family {family} compares two exposure levels, but {exposure} keeps {count} "
        "({kept}); keep the estimand's two contrast levels with a population filter on "
        "{exposure}",
        "{hid}: họ {family} so hai mức của yếu tố nghiên cứu, nhưng {exposure} giữ {count} "
        "({kept}); hãy giữ hai mức so sánh của đại lượng bằng một bộ lọc dòng theo {exposure}",
    ),
    "exposure_levels_many": (
        "{hid}: family {family} compares three or more exposure levels, but {exposure} keeps "
        "{count}; use a two-group family or keep more levels",
        "{hid}: họ {family} so ba mức trở lên của yếu tố nghiên cứu, nhưng {exposure} giữ "
        "{count}; hãy dùng họ so hai nhóm hoặc giữ thêm mức",
    ),
    "family_misfit": (
        "{hid}: family {family} does not fit the measurement level of its outcome and exposure; "
        "the families that fit are {allowed}{hint}",
        "{hid}: họ {family} không hợp với mức đo của kết quả và yếu tố nghiên cứu; các họ phù "
        "hợp là {allowed}{hint}",
    ),
    "family_misfit_score": (
        "; {name} has measure {measure}: to analyse it as a score add the transform {transform} "
        "and use {name}_score as outcome",
        "; {name} có mức đo {measure}: để phân tích nó như một điểm số, hãy thêm phép biến đổi "
        "{transform} và dùng {name}_score làm kết quả",
    ),
    "derived_source": (
        "{hid}: the {kind} transform into {into} reads {name}, which is {why}; a derived column "
        "is made from columns of the data that are numbers",
        "{hid}: phép biến đổi {kind} thành {into} đọc {name}, mà {why}; một cột dẫn xuất được "
        "tạo từ các cột của dữ liệu là số",
    ),
    "derived_name_taken": (
        "{hid}: the {kind} transform writes {into}, but the data already has a column of that "
        "name; give the derived column a new name",
        "{hid}: phép biến đổi {kind} ghi ra {into}, nhưng dữ liệu đã có cột tên đó; hãy đặt tên "
        "mới cho cột dẫn xuất",
    ),
    "word_scales": (
        "{hid}: {name} has word labels ({words}{more}); {kind} needs labels that are numbers; "
        "use a family that takes an ordinal outcome (ordinal_regression, log_odds_ratio) and "
        "define the estimand with that measure",
        "{hid}: {name} có nhãn là chữ ({words}{more}); {kind} cần nhãn là số; hãy dùng họ nhận "
        "kết quả có thứ tự (ordinal_regression, log_odds_ratio) và định nghĩa đại lượng bằng "
        "thước đo đó",
    ),
    "variables_unknown": (
        "{hid}: these variables are not in the dictionary: {names}",
        "{hid}: các biến này không có trong từ điển dữ liệu: {names}",
    ),
    "covariates_repeat": (
        "{hid}: covariates repeat the outcome or exposure: {names}",
        "{hid}: các biến điều chỉnh lặp lại kết quả hoặc yếu tố nghiên cứu: {names}",
    ),
    "covariates_renamed": (
        "{hid}: covariates include {names}, which a transform renames into the outcome or "
        "exposure; it is that column under its own name, so it cannot adjust the estimate: take "
        "it out of covariates",
        "{hid}: các biến điều chỉnh có {names}, mà một phép biến đổi đổi tên thành kết quả hoặc "
        "yếu tố nghiên cứu; nó chính là cột đó dưới tên riêng, nên không thể điều chỉnh ước "
        "lượng: hãy bỏ nó khỏi các biến điều chỉnh",
    ),
    "family_ignores": (
        "{hid}: family {family} ignores covariates; use a family that adjusts ({adjusting}) or "
        "leave covariates empty",
        "{hid}: họ {family} bỏ qua các biến điều chỉnh; hãy dùng họ có điều chỉnh ({adjusting}) "
        "hoặc để trống các biến điều chỉnh",
    ),
    "filter_on_outcome": (
        "{hid}: a population filter on {names} selects rows by the outcome; remove it. The "
        "program needs no filter on its outcome: the plan states a snapshot requirement on an "
        "outcome as a limitation by itself",
        "{hid}: bộ lọc dòng theo {names} chọn dòng theo kết quả; hãy bỏ nó. Chương trình không "
        "cần lọc theo kết quả của nó: kế hoạch tự nêu yêu cầu của bản chụp về một kết quả như "
        "một giới hạn",
    ),
    "reference_mismatch": (
        "{hid}: reference_level {reference} is not the estimand's reference {expected}",
        "{hid}: reference_level {reference} không phải là mức tham chiếu {expected} của đại lượng",
    ),
    "exposure_mismatch": (
        "{hid}: the program's exposure is not the estimand's exposure",
        "{hid}: yếu tố nghiên cứu của chương trình không phải của đại lượng",
    ),
    "outcome_mismatch": (
        "{hid}: the program's outcome is not the estimand's outcome",
        "{hid}: kết quả của chương trình không phải của đại lượng",
    ),
    "log_missing": (
        "{hid}: the estimand takes the log of the outcome; add a log transform",
        "{hid}: đại lượng lấy log của kết quả; hãy thêm phép biến đổi log",
    ),
    "snapshot_requires": (
        "{hid}: the snapshot requires for {column}: {what}; add a population filter on {column}",
        "{hid}: bản chụp yêu cầu với {column}: {what}; hãy thêm bộ lọc dòng theo {column}",
    ),
    "population_requires": (
        "{hid}: the question map of the snapshot sets the population ({requirement}) through "
        "{column}; add a population filter on {column} that keeps the levels the population "
        "names (show_levels lists them)",
        "{hid}: bản đồ câu hỏi của bản chụp đặt tổng thể ({requirement}) qua {column}; hãy thêm "
        "bộ lọc dòng theo {column} giữ các mức mà tổng thể nêu (show_levels liệt kê chúng)",
    ),
    "fallback_same": (
        "{hid}: a fallback names the program's own family {family}, which would fit the same "
        "model again; name another family or leave the fallback out",
        "{hid}: một phương án dự phòng nêu chính họ {family} của chương trình, sẽ khớp lại cùng "
        "mô hình; hãy nêu họ khác hoặc bỏ phương án dự phòng",
    ),
    "fallback_missing": (
        "{hid}: {family} can fail to converge; declare a not_converged fallback using one of "
        "{others}",
        "{hid}: {family} có thể không hội tụ; hãy khai báo phương án dự phòng not_converged dùng "
        "một trong {others}",
    ),
    "measure_mismatch": (
        "{hid}: family {family} estimates {got} ({unit}), but the estimand's effect_measure is "
        "{wanted}; the families that produce {wanted} are {producing} (for this hypothesis: "
        "{ways}); use one of them, or define the estimand again with the effect measure of "
        "{family}",
        "{hid}: họ {family} ước lượng {got} ({unit}), nhưng effect_measure của đại lượng là "
        "{wanted}; các họ cho ra {wanted} là {producing} (với giả thuyết này: {ways}); hãy dùng "
        "một trong số đó, hoặc định nghĩa lại đại lượng với effect_measure của {family}",
    ),
    "covariate_constant": (
        "{hid}: covariate {name} has one value after the population filter on {name}, so it "
        "adjusts for nothing. Remove it from the covariates: the filter already holds it fixed, "
        "and the adjustment set of a causal claim may keep it",
        "{hid}: biến điều chỉnh {name} chỉ còn một giá trị sau bộ lọc dòng theo {name}, nên nó "
        "không điều chỉnh gì. Hãy bỏ nó khỏi các biến điều chỉnh: bộ lọc đã giữ nó cố định, và "
        "bộ điều chỉnh của một kết luận nhân quả có thể giữ nút đó",
    ),
    "reference_needed": (
        "{hid}: family {family} compares the levels of a categorical exposure and needs "
        "reference_level; {use}",
        "{hid}: họ {family} so các mức của yếu tố phân loại và cần reference_level; {use}",
    ),
    "reference_use_contrast": (
        "set reference_level to {level}, the estimand's reference level",
        "đặt reference_level là {level}, mức tham chiếu của đại lượng",
    ),
    "reference_use_name": ("name the reference level", "hãy nêu mức tham chiếu"),
    "event_needed": (
        "{hid}: family {family} needs event_level; {use}",
        "{hid}: họ {family} cần event_level; {use}",
    ),
    "event_use_binarized": (
        'the outcome is binarized, so set event_level to "1"',
        'kết quả đã được nhị phân hóa, nên đặt event_level là "1"',
    ),
    "event_use_label": (
        "set event_level to the outcome label that counts as the event",
        "đặt event_level là nhãn của kết quả được tính là biến cố",
    ),
    "event_binarized_one": (
        '{hid}: the binarize transform makes the outcome labels "0" and "1", so event_level '
        'must be "1", not {got}',
        '{hid}: phép nhị phân hóa làm nhãn kết quả thành "0" và "1", nên event_level phải là '
        '"1", không phải {got}',
    ),
    "relabelled": (
        "{hid}: the {kind} transform rewrites the labels of {exposure}, so the estimand's "
        "contrast ({reference}, {compared}) is no longer a level of it; remove the transform and "
        "keep the two contrast levels with a population filter on {exposure}",
        "{hid}: phép biến đổi {kind} viết lại nhãn của {exposure}, nên cặp so sánh của đại lượng "
        "({reference}, {compared}) không còn là mức của nó; hãy bỏ phép biến đổi và giữ hai mức "
        "so sánh bằng một bộ lọc dòng theo {exposure}",
    ),
    "unit_mixed": (
        "{hid}: {column} looks recorded in another unit where {by} is {levels}, so its values "
        "are not comparable across rows. Add a population filter on {by} with levels that leave "
        "those rows out (show_levels lists them); a covariate on {by} does not fix a slope. If "
        "the researcher typed a refusal in this stage that asks to keep those rows, pass "
        'waived_units with {{name: "{column}", reason}} quoting their words',
        "{hid}: {column} có vẻ được ghi theo một đơn vị khác ở nơi {by} là {levels}, nên giá trị "
        "của nó không so sánh được giữa các dòng. Hãy thêm bộ lọc dòng theo {by} với các mức loại "
        "những dòng đó ra (show_levels liệt kê chúng); một biến điều chỉnh theo {by} không sửa "
        "được độ dốc. Nếu người nghiên cứu đã gõ ở bước này một lời từ chối yêu cầu giữ những "
        'dòng đó, hãy truyền waived_units với {{name: "{column}", reason}} trích lời của họ',
    ),
    "cluster_needed": (
        "{hid}: the rows repeat the units of {column}, and the {role} {name} does not cluster "
        "its standard errors by them; use one of {clustering}",
        "{hid}: các dòng lặp lại các đơn vị của {column}, và {role} {name} không gom sai số "
        "chuẩn theo chúng; hãy dùng một trong {clustering}",
    ),
    "without_none": (
        "It adjusts for no column, so the adjustment is not the cause.",
        "Nó không điều chỉnh theo cột nào, nên việc điều chỉnh không phải là nguyên nhân.",
    ),
    "without_no_help": (
        "Leaving out any one adjustment column does not make it compute; set_adjustment can try "
        "a smaller set.",
        "Bỏ bất kỳ một cột điều chỉnh nào cũng không làm nó tính được; set_adjustment có thể thử "
        "một bộ nhỏ hơn.",
    ),
    "without_helps": (
        "It computes when the adjustment leaves out {helps} (one at a time); set_adjustment "
        "changes the adjustment, and a rival whose column is left out stays open.",
        "Nó tính được khi phần điều chỉnh bỏ {helps} (từng cột một); set_adjustment đổi phần điều "
        "chỉnh, và một giả thuyết đối thủ có cột bị bỏ vẫn còn mở.",
    ),
    "aside_line": (
        "{hid} ({statement}) is set aside: {reason}",
        "{hid} ({statement}) bị gác lại: {reason}",
    ),
    "aside_line_primary": (
        "{hid} ({statement}) is set aside: {reason} It was the primary; the new primary is {new}.",
        "{hid} ({statement}) bị gác lại: {reason} Nó từng là giả thuyết chính; giả thuyết chính "
        "mới là {new}.",
    ),
    "aside_gap": (
        "hypothesis {hid} ({statement}) is set aside: {reason}",
        "giả thuyết {hid} ({statement}) bị gác lại: {reason}",
    ),
    "aside_gap_primary": (
        "hypothesis {hid} ({statement}) is set aside: {reason} It was the primary; the new "
        "primary is {new}.",
        "giả thuyết {hid} ({statement}) bị gác lại: {reason} Nó từng là giả thuyết chính; giả "
        "thuyết chính mới là {new}.",
    ),
    # ``ground_words`` of the contract package writes these; the contract cannot reach the catalog
    "ground_researcher": ('you said so: "{reason}"', 'bạn đã nói vậy: "{reason}"'),
    "ground_researcher_bare": ("you said so", "bạn đã nói vậy"),
    "ground_document": (
        'a document of this run says "{sentence}"; an independent reading agrees',
        'một tài liệu của lượt chạy này nói "{sentence}"; một lần đọc độc lập đồng ý',
    ),
    "ground_agent": (
        "the assistant said so, based on: {reason}",
        "trợ lý nói vậy, dựa trên: {reason}",
    ),
    "ground_agent_bare": ("the assistant said so", "trợ lý nói vậy"),
    "ground_check": (
        "an automatic check said so, based on: {reason}",
        "một phép kiểm tự động nói vậy, dựa trên: {reason}",
    ),
    "ground_check_bare": ("an automatic check said so", "một phép kiểm tự động nói vậy"),
}

#: The words the contract gives a state in a reason text (``PLAIN_WORDS``), as they stand there.
_CODES = {
    "no covariates to adjust for": "không có biến điều chỉnh",
    "usable, with limits": "dùng được, có giới hạn",
    "a column has too many levels to compare": "một cột có quá nhiều mức để so sánh",
    "too few rows": "quá ít dòng",
    "the check could not run": "phép kiểm không chạy được",
    "a number could not be computed": "không tính được một con số",
}


def say(key: str, language: str | None = None, **parameters: object) -> str:
    """The text of ``key`` in ``language`` (the run's when none is given: ``vi``, else English)
    with its ``parameters``."""
    english, vietnamese = TEMPLATES[key]
    return (vietnamese if (language or run_language()) == "vi" else english).format(**parameters)


# the contract package writes the ground and reason words in English; only those are found again
add_templates("vi", [v for k, v in TEMPLATES.items() if k.startswith("ground_")])
add_words("vi", phrases=_CODES)

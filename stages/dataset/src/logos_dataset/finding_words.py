"""The sentences code writes from the data, in Vietnamese: the findings of the screening, the
limits of the table, what each pair of variables can carry, and why the rows were split as they
were.

Each template is the English text a function writes, its ``{name}`` slots where the data goes,
and the same text in Vietnamese. The catalog (``add_templates``) finds the English text in a
published card and shows the second form, whatever the slots hold: a column name, a number, an id
or the student's own words, none of which is translated. A slot that ends in ``_n`` holds a number,
``_c`` a count that may read "some" when it was withheld, ``_w`` a word, and ``_item`` stops at the
next ``;``."""

from __future__ import annotations

import re
from collections.abc import Iterable
from itertools import combinations

from logos_dataset import impact
from logos_dataset.data import fitness as _fitness

Templates = list[tuple[str, str]]

_COUNT_SLOT = re.compile(r"\{(\w+_c)\}")
_SOME, _SOME_VI = "some", "một số"
_MORE_COLUMNS = [
    ("and {k_n} more columns", "và {k_n} cột khác"),
    ("and 1 more column", "và 1 cột khác"),
    ("and {k_n} more pairs", "và {k_n} cặp khác"),
]


def with_some(pairs: Iterable[tuple[str, str]]) -> Templates:
    """Each template, and the ones where a count that was withheld reads "some" (``{x_c}``)."""
    found: Templates = []
    for english, shown in pairs:
        names = list(dict.fromkeys(_COUNT_SLOT.findall(english)))
        for size in range(len(names), 0, -1):
            for chosen in combinations(names, size):
                en, vi = english, shown
                for name in chosen:
                    en = en.replace("{" + name + "}", _SOME)
                    vi = vi.replace("{" + name + "}", _SOME_VI)
                found.append((en, vi))
        found.append((english, shown))
    return found


def _by_role(wrap: str, shown: str) -> Templates:
    """The reasons that name which columns measure the exposure and the outcome, for up to three
    columns of each (``a``, ``a and b``, ``a and b and c``)."""
    found: Templates = []
    for exposed in range(4):
        for outcomes in range(4):
            if not exposed and not outcomes:
                continue
            parts_en, parts_vi = [], []
            for role, role_vi, count, tag in (
                ("exposure", "yếu tố nghiên cứu", exposed, "e"),
                ("outcome", "kết quả", outcomes, "o"),
            ):
                if not count:
                    continue
                slots = [f"{{{tag}{i}}}" for i in range(count)]
                verb = "measures" if count == 1 else "measure"
                parts_en.append(f"{' and '.join(slots)} {verb} the {role}")
                parts_vi.append(f"{' và '.join(slots)} đo lường {role_vi}")
            found.append(
                (wrap.format(", and ".join(parts_en)), shown.format(", còn ".join(parts_vi)))
            )
    return found


def _pairs_list(prefix_en: str, prefix_vi: str, suffix_en: str, suffix_vi: str) -> Templates:
    """The reason of the columns that move almost together: up to four pairs, then how many more."""
    found: Templates = []
    for count in range(1, 5):
        for more in (False, True):
            if more and count != 4:
                continue
            en = "; ".join(f"{{a{i}}} and {{b{i}}}" for i in range(count))
            vi = "; ".join(f"{{a{i}}} và {{b{i}}}" for i in range(count))
            if more:
                en += " and {k_n} more pairs"
                vi += " và {k_n} cặp khác"
            found.append((prefix_en + en + suffix_en, prefix_vi + vi + suffix_vi))
    return found


def _shifts_list() -> Templates:
    found: Templates = []
    for count in range(1, 5):
        for more in (False, True):
            if more and count != 4:
                continue
            en = "; ".join(f"{{a{i}}} where {{b{i}}} is {{l{i}}}" for i in range(count))
            vi = "; ".join(f"{{a{i}}} ở những dòng có {{b{i}}} là {{l{i}}}" for i in range(count))
            if more:
                en += " and {k_n} more columns"
                vi += " và {k_n} cột khác"
            found.append(
                (
                    "a column looks recorded in another unit in some rows: " + en + "; a value "
                    "from those rows is not comparable with the others until the unit is the same",
                    "một cột có vẻ được ghi theo đơn vị khác ở một số dòng: " + vi + "; giá trị "
                    "của những dòng đó không so sánh được với các dòng còn lại cho đến khi cùng "
                    "đơn vị",
                )
            )
    return found


_ZERO_READINGS: Templates = [
    (
        "You read them as real scores: a result about {o} counts those rows.",
        "Bạn đọc chúng là điểm thật: kết quả về {o} tính cả những dòng đó.",
    ),
    (
        "You read them as missing: the table keeps them, but the main analysis of {o} leaves "
        "those rows out and a second analysis reads them back in.",
        "Bạn đọc chúng là giá trị thiếu: bảng vẫn giữ chúng, nhưng phân tích chính của {o} bỏ "
        "những dòng đó ra và một phân tích thứ hai đọc chúng trở lại.",
    ),
    (
        "Nothing is recoded: until you say, a result about {o} counts those rows as real zeros.",
        "Không có gì bị mã hóa lại: cho đến khi bạn nói, kết quả về {o} tính những dòng đó là "
        "số 0 thật.",
    ),
]

FINDINGS: Templates = [
    (
        "{c} is empty on {n_c} of {t_c} rows ({share}): an analysis of it reads only the rows "
        "that answered.",
        "{c} để trống ở {n_c} trong {t_c} dòng ({share}): một phân tích về cột này chỉ đọc "
        "các dòng đã trả lời.",
    ),
    (
        "{c} is tied so closely to {o} that it may be another form of it or be known only after "
        "it: check this before using it to explain {o}.",
        "{c} gắn chặt với {o} đến mức nó có thể là một dạng khác của {o} hoặc chỉ biết được sau "
        "{o}: hãy kiểm tra điều này trước khi dùng nó để giải thích {o}.",
    ),
    (
        "{o} is 0 on {n_c} of {t_c} rows of the exploration part (the rest stays sealed until "
        "the lock) where {c}, measured earlier, is above 0: a 0 may mean a missing value (no "
        "measure was taken) and not the lowest score. Is a 0 of {o} a real value?",
        "{o} bằng 0 ở {n_c} trong {t_c} dòng của phần khám phá (phần còn lại vẫn niêm phong "
        "đến khi khóa) nơi {c}, đo trước đó, lớn hơn 0: số 0 có thể là giá trị thiếu (không "
        "đo được) chứ không phải điểm thấp nhất. Số 0 của {o} có phải giá trị thật không?",
    ),
    *_ZERO_READINGS,
    (
        "{c} is closely linked to {o}, and nobody has confirmed that it was fixed before {o}: "
        "it may have been recorded after it. Do not take it for an exposure of {o} until the "
        "time order is confirmed.",
        "{c} liên quan chặt với {o}, và chưa ai xác nhận rằng nó được xác định trước {o}: nó có "
        "thể được ghi sau {o}. Đừng coi nó là yếu tố nghiên cứu của {o} cho đến khi thứ tự "
        "thời gian được xác nhận.",
    ),
    (
        "{names} are empty together on {n_c} of {t_c} rows ({share}) and no other of these "
        "columns is: those rows skipped the same set of answers.",
        "{names} cùng để trống ở {n_c} trong {t_c} dòng ({share}) và không cột nào khác trong "
        "số này trống: những dòng đó bỏ qua cùng một nhóm câu trả lời.",
    ),
    (
        "{names} are empty on largely the same rows ({a_c} rows are empty in all of them, {b_c} "
        "in at least one): read them as one gap, such as one block of a form that some people "
        "skipped.",
        "{names} trống ở phần lớn cùng các dòng ({a_c} dòng trống ở tất cả, {b_c} dòng trống ở "
        "ít nhất một cột): hãy đọc chúng như một khoảng trống chung, chẳng hạn một khối của "
        "biểu mẫu mà một số người đã bỏ qua.",
    ),
    (
        "The empty cells of {names} do not look as if they fell completely at random (Little's "
        "test, {p}): which rows are empty depends on something, so leaving them out can bias an "
        "analysis.",
        "Các ô trống của {names} không giống như rơi hoàn toàn ngẫu nhiên (kiểm định Little, "
        "{p}): dòng nào trống phụ thuộc vào một điều gì đó, nên bỏ chúng đi có thể làm lệch "
        "phân tích.",
    ),
    (
        "{c} is empty on {n_c} of {t_c} rows, and {by} tell those rows from the others (AUC "
        "{v}): its empty cells do not fall at random, so leaving those rows out can bias an "
        "analysis.",
        "{c} trống ở {n_c} trong {t_c} dòng, và {by} phân biệt được những dòng đó với các dòng "
        "khác (AUC {v}): các ô trống của nó không rơi ngẫu nhiên, nên bỏ những dòng đó đi có "
        "thể làm lệch phân tích.",
    ),
    (
        "No row whose {by} is {levels} has a value of {c}: those rows ({n_c}) are {share} of "
        "its {m_c} empty cells. The table shows only that they are empty; the researcher says "
        "whether those people were not asked.",
        "Không dòng nào có {by} là {levels} có giá trị của {c}: những dòng đó ({n_c}) chiếm "
        "{share} trong {m_c} ô trống của nó. Bảng chỉ cho thấy chúng trống; người nghiên cứu "
        "nói những người đó có bị bỏ qua câu hỏi hay không.",
    ),
    (
        "{n_c} of {t_c} rows ({share}) have nothing from around {c} to the end of the file, as "
        "if those people left the form early. The order of the file is only a guess at the "
        "order of the questions, so check it against the questionnaire.",
        "{n_c} trong {t_c} dòng ({share}) không có gì từ khoảng {c} đến cuối tệp, như thể những "
        "người đó rời biểu mẫu sớm. Thứ tự trong tệp chỉ là phỏng đoán về thứ tự các câu hỏi, "
        "nên hãy đối chiếu với bảng hỏi.",
    ),
    (
        "{c} is empty on {n_c} of {t_c} rows; one kind of empty cell holds too few rows, so the "
        "kinds are not shown.",
        "{c} trống ở {n_c} trong {t_c} dòng; một loại ô trống có quá ít dòng, nên các loại "
        "không được hiển thị.",
    ),
    (
        "{c} is empty on {n_c} of {t_c} rows: {a_n} at levels of another column where no row "
        "has a value, {b_n} on rows that stopped before it, and {d_n} on rows that went on and "
        "left it blank.",
        "{c} trống ở {n_c} trong {t_c} dòng: {a_n} ở các mức của một cột khác mà không dòng nào "
        "có giá trị, {b_n} ở các dòng dừng trước cột này, và {d_n} ở các dòng vẫn tiếp tục "
        "nhưng để trống cột này.",
    ),
    (
        "The rows with {o} ({a_c}) and the rows without it ({b_c}) differ in {c} (effect {v} on "
        "the scale of a correlation): a result about {o} describes the people who answered it.",
        "Các dòng có {o} ({a_c}) và các dòng không có ({b_c}) khác nhau ở {c} (hiệu ứng {v} "
        "theo thang của hệ số tương quan): kết quả về {o} mô tả những người đã trả lời nó.",
    ),
    (
        "{c} is 0 on {n_c} of {t_c} rows ({share}), more than its other values suggest: a 0 may "
        "mean something different from a small amount.",
        "{c} bằng 0 ở {n_c} trong {t_c} dòng ({share}), nhiều hơn các giá trị khác gợi ý: số 0 "
        "có thể mang nghĩa khác với một lượng nhỏ.",
    ),
    (
        "{c} is 0 on {n_c} of {t_c} rows ({share}); an outcome is reported with its zeros "
        "whatever the share, so this is no defect: a 0 may mean something different from a "
        "small amount.",
        "{c} bằng 0 ở {n_c} trong {t_c} dòng ({share}); một kết quả luôn được báo cáo cùng các "
        "số 0 của nó dù tỷ lệ bao nhiêu, nên đây không phải khuyết điểm: số 0 có thể mang nghĩa "
        "khác với một lượng nhỏ.",
    ),
    (
        "{share} of the rows of {c} ({n_c} of {t_c} rows) sit at its lowest value: the scale "
        "cannot show differences beyond that end.",
        "{share} số dòng của {c} ({n_c} trong {t_c} dòng) nằm ở giá trị thấp nhất của nó: thang "
        "đo không thể cho thấy khác biệt vượt quá đầu đó.",
    ),
    (
        "{share} of the rows of {c} ({n_c} of {t_c} rows) sit at its highest value: the scale "
        "cannot show differences beyond that end.",
        "{share} số dòng của {c} ({n_c} trong {t_c} dòng) nằm ở giá trị cao nhất của nó: thang "
        "đo không thể cho thấy khác biệt vượt quá đầu đó.",
    ),
    (
        "An outcome is reported at each end it holds whatever the share, so a share this small "
        "is no defect on its own.",
        "Một kết quả luôn được báo cáo ở mỗi đầu thang mà nó có dù tỷ lệ bao nhiêu, nên một tỷ "
        "lệ nhỏ như thế tự nó không phải khuyết điểm.",
    ),
    (
        "{c} ends in 0 or 5 far more often than chance on {n_c} of {t_c} rows (Whipple index "
        "{v}): people likely rounded it, so it is less exact than it looks.",
        "{c} kết thúc bằng 0 hoặc 5 nhiều hơn hẳn mức ngẫu nhiên ở {n_c} trong {t_c} dòng (chỉ "
        "số Whipple {v}): người trả lời nhiều khả năng đã làm tròn, nên nó kém chính xác hơn vẻ "
        "ngoài.",
    ),
    (
        "The rarer of the two values of {c} holds {n_c} of {t_c} rows ({share}): an analysis "
        "has few cases of it to learn from.",
        "Giá trị hiếm hơn trong hai giá trị của {c} có {n_c} trong {t_c} dòng ({share}): phân "
        "tích có ít trường hợp của nó để học.",
    ),
    (
        "{a_n} of the {b_n} answers of {c} are given by very few rows ({n_c} of {t_c} rows in "
        "all): those answers cannot be compared reliably.",
        "{a_n} trong {b_n} câu trả lời của {c} chỉ do rất ít dòng đưa ra ({n_c} trong {t_c} dòng "
        "tính chung): những câu trả lời đó không thể so sánh một cách tin cậy.",
    ),
    (
        "{c} holds an infinite number on {n_c} of {t_c} rows: these cells are read as empty.",
        "{c} có số vô hạn ở {n_c} trong {t_c} dòng: những ô này được đọc là ô trống.",
    ),
    (
        "{c} mixes numbers and words: the rarer kind is on {n_c} of {t_c} rows ({share}), and "
        "those cells may be read as empty.",
        "{c} trộn lẫn số và chữ: loại hiếm hơn nằm ở {n_c} trong {t_c} dòng ({share}), và những "
        "ô đó có thể bị đọc là ô trống.",
    ),
    (
        "{c} has cells with control characters or unusually long text ({share} of its {t_c} "
        "rows): check how the file was made.",
        "{c} có các ô chứa ký tự điều khiển hoặc văn bản dài bất thường ({share} trong {t_c} "
        "dòng của nó): hãy kiểm tra cách tệp được tạo ra.",
    ),
    (
        "Rows with the same value of {g} ({n_c} values) are alike on {names} (intraclass "
        "correlation up to {v}): such rows are not independent, so an analysis that treats them "
        "as independent is too sure of itself.",
        "Các dòng có cùng giá trị của {g} ({n_c} giá trị) giống nhau ở {names} (tương quan nội "
        "lớp tối đa {v}): những dòng như vậy không độc lập, nên phân tích coi chúng là độc lập "
        "sẽ quá tự tin.",
    ),
    (
        "{c} changes along {by} (Kolmogorov-Smirnov distance {v}): what was measured or who "
        "answered may have changed while the data were collected.",
        "{c} thay đổi theo {by} (khoảng cách Kolmogorov-Smirnov {v}): điều được đo hoặc người "
        "trả lời có thể đã thay đổi trong lúc thu thập dữ liệu.",
    ),
    (
        "{c} changes from the start to the end of the file (Kolmogorov-Smirnov distance {v}): "
        "what was measured or who answered may have changed while the data were collected.",
        "{c} thay đổi từ đầu đến cuối tệp (khoảng cách Kolmogorov-Smirnov {v}): điều được đo "
        "hoặc người trả lời có thể đã thay đổi trong lúc thu thập dữ liệu.",
    ),
    (
        "The other numeric columns almost reproduce {names} (variance inflation up to {v}): a "
        "model that uses them together cannot tell their effects apart.",
        "Các cột số khác gần như tái tạo {names} (độ phóng đại phương sai tối đa {v}): một mô "
        "hình dùng chúng cùng nhau không thể tách riêng tác động của từng cột.",
    ),
    (
        "On {n_c} of {t_c} rows ({share}), {names} nearly decide {x}: for those rows the table "
        "holds almost no comparison between its values.",
        "Ở {n_c} trong {t_c} dòng ({share}), {names} gần như quyết định {x}: với những dòng đó "
        "bảng gần như không có phép so sánh nào giữa các giá trị của nó.",
    ),
    ("p below {x_n}", "p nhỏ hơn {x_n}"),
    *_MORE_COLUMNS,
]

#: What a finding means for the research, by check: the same keys as ``impact.CONSEQUENCES``.
_CONSEQUENCES_VI = {
    "cluster_icc": "Các dòng cùng một đơn vị giống nhau: thiết kế cần sai số chuẩn tính đến các "
    "đơn vị, và kết quả không đại diện cho những người độc lập.",
    "leakage": "Một giả thuyết giải thích kết quả bằng cột này có thể chỉ nhắc lại chính kết "
    "quả: hãy làm rõ cách đo từng cột trước khi coi nó là nguyên nhân.",
    "order_unconfirmed": "Một giả thuyết về nguyên nhân cần biết cái nào đến trước: cho đến khi "
    "bạn xác nhận thứ tự thời gian của cột này và kết quả, nó vẫn là một giới hạn.",
    "positivity": "Một số người trong dữ liệu hầu như không bao giờ có một mức của yếu tố nghiên "
    "cứu, nên thiết kế chỉ so sánh được những người có thể thuộc mức nào cũng được.",
    "little_mcar": "Các câu trả lời thiếu không ngẫu nhiên: kết luận dựa trên những người đã trả "
    "lời và có thể không đúng với những người không trả lời.",
    "missing_model": "Có thể biết ai để trống một ô từ các cột khác: kết luận có thể không đúng "
    "với những người không trả lời.",
    "gated_missing": "Các ô trống theo cấu trúc của bảng hỏi: những người chưa từng được hỏi "
    "không phải dữ liệu thiếu, và câu hỏi nói về những người còn lại.",
    "floor_ceiling": "Nhiều câu trả lời nằm ở một đầu của thang: khác biệt giữa các nhóm ở đầu "
    "đó bị che khuất, và một mô hình cho thang đo phù hợp với cột này hơn trung bình thường.",
    "near_copy": "Hai cột nói gần như cùng một điều: dùng cả hai làm nguyên nhân riêng sẽ đếm "
    "một sự việc hai lần.",
    "scale_shift": "Một số dòng có thể dùng đơn vị khác: kết luận trên các dòng so sánh những "
    "lượng không cùng loại cho đến khi đơn vị được thống nhất.",
    "unit_break": "Đơn vị của một cột đổi dọc theo một cột khác: kết luận trên cột đó so sánh "
    "những lượng không cùng loại.",
    "mixed_unit": "Các lượng được tính bằng nhiều loại tiền hoặc đơn vị: chúng không so sánh được "
    "cho đến khi được quy đổi.",
}
CONSEQUENCES: Templates = [(impact.CONSEQUENCES[key], vi) for key, vi in _CONSEQUENCES_VI.items()]

_CLUSTERED_VI = (
    "các hồi quy tuyến tính và logistic gom sai số chuẩn theo đơn vị, nên khoảng tin cậy của "
    "chúng tính đến việc lặp; các họ mô hình khác coi các dòng là độc lập, nên khoảng tin cậy "
    "có thể quá hẹp, và một cột thay đổi trong cùng một đơn vị không được mô hình hóa như thay "
    "đổi theo thời gian; hãy giữ một dòng cho mỗi đơn vị hoặc đọc những kết quả đó thận trọng"
)

_UNCLUSTERED_VI = (
    "không cột nào có đủ đơn vị cho sai số chuẩn theo cụm, nên mọi phương pháp coi các dòng là "
    "độc lập và khoảng tin cậy của chúng có thể quá hẹp; hãy đọc những kết quả đó thận trọng"
)

_LIMITS: Templates = [
    (
        "no column covers the exposure and outcome",
        "không cột nào bao phủ yếu tố nghiên cứu và kết quả",
    ),
    ("no column covers the exposure", "không cột nào bao phủ yếu tố nghiên cứu"),
    ("no column covers the outcome", "không cột nào bao phủ kết quả"),
    (
        "{s} of {n_n} rows are complete on the question's columns, fewer than {m_n}: two groups "
        "cannot each hold the {k_n} rows a count or a summary needs before it may leave the data "
        "host, so nothing about the question can be shown",
        "{s} trong {n_n} dòng đầy đủ ở các cột của câu hỏi, ít hơn {m_n}: hai nhóm không thể mỗi "
        "nhóm có {k_n} dòng mà một số đếm hoặc một bản tóm tắt cần trước khi được rời khỏi nơi "
        "giữ dữ liệu, nên không thể hiển thị gì về câu hỏi",
    ),
    (
        "{s} of {n_n} rows are complete on the question's columns, under the {m_n} from which a "
        "split with a reserve pays: the exploration part of {e_n} is kept and the confirmation "
        "part of about {k_n} rows detects a standardised difference of {d_n} or more ({g}, alpha "
        "{a_n}, power {p_n}), so a confirmation here is weak",
        "{s} trong {n_n} dòng đầy đủ ở các cột của câu hỏi, dưới {m_n} dòng mà từ đó việc chia có "
        "phần dự trữ mới đáng: phần khám phá {e_n} được giữ lại và phần xác nhận khoảng {k_n} dòng "
        "chỉ phát hiện được chênh lệch chuẩn hóa từ {d_n} trở lên ({g}, alpha {a_n}, power "
        "{p_n}), nên việc xác nhận ở đây yếu",
    ),
    (
        "Row use: on all complete rows the weakest comparison detects a standardised difference "
        "of {a_n} or more; on the confirmation share ({s_n}% of them) only {d_n} or more. The "
        "table is small: explore, and say plainly that a confirmation here is weak.",
        "Cách dùng các dòng: trên mọi dòng đầy đủ, phép so sánh yếu nhất phát hiện được chênh "
        "lệch chuẩn hóa từ {a_n} trở lên; trên phần xác nhận ({s_n}% số dòng) chỉ từ {d_n} trở "
        "lên. Bảng nhỏ: hãy khám phá, và nói thẳng rằng việc xác nhận ở đây yếu.",
    ),
    (
        "Row use: on all complete rows the weakest comparison detects a standardised difference "
        "of {a_n} or more; on the confirmation share ({s_n}% of them) {d_n} or more. Keep the "
        "holdout: a confirmation stays possible.",
        "Cách dùng các dòng: trên mọi dòng đầy đủ, phép so sánh yếu nhất phát hiện được chênh "
        "lệch chuẩn hóa từ {a_n} trở lên; trên phần xác nhận ({s_n}% số dòng) từ {d_n} trở lên. "
        "Giữ phần đối chứng: vẫn có thể xác nhận.",
    ),
    (
        "the confirmation part keeps at least {n_n} rows, the rows one comparison of two equal "
        "groups needs",
        "phần xác nhận giữ ít nhất {n_n} dòng, số dòng một phép so sánh giữa hai nhóm bằng nhau "
        "cần",
    ),
    (
        "the confirmation part keeps at least {n_n} rows, the rows one comparison of groups of "
        "{a_w} and {b_w} rows needs",
        "phần xác nhận giữ ít nhất {n_n} dòng, số dòng một phép so sánh giữa các nhóm {a_w} và "
        "{b_w} dòng cần",
    ),
    (
        "a reserve would leave the confirmation part under {n_n} rows, the rows one comparison "
        "of two equal groups needs",
        "phần dự trữ sẽ để phần xác nhận dưới {n_n} dòng, số dòng một phép so sánh giữa hai "
        "nhóm bằng nhau cần",
    ),
    (
        "a reserve would leave the confirmation part under {n_n} rows, the rows one comparison "
        "of groups of {a_w} and {b_w} rows needs",
        "phần dự trữ sẽ để phần xác nhận dưới {n_n} dòng, số dòng một phép so sánh giữa các "
        "nhóm {a_w} và {b_w} dòng cần",
    ),
    (
        "; the parts are drawn once per unit of {u}, so no unit has rows in two parts, and a part "
        "holds about its share of the rows, not exactly",
        "; các phần được bốc một lần cho mỗi đơn vị của {u}, nên không đơn vị nào có dòng ở hai "
        "phần, và mỗi phần chỉ có số dòng xấp xỉ tỷ lệ của nó, không chính xác",
    ),
    (
        "the most units a column gives is {n_n}, and a part of {k_w} would hold under {m_n} of "
        "them",
        "cột có nhiều đơn vị nhất cho {n_n} đơn vị, và một phần của {k_w} sẽ có dưới {m_n} đơn "
        "vị trong số đó",
    ),
    (
        "; {c} looks like a grouping with only {n_n} values, too few to split by, so the rows "
        "are drawn one by one and the rows of one value can sit in two parts",
        "; {c} trông như một cách nhóm nhưng chỉ có {n_n} giá trị, quá ít để chia theo, nên các "
        "dòng được bốc từng dòng một và các dòng cùng một giá trị có thể nằm ở hai phần",
    ),
    (
        "{r}; the table is not split, so no part is held back",
        "{r}; bảng không được chia, nên không có phần nào được giữ lại",
    ),
    (
        "the rows kept for checking your claim are fewer than the {n_n} that the comparison "
        "needs, at the sizes of its groups, to find a small difference (0.2 standard deviations, "
        "the default), so it may miss a real difference of that size",
        "các dòng được giữ để kiểm tra khẳng định của bạn ít hơn {n_n} dòng mà phép so sánh cần, "
        "ở cỡ các nhóm của nó, để tìm ra một khác biệt nhỏ (0,2 độ lệch chuẩn, mặc định), nên "
        "nó có thể bỏ lỡ một khác biệt thật ở cỡ đó",
    ),
    (
        "the smallest difference those rows detect is {m} standard deviations (approximate, "
        "before the method is chosen)",
        "khác biệt nhỏ nhất mà những dòng đó phát hiện được là {m} độ lệch chuẩn (xấp xỉ, trước "
        "khi chọn phương pháp)",
    ),
    ("self-reported answers ({c})", "câu trả lời tự báo cáo ({c})"),
    ("self-reported answers", "câu trả lời tự báo cáo"),
    ("one cross-section", "một lát cắt ngang"),
    ("self-selected sample", "mẫu tự chọn"),
    ("convenience sample", "mẫu thuận tiện"),
    (
        "the source is a panel: rows of one unit are not independent; when the table has an id "
        "column that repeats, " + _fitness._CLUSTERED,
        "nguồn là dữ liệu bảng (panel): các dòng của cùng một đơn vị không độc lập; khi bảng có "
        "một cột mã lặp lại, " + _CLUSTERED_VI,
    ),
    (
        "the source is repeated cross-sections: rows of one unit are not independent; when the "
        "table has an id column that repeats, " + _fitness._CLUSTERED,
        "nguồn là các lát cắt ngang lặp lại: các dòng của cùng một đơn vị không độc lập; khi "
        "bảng có một cột mã lặp lại, " + _CLUSTERED_VI,
    ),
    (
        "rows repeat one unit: {u}, with a time column, so the table looks longitudinal; "
        + _fitness._CLUSTERED,
        "các dòng lặp lại một đơn vị: {u}, cùng một cột thời gian, nên bảng trông như dữ liệu "
        "theo dõi dọc; " + _CLUSTERED_VI,
    ),
    (
        "rows repeat one unit: {u}, so the table is in long or panel format; "
        + _fitness._CLUSTERED,
        "các dòng lặp lại một đơn vị: {u}, nên bảng ở dạng dài hoặc dạng bảng (panel); "
        + _CLUSTERED_VI,
    ),
    ("({k_n} units)", "({k_n} đơn vị)"),
    ("({k_n} groups)", "({k_n} nhóm)"),
    (
        "rows repeat one unit: {u}, with a time column, so the table looks longitudinal; "
        + _fitness._UNCLUSTERED,
        "các dòng lặp lại một đơn vị: {u}, cùng một cột thời gian, nên bảng trông như dữ liệu "
        "theo dõi dọc; " + _UNCLUSTERED_VI,
    ),
    (
        "rows repeat one unit: {u}, so the table is in long or panel format; "
        + _fitness._UNCLUSTERED,
        "các dòng lặp lại một đơn vị: {u}, nên bảng ở dạng dài hoặc dạng bảng (panel); "
        + _UNCLUSTERED_VI,
    ),
    (
        "rows fall into groups by {u}: the rows of one group share those values and may not be "
        "independent; " + _fitness._CLUSTERED,
        "các dòng chia thành nhóm theo {u}: các dòng của một nhóm có chung các giá trị đó và có "
        "thể không độc lập; " + _CLUSTERED_VI,
    ),
    (
        "rows fall into groups by {u}: the rows of one group share those values and may not be "
        "independent; " + _fitness._UNCLUSTERED,
        "các dòng chia thành nhóm theo {u}: các dòng của một nhóm có chung các giá trị đó và có "
        "thể không độc lập; " + _UNCLUSTERED_VI,
    ),
    (
        "the sample is stated as {s}, which would lift the limit on the larger set, but the "
        "researcher has not confirmed it, so the limit stays",
        "mẫu được nêu là {s}, điều có thể gỡ giới hạn về nhóm lớn hơn, nhưng người nghiên cứu "
        "chưa xác nhận, nên giới hạn vẫn còn",
    ),
    (
        "the answers are stated as measured by an instrument, which would lift the limit of "
        "self-reported answers, but the researcher has not confirmed it, so the limit stays",
        "các câu trả lời được nêu là đo bằng một công cụ, điều có thể gỡ giới hạn của câu trả "
        "lời tự báo cáo, nhưng người nghiên cứu chưa xác nhận, nên giới hạn vẫn còn",
    ),
    (
        "it is not shown that the sample stands for the larger set (sampling: {s}, represents: "
        "{r})",
        "chưa chứng tỏ được mẫu đại diện cho nhóm lớn hơn (chọn mẫu: {s}, đại diện: {r})",
    ),
    (
        "it is not shown that the sample stands for the larger set (sampling: not stated, "
        "represents: {r})",
        "chưa chứng tỏ được mẫu đại diện cho nhóm lớn hơn (chọn mẫu: chưa nêu, đại diện: {r})",
    ),
    (
        "it is not shown that the sample stands for the larger set (sampling: {s}, represents: "
        "not stated)",
        "chưa chứng tỏ được mẫu đại diện cho nhóm lớn hơn (chọn mẫu: {s}, đại diện: chưa nêu)",
    ),
    (
        "it is not shown that the sample stands for the larger set (sampling: not stated, "
        "represents: not stated)",
        "chưa chứng tỏ được mẫu đại diện cho nhóm lớn hơn (chọn mẫu: chưa nêu, đại diện: chưa nêu)",
    ),
    (
        "how the source was collected and sampled is stated but not confirmed by the "
        "researcher, so a statement that would lift a limit does not",
        "cách nguồn được thu thập và chọn mẫu đã được nêu nhưng người nghiên cứu chưa xác nhận, "
        "nên một phát biểu có thể gỡ giới hạn thì chưa gỡ được",
    ),
    (
        "the assistant reports that no column covers the exposure and outcome; you have not "
        "confirmed this, so the table is not rejected for it",
        "trợ lý báo rằng không cột nào bao phủ yếu tố nghiên cứu và kết quả; bạn chưa xác nhận "
        "điều này, nên bảng không bị loại vì nó",
    ),
    (
        "the assistant reports that no column covers the exposure; you have not confirmed this, "
        "so the table is not rejected for it",
        "trợ lý báo rằng không cột nào bao phủ yếu tố nghiên cứu; bạn chưa xác nhận điều này, "
        "nên bảng không bị loại vì nó",
    ),
    (
        "the assistant reports that no column covers the outcome; you have not confirmed this, "
        "so the table is not rejected for it",
        "trợ lý báo rằng không cột nào bao phủ kết quả; bạn chưa xác nhận điều này, nên bảng "
        "không bị loại vì nó",
    ),
    *_by_role("{} only approximately", "{} chỉ ở mức xấp xỉ"),
    *_by_role(
        "the assistant read that {}; you have not confirmed this yet",
        "trợ lý đọc rằng {}; bạn chưa xác nhận điều này",
    ),
    (
        "no column says who the question is about, so the result speaks for the whole table",
        "không cột nào nói câu hỏi nhắm đến ai, nên kết quả nói cho cả bảng",
    ),
    (
        "{c} only approximates who the question is about and no level of it is chosen, so the "
        "result speaks for every row of the table",
        "{c} chỉ xấp xỉ việc câu hỏi nhắm đến ai và chưa chọn mức nào của nó, nên kết quả nói "
        "cho mọi dòng của bảng",
    ),
    (
        "who the question is about is the assistant's reading of {c}; you have not confirmed "
        "it, so it narrows no claim yet",
        "việc câu hỏi nhắm đến ai là cách trợ lý đọc {c}; bạn chưa xác nhận, nên nó chưa thu hẹp "
        "khẳng định nào",
    ),
    ("a covariate has no column", "một biến điều chỉnh chưa có cột"),
    (
        "the analysis plan must follow a requirement recorded on {c}",
        "kế hoạch phân tích phải tuân theo một yêu cầu đã ghi trên {c}",
    ),
    (
        "the analysis plan must follow requirements recorded on {c}",
        "kế hoạch phân tích phải tuân theo các yêu cầu đã ghi trên {c}",
    ),
    (
        "{where}, and you read those 0s as missing: the table keeps them, but the main analysis "
        "of {o} leaves those rows out and a second analysis reads them back in",
        "{where}, và bạn đọc những số 0 đó là giá trị thiếu: bảng vẫn giữ chúng, nhưng phân tích "
        "chính của {o} bỏ những dòng đó ra và một phân tích thứ hai đọc chúng trở lại",
    ),
    (
        "{where}; nobody has said whether those 0s are real scores, so they stay as real 0s and "
        "the analysis of {o} is also run without them",
        "{where}; chưa ai nói những số 0 đó có phải điểm thật không, nên chúng vẫn là số 0 thật "
        "và phân tích của {o} cũng được chạy khi không có chúng",
    ),
    (
        "{c} is 0 on {n_c} of {t_c} rows of the exploration part where {a} and {b}, measured "
        "earlier, is above 0",
        "{c} bằng 0 ở {n_c} trong {t_c} dòng của phần khám phá nơi {a} và {b}, đo trước đó, "
        "lớn hơn 0",
    ),
    (
        "{c} is 0 on {n_c} of {t_c} rows of the exploration part where {a}, measured earlier, "
        "is above 0",
        "{c} bằng 0 ở {n_c} trong {t_c} dòng của phần khám phá nơi {a}, đo trước đó, lớn hơn 0",
    ),
    (
        "{c} is 0 on some rows of the exploration part where {a} and {b}, measured earlier, is "
        "above 0",
        "{c} bằng 0 ở một số dòng của phần khám phá nơi {a} và {b}, đo trước đó, lớn hơn 0",
    ),
    (
        "{c} is 0 on some rows of the exploration part where {a}, measured earlier, is above 0",
        "{c} bằng 0 ở một số dòng của phần khám phá nơi {a}, đo trước đó, lớn hơn 0",
    ),
    *_pairs_list(
        "these columns move almost together: ",
        "các cột này gần như di chuyển cùng nhau: ",
        "; one may be derived from the other or recorded after it, so it may be leakage; check "
        "how each is made before you use both",
        "; một cột có thể được suy ra từ cột kia hoặc được ghi sau nó, nên có thể là rò rỉ; hãy "
        "kiểm tra từng cột được tạo ra thế nào trước khi dùng cả hai",
    ),
    *_shifts_list(),
]

_PAIRS: Templates = [
    (
        "the screening has not run, so check {names} did not look at this pair",
        "việc rà soát chưa chạy, nên kiểm tra {names} chưa xem xét cặp này",
    ),
    (
        "the screening could not run: {r}, so check {names} did not look at this pair",
        "việc rà soát không chạy được: {r}, nên kiểm tra {names} chưa xem xét cặp này",
    ),
    (
        "check {k} could not judge this pair: {r_item}",
        "kiểm tra {k} không đánh giá được cặp này: {r_item}",
    ),
    (
        "{c} is a proxy for what the question asks",
        "{c} chỉ là biến đại diện cho điều câu hỏi hỏi",
    ),
    (
        "only a model said that {c} measures what the question asks; the researcher has not "
        "confirmed it",
        "chỉ có một mô hình nói rằng {c} đo điều câu hỏi hỏi; người nghiên cứu chưa xác nhận",
    ),
    (
        "check {k} reports a problem with {c_item}",
        "kiểm tra {k} báo có vấn đề với {c_item}",
    ),
    (
        "; {c} was recorded after {x}, so it is a possible mediator and not a column to adjust for",
        "; {c} được ghi sau {x}, nên nó có thể là biến trung gian chứ không phải cột để điều chỉnh",
    ),
    *[
        (
            f"{{o}} was recorded {tier} {{x}}{tail_en}",
            f"{{o}} được ghi {tier_vi} {{x}}{tail_vi}",
        )
        for tier, tier_vi in (
            ("before the exposure", "trước yếu tố nghiên cứu"),
            ("at the same time as the exposure", "cùng lúc với yếu tố nghiên cứu"),
            ("after the exposure", "sau yếu tố nghiên cứu"),
        )
        for tail_en, tail_vi in (
            (
                " by a proposal the researcher has not confirmed",
                " theo một đề xuất mà người nghiên cứu chưa xác nhận",
            ),
            (", as the researcher said", ", như người nghiên cứu đã nói"),
            (
                ", as the researcher said, so {x} is not shown to come first",
                ", như người nghiên cứu đã nói, nên chưa chứng tỏ {x} đến trước",
            ),
        )
    ],
    (
        "the time order of {x} and {o} is not confirmed by the researcher",
        "thứ tự thời gian của {x} và {o} chưa được người nghiên cứu xác nhận",
    ),
    (
        "; {x} is closely linked to {o} and may have been recorded after it, so it is not an "
        "exposure that was fixed first",
        "; {x} liên quan chặt với {o} và có thể được ghi sau {o}, nên nó không phải yếu tố "
        "nghiên cứu được xác định trước",
    ),
    (
        "fewer than {k_n} of {n_n} rows are not complete on the pair and its covariates",
        "ít hơn {k_n} trong {n_n} dòng chưa đầy đủ ở cặp biến và các biến điều chỉnh của nó",
    ),
    (
        "more than {k_n} of {n_n} rows are not complete on the pair and its covariates",
        "nhiều hơn {k_n} trong {n_n} dòng chưa đầy đủ ở cặp biến và các biến điều chỉnh của nó",
    ),
    (
        "{k_n} of {n_n} rows are not complete on the pair and its covariates",
        "{k_n} trong {n_n} dòng chưa đầy đủ ở cặp biến và các biến điều chỉnh của nó",
    ),
    (
        "most rows cannot answer this question: fewer than {k_n} of {n_n} rows are not complete "
        "on {x}, {o} and their covariates, so a result speaks only for the rows that are complete",
        "phần lớn các dòng không trả lời được câu hỏi này: ít hơn {k_n} trong {n_n} dòng chưa "
        "đầy đủ ở {x}, {o} và các biến điều chỉnh của chúng, nên kết quả chỉ nói cho các dòng "
        "đầy đủ",
    ),
    (
        "most rows cannot answer this question: more than {k_n} of {n_n} rows are not complete "
        "on {x}, {o} and their covariates, so a result speaks only for the rows that are complete",
        "phần lớn các dòng không trả lời được câu hỏi này: nhiều hơn {k_n} trong {n_n} dòng chưa "
        "đầy đủ ở {x}, {o} và các biến điều chỉnh của chúng, nên kết quả chỉ nói cho các dòng "
        "đầy đủ",
    ),
    (
        "most rows cannot answer this question: {k_n} of {n_n} rows are not complete on {x}, {o} "
        "and their covariates, so a result speaks only for the rows that are complete",
        "phần lớn các dòng không trả lời được câu hỏi này: {k_n} trong {n_n} dòng chưa đầy đủ ở "
        "{x}, {o} và các biến điều chỉnh của chúng, nên kết quả chỉ nói cho các dòng đầy đủ",
    ),
    (
        "{c}: a model reads its empty cells as follows: {t_item}",
        "{c}: một mô hình đọc các ô trống của nó như sau: {t_item}",
    ),
    (
        "{c}: the kinds of its empty cells hold too few rows to show",
        "{c}: các loại ô trống của nó có quá ít dòng để hiển thị",
    ),
    (
        "{c}: {a_n} at levels where no row has a value, {b_n} on rows that stopped before it, "
        "{d_n} left blank",
        "{c}: {a_n} ở các mức mà không dòng nào có giá trị, {b_n} ở các dòng dừng trước cột này, "
        "{d_n} để trống",
    ),
    (
        "other columns predict where {c_item} is empty",
        "các cột khác dự đoán được chỗ {c_item} để trống",
    ),
    (
        "Little's test of a set of numeric columns that includes {c} rejects that their cells "
        "are missing completely at random: it is one test of those columns together and does "
        "not say which column is to blame",
        "Kiểm định Little trên một nhóm cột số có {c} bác bỏ giả thuyết rằng các ô của chúng "
        "thiếu hoàn toàn ngẫu nhiên: đó là một kiểm định chung cho các cột đó và không nói cột "
        "nào gây ra",
    ),
    ("no count of complete rows is recorded", "chưa ghi số dòng đầy đủ nào"),
    (
        "no count of the information about {o} in the rows that confirm is recorded, so the "
        "pair stays descriptive",
        "chưa ghi số đếm thông tin về {o} trong các dòng xác nhận, nên cặp biến vẫn chỉ ở mức "
        "mô tả",
    ),
    (
        "{s} events per parameter of {x} and its covariates in the rows that confirm (about "
        "{p_n} parameters)",
        "{s} biến cố cho mỗi tham số của {x} và các biến điều chỉnh của nó trong các dòng xác "
        "nhận (khoảng {p_n} tham số)",
    ),
    (
        "{s} complete rows per parameter of {x} and its covariates in the rows that confirm "
        "(about {p_n} parameters)",
        "{s} dòng đầy đủ cho mỗi tham số của {x} và các biến điều chỉnh của nó trong các dòng "
        "xác nhận (khoảng {p_n} tham số)",
    ),
    ("at least {n_n} are wanted", "cần ít nhất {n_n}"),
    (
        "the weakest comparison of {x} shows only a difference of {e} standard deviations or "
        "more in the rows that confirm; {w} is wanted",
        "phép so sánh yếu nhất của {x} chỉ cho thấy khác biệt từ {e} độ lệch chuẩn trở lên "
        "trong các dòng xác nhận; cần {w}",
    ),
    (
        "{x} has no contrast to compare: {t} (fewer than {k_n} rows each)",
        "{x} không có sự tương phản để so sánh: {t} (mỗi mức dưới {k_n} dòng)",
    ),
    ("{x} has no contrast to compare", "{x} không có sự tương phản để so sánh"),
    ("level {v_w} is empty", "mức {v_w} trống"),
    (
        "for some rows the chance of a level of {x} is far from its overall share",
        "với một số dòng, khả năng có một mức của {x} lệch xa tỷ lệ chung của nó",
    ),
    (
        "for {a_n} of {n_n} rows the chance of a level of {x} is far from its overall share, so "
        "that level is nearly empty among them",
        "với {a_n} trong {n_n} dòng, khả năng có một mức của {x} lệch xa tỷ lệ chung của nó, nên "
        "mức đó gần như trống trong số đó",
    ),
    (" (rows alike on {c})", " (các dòng giống nhau ở {c})"),
    (
        "the question names no covariate, so nothing shows whether every kind of row could have "
        "received each level of {x}",
        "câu hỏi không nêu biến điều chỉnh nào, nên không có gì cho thấy mọi loại dòng đều có "
        "thể nhận từng mức của {x}",
    ),
    (
        "check cluster_icc did not look at {x}: it does not read an outcome",
        "kiểm tra cluster_icc chưa xem xét {x}: nó không đọc một kết quả",
    ),
    (
        "check cluster_icc did not look at {x}: it reads numbers and the levels of a categorical "
        "exposure only",
        "kiểm tra cluster_icc chưa xem xét {x}: nó chỉ đọc số và các mức của một yếu tố nghiên "
        "cứu dạng phân loại",
    ),
    (
        "rows within {a} resemble each other and nothing clusters by them",
        "các dòng trong {a} giống nhau và không có gì gom nhóm theo chúng",
    ),
    (
        "rows within {a} and {b} resemble each other and nothing clusters by them",
        "các dòng trong {a} và {b} giống nhau và không có gì gom nhóm theo chúng",
    ),
    (
        "rows within {a}, {b} and {d} resemble each other and nothing clusters by them",
        "các dòng trong {a}, {b} và {d} giống nhau và không có gì gom nhóm theo chúng",
    ),
    (
        "; {n_n} more columns group the rows the same way",
        "; {n_n} cột khác nhóm các dòng theo cùng cách",
    ),
    (
        "rows repeat a unit ({u}) with too few units to cluster by",
        "các dòng lặp lại một đơn vị ({u}) nhưng có quá ít đơn vị để gom nhóm",
    ),
    (
        "rows repeat {u} and no family for this pair clusters by it",
        "các dòng lặp lại {u} và không họ mô hình nào cho cặp này gom nhóm theo nó",
    ),
    (
        "a linear or logistic regression clusters by {u}",
        "một hồi quy tuyến tính hoặc logistic gom nhóm theo {u}",
    ),
    (
        "the rows follow units over time: this stage is proven on cross-sections only",
        "các dòng theo dõi các đơn vị theo thời gian: bước này mới chỉ được kiểm chứng trên dữ "
        "liệu cắt ngang",
    ),
    (
        "the sample ({s}) does not stand for the larger set",
        "mẫu ({s}) không đại diện cho nhóm lớn hơn",
    ),
    (
        "the rows with {o} differ from the rows without it most in {c}, so a result describes "
        "the people who answered: any link found holds for this sample only",
        "các dòng có {o} khác các dòng không có nhiều nhất ở {c}, nên kết quả mô tả những người "
        "đã trả lời: mọi mối liên hệ tìm thấy chỉ đúng với mẫu này",
    ),
    (
        "the rows with {o} differ from the rows without it most in {c}, so a result describes "
        "the people who answered",
        "các dòng có {o} khác các dòng không có nhiều nhất ở {c}, nên kết quả mô tả những người "
        "đã trả lời",
    ),
    (
        "the sample is stated as {s}, and the researcher has not confirmed it",
        "mẫu được nêu là {s}, và người nghiên cứu chưa xác nhận",
    ),
    (
        "it is not known whether the sample stands for the larger set",
        "chưa biết mẫu có đại diện cho nhóm lớn hơn hay không",
    ),
    ("the source attributes are not stated", "các thuộc tính của nguồn chưa được nêu"),
    ("a column has too many levels to compare", "một cột có quá nhiều mức để so sánh"),
    ("too few rows", "quá ít dòng"),
    ("the check could not run", "kiểm tra không chạy được"),
    ("a number could not be computed", "không tính được một số"),
]


_COLUMN_REASONS_VI = {
    "outside_scope": "{name} chứa văn bản tự do, nằm ngoài phạm vi được hỗ trợ: giai đoạn này đọc "
    "các cột phân loại và cột số, nên đừng dùng nó làm biến của phân tích",
    "measure_assumed": "{name} chứa các số nguyên, được đọc là một thang có thứ tự: chỉ riêng "
    "tệp không cho thấy chúng có thứ tự chứ không phải mã của một thang danh nghĩa, nên hãy xác "
    "nhận thang đo trước khi dùng nó",
    "scale_outside": "{name} được đọc là một thang có thứ tự từ các nhãn của nó, và một số câu "
    "trả lời (từ chối hoặc không biết) nằm ngoài thứ tự đó: phân tích dùng thứ tự sẽ bỏ các dòng "
    "đó ra, nên hãy nói câu trả lời nào thuộc về thang",
    "possible_pii": "{name} có thể nhận dạng một người (tên hoặc giá trị của nó giống dữ liệu cá "
    "nhân), nên hãy kiểm tra bạn có được phép dùng nó không và bỏ nó khỏi phân tích trừ khi cần",
}
_MEASURE_MEANS_VI = {
    "ordinal": "một thang nhãn có thứ tự: phân tích so sánh các mức của nó với nhau, và chỉ đọc "
    "một bước cho mỗi mức khi kế hoạch nói vậy",
    "count": "một số đếm hoặc một lượng: phân tích dùng nó như một số, nên một tác động được đọc "
    "theo mỗi đơn vị tăng thêm",
    "scale": "một điểm số trong giới hạn: phân tích dùng nó như một số, nên một tác động được "
    "đọc theo mỗi điểm, và các giới hạn có thể hạn chế điều nó cho thấy",
    "nominal": "các mã không có thứ tự: phân tích so sánh các nhóm của nó, và không tính thứ tự",
}


def _anomalies() -> Templates:
    from logos_dataset import anomalies

    found: Templates = [(anomalies._COLUMN_REASONS[k], v) for k, v in _COLUMN_REASONS_VI.items()]
    found += [(anomalies._MEASURE_MEANS[k], v) for k, v in _MEASURE_MEANS_VI.items()]
    found += [
        (
            "{c} holds whole numbers, which the agent reads as {m} (the agent's reason: {r}). "
            "Code read them from the values alone as an ordered scale; the researcher has not "
            "confirmed either reading, so confirm the measure before you use it",
            "{c} chứa các số nguyên, mà tác nhân đọc là {m} (lý do của tác nhân: {r}). Mã đọc "
            "chúng chỉ từ các giá trị là một thang có thứ tự; người nghiên cứu chưa xác nhận cách "
            "đọc nào, nên hãy xác nhận thang đo trước khi dùng nó",
        ),
        (
            "{n_n} rows repeat an earlier row in every column but the row identifiers, more than "
            "chance explains and more than {s} of the table: the same record may be entered "
            "twice, which counts it twice in every analysis",
            "{n_n} dòng lặp lại một dòng trước đó ở mọi cột trừ mã định danh dòng, nhiều hơn mức "
            "ngẫu nhiên giải thích được và nhiều hơn {s} của bảng: cùng một bản ghi có thể được "
            "nhập hai lần, khiến nó bị tính hai lần trong mọi phân tích",
        ),
        (
            "some rows repeat an earlier row in every column but the row identifiers, more than "
            "chance explains and more than {s} of the table: the same record may be entered "
            "twice, which counts it twice in every analysis",
            "một số dòng lặp lại một dòng trước đó ở mọi cột trừ mã định danh dòng, nhiều hơn mức "
            "ngẫu nhiên giải thích được và nhiều hơn {s} của bảng: cùng một bản ghi có thể được "
            "nhập hai lần, khiến nó bị tính hai lần trong mọi phân tích",
        ),
        (
            "{c} holds the value {v} in {n_n} rows, far from the rest of the column: it may be a "
            "code for a missing or invalid answer",
            "{c} có giá trị {v} ở {n_n} dòng, xa phần còn lại của cột: nó có thể là mã cho một "
            "câu trả lời thiếu hoặc không hợp lệ",
        ),
        (
            "{a} and {b} move almost together: one may be derived from the other or recorded "
            "after it, so it may be leakage",
            "{a} và {b} di chuyển gần như cùng nhau: một cột có thể được suy ra từ cột kia hoặc "
            "được ghi sau nó, nên có thể là rò rỉ",
        ),
        (
            "{c} looks recorded in another unit where {b} is {l}: the groups differ by about a "
            "power of ten ({p})",
            "{c} có vẻ được ghi theo đơn vị khác ở nơi {b} là {l}: các nhóm khác nhau cỡ một lũy "
            "thừa của mười ({p})",
        ),
        (
            "{c} changes sharply where {b} reaches {x_n}, and its spread changes with it: this "
            "looks like a unit change, so values on the two sides are not comparable until you "
            "know the unit of each",
            "{c} thay đổi mạnh ở nơi {b} đạt {x_n}, và độ phân tán của nó đổi theo: đây trông như "
            "một thay đổi đơn vị, nên giá trị ở hai phía không so sánh được cho đến khi bạn biết "
            "đơn vị của từng phía",
        ),
        (
            "{c} may not be in one unit: its typical value differs about {r_n} times between the "
            "currencies of {b}. The table suggests it, and no currency was converted or dropped. "
            "Choose a converted column, keep one currency, or accept the limit",
            "{c} có thể không ở cùng một đơn vị: giá trị điển hình của nó khác nhau cỡ {r_n} lần "
            "giữa các loại tiền của {b}. Bảng gợi ý điều đó, và không loại tiền nào được quy đổi "
            "hay bỏ đi. Hãy chọn một cột đã quy đổi, giữ một loại tiền, hoặc chấp nhận giới hạn",
        ),
    ]
    found += [
        (
            "{c}: a value far from the rest of the column may be a code for a missing or invalid "
            "answer; too few rows hold it for it to be named",
            "{c}: một giá trị xa phần còn lại của cột có thể là mã cho một câu trả lời thiếu hoặc "
            "không hợp lệ; có quá ít dòng chứa nó nên không gọi tên được",
        ),
        (
            "near-copies, unit shifts and extreme values were read in the first {n_n} numeric "
            "columns only",
            "các bản sao gần giống, thay đổi đơn vị và giá trị cực đoan chỉ được đọc trong {n_n} "
            "cột số đầu tiên",
        ),
    ]
    tail_en = (
        "; a mean or a regression on it may follow a few rows, so read it with a robust measure "
        "or state the limit"
    )
    tail_vi = (
        "; một giá trị trung bình hoặc một hồi quy trên nó có thể chạy theo vài dòng, nên hãy đọc "
        "nó bằng một thước đo vững hoặc nêu giới hạn"
    )
    far = (
        "{n_c} values lie very far from the middle of the column",
        "{n_c} giá trị nằm rất xa giữa của cột",
    )
    for side, side_vi in (("left", "trái"), ("right", "phải")):
        lopsided = (
            f"its middle is lopsided, with a long {side} tail",
            f"phần giữa của nó lệch, với một đuôi dài bên {side_vi}",
        )
        found += [
            (
                f"{{c}}: {far[0]} and {lopsided[0]}{tail_en}",
                f"{{c}}: {far[1]} và {lopsided[1]}{tail_vi}",
            ),
            (f"{{c}}: {lopsided[0]}{tail_en}", f"{{c}}: {lopsided[1]}{tail_vi}"),
        ]
    found.append((f"{{c}}: {far[0]}{tail_en}", f"{{c}}: {far[1]}{tail_vi}"))
    return found


#: Every template of this module. The card registers them with its own in one call, so the longer
#: text of any of them is tried first.
TEMPLATES: Templates = with_some([*FINDINGS, *CONSEQUENCES, *_LIMITS, *_PAIRS, *_anomalies()])

"""The paper's figures: which ones it shows, and how each is drawn from what its rows are.

Execution sends each figure's data with a ``kind`` (``FigureData.kind``). This module picks the
paper's exhibits from them, joins the related ones into one figure of panels, and draws each by
kind in the look of a published paper (text-width, a numbers column, rounds as coloured headers).
Nothing here computes a result: it only places numbers the package carries, and the captions say
what the marks are without stating a finding.

A figure without a ``kind`` keeps the drawing of its ``chart`` (``exhibits.draw``).
"""

from __future__ import annotations

import textwrap
from dataclasses import dataclass, field
from typing import Any

from logos_contract.artifacts.experiment_result import Axis, ExperimentResultPackage, FigureData

from logos_writing import studies
from logos_writing.evidence import WITHHELD_CLAIMS

INK, INK2, MUTED, RULE = "#1a1a1a", "#4a4a48", "#8a8984", "#e4e3df"
BLUE, ORANGE, GREY, AQUA = "#2a78d6", "#eb6834", "#a3a29c", "#1baf7a"
#: One colour per group of a distribution: the comparison group muted, the next accented.
GROUPS = ("#7a8fa6", ORANGE, BLUE, AQUA)
TEXT_W = 6.3  # inches: the text width of the paper
MINUS = "−"

WORDS: dict[str, dict[str, str]] = {
    "en": {
        "explore": "Round 1 · exploration half",
        "development": "Development rows (exploratory)",
        "sealed": "Sealed rows (planned analysis)",
        "all_rows": "All rows (exploratory)",
        "confirm": "Round 2 · confirmation half (sealed)",
        "analysis": "Analysis",
        "ci": "CI",
        "estimate": "Estimate  [{interval}]",
        "lower_higher": "← lower      higher →",
        "chosen": "Directions chosen",
        "dropped": "Directions dropped",
        "good": "Robustness checks of the search",
        "outcome": "Outcome",
        "median": "median",
        "mean": "mean",
        "suppressed": "too few rows\nto show",
        "rows_per_bin": "Rows per bin",
        "rows": "Rows",
        "panel_dist": "Outcome by group",
        "panel_bins": "Rows per outcome bin",
        "panel_forks": "Confirmation estimates under each variation",
        "panel_evalue": "How strong a hidden confounder must be (E-value)",
        "evalue_x": "Minimum strength of an unmeasured confounder tied to both exposure and "
        "outcome (E-value, risk-ratio scale)",
        "evalue_limit": "enough to bring the interval to the null",
        "evalue_point": "enough to explain the estimate away",
        "weak": "weak confounder",
        "proportion": "Share",
        "smd": "Absolute standardised difference",
        "before": "before adjustment",
        "after": "after adjustment",
        "balanced": "below 0.1: balanced",
        "step": "Step",
        "removed": "Removed",
        "part": "rows of the part used",
        "program": "Program",
        "margin": "margin",
        "pointers": "shown",
        "subgroup": "Subgroup",
        "planned": "planned analysis",
        "spec_axis": "Each column is one subset of the adjustment set; a mark means adjusted for",
        "observed": "observed",
        "panel_spec": "Estimate for every subset of the adjustment set",
        "panel_null": "Permutation null of the exposure's t statistic",
        "perfect": "predicted = observed",
        "supported": "supported",
        "not_shown": "not shown",
        "open": "left open",
        "contradicted": "contradicted",
        "region": "where the whole interval must lie",
        "untested": "not tested",
    },
    "vi": {
        "explore": "Vòng 1 · nửa khám phá",
        "development": "Dòng phát triển (khám phá)",
        "sealed": "Dòng niêm phong (theo kế hoạch)",
        "all_rows": "Toàn bộ dòng (khám phá)",
        "confirm": "Vòng 2 · nửa xác nhận (niêm phong)",
        "analysis": "Phân tích",
        "ci": "KTC",
        "estimate": "Ước lượng  [{interval}]",
        "lower_higher": "← thấp hơn      cao hơn →",
        "chosen": "Hướng được chọn",
        "dropped": "Hướng bị bỏ",
        "good": "Kiểm tra độ nhạy của cuộc tìm",
        "outcome": "Kết quả",
        "median": "trung vị",
        "mean": "trung bình",
        "suppressed": "quá ít dòng\nđể hiển thị",
        "rows_per_bin": "Số dòng mỗi khoảng",
        "rows": "Số dòng",
        "panel_dist": "Kết quả theo nhóm",
        "panel_bins": "Số dòng theo khoảng giá trị",
        "panel_forks": "Ước lượng ở nửa xác nhận theo từng biến thể",
        "panel_evalue": "Biến nhiễu ẩn phải mạnh đến đâu (E-value)",
        "evalue_x": "Độ mạnh tối thiểu của một biến nhiễu chưa đo, liên hệ với cả phơi nhiễm lẫn "
        "kết quả (E-value, thang tỉ số nguy cơ)",
        "evalue_limit": "đủ để khoảng tin cậy chạm 0",
        "evalue_point": "đủ để xóa hẳn ước lượng",
        "weak": "biến nhiễu yếu",
        "proportion": "Tỉ lệ",
        "smd": "Chênh lệch chuẩn hóa tuyệt đối",
        "before": "trước hiệu chỉnh",
        "after": "sau hiệu chỉnh",
        "balanced": "dưới 0.1: cân bằng",
        "step": "Bước",
        "removed": "Bị loại",
        "part": "số dòng của phần được dùng",
        "program": "Chương trình",
        "margin": "biên",
        "pointers": "hiển thị",
        "subgroup": "Nhóm con",
        "planned": "phân tích theo kế hoạch",
        "spec_axis": "Mỗi cột là một tập con các biến hiệu chỉnh; ô đặc là biến có trong mô hình",
        "observed": "quan sát",
        "panel_spec": "Ước lượng cho mọi tập con của các biến hiệu chỉnh",
        "panel_null": "Phân phối hoán vị của thống kê t của phơi nhiễm",
        "perfect": "dự đoán = quan sát",
        "supported": "được ủng hộ",
        "not_shown": "chưa cho thấy",
        "open": "còn để ngỏ",
        "contradicted": "bị bác bỏ",
        "region": "vùng mà cả khoảng phải nằm trong",
        "untested": "không kiểm định",
    },
}

#: The captions' sentences, each a template: what the marks are, never a finding.
CAPTIONS: dict[str, dict[str, str]] = {
    "en": {
        "estimates": "Points are estimates and bars their {interval}; the vertical line marks "
        "{ref}.",
        "ref_zero": "no difference",
        "ref_value": "the reference value {value}",
        "explore": "Blue: the directions the exploration half kept (round 1, exploratory).",
        "confirm": "Orange: the planned analysis on the sealed confirmation half (round 2, "
        "confirmatory{n}).",
        "result_read": "Compare the confirmation estimate and its interval with the exploratory "
        "ones.",
        "development": "Blue: the same comparison on the development rows, read before the plan "
        "was locked (exploratory).",
        "sealed": "Orange: the planned analysis on the sealed rows.",
        "all_rows": "The study kept no rows apart to confirm it, so the result is exploratory.",
        "margin_read": "The dotted lines mark the smallest difference that matters, {margin} on "
        "either side.",
        "robust_title": "Robustness of the confirmation estimate to variations of the analysis "
        "and to an unmeasured confounder.",
        "forks": "(a) The same estimate when the analysis is varied, on the confirmation half "
        "(round 2, confirmatory{n}); hollow circles are the variations, the filled square the "
        "planned analysis.",
        "evalue": "(b) E-value: the weakest association, on the risk-ratio scale, an unmeasured "
        "confounder would need with both the exposure and the outcome to explain the estimate away "
        "(point) or to bring its interval to the null (limit). Larger values are harder to "
        "explain away.",
        "dist": "(a) Boxes span the quartiles, the line is the median, whiskers run from the 5th "
        "to the 95th percentile and the diamond is the mean; n is the rows of each group.",
        "dist_no_whisker": "(a) Boxes span the quartiles, the line is the median and the "
        "diamond is the mean; n is the rows of each group.",
        "bins": "(b) Rows of each group in bins of the outcome; bins with too few rows are not "
        "shown, so a small group may show few bars.",
        "data_round": "Confirmation half (round 2, confirmatory).",
        "proportion": "Bars start at zero and carry their {interval}; n is the {counted} of each "
        "group.",
        "proportion_bare": "Bars start at zero; n is the {counted} of each group.",
        "rows": "rows",
        "tree_head": "Every direction the search tried that produced an estimate, by what became "
        "of it (round 1, exploratory, exploration half).",
        "tree_read": "Points are estimates and bars their {interval}; filled marks are the "
        "chosen directions, hollow marks the dropped ones.",
        "tree_skipped": "{k} rows whose estimate lies outside its own interval are not drawn.",
        "balance": "Absolute standardised difference between the groups for each covariate, "
        "before and after adjustment; the band marks values below 0.1.",
        "balance_one": "Absolute standardised difference between the exposure groups for each "
        "covariate of the adjustment set{n}; the band marks values below 0.1, orange marks the "
        "covariates at or above it.",
        "subgroups": "Points are the planned analysis within each level of a covariate and bars "
        "their {interval}; the vertical line marks {ref}. A level where a group has too few rows "
        "to estimate shows a note and no mark. Subgroups are an exploration of where the estimate "
        "differs; none was planned ({round}).",
        "spec": "(a) The estimate and its {interval} for every subset of the adjustment set, "
        "sorted by estimate; blue bars are intervals that exclude the dotted reference line, and "
        "the matrix below shows which covariates each subset adjusts for. It displays how the "
        "estimate moves with the adjustment and decides nothing ({round}).",
        "null": "(b) The t statistic of the exposure in each permutation of the residuals "
        "(Freedman-Lane); the line is the observed t.",
        "decisions_title": "The comparisons that decide each hypothesis, study by study, on the "
        "sealed rows of each study.",
        "decisions": "Each panel is one hypothesis and each row one study: the point is the "
        "estimate, the first minus the second, and the bar its {interval}; the vertical "
        "line marks no difference. The shaded part is where the locked rule needs the whole "
        "interval to lie for the hypothesis to be supported. The panels have scales of their own, "
        "and no estimate combines studies.",
        "calibration_title": "Predicted probabilities against observed shares on the sealed rows "
        "of each study.",
        "calibration": "Each panel is one study. Each point is one of {k} groups of about equal "
        "size, formed by predicted probability: its mean predicted probability against the share "
        "of positive outcomes observed in it. On the dashed line the two are equal; below it, the "
        "probabilities are too high. The figure describes the models and decides no hypothesis.",
        "round_tag": "round 2, confirmatory{n}",
        "n_rows": ", n = {n} rows",
    },
    "vi": {
        "estimates": "Chấm là ước lượng, thanh là {interval}; đường dọc đánh dấu {ref}.",
        "ref_zero": "không có chênh lệch",
        "ref_value": "giá trị tham chiếu {value}",
        "explore": "Xanh: các hướng nửa khám phá giữ lại (vòng 1, khám phá).",
        "confirm": "Cam: phân tích theo kế hoạch trên nửa xác nhận đã niêm phong (vòng 2, xác "
        "nhận{n}).",
        "result_read": "So khoảng tin cậy của kết quả xác nhận với các ước lượng khám phá.",
        "development": "Xanh: cùng phép so sánh trên các dòng phát triển, đọc trước khi khóa kế "
        "hoạch (khám phá).",
        "sealed": "Cam: phân tích theo kế hoạch trên các dòng niêm phong.",
        "all_rows": "Nghiên cứu không giữ riêng dòng nào để xác nhận, nên kết quả là khám phá.",
        "margin_read": "Đường chấm đánh dấu chênh lệch nhỏ nhất đáng kể, {margin} về mỗi phía.",
        "robust_title": "Độ vững của ước lượng xác nhận trước các biến thể của phân tích và "
        "trước một biến nhiễu chưa đo.",
        "forks": "(a) Cùng ước lượng khi biến đổi phân tích, trên nửa xác nhận (vòng 2, xác "
        "nhận{n}); vòng rỗng là các biến thể, ô vuông đặc là phân tích theo kế hoạch.",
        "evalue": "(b) E-value: mức liên hệ yếu nhất, theo thang tỉ số nguy cơ, mà một biến nhiễu "
        "chưa đo cần có với cả phơi nhiễm lẫn kết quả để xóa hẳn ước lượng (điểm) hoặc đưa khoảng "
        "tin cậy chạm 0 (giới hạn). Giá trị càng lớn càng khó xóa.",
        "dist": "(a) Hộp trải từ tứ phân vị dưới đến trên, vạch là trung vị, râu chạy từ bách phân "
        "vị 5 đến 95, hình thoi là trung bình; n là số dòng của mỗi nhóm.",
        "dist_no_whisker": "(a) Hộp trải từ tứ phân vị dưới đến trên, vạch là trung vị, hình "
        "thoi là trung bình; n là số dòng của mỗi nhóm.",
        "bins": "(b) Số dòng của mỗi nhóm theo khoảng giá trị; khoảng có quá ít dòng không hiển "
        "thị, nên nhóm nhỏ có thể chỉ có vài cột.",
        "data_round": "Nửa xác nhận (vòng 2, xác nhận).",
        "proportion": "Cột bắt đầu từ 0 và có {interval}; n là số {counted} của mỗi nhóm.",
        "proportion_bare": "Cột bắt đầu từ 0; n là số {counted} của mỗi nhóm.",
        "rows": "dòng",
        "tree_head": "Mọi hướng mà cuộc tìm đã thử và cho ra ước lượng, theo số phận của nó "
        "(vòng 1, khám phá, nửa khám phá).",
        "tree_read": "Chấm là ước lượng, thanh là {interval}; dấu đặc là hướng được chọn, dấu "
        "rỗng là hướng bị bỏ.",
        "tree_skipped": "{k} dòng có ước lượng nằm ngoài khoảng của chính nó không được vẽ.",
        "balance": "Chênh lệch chuẩn hóa tuyệt đối giữa hai nhóm cho từng biến hiệu chỉnh, trước "
        "và sau hiệu chỉnh; dải xám là các giá trị dưới 0.1.",
        "balance_one": "Chênh lệch chuẩn hóa tuyệt đối giữa các nhóm phơi nhiễm cho từng biến hiệu "
        "chỉnh{n}; dải xám là các giá trị dưới 0.1, màu cam là các biến từ 0.1 trở lên.",
        "subgroups": "Chấm là phân tích theo kế hoạch trong từng mức của một biến và thanh là "
        "{interval}; đường dọc đánh dấu {ref}. Mức mà một nhóm có quá ít dòng để ước lượng chỉ có "
        "ghi chú, không có chấm. Nhóm con là thăm dò xem ước lượng khác nhau ở đâu; không nhóm nào "
        "được lập kế hoạch từ trước ({round}).",
        "spec": "(a) Ước lượng và {interval} cho mọi tập con của các biến hiệu chỉnh, xếp theo ước "
        "lượng; thanh xanh là khoảng không chứa đường tham chiếu (đường chấm), ma trận bên dưới "
        "cho biết mỗi tập con hiệu chỉnh cho biến nào. Hình chỉ cho thấy ước lượng dịch chuyển ra "
        "sao theo hiệu chỉnh và không quyết định điều gì ({round}).",
        "null": "(b) Thống kê t của phơi nhiễm trong từng hoán vị của phần dư (Freedman-Lane); "
        "đường dọc là t quan sát được.",
        "decisions_title": "Các so sánh quyết định từng giả thuyết, theo từng nghiên cứu, trên "
        "phần dữ liệu niêm phong của nghiên cứu đó.",
        "decisions": "Mỗi ô là một giả thuyết, mỗi hàng là một nghiên cứu: điểm là ước lượng, mô "
        "hình thứ nhất trừ mô hình thứ hai, và thanh là {interval}; đường dọc đánh dấu không có "
        "khác biệt. Phần tô là vùng mà quy tắc đã khóa đòi cả khoảng phải nằm trong để giả thuyết "
        "được ủng hộ. Mỗi ô có thang riêng, và không ước lượng nào gộp các nghiên cứu.",
        "calibration_title": "Xác suất dự đoán so với tỉ lệ quan sát trên phần dữ liệu niêm phong "
        "của từng nghiên cứu.",
        "calibration": "Mỗi ô là một nghiên cứu. Mỗi điểm là một trong {k} nhóm có cỡ gần bằng "
        "nhau, chia theo xác suất dự đoán: xác suất dự đoán trung bình so với tỉ lệ dương tính "
        "quan sát được. Trên đường gạch, hai giá trị bằng nhau; dưới đường này, xác suất dự đoán "
        "quá cao. Hình mô tả các mô hình và không quyết định giả thuyết nào.",
        "round_tag": "vòng 2, xác nhận{n}",
        "n_rows": ", n = {n} dòng",
    },
}


def words(language: str) -> dict[str, str]:
    return WORDS.get(language, WORDS["en"])


def captions(language: str) -> dict[str, str]:
    return CAPTIONS.get(language, CAPTIONS["en"])


@dataclass(frozen=True)
class Exhibit:
    """One figure of the paper: the package figures it draws as panels, in order."""

    key: str  # fig:<id of the first panel's figure>
    #: result | data | robustness | proportion | tree | balance | calibration | decisions | plain
    layout: str
    panels: tuple[FigureData, ...]
    appendix: bool = False
    #: Values only this figure shows (the exploration estimates, the E-value): not in a table.
    marks: frozenset[str] = field(default_factory=frozenset)

    @property
    def lead(self) -> FigureData:
        return self.panels[0]

    @property
    def title(self) -> str:
        """What the outline calls it: the title of the package figure that names the exhibit."""
        if self.layout in ("calibration", "decisions"):
            return CAPTIONS["en"][f"{self.layout}_title"].rstrip(".")
        return next((p for p in self.panels if f"fig:{p.figure_id}" == self.key), self.lead).title


def _num(row: dict, name: str) -> float | None:
    value = row.get(name)
    return float(value) if isinstance(value, int | float) and not isinstance(value, bool) else None


def _estimates(rows: list[dict]) -> list[dict]:
    return [
        r for r in rows if all(_num(r, k) is not None for k in ("estimate", "ci_low", "ci_high"))
    ]


def _curves(figure: FigureData) -> dict[str, list[tuple[float, float]]]:
    """Each model's points, in the order of their predicted probability."""
    out: dict[str, list[tuple[float, float]]] = {}
    for r in figure.rows:
        x, y = _num(r, "predicted"), _num(r, "observed")
        if x is not None and y is not None and r.get("treatment_id"):
            out.setdefault(str(r["treatment_id"]), []).append((x, y))
    return {k: sorted(v) for k, v in out.items()}


def _is_forks(row: dict) -> bool:
    return row.get("role") == "robustness" and row.get("round", "confirm") == "confirm"


def tree_rows(figure: FigureData) -> tuple[list[dict], int]:
    """The nodes of a tree figure that can be drawn, and how many were skipped: a node that has
    no estimate failed or never ran, and one whose estimate lies outside its own interval would
    read as a mistake."""
    with_numbers = _estimates(figure.rows)
    kept = [r for r in with_numbers if r["ci_low"] <= r["estimate"] <= r["ci_high"]]
    return kept, len(with_numbers) - len(kept)


def decision_figures(pkg: ExperimentResultPackage) -> tuple[FigureData, ...]:
    """The comparisons that decide each shared hypothesis of several studies, one figure a
    hypothesis and one row a study, from the results the package carries: where each interval
    lies against the margin, which the table of the same comparisons gives as numbers only."""
    if not studies.several(pkg):
        return ()
    rules = {a.analysis_id: a.decision for a in pkg.analyses()}
    # a claim its record withholds is drawn as left open, as the text and the table say it
    verdicts = {
        c: "open" if v.assessment and v.assessment.value in WITHHELD_CLAIMS else v.verdict
        for v in pkg.results.verdicts
        for c in v.comparison_ids
    }
    metrics = {m.metric_id: m for m in pkg.protocol.specification.metrics}
    decided = studies.deciding(pkg)
    out = []
    for f in pkg.families:
        rows: list[dict[str, Any]] = []
        for s in pkg.studies:
            c = next(
                (
                    c
                    for c in decided
                    if studies.study_of(c) == s.study_id
                    and studies.family_of(pkg)[_decides(pkg, c)].family_id == f.family_id
                ),
                None,
            )
            rule = rules.get(c.analysis_id) if c is not None else None
            if c is None or rule is None or None in (c.estimate, c.ci_low, c.ci_high):
                rows.append({"study": s.name})
                continue
            low, high = _region(rule, f.claim)
            rows.append(
                {
                    "study": s.name,
                    "estimate": c.estimate,
                    "ci_low": c.ci_low,
                    "ci_high": c.ci_high,
                    "region_low": low,
                    "region_high": high,
                    "verdict": verdicts.get(c.comparison_id),
                }
            )
        if f.target_treatment_id is None or not _estimates(rows):
            continue
        out.append(
            FigureData(
                figure_id=f"decisions-{f.family_id}",
                title=f.family_id,
                chart="interval",
                x=Axis(
                    field="estimate",
                    label=f"{f.target_treatment_id} {MINUS} {f.control_treatment_id}",
                    unit=metrics[f.metric_id].name,
                ),
                y=Axis(field="study", label="Study", unit=None),
                group=None,
                rows=rows,
                source_ids=[
                    c.comparison_id
                    for c in decided
                    if studies.family_of(pkg)[_decides(pkg, c)] is f
                ],
                kind="estimates",
                reference=0.0,
            )  # fmt: skip
        )
    return tuple(out)


def _decides(pkg: ExperimentResultPackage, comparison: Any) -> str:
    """The hypothesis a deciding comparison decides."""
    return next(
        v.hypothesis_id
        for v in pkg.results.verdicts
        if comparison.comparison_id in v.comparison_ids
    )


def _region(rule: Any, claim: str | None) -> tuple[float | None, float | None]:
    """Where the locked rule needs the whole interval to lie: within the margin for a claim of
    equivalence, beyond it on the side the claim names otherwise. None: no bound on that side."""
    size = rule.min_effect or 0.0
    if claim == "equivalence":
        return rule.null_value - size, rule.null_value + size
    if claim == "below":
        return (None, size) if rule.direction == "greater" else (-size, None)
    if rule.direction == "less":
        return None, rule.null_value - size
    return rule.null_value + size, None


def plan(pkg: ExperimentResultPackage) -> list[Exhibit]:
    """The paper's figures from the package's, by kind. Flow is a table, not a figure, and a
    figure with nothing to draw is left out. A kind the module does not know keeps the drawing of
    its ``chart``."""
    figures = [f for f in pkg.figures if f.rows]
    main: list[Exhibit] = []
    appendix: list[Exhibit] = []

    def of(kind: str) -> list[FigureData]:
        return [f for f in figures if f.kind == kind]

    def stats(f: FigureData) -> bool:
        return any(k in f.rows[0] for k in ("median", "q25"))

    if decisions := decision_figures(pkg):
        # the plan of a paper on several studies asks for it (approved 25 December 2026); what it
        # shows and the table does not is where each interval lies against its margin
        main.append(
            Exhibit("fig:decisions", "decisions", decisions, marks=frozenset({"decisions#regions"}))
        )
    est = next((f for f in of("estimates") if _estimates(f.rows) and not _is_subgroups(f)), None)
    ev = next((f for f in of("sensitivity") if _evalue_rows(f)), None)
    rows = _estimates(est.rows) if est else []
    if est and any(not _is_forks(r) for r in rows):
        marks = (
            {f"{est.figure_id}#explore"}
            if any(r.get("round") == "explore" for r in rows)
            else set()
        )
        main.append(Exhibit(f"fig:{est.figure_id}", "result", (est,), marks=frozenset(marks)))
        # a study read in several metrics has a figure for each: they share no axis
        main += [
            Exhibit(f"fig:{f.figure_id}", "result", (f,))
            for f in of("estimates")
            if f is not est
            and not _is_subgroups(f)
            and any(r.get("round") in ("sealed", "all_rows") for r in _estimates(f.rows))
        ]
    dists = of("distribution")
    boxes = next((f for f in dists if stats(f)), None)
    bins = next((f for f in dists if "bin_low" in f.rows[0]), None)
    if boxes or bins:
        panels = tuple(f for f in (boxes, bins) if f is not None)
        main.append(Exhibit(f"fig:{panels[0].figure_id}", "data", panels))
    for f in of("proportion"):
        if any(_num(r, "p") is not None for r in f.rows):
            main.append(Exhibit(f"fig:{f.figure_id}", "proportion", (f,)))
    for f in of("estimates"):
        if _is_subgroups(f) and _estimates(f.rows):
            main.append(Exhibit(f"fig:{f.figure_id}", "subgroups", (f,)))
    forks = est is not None and any(_is_forks(r) for r in rows)
    if forks or ev:
        panels = tuple(f for f in (est if forks else None, ev) if f is not None)
        key = f"fig:{ev.figure_id}" if ev else f"fig:{est.figure_id}-variations"
        marks = frozenset({f"{ev.figure_id}#evalue"} if ev else ())
        main.append(Exhibit(key, "robustness", panels, marks=marks))
    if curves := tuple(f for f in of("calibration") if _curves(f)):
        # the studies' curves are one figure, a panel each: a table of the points would hold them
        main.append(
            Exhibit(
                "fig:calibration", "calibration", curves, marks=frozenset({"calibration#curves"})
            )
        )
    for f in of("tree"):
        if tree_rows(f)[0]:
            appendix.append(Exhibit(f"fig:{f.figure_id}", "tree", (f,), appendix=True))
    for f in of("balance"):
        if any(_num(r, k) is not None for r in f.rows for k in ("smd_before", "smd")):
            appendix.append(Exhibit(f"fig:{f.figure_id}", "balance", (f,), appendix=True))
    sens = of("sensitivity")
    curve = next((f for f in sens if f.layout == "spec_curve" and _estimates(f.rows)), None)
    null = next((f for f in sens if f.layout == "permutation_null"), None)
    if curve or null:
        panels = tuple(f for f in (curve, null) if f is not None)
        appendix.append(
            Exhibit(f"fig:{panels[0].figure_id}", "specification", panels, appendix=True)
        )
    # a package of an older engine names no kind: its chart is drawn as it always was
    main += [
        Exhibit(f"fig:{f.figure_id}", "plain", (f,))
        for f in figures
        if f.kind is None and f.chart != "table"
    ]
    return [*main, *appendix]


def flow_figure(pkg: ExperimentResultPackage) -> FigureData | None:
    """The figure of the rows left after each step: the paper shows it as a table."""
    return next((f for f in pkg.figures if f.kind == "flow" and len(f.rows) > 1), None)


def flow_cells(figure: FigureData, language: str = "en") -> tuple[list[str], list[list[str]]]:
    """The header and the rows of the flow table, one block of steps for each program; ``Removed``
    is the difference with the step before."""
    w = words(language)
    several = len({r.get("program") for r in figure.rows}) > 1
    header = [*([w["program"]] if several else []), w["step"], w["rows"], w["removed"]]
    rows: list[list[str]] = []
    last: dict[Any, float] = {}
    for r in figure.rows:
        n = _num(r, "rows")
        if n is None:
            continue
        step = w["part"] if r.get("step") == "part" else str(r.get("step"))
        prog = r.get("program")
        gone = last.get(prog, n) - n
        rows.append(
            [
                *([str(prog)] if several else []),
                step,
                f"{n:,.0f}",
                f"{gone:,.0f}" if gone > 0 else "",
            ]
        )
        last[prog] = n
    return header, rows


def confirmation_rows(pkg: ExperimentResultPackage) -> int | None:
    """The rows the confirmation analysis ran on: the last step of the flow."""
    flow = flow_figure(pkg)
    if flow is None:
        return None
    n = _num(flow.rows[-1], "rows")
    return int(n) if n is not None else None


def _fmt(value: float, places: int = 2) -> str:
    return f"{value:.{places}f}".replace("-", MINUS)


def _label(text: object) -> str:
    return str(text).replace("_", " ")


def _group_text(row: dict, axis: str) -> str:
    """What names a group: the plain word the package carries for its level, else the axis label
    and the raw level."""
    return str(row["group_label"]) if row.get("group_label") else f"{axis} = {row.get('group')}"


def _axis_text(figure: FigureData) -> str:
    return f"{figure.y.label} ({figure.y.unit})" if figure.y.unit else figure.y.label


# ---------------------------------------------------------------- drawing


def _style() -> dict[str, Any]:
    return {
        "font.family": "DejaVu Sans",
        "font.size": 8,
        "text.color": INK,
        "axes.labelcolor": INK2,
        "axes.labelsize": 7.5,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "axes.edgecolor": MUTED,
        "axes.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.fontsize": 7,
        "legend.frameon": False,
    }


class _Panel:
    """A part of a figure, full text width, stacked top to bottom. ``title`` is "(a) ..." when the
    figure has several."""

    title: str = ""
    height: float = 0.0

    def draw(self, fig, top: float, total: float) -> None:  # pragma: no cover - interface
        raise NotImplementedError

    @staticmethod
    def frame(top: float, height: float, left: float, width: float, total: float) -> list[float]:
        """Figure-fraction box of a region ``top`` inches below the figure's top."""
        return [left / TEXT_W, 1 - (top + height) / total, width / TEXT_W, height / total]

    def head(self, fig, top: float, total: float) -> None:
        if self.title:
            fig.text(
                0.0,
                1 - (top + 0.02) / total,
                self.title,
                fontsize=8.5,
                fontweight="bold",
                va="top",
                ha="left",
                color=INK,
            )


TITLE_H = 0.3


def _wrap(text: str, width: int) -> list[str]:
    return textwrap.wrap(text, width) or [""]


@dataclass
class _Row:
    label: str
    est: float | None = None
    lo: float | None = None
    hi: float | None = None
    color: str = INK
    hollow: bool = False
    n: str = ""
    header: bool = False
    lines: int = 1
    note: str = ""  # shown in place of the numbers when a row has none

    @property
    def h(self) -> float:
        return 0.24 if self.header else 0.2 + 0.125 * (self.lines - 1)


class _Forest(_Panel):
    """Estimates with their intervals, one per row, a numbers column and n; rounds or statuses as
    coloured headers."""

    def __init__(
        self,
        rows: list[_Row],
        *,
        reference: float | None,
        margin: float | None,
        xlabel: str,
        interval: str,
        w: dict[str, str],
        title: str = "",
        first_head: str | None = None,
    ):
        self.rows, self.reference, self.margin = rows, reference, margin
        self.xlabel, self.interval, self.w, self.title = xlabel, interval, w, title
        self.first_head = first_head or w["analysis"]
        self.has_n = any(r.n for r in rows)
        self.body = sum(r.h for r in rows)
        self.height = (TITLE_H if title else 0.0) + 0.26 + self.body + 0.7

    def draw(self, fig, top: float, total: float) -> None:
        self.head(fig, top, total)
        y0 = top + (TITLE_H if self.title else 0.0)
        lab_x, ax_l, ax_w = 0.1, 2.4, 2.0
        num_x = 4.5
        n_x = TEXT_W - 0.05
        body_top = y0 + 0.26
        ax = fig.add_axes(self.frame(body_top, self.body, ax_l, ax_w, total))
        ax.spines["left"].set_visible(False)
        ax.set_yticks([])
        ax.set_ylim(self.body, 0)
        pts = [v for r in self.rows for v in (r.lo, r.hi) if v is not None]
        extra = [self.reference] if self.reference is not None else []
        extra += [-self.margin, self.margin] if self.margin else []
        lo, hi = min(pts + extra), max(pts + extra)
        pad = 0.1 * (hi - lo or 1)
        ax.set_xlim(lo - pad, hi + pad)
        y = 0.0
        for r in self.rows:
            yc = y + r.h / 2
            ytxt = 1 - (body_top + yc) / total
            if r.header:
                fig.text(
                    lab_x / TEXT_W - 0.08 / TEXT_W,
                    ytxt,
                    r.label,
                    fontsize=8,
                    fontweight="bold",
                    color=r.color,
                    va="center",
                )
            else:
                if r.est is not None and r.lo is not None and r.hi is not None:
                    ax.plot([r.lo, r.hi], [yc, yc], color=r.color, lw=1.6, solid_capstyle="butt")
                    ax.plot(
                        r.est,
                        yc,
                        "o" if r.hollow else "s",
                        ms=5.5,
                        color=r.color,
                        mfc="white" if r.hollow else r.color,
                        mew=1.4,
                        zorder=3,
                    )
                fig.text(
                    lab_x / TEXT_W,
                    ytxt,
                    "\n".join(_wrap(r.label, 36)),
                    fontsize=7.8,
                    va="center",
                    color=INK,
                    linespacing=1.15,
                )
                fig.text(
                    num_x / TEXT_W,
                    ytxt,
                    r.note if r.est is None else f"{_fmt(r.est)}  [{_fmt(r.lo)}; {_fmt(r.hi)}]",
                    fontsize=7.2 if r.est is None else 7.8,
                    va="center",
                    color=MUTED if r.est is None else INK,
                )
                if r.n:
                    fig.text(
                        n_x / TEXT_W, ytxt, r.n, fontsize=7.8, va="center", ha="right", color=INK2
                    )
            y += r.h
        head_y = 1 - (y0 + 0.02) / total
        fig.text(lab_x / TEXT_W, head_y, self.first_head, fontsize=7.5, color=MUTED, va="top")
        fig.text(
            num_x / TEXT_W,
            head_y,
            self.w["estimate"].format(interval=self.interval),
            fontsize=7.5,
            color=MUTED,
            va="top",
        )
        if self.has_n:
            fig.text(n_x / TEXT_W, head_y, "n", fontsize=7.5, color=MUTED, va="top", ha="right")
        if self.reference is not None:
            ax.axvline(self.reference, color=INK2, lw=0.7)
        if self.margin:
            for side in (-self.margin, self.margin):
                ax.axvline((self.reference or 0) + side, color="#b5651d", lw=0.8, ls=":")
        ax.set_xlabel(f"{self.xlabel}\n{self.w['lower_higher']}", fontsize=7.5, color=MUTED)
        ax.tick_params(axis="x", length=3, width=0.6)


class _Scale(_Panel):
    """E-values: where a confounder's strength would explain the estimate away, on one scale."""

    def __init__(self, rows: list[tuple[str, float, float]], w: dict[str, str], title: str = ""):
        self.rows, self.w, self.title = rows, w, title
        self.height = (TITLE_H if title else 0.0) + 0.55 + 0.36 * len(rows) + 0.8

    def draw(self, fig, top: float, total: float) -> None:
        self.head(fig, top, total)
        y0 = top + (TITLE_H if self.title else 0.0) + 0.55
        body = 0.36 * len(self.rows)
        ax = fig.add_axes(self.frame(y0, body, 2.45, 3.6, total))
        ax.spines["left"].set_visible(False)
        ax.set_yticks([])
        top_v = max(p for _, p, _ in self.rows)
        ax.set_xlim(1, top_v * 1.18)
        ax.set_ylim(body, 0)
        for i, (name, point, limit) in enumerate(self.rows):
            yc = 0.18 + 0.36 * i
            ax.axvspan(
                1,
                limit,
                ymin=1 - (i + 1) / len(self.rows),
                ymax=1 - i / len(self.rows),
                color=ORANGE,
                alpha=0.12,
                lw=0,
            )
            ax.vlines(limit, yc - 0.12, yc + 0.12, color=ORANGE, lw=1.6)
            ax.vlines(point, yc - 0.12, yc + 0.12, color=INK2, lw=1.6)
            fig.text(
                0.1 / TEXT_W,
                1 - (y0 + yc) / total,
                "\n".join(_wrap(name, 36)),
                fontsize=7.8,
                va="center",
            )
            if i == 0:
                for v, txt, col, up in (
                    (limit, self.w["evalue_limit"], ORANGE, 0.22),
                    (point, self.w["evalue_point"], INK2, 0.5),
                ):
                    ax.vlines(v, yc - 0.12, -up + 0.05, color=col, lw=0.7, clip_on=False)
                    near_end = (v - 1) / (top_v * 1.18 - 1) > 0.55
                    ax.text(
                        v + (-0.02 if near_end else 0.02),
                        -up,
                        f"{_fmt(v)}  {txt}",
                        ha="right" if near_end else "left",
                        va="bottom",
                        fontsize=7.2,
                        color=INK,
                        clip_on=False,
                    )
            else:
                ax.text(point + 0.02, yc, _fmt(point), va="center", fontsize=7.2, color=INK2)
        ax.set_xlabel("\n".join(_wrap(self.w["evalue_x"], 78)), fontsize=7.3)
        ax.tick_params(axis="x", length=3, width=0.6)
        ax.text(1.015, 0.03, self.w["weak"], fontsize=6.6, color=MUTED, va="top")


class _Data(_Panel):
    """A distribution by group as boxes, and the outcome's bins, side by side."""

    def __init__(self, stats: FigureData | None, bins: FigureData | None, w: dict[str, str]):
        self.stats, self.bins, self.w = stats, bins, w
        self.height = 0.35 + 1.75 + 0.62
        self.title = ""

    def groups(self) -> list[str]:
        rows = (self.stats.rows if self.stats else []) + (self.bins.rows if self.bins else [])
        return list(dict.fromkeys(str(r.get("group")) for r in rows))

    def draw(self, fig, top: float, total: float) -> None:
        names = self.groups()
        color = {g: GROUPS[i % len(GROUPS)] for i, g in enumerate(names)}
        label = (self.stats or self.bins).x  # type: ignore[union-attr]
        both = self.stats is not None and self.bins is not None
        left_w = 2.75 if both else 4.6
        if self.stats:
            fig.text(
                0.0,
                1 - top / total,
                ("(a)  " if both else "") + self.w["panel_dist"],
                fontsize=8.5,
                fontweight="bold",
                va="top",
            )
            ax = fig.add_axes(self.frame(top + 0.35, 1.75, 0.55, left_w - 0.55, total))
            ordered = [r for g in names for r in self.stats.rows if str(r.get("group")) == g]
            unit = self.bins.x.unit if self.bins else self.stats.y.unit
            ylab = (self.bins.x.label if self.bins else self.w["outcome"]) + (
                f" ({unit})" if unit else ""
            )
            ticks = []
            for i, r in enumerate(ordered):
                g = str(r.get("group"))
                n = _num(r, "n")
                ticks.append(_group_text(r, label.label) + (f"\n(n = {n:,.0f})" if n else ""))
                q1, med, q3 = _num(r, "q25"), _num(r, "median"), _num(r, "q75")
                if None in (q1, med, q3):
                    ax.text(
                        i,
                        0.5,
                        self.w["suppressed"],
                        transform=ax.get_xaxis_transform(),
                        ha="center",
                        va="center",
                        fontsize=7,
                        color=MUTED,
                    )
                    continue
                lo5, hi95, mean = _num(r, "q05"), _num(r, "q95"), _num(r, "mean")
                if lo5 is not None and hi95 is not None:
                    ax.vlines(i, lo5, hi95, color=color[g], lw=1.1)
                    for v in (lo5, hi95):
                        ax.hlines(v, i - 0.1, i + 0.1, color=color[g], lw=1.1)
                ax.add_patch(_rect(i - 0.22, q1, 0.44, q3 - q1, color[g]))
                ax.hlines(med, i - 0.22, i + 0.22, color=INK, lw=1.6)
                if mean is not None:
                    ax.plot(i, mean, "D", color="white", mec=INK, mew=0.9, ms=4.2, zorder=4)
            ax.set_xticks(range(len(ordered)), ticks)
            ax.set_xlim(-0.6, len(ordered) - 0.4)
            ax.tick_params(axis="x", length=0)
            if any("group_label" in r for r in ordered):
                ax.set_xlabel("\n".join(_wrap(label.label, 30)), fontsize=7)
            ax.set_ylabel(ylab, fontsize=7.5)
            ax.margins(y=0.08)
            ax.grid(axis="y", color=RULE, lw=0.5)
            ax.set_axisbelow(True)
        if self.bins:
            x0 = left_w + 0.55 if both else 0.55
            fig.text(
                (x0 - 0.55) / TEXT_W,
                1 - top / total,
                ("(b)  " if both else "") + self.w["panel_bins"],
                fontsize=8.5,
                fontweight="bold",
                va="top",
            )
            ax = fig.add_axes(self.frame(top + 0.35, 1.75, x0, TEXT_W - x0 - 0.1, total))
            finite = sorted(
                {
                    float(v)
                    for r in self.bins.rows
                    for v in (r.get("bin_low"), r.get("bin_high"))
                    if isinstance(v, int | float)
                }
            )
            widths = [b - a for a, b in zip(finite, finite[1:], strict=False)]
            step = sorted(widths)[len(widths) // 2] if widths else 1.0
            for g in names:
                for r in self.bins.rows:
                    if str(r.get("group")) != g or _num(r, "count") is None:
                        continue
                    lo, hi = _num(r, "bin_low"), _num(r, "bin_high")
                    lo = hi - step if lo is None and hi is not None else lo
                    hi = lo + step if hi is None and lo is not None else hi
                    if lo is None or hi is None:
                        continue
                    ax.bar(
                        (lo + hi) / 2,
                        float(r["count"]),
                        width=(hi - lo) * 0.94,
                        color=color[g],
                        alpha=0.75,
                        lw=0,
                    )
            from matplotlib.patches import Patch

            handles = []
            for g in names:
                n = next(
                    (
                        _num(r, "n")
                        for r in (self.stats.rows if self.stats else [])
                        if str(r.get("group")) == g
                    ),
                    None,
                )
                row = next(
                    (
                        r
                        for r in [*(self.stats.rows if self.stats else []), *self.bins.rows]
                        if str(r.get("group")) == g
                    ),
                    {},
                )
                handles.append(
                    Patch(
                        color=color[g],
                        alpha=0.75,
                        lw=0,
                        label=_group_text(row, label.label) + (f" (n = {n:,.0f})" if n else ""),
                    )
                )
            ax.margins(y=0.0)
            ax.set_ylim(0, ax.get_ylim()[1] * 1.3)
            named = self.stats is None and any("group_label" in r for r in self.bins.rows)
            ax.legend(
                handles=handles,
                loc="upper right",
                title="\n".join(_wrap(label.label, 34)) if named else None,
                title_fontsize=6.8,
            )
            ax.set_xlabel(
                f"{self.bins.x.label}" + (f" ({self.bins.x.unit})" if self.bins.x.unit else ""),
                fontsize=7.5,
            )
            ax.set_ylabel(self.w["rows_per_bin"], fontsize=7.5)
            ax.grid(axis="y", color=RULE, lw=0.5)
            ax.set_axisbelow(True)


def _rect(x: float, y: float, w: float, h: float, color: str):
    from matplotlib.patches import Rectangle

    return Rectangle((x, y), w, h, facecolor=color, alpha=0.35, edgecolor=color, lw=1.1)


class _Bars(_Panel):
    """Proportions from zero with their intervals, n under each group."""

    def __init__(self, figure: FigureData, w: dict[str, str]):
        self.figure, self.w, self.title = figure, w, ""
        self.height = 2.6

    def draw(self, fig, top: float, total: float) -> None:
        rows = [r for r in self.figure.rows if _num(r, "p") is not None]
        ax = fig.add_axes(self.frame(top + 0.1, 1.85, 0.7, TEXT_W - 1.0, total))
        for i, r in enumerate(rows):
            # The bars are levels of one variable (courses, groups): one colour, since a colour
            # for each would read as a meaning none of them has.
            p = float(r["p"])
            ax.bar(i, p, width=0.55, color=GROUPS[0], alpha=0.8, lw=0)
            lo, hi = _num(r, "ci_low"), _num(r, "ci_high")
            if lo is not None and hi is not None:
                ax.vlines(i, lo, hi, color=INK, lw=1.2)
            ax.text(
                i,
                (hi if hi is not None else p) + 0.015,
                # On the scale of the axis and of the tables: a percentage here beside "0.666"
                # in the text reads as two quantities.
                f"{p:.3f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )
        n = [_num(r, "n") for r in rows]
        ax.set_xticks(
            range(len(rows)),
            [
                f"{r.get('group')}" + (f"\n(n = {m:,.0f})" if m else "")
                for r, m in zip(rows, n, strict=True)
            ],
        )
        ax.set_ylim(0, 1)
        # The axis names the measure the figure's data names ("Recall at 20% flagged"); the
        # generic word only when the data names none.
        ax.set_ylabel(self.figure.y.label or self.w["proportion"])
        if self.figure.x.label:
            ax.set_xlabel(self.figure.x.label)
        ax.tick_params(axis="x", length=0)
        ax.grid(axis="y", color=RULE, lw=0.5)
        ax.set_axisbelow(True)


#: One model's marks in every panel, told apart by colour, shape and line: two curves may lie on
#: each other, so the later ones are hollow and the ones under them stay in sight.
CURVE_MARKS = (
    {"color": BLUE, "marker": "o", "ls": "-", "mfc": BLUE, "ms": 4.5},
    {"color": ORANGE, "marker": "s", "ls": "-", "mfc": ORANGE, "ms": 4},
    {"color": AQUA, "marker": "^", "ls": "--", "mfc": "none", "ms": 7},
    {"color": INK2, "marker": "D", "ls": ":", "mfc": "none", "ms": 6},
)


#: Inches between two panels side by side: room for the last tick of one and the first of the next.
GAP = 0.32


class _Calibration(_Panel):
    """The studies side by side on one scale: predicted probability against observed share."""

    def __init__(self, figures: tuple[FigureData, ...], order: list[str], w: dict[str, str]):
        self.figures, self.w, self.title = figures, w, ""
        held = {t for f in figures for t in _curves(f)}
        self.marks = dict(zip([t for t in order if t in held], CURVE_MARKS, strict=False))
        self.across = min(len(figures), 3)
        self.side = (TEXT_W - 0.6 - GAP * (self.across - 1)) / self.across
        self.rows = -(-len(figures) // self.across)
        self.height = 0.3 + self.rows * (self.side + 0.65)

    def draw(self, fig, top: float, total: float) -> None:
        handles: dict[str, Any] = {}
        for i, f in enumerate(self.figures):
            row, col = divmod(i, self.across)
            left = 0.5 + col * (self.side + GAP)
            down = top + 0.52 + row * (self.side + 0.65)
            ax = fig.add_axes(self.frame(down, self.side, left, self.side, total))
            (line,) = ax.plot([0, 1], [0, 1], color=MUTED, lw=0.8, ls=(0, (4, 3)), zorder=1)
            for t, points in _curves(f).items():
                if t in self.marks:
                    (handles[t],) = ax.plot(
                        *zip(*points, strict=True), lw=1.4, mew=1.1, zorder=3, **self.marks[t]
                    )
            handles.setdefault("", line)
            ax.set(xlim=(0, 1), ylim=(0, 1), xticks=(0, 0.5, 1), yticks=(0, 0.5, 1))
            ax.set_title(f"({chr(97 + i)})  {f.title}", fontsize=8.5, loc="left", color=INK)
            ax.set_xlabel(f.x.label)
            if col == 0:
                ax.set_ylabel(f.y.label)
            else:
                ax.set_yticklabels([])
            ax.grid(color=RULE, lw=0.5)
            ax.set_axisbelow(True)
        named = [t for t in self.marks if t in handles]
        fig.legend(
            [*(handles[t] for t in named), handles[""]],
            [*named, self.w["perfect"]],
            loc="upper left",
            bbox_to_anchor=(0.5 / TEXT_W - 0.01, 1 - top / total),
            ncols=len(named) + 1,
            handlelength=2.6,
            borderaxespad=0,
        )


class _Decisions(_Panel):
    """The deciding comparisons, a panel a hypothesis side by side and a row a study, each panel
    on its own scale with the part shaded where the rule needs the whole interval to lie."""

    LABELS = 1.05  # inches for the names of the studies, said once at the left
    ROW = 0.3

    def __init__(self, figures: tuple[FigureData, ...], w: dict[str, str]):
        self.figures, self.w, self.title = figures, w, ""
        self.studies = [str(r["study"]) for r in figures[0].rows]
        self.across = min(len(figures), 3)
        self.wide = (TEXT_W - self.LABELS - 0.1 - GAP * (self.across - 1)) / self.across
        self.body = self.ROW * len(self.studies)
        self.lines = -(-len(figures) // self.across)
        self.height = 0.1 + self.lines * (self.body + 0.85)

    def draw(self, fig, top: float, total: float) -> None:
        from matplotlib.lines import Line2D
        from matplotlib.patches import Patch
        from matplotlib.ticker import MaxNLocator

        seen: list[str] = []
        for i, f in enumerate(self.figures):
            line, col = divmod(i, self.across)
            left = self.LABELS + col * (self.wide + GAP)
            down = top + 0.5 + line * (self.body + 0.85)
            ax = fig.add_axes(self.frame(down, self.body, left, self.wide, total))
            held = _estimates(f.rows)
            points = [r[k] for r in held for k in ("ci_low", "ci_high")] + [0.0]
            points += [
                r[k] for r in held for k in ("region_low", "region_high") if r[k] is not None
            ]
            pad = 0.08 * (max(points) - min(points) or 1)
            lo, hi = min(points) - pad, max(points) + pad
            ax.set(xlim=(lo, hi), ylim=(len(f.rows) - 0.5, -0.5))
            for y, r in enumerate(f.rows):
                if _num(r, "estimate") is None:
                    ax.text(
                        (lo + hi) / 2, y, self.w["untested"],
                        fontsize=7, color=MUTED, ha="center", va="center", zorder=4,
                        bbox={"fc": "white", "ec": "none", "pad": 1.5},
                    )  # fmt: skip
                    continue
                # each study's own margin, over its own row: plans may differ in it
                a = lo if r["region_low"] is None else r["region_low"]
                b = hi if r["region_high"] is None else r["region_high"]
                ax.fill_between([a, b], y - 0.5, y + 0.5, color=RULE, lw=0, zorder=0)
                verdict = VERDICT_AS.get(str(r["verdict"]), str(r["verdict"]))
                seen += [verdict] if verdict not in seen else []
                ax.plot(
                    [r["ci_low"], r["ci_high"]], [y, y], color=BLUE, lw=1.6, solid_capstyle="butt",
                    zorder=2,
                )  # fmt: skip
                ax.plot(r["estimate"], y, zorder=3, **self._mark(verdict))
            ax.axvline(f.reference or 0.0, color=INK2, lw=0.7, zorder=1)
            ax.spines["left"].set_visible(False)
            ax.tick_params(axis="y", length=0)
            ax.set_yticks(range(len(f.rows)), self.studies if col == 0 else [""] * len(f.rows))
            ax.xaxis.set_major_locator(MaxNLocator(3, steps=[1, 2, 5, 10]))
            ax.xaxis.set_major_formatter(lambda v, _: _tick(v))
            ax.set_title(
                f"({chr(97 + i)})  {f.title}: {f.x.unit}", fontsize=8, loc="left", color=INK
            )
            ax.set_xlabel(f.x.label, fontsize=7)
        handles = [
            Line2D([], [], color=BLUE, lw=1.6, label=self.w.get(v, v), **self._mark(v))
            for v in ("supported", "not_shown", "contradicted", "open")
            if v in seen
        ]
        handles.append(Patch(color=RULE, lw=0, label=self.w["region"]))
        fig.legend(
            handles=handles,
            loc="upper left",
            bbox_to_anchor=(self.LABELS / TEXT_W - 0.01, 1 - top / total),
            ncols=len(handles),
            handlelength=2.2,
            borderaxespad=0,
        )

    @staticmethod
    def _mark(verdict: str) -> dict[str, Any]:
        """Filled where the rule gave the hypothesis its support, hollow where it did not, so the
        verdict reads without colour."""
        full = verdict == "supported"
        return {
            "marker": {"contradicted": "x", "open": "D"}.get(verdict, "o"),
            "ms": 5.5,
            "mew": 1.4,
            "mec": BLUE,
            "mfc": BLUE if full else "white",
        }


#: The verdict words of a package that the figure reads as another one.
VERDICT_AS = {"equivalent": "supported", "inconclusive": "not_shown"}


def _tick(value: float) -> str:
    """A tick in as few digits as it needs, with the minus sign the text prints."""
    text = f"{value:.4f}".rstrip("0").rstrip(".")
    return (text if text not in ("", "-0") else "0").replace("-", MINUS)


class _Love(_Panel):
    """Standardised differences before and after adjustment, one covariate per row."""

    def __init__(self, figure: FigureData, w: dict[str, str]):
        self.paired = any(_num(r, "smd_before") is not None for r in figure.rows)
        self.field = "smd_before" if self.paired else "smd"
        self.rows = [r for r in figure.rows if _num(r, self.field) is not None]
        self.cut = figure.reference if figure.reference is not None else 0.1
        self.w, self.title = w, ""
        self.height = 0.55 + 0.24 * len(self.rows) + 0.6

    def draw(self, fig, top: float, total: float) -> None:
        body = 0.24 * len(self.rows)
        ax = fig.add_axes(self.frame(top + 0.4, body, 2.75, 3.0, total))
        ax.spines["left"].set_visible(False)
        ax.set_yticks([])
        ax.set_ylim(body, 0)
        ordered = sorted(self.rows, key=lambda r: -abs(float(r[self.field])))
        for i, r in enumerate(ordered):
            yc = 0.12 + 0.24 * i
            b, a = abs(float(r[self.field])), _num(r, "smd_after")
            fig.text(
                0.1 / TEXT_W,
                1 - (top + 0.4 + yc) / total,
                "\n".join(_wrap(_label(r.get("label") or r.get("covariate")), 44)),
                fontsize=7.4,
                va="center",
            )
            if self.paired:
                if a is not None:
                    ax.hlines(yc, abs(a), b, color=GREY, lw=1)
                    ax.plot(abs(a), yc, "o", color=ORANGE, ms=4.5)
                ax.plot(b, yc, "o", color="white", mec=INK2, mew=1.2, ms=4.5)
            else:
                big = b >= self.cut
                ax.hlines(yc, 0, b, color=ORANGE if big else GREY, lw=1.2)
                ax.plot(b, yc, "o", color=ORANGE if big else GREY, ms=4.5)
        ax.axvspan(0, self.cut, color=RULE, alpha=0.6, lw=0)
        ax.set_xlim(0, None)
        if self.paired:
            ax.plot([], [], "o", color="white", mec=INK2, label=self.w["before"])
            ax.plot([], [], "o", color=ORANGE, label=self.w["after"])
            ax.legend(loc="lower right", ncol=1, bbox_to_anchor=(1, 1.0), fontsize=6.8)
        ax.set_xlabel(
            "\n".join(_wrap(self.w["smd"], 46)) + f"\n({self.w['balanced']})", fontsize=7.3
        )


def _interval(figure: FigureData, w: dict[str, str]) -> str:
    """What the bars are, in the reader's words ("95% CI" is "KTC 95%" in Vietnamese)."""
    # The interval is named as the text names every interval ("95% interval", which a journal's
    # convention may turn into "95% CI" for the whole paper), whatever the record calls it: a
    # caption that says "95% CI" beside a text that says "95% interval" reads as two things.
    text = figure.interval or "95% interval"
    for tail in (" CI", " interval"):
        if text.endswith(tail):
            level = text[: -len(tail)]
            return f"{w['ci']} {level}" if w["ci"] != "CI" else f"{level} interval"
    return text


def _result_panel(
    figure: FigureData,
    pkg: ExperimentResultPackage,
    w: dict[str, str],
    *,
    forks: bool,
    title: str = "",
) -> _Forest:
    rows: list[_Row] = []
    n_confirm = confirmation_rows(pkg)

    # the variations stand beside the planned analysis they vary; the result has the rest
    def kept(r: dict) -> bool:
        return r.get("round", "confirm") == "confirm" if forks else not _is_forks(r)

    est = [r for r in _estimates(figure.rows) if kept(r)]
    for rnd in ("explore", "confirm", "development", "sealed", "all_rows"):
        part = [r for r in est if r.get("round", "confirm") == rnd]
        if not part:
            continue
        head_color = BLUE if rnd in ("explore", "development", "all_rows") else ORANGE
        if not (forks and rnd == "confirm"):
            rows.append(_Row(w[rnd], color=head_color, header=True))
        for r in part:
            label = _label(r.get("label", ""))
            rows.append(
                _Row(
                    label,
                    float(r["estimate"]),
                    float(r["ci_low"]),
                    float(r["ci_high"]),
                    head_color,
                    hollow=_is_forks(r),
                    n=f"{n:,.0f}"
                    if (n := _num(r, "n") or (n_confirm if rnd == "confirm" else None))
                    else "",
                    lines=len(_wrap(label, 36)),
                )
            )
    margin = next((abs(m) for r in figure.rows if (m := _num(r, "margin"))), None)
    return _Forest(
        rows,
        reference=figure.reference if figure.reference is not None else 0.0,
        margin=margin,
        xlabel=_axis_text(figure),
        interval=_interval(figure, w),
        w=w,
        title=title,
    )


def _tree_panel(figure: FigureData, w: dict[str, str]) -> _Forest:
    kept, _ = tree_rows(figure)
    colors = {"chosen": BLUE, "dropped": GREY, "good": AQUA}
    rows: list[_Row] = []
    for status in dict.fromkeys(str(r.get("status")) for r in kept):
        rows.append(_Row(w.get(status, status), color=colors.get(status, INK2), header=True))
        for r in (x for x in kept if str(x.get("status")) == status):
            label = _label(r.get("label", r.get("node_id", "")))
            rows.append(
                _Row(
                    label,
                    float(r["estimate"]),
                    float(r["ci_low"]),
                    float(r["ci_high"]),
                    colors.get(status, INK2),
                    hollow=status == "dropped",
                    lines=len(_wrap(label, 36)),
                )
            )
    return _Forest(
        rows,
        reference=figure.reference if figure.reference is not None else 0.0,
        margin=None,
        xlabel=_axis_text(figure),
        interval=_interval(figure, w),
        w=w,
        first_head=figure.x.label,
    )


def _is_subgroups(figure: FigureData) -> bool:
    return any(r.get("role") == "subgroup" for r in figure.rows)


def _subgroup_panel(figure: FigureData, w: dict[str, str]) -> _Forest:
    """The estimate within each level of each covariate, a header per covariate; a level with a
    group too small to estimate has the package's note and no mark."""
    rows: list[_Row] = [_Row(w["confirm"], color=ORANGE, header=True)]
    for r in (x for x in figure.rows if x.get("role") == "overall"):
        rows.append(_estimate_row(r, w, str(r.get("label", ""))))
    covariates = list(
        dict.fromkeys(str(r["covariate"]) for r in figure.rows if r.get("role") == "subgroup")
    )
    for name in covariates:
        own = [r for r in figure.rows if r.get("covariate") == name]
        rows.append(_Row(_label(own[0].get("covariate_label") or name), color=INK2, header=True))
        rows += [_estimate_row(r, w, _label(r.get("level_label") or r.get("level"))) for r in own]
    margin = next((abs(m) for r in figure.rows if (m := _num(r, "margin"))), None)
    return _Forest(
        rows,
        reference=figure.reference if figure.reference is not None else 0.0,
        margin=margin,
        xlabel=_axis_text(figure),
        interval=_interval(figure, w),
        w=w,
        first_head=w["subgroup"],
    )


def _estimate_row(r: dict, w: dict[str, str], label: str) -> _Row:
    n = _num(r, "n")
    numbers = [_num(r, k) for k in ("estimate", "ci_low", "ci_high")]
    return _Row(
        label,
        *(numbers if None not in numbers else (None, None, None)),
        color=ORANGE,
        n=f"{n:,.0f}" if n else "",
        lines=len(_wrap(label, 36)),
        note="" if None not in numbers else str(r.get("note") or ""),
    )


class _Spec(_Panel):
    """The estimate for every subset of the adjustment set, sorted, with the subset below it."""

    def __init__(self, figure: FigureData, names: dict[str, str], w: dict[str, str], title: str):
        self.rows = sorted(
            (r for r in figure.rows if _num(r, "estimate") is not None), key=lambda r: r["spec"]
        )
        planned = next((r for r in self.rows if r.get("planned")), None)
        first = planned or (self.rows[0] if self.rows else {})
        self.covariates = [c for c in str(first.get("included", "")).split("|") if c]
        self.names, self.w, self.title, self.figure = names, w, title, figure
        self.matrix = max(0.55, 0.17 * len(self.covariates))
        self.height = TITLE_H + 1.75 + 0.08 + self.matrix + 0.5

    def draw(self, fig, top: float, total: float) -> None:
        self.head(fig, top, total)
        left, width = 2.6, TEXT_W - 2.6 - 0.1
        y0 = top + TITLE_H
        ax = fig.add_axes(self.frame(y0, 1.75, left, width, total))
        ref = self.figure.reference
        count = len(self.rows)
        xs = list(range(count))
        low, high = [r["ci_low"] for r in self.rows], [r["ci_high"] for r in self.rows]
        excludes = [ref is not None and not (a <= ref <= b) for a, b in zip(low, high, strict=True)]
        ax.fill_between(xs, low, high, color=GREY, alpha=0.3, lw=0, step="mid")
        ax.fill_between(
            xs,
            low,
            high,
            where=excludes,
            color=BLUE,
            alpha=0.3,
            lw=0,
            step="mid",
        )
        ax.plot(xs, [r["estimate"] for r in self.rows], "-", lw=1.1, color=INK2)
        at = next((i for i, r in enumerate(self.rows) if r.get("planned")), None)
        if at is not None:
            ax.plot(at, self.rows[at]["estimate"], "s", ms=5, color=ORANGE, zorder=4)
            ax.annotate(
                self.w["planned"],
                (at, self.rows[at]["estimate"]),
                xytext=(0.03, 0.96),
                textcoords="axes fraction",
                va="top",
                fontsize=7,
                color=ORANGE,
                bbox={"fc": "white", "ec": "none", "alpha": 0.9, "pad": 1.5},
                arrowprops={"arrowstyle": "-", "color": ORANGE, "lw": 0.7},
            )
        if ref is not None:
            ax.axhline(ref, color=INK2, lw=0.7, ls=":")
        ax.set_xlim(-0.5, count - 0.5)
        ax.set_xticks([])
        ax.set_ylabel("\n".join(_wrap(_axis_text(self.figure), 28)), fontsize=7.3)
        ax.grid(axis="y", color=RULE, lw=0.5)
        ax.set_axisbelow(True)
        grid = fig.add_axes(self.frame(y0 + 1.83, self.matrix, left, width, total), sharex=ax)
        matrix = [
            [1.0 if name in str(r["included"]).split("|") else 0.0 for r in self.rows]
            for name in self.covariates
        ]
        grid.imshow(matrix, aspect="auto", cmap="Greys", vmin=0, vmax=1.4, interpolation="nearest")
        grid.set_yticks(
            range(len(self.covariates)),
            [_clip(self.names.get(c, c), 44) for c in self.covariates],
            fontsize=6.6,
        )
        grid.tick_params(axis="y", length=0)
        grid.set_xticks([])
        for side in ("left", "bottom"):
            grid.spines[side].set_visible(False)
        grid.set_xlabel(f"{self.w['spec_axis']}  (n = {count:,})", fontsize=7.3)


def _clip(text: str, width: int) -> str:
    return text if len(text) <= width else text[: width - 1].rstrip() + "…"


class _Null(_Panel):
    """The statistic of each permutation in bins, with the observed one as a line."""

    def __init__(self, figure: FigureData, w: dict[str, str], title: str):
        self.bins = [r for r in figure.rows if _num(r, "bin_low") is not None]
        self.observed = next((r for r in figure.rows if r.get("role") == "observed"), {})
        self.figure, self.w, self.title = figure, w, title
        self.height = TITLE_H + 1.7 + 0.55

    def draw(self, fig, top: float, total: float) -> None:
        self.head(fig, top, total)
        ax = fig.add_axes(self.frame(top + TITLE_H, 1.7, 0.7, TEXT_W - 1.0, total))
        for r in self.bins:
            lo, hi = float(r["bin_low"]), float(r["bin_high"])
            height = float(r[self.figure.y.field])
            ax.bar((lo + hi) / 2, height, width=(hi - lo) * 0.94, color=GREY, lw=0)
        seen = _num(self.observed, "observed")
        if seen is not None:
            ax.axvline(seen, color=ORANGE, lw=1.6)
            p = _num(self.observed, "p_value")
            ax.text(
                seen,
                1.0,
                f" {self.w['observed']} t = {_fmt(seen)}"
                + (f", p = {p:.3f}" if p is not None else ""),
                transform=ax.get_xaxis_transform(),
                ha="left" if seen < sum(ax.get_xlim()) / 2 else "right",
                va="top",
                fontsize=7.2,
                color=ORANGE,
            )
        ax.set_ylim(0, ax.get_ylim()[1] * 1.22)
        ax.set_xlabel(self.figure.x.label, fontsize=7.3)
        ax.set_ylabel(self.figure.y.label, fontsize=7.3)
        ax.grid(axis="y", color=RULE, lw=0.5)
        ax.set_axisbelow(True)


def _covariate_names(pkg: ExperimentResultPackage) -> dict[str, str]:
    """The plain label of each covariate the package's figures carry."""
    found: dict[str, str] = {}
    for f in pkg.figures:
        for r in f.rows:
            plain = r.get("covariate_label") or (None if r.get("role") else r.get("label"))
            if r.get("covariate") and plain:
                found[str(r["covariate"])] = str(plain)
    return found


def _evalue_rows(figure: FigureData) -> list[tuple[str, float, float]]:
    out = []
    for r in figure.rows:
        point = _num(r, "evalue_point")
        if point is None:
            continue
        limit = _num(r, "evalue_limit")
        out.append((_label(r.get("label", "")), point, 1.0 if limit is None else limit))
    return out


def _role(treatment_id: str, pkg: ExperimentResultPackage) -> int:
    """The compared-against models first, so a model keeps its mark whatever else is drawn."""
    given = pkg.protocol.specification.treatments
    role = next((t.role for t in given if t.treatment_id == treatment_id), "")
    return 0 if role in ("control", "baseline", "reference") else 1


def panels_of(ex: Exhibit, pkg: ExperimentResultPackage, language: str) -> list[_Panel]:
    w = words(language)
    if ex.layout == "result":
        return [_result_panel(ex.lead, pkg, w, forks=False)]
    if ex.layout == "robustness":
        out: list[_Panel] = []
        by_kind = {f.kind: f for f in ex.panels}
        titled = len(ex.panels) > 1
        if "estimates" in by_kind:
            out.append(
                _result_panel(
                    by_kind["estimates"],
                    pkg,
                    w,
                    forks=True,
                    title=("(a)  " if titled else "") + w["panel_forks"],
                )
            )
        if "sensitivity" in by_kind:
            rows = _evalue_rows(by_kind["sensitivity"])
            out.append(_Scale(rows, w, title=("(b)  " if titled else "") + w["panel_evalue"]))
        return out
    if ex.layout == "data":
        stats = next((f for f in ex.panels if "median" in f.rows[0] or "q25" in f.rows[0]), None)
        bins = next((f for f in ex.panels if "bin_low" in f.rows[0]), None)
        return [_Data(stats, bins, w)]
    if ex.layout == "proportion":
        return [_Bars(ex.lead, w)]
    if ex.layout == "tree":
        return [_tree_panel(ex.lead, w)]
    if ex.layout == "balance":
        return [_Love(ex.lead, w)]
    if ex.layout == "subgroups":
        return [_subgroup_panel(ex.lead, w)]
    if ex.layout == "decisions":
        return [_Decisions(ex.panels, w)]
    if ex.layout == "calibration":
        order = [t.treatment_id for t in pkg.protocol.specification.treatments]
        return [_Calibration(ex.panels, sorted(order, key=lambda t: _role(t, pkg)), w)]
    if ex.layout == "specification":
        titled = len(ex.panels) > 1
        out = []
        for f in ex.panels:
            if f.layout == "spec_curve":
                title = ("(a)  " if titled else "") + w["panel_spec"]
                out.append(_Spec(f, _covariate_names(pkg), w, title))
            else:
                out.append(_Null(f, w, ("(b)  " if titled else "") + w["panel_null"]))
        return out
    return []


def build(ex: Exhibit, pkg: ExperimentResultPackage, language: str = "en"):
    """The matplotlib figure of a kinded exhibit: its panels stacked at the paper's text width."""
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    panels = panels_of(ex, pkg, language)
    total = sum(p.height for p in panels) + 0.05 * len(panels)
    with matplotlib.rc_context(_style()):
        fig = plt.figure(figsize=(TEXT_W, total))
        top = 0.0
        for p in panels:
            p.draw(fig, top, total)
            top += p.height + 0.05
    return fig


# ---------------------------------------------------------------- captions
#: How the record's unit names what a share is taken over ("share of dropouts").
SHARE_OF = "share of "


def caption(ex: Exhibit, pkg: ExperimentResultPackage, language: str = "en") -> str:
    """A figure's caption, which reads apart from the text: what it is, the rows and interval,
    one sentence on how to read it and the round. No sentence states a finding."""
    c = captions(language)
    n = confirmation_rows(pkg)
    nn = c["n_rows"].format(n=f"{n:,}") if n else ""
    interval = _interval(ex.lead, words(language))
    title = ex.lead.title.rstrip(".") + "."
    parts: list[str] = [title]
    if ex.layout == "result":
        est = _estimates(ex.lead.rows)
        ref = ex.lead.reference if ex.lead.reference is not None else 0.0
        parts.append(
            c["estimates"].format(
                interval=interval,
                ref=c["ref_zero"] if ref == 0 else c["ref_value"].format(value=f"{ref:g}"),
            )
        )
        if any(r.get("round") == "explore" for r in est):
            parts.append(c["explore"])
        if any(r.get("round", "confirm") == "confirm" for r in est):
            parts.append(c["confirm"].format(n=nn))
            parts.append(c["result_read"])
        parts += [
            c[k]
            for k in ("development", "sealed", "all_rows")
            if any(r.get("round") == k for r in est)
        ]
        if margin := next((abs(m) for r in est if (m := _num(r, "margin"))), None):
            parts.append(c["margin_read"].format(margin=f"{margin:g}"))
    elif ex.layout == "robustness":
        kinds = {f.kind for f in ex.panels}
        if len(kinds) > 1:
            parts[0] = c["robust_title"]
        if "estimates" in kinds:
            parts.append(c["forks"].format(n=nn))
            parts.append(c["estimates"].format(interval=interval, ref=c["ref_zero"]))
        if "sensitivity" in kinds:
            parts.append(c["evalue"] if "estimates" in kinds else c["evalue"].replace("(b) ", ""))
    elif ex.layout == "data":
        stats = next((f for f in ex.panels if "median" in f.rows[0] or "q25" in f.rows[0]), None)
        bins = next((f for f in ex.panels if "bin_low" in f.rows[0]), None)
        if stats is not None:
            whisk = any(_num(r, "q05") is not None for r in stats.rows)
            line = c["dist" if whisk else "dist_no_whisker"]
            parts.append(line if bins else line.replace("(a) ", ""))
        if bins is not None:
            parts.append(c["bins"] if stats else c["bins"].replace("(b) ", ""))
        if ex.lead.rows[0].get("round") is None:  # a newer figure's title names its rows
            parts.append(c["data_round"])
    elif ex.layout == "proportion":
        # What each bar's n counts is what its share is taken over, as the figure's unit says
        # ("share of dropouts"): never the rows of the group when the share is of fewer.
        unit = ex.lead.y.unit or ""
        counted = unit.removeprefix(SHARE_OF) if unit.startswith(SHARE_OF) else c["rows"]
        said = c["proportion"]
        if all(_num(r, "ci_low") is None for r in ex.lead.rows):
            said = c["proportion_bare"]
        parts.append(said.format(interval=interval, counted=counted))
    elif ex.layout == "tree":
        parts.append(c["tree_head"])
        parts.append(c["tree_read"].format(interval=interval))
        skipped = tree_rows(ex.lead)[1]
        if skipped:
            parts.append(c["tree_skipped"].format(k=skipped))
    elif ex.layout == "balance":
        paired = any(_num(r, "smd_before") is not None for r in ex.lead.rows)
        parts.append(c["balance"] if paired else c["balance_one"].format(n=nn))
    elif ex.layout == "decisions":
        parts[0] = c["decisions_title"]
        parts.append(c["decisions"].format(interval=interval))
    elif ex.layout == "calibration":
        parts[0] = c["calibration_title"]
        most = max(len(points) for f in ex.panels for points in _curves(f).values())
        parts.append(c["calibration"].format(k=most))
    elif ex.layout == "subgroups":
        ref = ex.lead.reference if ex.lead.reference is not None else 0.0
        parts.append(
            c["subgroups"].format(
                interval=interval,
                ref=c["ref_zero"] if ref == 0 else c["ref_value"].format(value=f"{ref:g}"),
                round=c["round_tag"].format(n=nn),
            )
        )
    elif ex.layout == "specification":
        curve = next((f for f in ex.panels if f.layout == "spec_curve"), None)
        if curve is not None:
            ref = curve.reference if curve.reference is not None else 0.0
            line = c["spec"].format(
                interval=_interval(curve, words(language)),
                ref=c["ref_zero"] if ref == 0 else c["ref_value"].format(value=f"{ref:g}"),
                round=c["round_tag"].format(n=nn),
            )
            parts.append(line if len(ex.panels) > 1 else line.replace("(a) ", ""))
        if any(f.layout == "permutation_null" for f in ex.panels):
            parts.append(c["null"] if curve else c["null"].replace("(b) ", ""))
    return " ".join(parts)

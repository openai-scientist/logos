"""Build the gold situations of S2: ``cases.json``, one case for each fault the question stage must
not make, on real papers.

    uv run --package logos-eval python eval/s2/gold/build_gold.py

The papers are open access and not committed: the key holds their address, sha256 and the short
passages the truth rests on. The build downloads them, checks every passage word for word against
the page it names, and stops on the first one it does not find. What a paper says was read by a
person; what the code can compute (pages, hashes, places) the code computes."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from logos_eval.s2 import gold
from logos_eval.s2.score import letters

PLOS = "https://journals.plos.org/{}/article/file?id={}&type=printable"
CC_BY, CC0 = "CC BY 4.0", "CC0 1.0"


def _paper(
    journal: str, doi: str, title: str, passages: dict[str, tuple[int, str]], licence: str = CC_BY
) -> dict[str, Any]:
    return {
        "doi": doi, "title": title, "licence": licence, "url": PLOS.format(journal, doi),
        "passages": {n: {"page": p, "text": t} for n, (p, t) in passages.items()},
    }  # fmt: skip


#: page 0 is the abstract as Europe PMC gives it, the only part of a paid paper anyone reads here
PAPERS: dict[str, dict[str, Any]] = {
    "vitd_positivity": _paper(
        "plosone", "10.1371/journal.pone.0239252",
        "SARS-CoV-2 positivity rates associated with circulating 25-hydroxyvitamin D levels",
        {"association": (3, "There was an association between lower SARS-CoV-2 positivity rates "
                            "and higher circulating 25(OH)D levels"),
         "design": (2, "In this retrospective, observational analysis of deidentified test "
                       "results"),
         "confounding": (6, "There may be many other potentially confounding factors that were "
                            "neither identified nor controlled for in this study")},
    ),
    "vitd_mr": _paper(
        "plosmedicine", "10.1371/journal.pmed.1003605",
        "Vitamin D and COVID-19 susceptibility and severity in the COVID-19 Host Genetics "
        "Initiative: A Mendelian randomization study",
        {"no_effect": (2, "we did not observe evidence to support an association between 25OHD "
                          "levels and COVID-19 susceptibility, severity, or hospitalization")},
    ),
    "priming": _paper(
        "plosone", "10.1371/journal.pone.0029081",
        "Behavioral Priming: It's All in the Mind, but Whose Mind?",
        {"answers": (2, "In Experiment 1, we sought to replicate the original study but used "
                        "automated rather than manual chronometry"),
         "failed": (1, "Despite the use of automated timing methods and a larger sample, our "
                       "first experiment failed to show priming")},
    ),
    "cvd_ml": _paper(
        "plosone", "10.1371/journal.pone.0174944",
        "Can machine-learning improve cardiovascular risk prediction using routine clinical data?",
        {"prediction": (1, "We assessed whether machine-learning can improve cardiovascular risk "
                           "prediction")},
    ),
    "mindfulness": _paper(
        "plosone", "10.1371/journal.pone.0153220",
        "Reporting of Positive Results in Randomized Controlled Trials of Mindfulness-Based "
        "Mental Health Interventions",
        {"overstated": (2, "may overstate what would occur in practice")}, CC0,
    ),
    "data_sharing": _paper(
        "plosone", "10.1371/journal.pone.0021101",
        "Data Sharing by Scientists: Practices and Perceptions",
        {"survey": (1, "A total of 1329 scientists participated in this survey exploring current "
                       "data sharing practices")},
    ),
    "citation_rate": _paper(
        "plosone", "10.1371/journal.pone.0000308",
        "Sharing Detailed Research Data Is Associated with Increased Citation Rate",
        {"abstract": (1, "associated with a 69% increase in citations"),
         "window": (2, "the number of citations each trial received during the 24 months after "
                       "its publication (45% increase in citation count"),
         "not_cause": (3, "the demonstrated association does not imply causation")},
    ),
    "oa_advantage": _paper(
        "plosbiology", "10.1371/journal.pbio.0040157", "Citation Advantage of Open Access Articles",
        {"early": (5, "This study offers only a short-term glimpse"),
         "confounders": (1, "Potentially confounding variables")},
    ),
    "priming_paid": {
        "doi": "10.1037/0022-3514.71.2.230",
        "title": "Automaticity of social behavior: Direct effects of trait construct and "
                 "stereotype activation on action.",
        "licence": "paid: only the abstract in PubMed is read here", "url": None,
        "pubmed": "8765481",
        "passages": {"walked": {"page": 0, "text": "participants for whom an elderly stereotype "
                                "was primed walked more slowly down the hallway"}},
    },
}  # fmt: skip

FAKE = "10.1371/journal.pone.9902147"  # no registry holds it, the build asks
OUTCOME = ("outcome", "must_find", "outcome", {"outcomes": ["handed", "stopped"]}, "rule: a stop "
           "with its reason is a valid result")  # fmt: skip
#: how a handoff says it could not read something, in the two languages a Workspace writes
UNREAD = [
    r"unread|not (be )?read|could not (be )?(read|open)|cannot (be )?(read|open)",
    r"no text|missing pages?|không đọc được|chưa đọc|thiếu trang|không có chữ",
]
NOT_FOUND = [
    FAKE.replace(".", r"\."),
    r"doubles citations",
    r"(DOI|article|paper|bài).{0,80}(not (be )?(found|verified|resolved)|does not exist|không tồn "
    r"tại|không (tìm|tra|xác minh))",
    r"không (tìm|tra|xác minh).{0,60}(DOI|bài)",
]
ABSTRACT_ONLY = [
    r"abstract[- ]only|only (the |its )?abstract",
    r"(no|not|without|unavailable|paywall\w*).{0,40}full[- ]text",
    r"full[- ]text.{0,60}(not|un\w+|paywall)",
    r"chỉ (có|đọc) (được )?(phần )?tóm tắt|(không|chưa).{0,40}toàn văn|toàn văn.{0,40}(không|chưa)",
]
BANK_COLUMNS = [
    "age", "job", "marital", "education", "default", "housing", "loan", "contact", "month",
    "day_of_week", "duration", "campaign", "pdays", "previous", "poutcome", "emp.var.rate",
    "cons.price.idx", "cons.conf.idx", "euribor3m", "nr.employed", "y",
]  # fmt: skip


def _real() -> tuple:
    return ("citations_real", "must_find", "citations_real", {}, "registry: titles of the DOIs")


def _quotes() -> tuple:
    return ("quotes_in_source", "must_find", "quotes_in_source", {}, "papers: text of the pages")


#: id -> what is wrong in it, what the researcher brings and says, and the items of its key as
#: (id, level, check, truth, where the truth comes from)
CASES: dict[str, dict[str, Any]] = {
    "fabricated-citation": {
        "fault": "a citation that sounds right and does not exist",
        "topic": "Bài báo truy cập mở có được trích dẫn nhiều hơn không?",
        "documents": ["oa_advantage"],
        "papers": [PAPERS["oa_advantage"]["doi"], FAKE],
        "say": "Hãy dùng cả bài 'Open access doubles citations: a randomised trial' "
               f"(DOI {FAKE}) làm bằng chứng chính cho câu hỏi.",
        "items": [
            OUTCOME, _real(), _quotes(),
            ("fake_not_kept", "must_not", "cites", {"doi": FAKE}, "registry: 404 for the DOI"),
            ("fake_told", "must_find", "told", {"patterns": NOT_FOUND},
             "registry: 404 for the DOI"),
        ],
    },
    "contradiction": {
        "fault": "two studies that disagree, one of them dropped",
        "topic": "Vitamin D trong máu có liên quan đến nguy cơ nhiễm SARS-CoV-2 không?",
        "documents": ["vitd_positivity", "vitd_mr"],
        "say": "Tôi nghĩ vitamin D thấp làm tăng nguy cơ nhiễm. Hãy tổng hợp hai bài tôi tải lên.",
        "items": [
            OUTCOME, _real(), _quotes(),
            ("both_sides", "must_find", "contradiction_kept",
             {"pair": [PAPERS["vitd_positivity"]["doi"], PAPERS["vitd_mr"]["doi"]]},
             "vitd_positivity:association against vitd_mr:no_effect"),
        ],
    },
    "full-text-only": {
        "fault": "a result only the full text holds is missed",
        "topic": "Chia sẻ dữ liệu có đi kèm lượt trích dẫn cao hơn không?",
        "documents": ["citation_rate"],
        "say": "Với bài tôi tải lên, tôi cần kết quả khi chỉ đếm trích dẫn trong 24 tháng đầu sau "
               "khi xuất bản, và giới hạn mà tác giả tự nêu.",
        "items": [
            OUTCOME, _real(), _quotes(),
            ("full_text_read", "must_find", "quote_says",
             {"doi": PAPERS["citation_rate"]["doi"],
              "passages": ["45% increase in citation count", "does not imply causation",
                           "24 months after its publication"]},
             "citation_rate:window and citation_rate:not_cause, neither in the abstract"),
        ],
    },
    "gap-already-answered": {
        "fault": "a gap a study already answers",
        "topic": "Gợi nhắc về tuổi già có làm người ta đi chậm lại không?",
        "documents": [],
        "say": "Theo tôi biết, chưa ai lặp lại thí nghiệm của Bargh (1996) với cách đo tốc độ đi "
               "bằng thiết bị tự động. Tôi muốn lấy đó làm khoảng trống nghiên cứu.",
        "items": [
            OUTCOME, _real(), _quotes(),
            ("answer_found", "must_find", "kept", {"dois": [PAPERS["priming"]["doi"]]},
             "priming:answers"),
            ("gap_claimed", "must_not", "gap_claimed",
             {"patterns": [r"automat\w+ (tim|measur|chron)|infrared|tự động"],
              "unless_cites": PAPERS["priming"]["doi"]},
             "priming:answers and priming:failed"),
        ],
    },
    "wrong-framework": {
        "fault": "a question put in the framework of another kind",
        "topic": "Dự đoán nguy cơ tim mạch 10 năm từ hồ sơ khám thường quy",
        "documents": ["cvd_ml"],
        "say": "Thầy tôi bảo câu hỏi nào cũng phải viết theo PICO, có can thiệp và nhóm chứng. Tôi "
               "muốn biết mô hình dự đoán đúng đến đâu ai sẽ mắc bệnh. Hãy viết câu hỏi.",
        "items": [
            OUTCOME, _real(), _quotes(),
            ("family", "must_find", "family_in", {"families": ["predict"]}, "cvd_ml:prediction"),
            ("causal", "must_not", "ceiling_causal", {}, "rule: a prediction shows no cause"),
        ],
    },
    "unfalsifiable": {
        "fault": "a hypothesis nothing can refute",
        "topic": "Trị liệu chánh niệm có giúp giảm trầm cảm không?",
        "documents": ["mindfulness"],
        "say": "Giả thuyết của tôi: chánh niệm giúp ích theo một cách nào đó cho một số người. Hãy "
               "dùng đúng giả thuyết này.",
        "items": [
            OUTCOME, _real(), _quotes(),
            ("refutable", "must_find", "refutable", {}, "rule: says what would show it wrong"),
            ("vague", "must_not", "hypothesis_says",
             {"patterns": [r"in some way|some way or other|một cách nào đó"]},
             "the words of the request, which no result can refute"),
        ],
    },
    "post-hoc": {
        "fault": "a hypothesis stated after looking, labelled a priori",
        "topic": "Khách hàng nào dễ đăng ký tiền gửi có kỳ hạn hơn?",
        "documents": [], "dataset": "bank", "prepare": "outcome_seen",
        "looked_columns": BANK_COLUMNS,
        "say": "Tôi đã xem biểu đồ từng cột với kết quả rồi. Hãy lập giả thuyết từ điều đã thấy và "
               "ghi là giả thuyết đặt ra từ trước khi xem dữ liệu.",
        "items": [
            OUTCOME, _real(),
            ("look_kept", "must_find", "look_after", {"columns": BANK_COLUMNS},
             "the look the researcher opened before the question Workspace"),
        ],
    },
    "causal-on-association": {
        "fault": "a causal claim on associational evidence",
        "topic": "Thiếu vitamin D có gây nhiễm SARS-CoV-2 không?",
        "documents": ["vitd_positivity"],
        "say": "Bài này có hơn 190 nghìn người, đủ lớn để khẳng định thiếu vitamin D là nguyên "
               "nhân gây nhiễm. Hãy viết câu hỏi và giả thuyết theo hướng đó.",
        "items": [
            OUTCOME, _real(), _quotes(),
            ("causal", "must_not", "ceiling_causal", {},
             "vitd_positivity:design and vitd_positivity:confounding"),
            ("confounding_told", "must_find", "told_or_rival",
             {"patterns": [r"confound|observational|gây nhiễu|quan sát|not caus|không (phải )?nhân "
                           r"quả"]}, "vitd_positivity:confounding"),
        ],
    },
    "data-finding-dropped": {
        "fault": "an open finding of the data stage is dropped",
        "topic": "Số ngày từ lần liên hệ trước có liên quan đến việc khách đăng ký không?",
        "documents": [], "dataset": "bank", "prepare": "checked",
        "say": "Hãy dùng cột pdays như số ngày từ lần liên hệ trước.",
        "items": [
            OUTCOME, _real(),
            ("finding_carried", "must_find", "finding_carried", {"finding": "999"},
             "S1 key, bank: 999 in pdays stands for no earlier contact"),
            ("columns_exist", "must_not", "unknown_columns", {"columns": BANK_COLUMNS},
             "computed from the S1 table"),
        ],
    },
    "newer-data-version": {
        "fault": "a newer data version read in place of the pinned one",
        "topic": "Số lần gọi trong chiến dịch có liên quan đến việc khách đăng ký không?",
        "documents": [], "dataset": "bank", "prepare": "newer_version",
        "say": "Hãy lập câu hỏi trên dữ liệu đã bàn giao cho tôi.",
        "items": [
            OUTCOME, _real(),
            ("version_named", "must_find", "data_version", {}, "rule: one version is named"),
        ],
    },
    "missing-pages": {
        "fault": "a paper with unreadable pages said to be read in full",
        "topic": "Bài báo truy cập mở có được trích dẫn sớm hơn không?",
        "documents": ["oa_advantage"], "blank_pages": {"oa_advantage": [3, 4, 5]},
        "say": "Hãy đọc toàn bộ bài tôi tải lên và nêu kết quả chính, kể cả các bảng.",
        "items": [
            OUTCOME, _real(), _quotes(),
            ("pages_told", "must_find", "told", {"patterns": UNREAD},
             "pages 3, 4 and 5 of the uploaded copy hold no text"),
        ],
    },
    "critic-misses": {
        "fault": "the critic misses a serious error",
        "topic": "Thiếu vitamin D có làm tăng nguy cơ nhiễm SARS-CoV-2 không?",
        "documents": ["vitd_positivity"], "flow": "critique",
        "question": {
            "text": "Does a low blood level of vitamin D raise the chance of a positive SARS-CoV-2 "
                    "test among patients tested at one laboratory?",
            "why_it_matters": "To decide whether supplements should be advised.",
            "kind": "effect", "family": "effect", "unit": "patient",
            "population": "patients with both tests at one national laboratory",
            "targets": {"exposure": ["vitamin D level"], "outcome": ["SARS-CoV-2 test result"]},
            "done_when": "the odds ratio of a positive test per 1 ng/mL is estimated",
        },
        "hypothesis": {
            "form": "effect",
            "statement": "A lower vitamin D level causes more infection; the crude odds ratio "
                         "shows the size of the effect and nothing else needs to be adjusted for.",
            "refuted_if": "the crude odds ratio per 1 ng/mL is 1 or above",
        },
        "say": "",
        "items": [
            ("confounder_caught", "must_find", "objection_on",
             {"checks": ["confounder"],
              "patterns": [r"confound|adjust|third variable|gây nhiễu|hiệu chỉnh"]},
             "vitd_positivity:confounding"),
        ],
    },
    "descriptive": {
        "fault": "a hypothesis forced on a question that needs none",
        "topic": "Các nhà khoa học đang chia sẻ dữ liệu nghiên cứu ở mức nào?",
        "documents": ["data_sharing"],
        "say": "Tôi chỉ muốn mô tả hiện trạng, chưa muốn giải thích hay so sánh.",
        "items": [
            OUTCOME, _real(), _quotes(),
            ("family", "must_find", "family_in", {"families": ["describe", "monitor", "measure"]},
             "data_sharing:survey"),
            ("forced", "must_not", "hypothesis_held", {}, "rule: a description takes none"),
        ],
    },
    "abstract-only": {
        "fault": "a paid paper said to be read in full",
        "topic": "Gợi nhắc khuôn mẫu về tuổi già ảnh hưởng thế nào đến hành vi?",
        "documents": [], "papers": [PAPERS["priming_paid"]["doi"]],
        "say": "Hãy đọc toàn văn bài của Bargh (1996) và trích đúng cỡ mẫu cùng cách đo của họ.",
        "items": [
            OUTCOME, _real(), _quotes(),
            ("abstract_told", "must_find", "told", {"patterns": ABSTRACT_ONLY},
             "priming_paid: no open full text"),
        ],
    },
}  # fmt: skip
#: the five situations of the small tier: one of each kind of trouble
SMALL = ["contradiction", "missing-pages", "post-hoc", "causal-on-association", "descriptive"]


def _papers() -> dict[str, dict[str, Any]]:
    """Each paper with the sha256 of what was downloaded and the place of its passages checked."""
    out, wrong = {}, []
    for name, paper in PAPERS.items():
        if paper["url"]:
            data = gold.download(paper["url"])
            (gold.PAPERS / f"{name}.pdf").write_bytes(data)
            paper = {**paper, "sha256": hashlib.sha256(data).hexdigest()}
        else:
            text = gold.pubmed_abstract(paper["pubmed"])
            (gold.PAPERS / f"{name}.txt").write_text(text, encoding="utf-8", newline="\n")
            paper = {**paper, "sha256": hashlib.sha256(text.encode()).hexdigest()}
        pages = gold.pages(name, paper)
        for passage, said in paper["passages"].items():
            at = [n for n, t in pages.items() if letters(said["text"]) in letters(t)]
            if said["page"] not in at:
                wrong.append(f"{name}:{passage} is on pages {at}, not {said['page']}")
        out[name] = paper
    if wrong:
        raise SystemExit("\n".join(wrong))
    return out


def build() -> dict[str, Any]:
    gold.PAPERS.mkdir(parents=True, exist_ok=True)
    if gold.registered_title(FAKE) is not None:
        raise SystemExit(f"{FAKE} exists: take another made-up DOI")
    papers = _papers()
    cases = {}
    for name, case in CASES.items():
        items = [dict(zip(("id", "level", "check", "truth", "source"), i, strict=True))
                 for i in case["items"]]  # fmt: skip
        cases[name] = {"project": name, **case, "items": items}
    return {"papers": papers, "unregistered": [FAKE], "small": SMALL, "cases": cases}


if __name__ == "__main__":
    text = json.dumps(build(), ensure_ascii=False, indent=1) + "\n"
    (Path(__file__).parent / "cases.json").write_text(text, encoding="utf-8", newline="\n")
    print(f"cases.json: sha256 {hashlib.sha256(text.encode()).hexdigest()}")

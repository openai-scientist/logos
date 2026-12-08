"""The experiment result package of a run as a reader takes it, at two levels: the research
overview (opens first) and the full research package, with the three kinds of reproducibility and
the export. It is built over what the stages have handed over so far, so it reads before the run
ends and names what is missing.

Pure: every number is one a stage computed, read from its objects and printed in the run's
language. A model's words are the reading the execution stage already filled, marked as the
model's."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from html import escape
from typing import Any

from logos_contract.artifacts import SettledPremise
from logos_contract.handoff_finding import (
    CLAIM_WORDS,
    PLACE_WORDS,
    ResearchFinding,
    bound_words,
    computation_words,
    exposure_words,
    next_step_words,
    premise_words,
)

from management.research.package import stories, tables
from management.research.package.common import (
    BUNDLE,
    HYPOTHESES,
    LOCK,
    MODEL,
    PLAN,
    RESULT,
    SNAPSHOT,
    as_dict,
    as_list,
    get,
    main_id,
    main_result,
    main_verdict,
    plain,
    plan_hypotheses,
)
from management.research.package.erp_sections import (
    STAGE_NAMES,
    STATE_WORDS,
    Handoff,
    Section,
    is_complete,
    pick,
    sections,
    title_of,
)
from management.research.package.finding import _filler, findings_of
from management.research.package.vega import said

_WORDS = {
    "title": ("Experiment result package", "Gói kết quả thí nghiệm"),
    "complete": ("Complete", "Đầy đủ"),
    "partial": ("Partial", "Chưa đầy đủ"),
    "overview": ("Research overview", "Tổng quan nghiên cứu"),
    "full": ("Full research package", "Gói nghiên cứu đầy đủ"),
    "sections": ("Sections of this package", "Các phần của gói"),
    "answers": ("The answer to each hypothesis", "Câu trả lời cho từng giả thuyết"),
    "key_figures": ("Key figures", "Hình chính"),
    "estimates": ("Estimates", "Các ước lượng"),
    "limits": ("Limits that change a claim", "Giới hạn làm thay đổi kết luận"),
    "next": ("Next work", "Việc tiếp theo"),
    "changes": ("What superseded earlier versions", "Những thay đổi so với phiên bản trước"),
    "key_number": ("Key number", "Con số chính"),
    "means": ("What it means", "Ý nghĩa"),
    "notable": ("Notable", "Đáng chú ý"),
    "execution": ("Execution", "Thực thi"),
    "computation": ("Computation", "Tính toán"),
    "verdict": ("Verdict against the locked rule", "Phán quyết theo quy tắc đã khóa"),
    "claim": ("Claim", "Mức kết luận"),
    "why": ("Why", "Căn cứ"),
    "card_limits": ("Limits", "Giới hạn"),
    "card_next": ("What would change it, or what to do next", "Điều gì làm đổi, việc tiếp theo"),
    "none": ("None recorded.", "Không có ghi nhận."),
    "no_estimate": ("No number to show.", "Chưa có con số để trình bày."),
    "interval": (
        "{value}{unit} (95% interval {low} to {high}{rows})",
        "{value}{unit} (khoảng 95%: {low} đến {high}{rows})",
    ),
    "range": (
        "from {low} to {high}{unit} across the locked answers",
        "từ {low} đến {high}{unit} giữa các câu trả lời đã khóa",
    ),
    "confirmation": ("{n} confirmation rows", "{n} dòng xác nhận"),
    "exploration": ("{n} exploration rows", "{n} dòng thăm dò"),
    "unanswered": ("Not answered yet", "Chưa có câu trả lời"),
    "no_finding": (
        "The run holds no finding for this hypothesis: {why}.",
        "Lượt chạy chưa có phát hiện cho giả thuyết này: {why}.",
    ),
    "sealed": (
        "no result is shown before the unseal and the accepted execution",
        "chưa hiển thị kết quả trước khi mở niêm phong và nhận giai đoạn thực thi",
    ),
    "not_computed": ("not computed", "không tính được"),
    "ran": ("ran", "đã chạy"),
    "answered_next": (
        "Wait for the execution stage to hand over its results.",
        "Chờ giai đoạn thực thi bàn giao kết quả.",
    ),
    "under": (
        "Under {premise}: {estimate}, {place}.",
        "Với giả định {premise}: {estimate}, {place}.",
    ),
    "differs": (
        "{analysis} reads {verdict}: {estimate}.",
        "{analysis} cho phán quyết {verdict}: {estimate}.",
    ),
    "chosen": (
        "The figures the assistant chose as carrying the science.",
        "Các hình trợ lý chọn vì mang nội dung khoa học.",
    ),
    "not_chosen": (
        "No choice of figures was made; these are the results figures in the order the code "
        "computed them.",
        "Chưa có lựa chọn hình; đây là các hình kết quả theo thứ tự mã tính.",
    ),
}
_ESTIMATE_COLUMNS = (
    ("hypothesis", "giả thuyết"),
    ("analysis", "phân tích"),
    ("measure", "thước đo"),
    ("estimate", "ước lượng"),
    ("lower", "cận dưới"),
    ("upper", "cận trên"),
    ("p", "p"),
    ("rows", "số dòng"),
)
_BY = {
    "researcher": ("The researcher", "Nhà nghiên cứu"),
    "user": ("The researcher", "Nhà nghiên cứu"),
    "pi": ("The AI PI", "PI tự động"),
    "system": ("The Platform", "Nền tảng"),
    "agent": ("The assistant", "Trợ lý"),
    "code": ("Code", "Mã"),
}
_PREPARATION = "dataset"
_REPLAY = "replay"
ANALYSIS_DIR = "reproducibility/analysis"
PRESENTATION_DIR = "reproducibility/presentation"
VERIFICATION_DIR = "reproducibility/verification"


@dataclass
class Run:
    """What the package is built from. ``handoffs`` are the accepted and superseded stage runs,
    oldest first; ``working`` the stages with a run that has not handed over; ``raw`` the stored
    bytes of each accepted object by schema; ``stories`` the accepted story of each stage."""

    handoffs: Sequence[Handoff]
    working: Sequence[str]
    language: str = "en"
    label: str | None = None
    stories: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    raw: Mapping[str, bytes] = field(default_factory=dict)
    answers: Sequence[Mapping[str, Any]] = ()
    premises: Sequence[SettledPremise] = ()
    limits: Sequence[Mapping[str, Any]] = ()

    @property
    def objects(self) -> dict[str, Any]:
        """The newest accepted object of each schema."""
        found: dict[str, Any] = {}
        for handoff in self.handoffs:
            if handoff.accepted:
                found.update(handoff.objects)
        return found


def _w(key: str, language: str, **slots: object) -> str:
    return pick(_WORDS[key], language).format(**slots)


def number(value: Any, language: str) -> str:
    """A computed number as a reader of ``language`` reads it."""
    if value is None:
        return _w("not_computed", language)
    text = said(value)
    if language == "vi" and isinstance(value, float):
        return text.replace(".", ",")
    return text


def _estimate(
    value: Any, low: Any, high: Any, unit: str, rows: Any, part: str, language: str
) -> str:
    if value is None:
        return _w("not_computed", language)
    return _w(
        "interval",
        language,
        value=number(value, language),
        unit=f" {unit}" if unit else "",
        low=number(low, language),
        high=number(high, language),
        rows=f"; {_w(part, language, n=number(rows, language))}" if rows else "",
    )


def _key_number(finding: ResearchFinding, part: str, language: str) -> dict[str, Any] | None:
    chosen = next((a for a in finding.answers if a.selected), None)
    if chosen is None and finding.claim != "conditional" and finding.answers:
        chosen = finding.answers[0]
    if chosen is None:
        across = finding.across
        if across is None or across.estimate_low is None:
            return None
        unit = finding.answers[0].unit if finding.answers else ""
        text = _w(
            "range",
            language,
            low=number(across.estimate_low, language),
            high=number(across.estimate_high, language),
            unit=f" {unit}" if unit else "",
        )
        return {
            "text": text,
            "value": None,
            "unit": unit,
            "low": across.estimate_low,
            "high": across.estimate_high,
            "rows": None,
            "rows_label": part,
        }
    if chosen.estimate is None:
        return None
    return {
        "text": _estimate(
            chosen.estimate, chosen.ci_low, chosen.ci_high, chosen.unit, chosen.rows, part, language
        ),
        "value": chosen.estimate,
        "unit": chosen.unit,
        "low": chosen.ci_low,
        "high": chosen.ci_high,
        "rows": chosen.rows,
        "rows_label": part,
    }


def _notable(
    finding: ResearchFinding, bundle: Mapping[str, Any], hid: str, part: str, language: str
) -> list[str]:
    """What a reader should not miss beside the key number: the other locked answers, the other
    specifications that read differently, what the interval rules out and what the rows had
    been through."""
    lead = next((a for a in finding.answers if a.selected), None)
    if lead is None and finding.claim != "conditional" and finding.answers:
        lead = finding.answers[0]
    found = [
        _w(
            "under",
            language,
            premise=a.premise,
            estimate=_estimate(a.estimate, a.ci_low, a.ci_high, a.unit, a.rows, part, language),
            place=PLACE_WORDS.get(a.verdict, plain(a.verdict)),
        )
        for a in finding.answers
        if a is not lead
    ]
    main = next((str(a.verdict) for a in finding.answers[:1]), "")
    for run in as_list(bundle.get("robustness")):
        verdict = str(run.get("verdict") or "")
        estimate = as_dict(run.get("estimate"))
        if run.get("hypothesis_id") != hid or not verdict or verdict == main or not estimate:
            continue
        found.append(
            _w(
                "differs",
                language,
                analysis=plain(run.get("kind") or run.get("experiment_id")),
                verdict=plain(verdict),
                estimate=_estimate(
                    estimate.get("value"),
                    estimate.get("ci_low"),
                    estimate.get("ci_high"),
                    "",
                    estimate.get("n_used"),
                    part,
                    language,
                ),
            )
        )
    if finding.rules_out is not None:
        found.append(bound_words(finding.rules_out))
    if finding.exposure is not None and finding.exposure.state != "fresh":
        found.append(exposure_words(finding.exposure))
    return found


def answer_cards(run: Run, held: Sequence[Section]) -> list[dict[str, Any]]:
    """One card for each hypothesis, in the one reading pattern: the statement, the key number,
    what it means, what is notable, the states on separate lines, why, the limits and what
    next."""
    objects, language = run.objects, run.language
    bundle = get(objects, BUNDLE)
    findings = findings_of(objects, run.answers, run.premises)
    part = "exploration" if get(objects, PLAN).get("row_mode") == "explore" else "confirmation"
    results = next(s for s in held if s.key == "results")
    deviations = list(dict.fromkeys(s.deviation for s in held if s.deviation))
    fill = _filler(bundle)
    cards = []
    for hypothesis in plan_hypotheses(objects):
        hid = str(hypothesis.get("id"))
        finding = findings.get(hid)
        verdict = main_verdict(bundle, main_id(hypothesis))
        ran = str(as_dict(verdict.get("execution_status")).get("state") or "")
        card: dict[str, Any] = {
            "item_id": f"erp/answer/{hid}",
            "hypothesis_id": hid,
            "label": run.label,
            "codes": {
                "execution_status": ran or None,
                "verdict": verdict.get("verdict"),
                "claim": finding.claim if finding else None,
            },
        }
        if finding is None:
            why = results.reason if results.state != "present" else _w("sealed", language)
            question = str(hypothesis.get("statement") or hypothesis.get("question") or "")
            card |= {
                "statement": f"{_w('unanswered', language)}: {question}",
                "key_number": None,
                "means": _w("no_finding", language, why=why),
                "notable": [],
                "states": {k: _w("not_computed", language) for k in _STATES},
                "why": [],
                "limits": deviations,
                "next": _w("answered_next", language),
            }
            cards.append(card)
            continue
        claim = CLAIM_WORDS.get(finding.claim, plain(finding.claim))
        reading = as_dict(as_dict(finding.reading).get("answer")).get("text")
        place = PLACE_WORDS.get(finding.answers[0].verdict, "") if finding.answers else ""
        why = [finding.reason] if finding.reason else []
        why += list(finding.decided_by)
        why += [premise_words(p) for p in finding.premises if p.state != "open"]
        result = main_result(bundle, main_id(hypothesis))
        card |= {
            "statement": f"{claim}: {finding.question}",
            "key_number": _key_number(finding, part, language),
            "means": MODEL + fill(reading) if reading else place or finding.reading_missing,
            "notable": _notable(finding, bundle, hid, part, language),
            "states": {
                "execution": plain(ran)
                if ran
                else _w("ran" if result else "not_computed", language),
                "computation": computation_words(finding),
                "verdict": plain(verdict.get("verdict") or _w("not_computed", language)),
                "claim": claim,
            },
            "why": why,
            "limits": [
                *deviations,
                *(x.text for x in sorted(finding.limits, key=lambda x: not x.changes_claim)),
            ],
            "next": next_step_words(finding),
        }
        cards.append(card)
    return cards


_STATES = ("execution", "computation", "verdict", "claim")


def _views(run: Run) -> dict[str, dict[str, Any]]:
    return {stage: stories.present(stage, raw, run.label) for stage, raw in run.stories.items()}


def _figures(views: Mapping[str, Mapping[str, Any]]) -> list[dict[str, Any]]:
    return [f for view in views.values() for step in view["steps"] for f in step["figures"]]


def _estimates(run: Run) -> dict[str, Any]:
    objects, language = run.objects, run.language
    bundle = get(objects, BUNDLE)
    rows = []
    for hypothesis in plan_hypotheses(objects):
        result = main_result(bundle, main_id(hypothesis))
        if estimate := as_dict(result.get("estimate")):
            rows.append(
                [
                    hypothesis.get("id"),
                    plain(result.get("kind") or "main"),
                    plain(estimate.get("metric") or ""),
                    estimate.get("value"),
                    estimate.get("ci_low"),
                    estimate.get("ci_high"),
                    estimate.get("p_value"),
                    estimate.get("n_used"),
                ]
            )
    return {"columns": [pick(c, language) for c in _ESTIMATE_COLUMNS], "rows": rows}


def _next_work(run: Run) -> list[str]:
    findings = findings_of(run.objects, run.answers, run.premises)
    found = [f"{hid}: {next_step_words(f)}" for hid, f in findings.items()]
    foundation = _foundation(run)
    found += [
        str(idea.get("question") or idea.get("title") or idea.get("idea") or "")
        for idea in as_list(foundation.get("research_ideas"))
    ]
    return [x for x in dict.fromkeys(found) if x]


def _limits(run: Run, held: Sequence[Section]) -> list[str]:
    findings = findings_of(run.objects, run.answers, run.premises)
    found = [s.deviation for s in held if s.deviation]
    found += [
        f"{hid}: {x.text}" for hid, f in findings.items() for x in f.limits if x.changes_claim
    ]
    return list(dict.fromkeys(found))


def _section_rows(held: Sequence[Section], language: str) -> list[dict[str, Any]]:
    return [
        {
            "key": s.key,
            "title": title_of(s.key, language),
            "state": s.state,
            "state_words": pick(STATE_WORDS[s.state], language),
            "reason": s.reason,
            "version": s.version,
            "sha256": s.sha256,
            "change_note": s.change_note,
            "deviation": s.deviation,
        }
        for s in held
    ]


def overview(run: Run, views: Mapping[str, Mapping[str, Any]] | None = None) -> dict[str, Any]:
    """The research overview: what opens first."""
    views = _views(run) if views is None else views
    held, version, notes = sections(run.handoffs, run.working, run.language)
    chosen = [f for f in _figures(views) if f["shows"]]
    results = views.get("execution")
    shown = chosen or _figures({"execution": results} if results else {})
    status = "complete" if is_complete(held) else "partial"
    return {
        "title": _w("title", run.language),
        "language": run.language,
        "label": run.label,
        "version": version,
        "supersedes_version": version - 1 or None,
        "change_notes": notes,
        "status": status,
        "status_words": _w(status, run.language),
        "sections": _section_rows(held, run.language),
        "answers": answer_cards(run, held),
        "figures_note": _w("chosen" if chosen else "not_chosen", run.language),
        "key_figures": shown,
        "estimates": _estimates(run),
        "limits": _limits(run, held),
        "next_work": _next_work(run),
    }


def _content(held: Sequence[Section], key: str) -> dict[str, Any]:
    return next((s.content or {} for s in held if s.key == key), {})


def _foundation(run: Run) -> dict[str, Any]:
    """The foundation narrowed to the plan when the experiment has composed it, else the whole
    one the hypothesis stage published."""
    composed = as_dict(get(run.objects, RESULT).get("scientific_foundation"))
    if composed:
        return composed
    held, _, _ = sections(run.handoffs, run.working, run.language)
    return _content(held, "scientific_foundation")


def _limitations(run: Run, views: Mapping[str, Mapping[str, Any]]) -> list[dict[str, str]]:
    """Every limit of the run as one list, each stated once."""
    found: dict[str, str] = {}
    for stage, view in views.items():
        for step in view["steps"]:
            for limit in step["limitations"]:
                found.setdefault(limit["text"], stage)
    for finding in findings_of(run.objects, run.answers, run.premises).values():
        for limit in finding.limits:
            found.setdefault(limit.text, "execution")
    for limit in run.limits:
        found.setdefault(str(limit.get("reason")), str(limit.get("stage")))
    return [
        {"text": text, "stage": pick(STAGE_NAMES.get(stage, (stage, stage)), run.language)}
        for text, stage in found.items()
    ]


def _decisions(run: Run, views: Mapping[str, Mapping[str, Any]]) -> list[dict[str, str]]:
    """Who decided what: the lines of each stage's log, then the answers given on the Platform."""
    found = [
        {
            "stage": view["title"],
            "by": d["by"],
            "what": d["what"],
            "choice": d["typed"] or d["chosen"] or d["proposal"],
            "reason": d["reason"],
        }
        for view in views.values()
        for step in view["steps"]
        for d in step["decisions"]
    ]
    for answer in run.answers:
        actor = str(answer.get("actor"))
        stage = str(answer.get("stage"))
        found.append(
            {
                "stage": pick(STAGE_NAMES.get(stage, (stage, stage)), run.language),
                "by": pick(_BY.get(actor, (actor, actor)), run.language),
                "what": plain(answer.get("topic") or answer.get("action")),
                "choice": str(answer.get("answer") or ""),
                "reason": str(answer.get("reason") or ""),
            }
        )
    return found


def _source(objects: Mapping[str, Any]) -> Mapping[str, Any]:
    return as_dict(next(iter(as_list(get(objects, SNAPSHOT).get("sources"))), None))


def _object_file(schema: str) -> str:
    return schema.replace("/", ".") + ".json"


def _codes(run: Run) -> list[tuple[str, Mapping[str, Any]]]:
    return [
        (stage, code) for stage, raw in run.stories.items() for code in as_list(raw.get("code"))
    ]


def _analysis_files(run: Run) -> dict[str, bytes]:
    """The preparation code, the script that runs the locked and exploration programs again and
    the code the agent wrote, with the objects the script reads."""
    files: dict[str, bytes] = {}
    for stage, code in _codes(run):
        if str(code.get("id", "")).startswith(_REPLAY):
            continue
        name = str(code.get("filename"))
        if f"{ANALYSIS_DIR}/{name}" in files:
            name = f"{stage}-{code.get('id')}-{name}"
        files[f"{ANALYSIS_DIR}/{name}"] = str(code.get("code")).encode("utf-8")
    if files:
        for schema in (SNAPSHOT, PLAN):
            if schema in run.raw:
                files[f"{ANALYSIS_DIR}/{_object_file(schema)}"] = run.raw[schema]
    return files


def _verification_files(run: Run) -> dict[str, bytes]:
    objects = run.objects
    if not as_list(get(objects, BUNDLE).get("confirmatory_results")):
        return {}
    files = {
        f"{VERIFICATION_DIR}/{path.rpartition('/')[2]}": text.encode("utf-8")
        for path, text in tables.table_files(objects).items()
        if path in (tables.RECOMPUTE, tables.REQUIREMENTS)
    }
    for _, code in _codes(run):
        if str(code.get("id", "")).startswith(_REPLAY):
            files[f"{VERIFICATION_DIR}/{code.get('filename')}"] = str(code["code"]).encode("utf-8")
    for schema in (SNAPSHOT, PLAN, LOCK, BUNDLE):
        if schema in run.raw:
            files[f"{VERIFICATION_DIR}/{_object_file(schema)}"] = run.raw[schema]
    return files


_REBUILD = '''"""Draw the figures and write the tables of this export again from the record.
Needs: pip install "vl-convert-python>=1.6,<2". Run: python rebuild.py
This shows that the figures and tables follow from the recorded results. It does not read the
data and does not reproduce the study."""

import csv
import json
from pathlib import Path

import vl_convert

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "rebuilt"


def main():
    drawn = 0
    for path in sorted(ROOT.glob("figures/*/*.vl.json")):
        spec = json.loads(path.read_text(encoding="utf-8"))
        name = path.name[: -len(".vl.json")]
        target = OUT / "figures" / path.parent.name
        target.mkdir(parents=True, exist_ok=True)
        svg = vl_convert.vegalite_to_svg(spec, vl_version="5.21", allowed_base_urls=[])
        (target / f"{name}.svg").write_text(svg, encoding="utf-8")
        drawn += 1
    full = json.loads((ROOT / "full.json").read_text(encoding="utf-8"))
    written = 0
    for view in full["stages"]:
        for step in view["steps"]:
            for table in step["tables"]:
                target = OUT / "tables" / view["stage"]
                target.mkdir(parents=True, exist_ok=True)
                with (target / table["csv"]).open("w", newline="", encoding="utf-8") as out:
                    rows = csv.writer(out)
                    rows.writerow(table["columns"])
                    rows.writerows(table["rows"])
                written += 1
    print(f"{drawn} figures and {written} tables rebuilt in {OUT}")


if __name__ == "__main__":
    main()
'''


def reproducibility(run: Run) -> list[dict[str, Any]]:
    """The three kinds, named apart, each with what it needs and what it proves."""
    objects, language = run.objects, run.language
    source = _source(objects)
    data = str(source.get("filename") or "")
    digest = str(source.get("sha256") or "")
    your_copy = pick(
        (
            f"your own copy of the data file {data} (sha256 {digest})",
            f"bản dữ liệu {data} của bạn (sha256 {digest})",
        ),
        language,
    )
    analysis = _analysis_files(run)
    rerun = any(path.endswith("/rerun.py") for path in analysis)
    verification = _verification_files(run)
    waits = pick(
        (
            "the script that runs the programs again is written when the execution stage hands "
            "over unsealed results",
            "script chạy lại các chương trình được viết khi giai đoạn thực thi bàn giao kết quả "
            "đã mở niêm phong",
        ),
        language,
    )
    return [
        {
            "kind": "analysis",
            "title": pick(("Analysis reproducibility", "Tái lập phân tích"), language),
            "needs": [
                your_copy,
                pick(("the LOGOS packages", "các gói phần mềm LOGOS"), language),
            ],
            "proves": pick(
                (
                    "The preparation code, the locked programs and the exploration programs give "
                    "the same numbers on your copy of the data. It uses the same code as the run, "
                    "so it is not an independent check.",
                    "Mã chuẩn bị dữ liệu, các chương trình đã khóa và chương trình thăm dò cho "
                    "cùng con số trên bản dữ liệu của bạn. Cùng mã với lượt chạy nên không phải "
                    "kiểm tra độc lập.",
                ),
                language,
            ),
            "available": rerun,
            "missing": "" if rerun else waits,
            "files": sorted(analysis),
        },
        {
            "kind": "presentation",
            "title": pick(("Presentation reproducibility", "Tái lập trình bày"), language),
            "needs": ["vl-convert-python", pick(("this export", "bản xuất này"), language)],
            "proves": pick(
                (
                    "The figures and tables follow from the recorded results. It does not read "
                    "the data and does not reproduce the study.",
                    "Hình và bảng đúng là dựng từ kết quả đã ghi. Không đọc dữ liệu và không tái "
                    "lập nghiên cứu.",
                ),
                language,
            ),
            "available": bool(run.stories),
            "missing": ""
            if run.stories
            else pick(("no stage handed over a story", "chưa giai đoạn nào bàn giao"), language),
            "files": [f"{PRESENTATION_DIR}/rebuild.py"] if run.stories else [],
        },
        {
            "kind": "independent_verification",
            "title": pick(("Independent verification", "Kiểm chứng độc lập"), language),
            "needs": [
                your_copy,
                pick(
                    ("the packages of requirements.txt", "các gói trong requirements.txt"),
                    language,
                ),
            ],
            "proves": pick(
                (
                    "A second implementation that shares no code with the pipeline computes the "
                    "locked estimates again.",
                    "Một cài đặt thứ hai, không dùng chung mã với pipeline, tính lại các ước "
                    "lượng đã khóa.",
                ),
                language,
            ),
            "available": bool(verification),
            "missing": ""
            if verification
            else pick(
                (
                    "no unsealed confirmatory result is held",
                    "chưa có kết quả xác nhận đã mở niêm phong",
                ),
                language,
            ),
            "files": sorted(verification),
        },
    ]


def full(run: Run, views: Mapping[str, Mapping[str, Any]] | None = None) -> dict[str, Any]:
    """The full research package."""
    views = _views(run) if views is None else views
    objects = run.objects
    held, _, notes = sections(run.handoffs, run.working, run.language)
    composed = get(objects, RESULT)
    foundation = _foundation(run)
    return {
        "scientific_foundation": foundation,
        "data": {
            "intelligence": as_dict(composed.get("data_intelligence"))
            or _content(held, "data_intelligence"),
            "provenance": _content(held, "provenance"),
        },
        "methodology": {
            "protocol": _content(held, "protocol"),
            "design": _content(held, "design"),
        },
        "stages": list(views.values()),
        "limitations": _limitations(run, views),
        "decisions": _decisions(run, views),
        "implications": _next_work(run),
        "references": as_list(foundation.get("references")),
        "reproducibility": reproducibility(run),
        "appendix": {
            "sections": _section_rows(held, run.language),
            "change_notes": notes,
            "hypotheses": [str(h.get("id")) for h in plan_hypotheses(objects)]
            or [str(h.get("id")) for h in as_list(get(objects, HYPOTHESES).get("hypotheses"))],
        },
    }


def _list(items: Sequence[str], empty: str) -> str:
    if not items:
        return f'<p class="note">{escape(empty)}</p>'
    return "<ul>" + "".join(f"<li>{escape(str(x))}</li>" for x in items) + "</ul>"


def _card_html(card: Mapping[str, Any], language: str) -> str:
    none = _w("none", language)
    key = card["key_number"]
    parts = [f"<section><h3>{escape(card['statement'])}</h3>"]
    if card["label"]:
        parts.append(f"<p><strong>{escape(card['label'])}</strong></p>")
    number_text = key["text"] if key else _w("no_estimate", language)
    parts.append(
        f"<p><strong>{escape(_w('key_number', language))}:</strong> {escape(number_text)}</p>"
        f"<p><strong>{escape(_w('means', language))}:</strong> {escape(card['means'])}</p>"
    )
    parts.append(f"<h4>{escape(_w('notable', language))}</h4>{_list(card['notable'], none)}")
    parts.append(
        "<table>"
        + "".join(
            f"<tr><th>{escape(_w(k, language))}</th><td>{escape(card['states'][k])}</td></tr>"
            for k in _STATES
        )
        + "</table>"
    )
    parts.append(f"<h4>{escape(_w('why', language))}</h4>{_list(card['why'], none)}")
    parts.append(f"<h4>{escape(_w('card_limits', language))}</h4>{_list(card['limits'], none)}")
    parts.append(f"<h4>{escape(_w('card_next', language))}</h4><p>{escape(card['next'])}</p>")
    return "".join(parts) + "</section>"


def report_html(top: Mapping[str, Any], whole: Mapping[str, Any]) -> str:
    """The package as one self-contained page: the overview, then the full package."""
    language = top["language"]
    none = _w("none", language)

    def head(key: str) -> str:
        return f"<h2>{escape(_w(key, language))}</h2>"

    parts = [f"<h1>{escape(top['title'])} v{top['version']}: {escape(top['status_words'])}</h1>"]
    if top["label"]:
        parts.append(f"<p><strong>{escape(top['label'])}</strong></p>")
    parts.append(head("answers"))
    parts += [_card_html(card, language) for card in top["answers"]]
    parts.append(head("key_figures") + f'<p class="note">{escape(top["figures_note"])}</p>')
    view = {"steps": [{"figures": top["key_figures"]}]}
    parts += [stories._figure_html(view, f) for f in top["key_figures"]]
    estimates = top["estimates"]
    parts.append(
        stories._table_html(_w("estimates", language), estimates["columns"], estimates["rows"])
    )
    parts.append(head("limits") + _list(top["limits"], none))
    parts.append(head("next") + _list(top["next_work"], none))
    parts.append(head("sections"))
    parts.append(
        stories._table_html(
            "",
            ["", "", "v", ""],
            [
                [s["title"], s["state_words"], s["version"], f"{s['reason']} {s['deviation']}"]
                for s in top["sections"]
            ],
        )
    )
    if top["change_notes"]:
        parts.append(head("changes") + _list(top["change_notes"], none))
    parts.append(head("full"))
    for key, value in (
        ("scientific_foundation", whole["scientific_foundation"]),
        ("data_intelligence", whole["data"]),
        ("protocol", whole["methodology"]),
    ):
        text = json.dumps(value, ensure_ascii=False, indent=2)
        parts.append(
            f"<details><summary>{escape(title_of(key, language))}</summary>"
            f"<pre>{escape(text)}</pre></details>"
        )
    for stage in whole["stages"]:
        body = stories.report_html(stage)
        parts.append(body[body.index("<body>") + 6 : body.index("</body>")])
    parts.append(head("card_limits"))
    parts.append(_list([f"{x['stage']}: {x['text']}" for x in whole["limitations"]], none))
    if whole["decisions"]:
        columns = ["stage", "by", "what", "choice", "reason"]
        parts.append(
            stories._table_html("", columns, [[d[c] for c in columns] for d in whole["decisions"]])
        )
    references = [
        " ".join(str(r.get(k) or "") for k in ("key", "title", "year", "doi")).strip()
        for r in whole["references"]
    ]
    parts.append(_list(references, none))
    for kind in whole["reproducibility"]:
        parts.append(
            f"<h3>{escape(kind['title'])}</h3><p>{escape(kind['proves'])}</p>"
            f"{_list(kind['needs'], none)}{_list(kind['files'], kind['missing'] or none)}"
        )
    return (
        f'<!DOCTYPE html><html lang="{escape(language)}"><head><meta charset="utf-8">'
        f"<title>{escape(top['title'])}</title><style>{stories._PAGE}</style></head>"
        f"<body>{''.join(parts)}</body></html>"
    )


def export_files(run: Run) -> dict[str, bytes]:
    """Every file of the package: the page, both levels as data, each figure as SVG, PNG, CSV and
    its specification, the tables and the three kinds of reproducibility."""
    views = _views(run)
    top, whole = overview(run, views), full(run, views)

    def encoded(value: Any) -> bytes:
        return json.dumps(value, ensure_ascii=False, indent=2).encode("utf-8")

    files = {
        "report.html": report_html(top, whole).encode("utf-8"),
        "overview.json": encoded(top),
        "full.json": encoded(whole),
    }
    for stage, view in views.items():
        for path, body in stories.export_files(view).items():
            folder, _, name = path.partition("/")
            if folder in ("figures", "tables"):
                files[f"{folder}/{stage}/{name}"] = body
        for step in view["steps"]:
            for figure in step["figures"]:
                if figure["spec"] is not None:
                    stem = figure["files"]["svg"].rpartition(".")[0]
                    files[f"figures/{stage}/{stem}.vl.json"] = encoded(figure["spec"])
    files |= _analysis_files(run)
    files |= _verification_files(run)
    if run.stories:
        files[f"{PRESENTATION_DIR}/rebuild.py"] = _REBUILD.encode("utf-8")
    lines = []
    for kind in whole["reproducibility"]:
        lines += [f"## {kind['title']}", "", kind["proves"], ""]
        lines += [f"- {need}" for need in kind["needs"]]
        lines += [f"- `{path}`" for path in kind["files"]]
        lines += [kind["missing"]] if kind["missing"] else []
        lines.append("")
    files["reproducibility/README.md"] = "\n".join(lines).encode("utf-8")
    return files

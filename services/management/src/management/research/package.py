"""The research package of a run: one manifest and one report, built from the objects the stages
of the run published.

Both functions are pure: plain dicts in, a dict or a string out. They read no database, call no
model and compute no result. Every number the report prints is read from an object; a section
whose facts no object holds says so in one line. The package holds computed results and words,
never a row of a source table and never a value of a row.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from typing import Any

PACKAGE_SCHEMA = "platform.research_package/v1"

SNAPSHOT = "dataset.snapshot/v1"
HYPOTHESES = "hypothesis.set/v1"
LITERATURE = "hypothesis.literature_base/v1"
PLAN = "experiment_design.plan/v1"
LOCK = "experiment_design.lock/v1"
BUNDLE = "execution.bundle/v1"
RESULT = "platform.experiment_result/v1"
RECORDS = "evidence.records/v1"
STORY = "stage.story/v1"

#: The schema of each member object, and the name the manifest pins it under.
OBJECT_ROLES = {
    SNAPSHOT: "snapshot",
    HYPOTHESES: "hypothesis_set",
    LITERATURE: "literature_base",
    PLAN: "plan",
    LOCK: "lock",
    BUNDLE: "bundle",
    RESULT: "result_package",
}
_FILE_ROLES = {RECORDS: "evidence", STORY: "story"}
MODEL = "Model-written: "
NOT_HELD = "No object of this run holds this."

#: The owner of a plan gap, by its kind; a kind not listed is the researcher's to answer.
_GAP_OWNERS = {
    "rival_not_adjusted": "next study",
    "rival_without_column": "next study",
    "adjustment_chosen": "researcher",
}
_QUESTION_LEAD = {
    "researcher": "Will the researcher settle this: ",
    "data owner": "Can the data owner say more on this: ",
    "next study": "Can a next study settle this: ",
}


def canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_of(value: Any) -> str:
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


def _get(objects: Mapping[str, Any], schema: str) -> dict[str, Any]:
    found = objects.get(schema)
    return found if isinstance(found, dict) else {}


def _plan_hypotheses(objects: Mapping[str, Any]) -> list[dict[str, Any]]:
    return list(
        _get(objects, PLAN).get("hypotheses") or _get(objects, HYPOTHESES).get("hypotheses") or []
    )


def _main_id(hypothesis: Mapping[str, Any]) -> str:
    return str(
        (hypothesis.get("program") or {}).get("experiment_id") or f"{hypothesis.get('id')}-main"
    )


def _main_verdict(bundle: Mapping[str, Any], experiment_id: str) -> dict[str, Any]:
    for verdict in bundle.get("verdicts") or []:
        if verdict.get("experiment_id") == experiment_id and not verdict.get("comparison"):
            return verdict
    return {}


def _main_result(bundle: Mapping[str, Any], experiment_id: str) -> dict[str, Any]:
    for result in bundle.get("confirmatory_results") or []:
        if result.get("experiment_id") == experiment_id:
            return result
    return {}


def _second_computation(result: Mapping[str, Any]) -> str:
    if not result.get("estimate"):
        return "no estimate"
    status = (result.get("second_path") or {}).get("status")
    return {"equal": "agreed", "differs": "differs"}.get(status, "not run")


def _freshness(verdict: Mapping[str, Any]) -> str:
    earlier = (verdict.get("not_fresh") or {}).get("earlier_runs")
    return f"seen before: {earlier} earlier runs" if earlier else "new test"


def _list(value: Any) -> list[Any]:
    return list(value) if isinstance(value, (list, tuple)) else []


def _summary(objects: Mapping[str, Any]) -> list[dict[str, Any]]:
    bundle = _get(objects, BUNDLE)
    rows = []
    for hypothesis in _plan_hypotheses(objects):
        program = hypothesis.get("program") or {}
        rule = hypothesis.get("decision_rule") or {}
        main = _main_id(hypothesis)
        verdict, result = _main_verdict(bundle, main), _main_result(bundle, main)
        estimate = result.get("estimate") or {}
        assessment = verdict.get("assessment") or {}
        rows.append(
            {
                "hypothesis_id": hypothesis.get("id"),
                "statement": hypothesis.get("statement"),
                "exposure": _list(program.get("exposure")),
                "outcome": _list(program.get("outcome")),
                "family": program.get("family"),
                "covariates": _list(program.get("covariates")),
                "margin": rule.get("sesoi"),
                "direction": rule.get("direction"),
                "rows_used": result.get("n_used", estimate.get("n_used")),
                "estimate": estimate.get("value"),
                "ci_low": estimate.get("ci_low"),
                "ci_high": estimate.get("ci_high"),
                "p": estimate.get("p_value"),
                "execution_status": (verdict.get("execution_status") or {}).get("state"),
                "verdict": verdict.get("verdict"),
                "claim_assessment": {
                    "value": assessment.get("value"),
                    "codes": _list(assessment.get("codes")),
                },
                "next_step": verdict.get("next_step"),
                "freshness": _freshness(verdict) if verdict else None,
                "second_computation": _second_computation(result),
            }
        )
    return rows


def _decisions(objects: Mapping[str, Any]) -> list[dict[str, Any]]:
    plan, lock, bundle = _get(objects, PLAN), _get(objects, LOCK), _get(objects, BUNDLE)
    found: list[dict[str, Any]] = []
    for hypothesis_id, entry in sorted((plan.get("robustness") or {}).items()):
        if entry.get("timing_confirmed"):
            for column, tier in sorted((entry.get("timing_answers") or {}).items()):
                found.append(
                    {
                        "kind": "timing_answer",
                        "by": entry.get("timing_source") or "researcher",
                        "hypothesis_id": hypothesis_id,
                        "detail": f"{column}: {tier}",
                    }
                )
        for column, reason in sorted((entry.get("timing_agent_order") or {}).items()):
            found.append(
                {
                    "kind": "adjusted_on_agent_reason",
                    "by": "agent",
                    "hypothesis_id": hypothesis_id,
                    "detail": f"{column}: {reason}",
                }
            )
        for item in _list(entry.get("code_decided")):
            found.append(
                {
                    "kind": "code_decision",
                    "by": "code",
                    "hypothesis_id": hypothesis_id,
                    "detail": f"{item.get('column')}: {item.get('decision')}",
                }
            )
    if lock:
        found.append(
            {
                "kind": "lock",
                "by": lock.get("locked_by"),
                "at": lock.get("locked_at"),
                "teach_back_by": lock.get("teach_back_by"),
                "teach_back": lock.get("teach_back"),
            }
        )
    for entry in _list(bundle.get("envelope_log")):
        if entry.get("kind") == "unseal":
            found.append(
                {
                    "kind": "unseal",
                    "by": entry.get("approved_by"),
                    "at": entry.get("unsealed_at"),
                    "detail": f"{len(_list(entry.get('entries')))} sealed results opened",
                }
            )
    for item in _list(bundle.get("claim_acceptances")):
        found.append(
            {
                "kind": "claim_acceptance",
                "by": item.get("by"),
                "at": item.get("at"),
                "hypothesis_id": item.get("hypothesis_id"),
                "accepted": item.get("accepted"),
                "teach_back": item.get("teach_back"),
                "warning": item.get("warning"),
            }
        )
    return found


#: Who can answer a limit the snapshot recorded under one dimension of how well the columns fit
#: the question.
_FITNESS_OWNERS = {
    "measurement": "researcher",
    "generalisation": "data owner",
    "cluster": "data owner",
    "missing": "data owner",
    "positivity": "next study",
}


def _fitness_owners(snapshot: Mapping[str, Any]) -> dict[str, str]:
    """The owner of each limit the snapshot states word for word under a dimension of its pair
    fitness; a limit stated nowhere else keeps the owner of its source."""
    found: dict[str, str] = {}
    for pair in _list(snapshot.get("pair_fitness")):
        for dimension, owner in _FITNESS_OWNERS.items():
            reason = (pair.get(dimension) or {}).get("reason")
            if reason:
                found[str(reason)] = owner
    return found


def _open_questions(objects: Mapping[str, Any]) -> list[dict[str, str]]:
    snapshot, plan, bundle = _get(objects, SNAPSHOT), _get(objects, PLAN), _get(objects, BUNDLE)
    asked: list[tuple[str, str, str]] = [
        (str(text), "data owner", "snapshot.table_limits")
        for text in _list(snapshot.get("table_limits"))
    ]
    asked += [
        (
            str(gap.get("text")),
            _GAP_OWNERS.get(str(gap.get("kind")), "researcher"),
            "plan.open_gaps",
        )
        for gap in _list(plan.get("open_gaps"))
    ]
    for hypothesis_id, entry in sorted((plan.get("robustness") or {}).items()):
        for column in _list(entry.get("timing_unconfirmed")):
            asked.append(
                (
                    f"{hypothesis_id}: was {column} measured before the exposure? Nobody "
                    "confirmed it.",
                    "researcher",
                    "plan.timing_unconfirmed",
                )
            )
    for hypothesis_id, entry in sorted((bundle.get("grade") or {}).items()):
        asked += [
            (f"{hypothesis_id}: {note}", "next study", "bundle.grade")
            for note in _list(entry.get("notes"))
        ]
    owners = _fitness_owners(snapshot)
    seen: set[str] = set()
    questions = []
    for text, owner, source in asked:
        owner = owners.get(text, owner)
        key = " ".join(text.split()).lower().removeprefix("h1: ")
        if (
            not text
            or key in seen
            or any(key in other or other in key for other in seen if len(key) > 20)
        ):
            continue
        seen.add(key)
        questions.append(
            {"question": _QUESTION_LEAD[owner] + text, "owner": owner, "source": source}
        )
    return questions


def _inputs(objects: Mapping[str, Any]) -> list[dict[str, Any]]:
    return [
        {
            "name": s.get("filename"),
            "sha256": s.get("sha256"),
            "rows": s.get("rows"),
            "columns": s.get("columns"),
            "access": "private",
        }
        for s in _list(_get(objects, SNAPSHOT).get("sources"))
    ]


def _role(path: str, schema: str | None) -> str:
    if schema in OBJECT_ROLES:
        return "core"
    if schema in _FILE_ROLES:
        return _FILE_ROLES[schema]
    return "report" if path.endswith(".md") else "other"


def manifest(
    objects: Mapping[str, Any],
    files: Sequence[Mapping[str, Any]],
    *,
    generated_at: str | None = None,
) -> dict[str, Any]:
    """The package manifest. ``objects`` are the parsed member objects by schema id; ``files``
    describe every member (``path``, ``schema``, ``sha256``, ``size_bytes``, ``media_type``).
    ``package_hash`` covers everything but ``generated_at``, so two builds of one evidence agree."""
    members = sorted(
        (
            {
                "path": f["path"],
                "schema": f.get("schema"),
                "role": _role(f["path"], f.get("schema")),
                "sha256": f["sha256"],
                "size_bytes": f.get("size_bytes"),
                "media_type": f.get("media_type"),
            }
            for f in files
        ),
        key=lambda m: m["path"],
    )
    pinned = {
        OBJECT_ROLES[m["schema"]]: m["sha256"] for m in members if m["schema"] in OBJECT_ROLES
    }
    pinned["reports"] = {m["path"]: m["sha256"] for m in members if m["role"] == "report"}
    body = {
        "schema": PACKAGE_SCHEMA,
        "pinned": pinned,
        "files": members,
        "inputs": _inputs(objects),
        "summary": _summary(objects),
        "decisions": _decisions(objects),
        "open_questions": _open_questions(objects),
    }
    return {
        **body,
        "package_hash": sha256_of(body),
        **({"generated_at": generated_at} if generated_at else {}),
    }


# ---- report -------------------------------------------------------------------------------


def _num(value: Any) -> str:
    if value is None:
        return "not computed"
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return f"{value:.4g}"
    return str(value)


def _interval(low: Any, high: Any) -> str:
    return f"[{_num(low)}, {_num(high)}]"


def _cell(value: Any) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


def _table(header: Sequence[str], rows: Sequence[Sequence[Any]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    lines += ["| " + " | ".join(_cell(c) for c in row) + " |" for row in rows]
    return lines + [""]


def _codes(assessment: Mapping[str, Any]) -> str:
    codes = _list(assessment.get("codes"))
    return f" ({', '.join(codes)})" if codes else ""


def _claim_opening(row: Mapping[str, Any], verdict: Mapping[str, Any]) -> str:
    """The first words of the answer: the state of the claim, before any estimate."""
    assessment = row["claim_assessment"]
    value = assessment.get("value")
    reason = (verdict.get("assessment") or {}).get("reason")
    if value in ("invalid", "inconclusive"):
        return f"Claim withheld ({value}{_codes(assessment)}): {reason or NOT_HELD}"
    if value == "unsupported":
        return f"Claim not supported{_codes(assessment)}."
    if value == "supported":
        return f"Claim assessment: supported{_codes(assessment)}."
    return "Claim assessment: none recorded."


def _next_step(step: Any) -> str:
    """The code's next step in words. The package is the product, so the step that hands the
    result on for a manuscript reads as a finished result."""
    if step == "write_paper":
        return (
            "the result is ready to use as it stands; a manuscript is optional and reads this "
            "package."
        )
    return f"{step}." if step else "not recorded."


def _section_answer(objects: Mapping[str, Any], summary: Sequence[Mapping[str, Any]]) -> list[str]:
    bundle = _get(objects, BUNDLE)
    out = ["## 1. The question and the answer", ""]
    if not summary:
        return out + [NOT_HELD, ""]
    for row in summary:
        verdict = _main_verdict(bundle, f"{row['hypothesis_id']}-main")
        speaks = next(
            (
                h.get("speaks_for") or {}
                for h in _plan_hypotheses(objects)
                if h.get("id") == row["hypothesis_id"]
            ),
            {},
        )
        out += [
            f"**{row['hypothesis_id']}.** {MODEL}{row['statement']}",
            "",
            f"Who it is about: {speaks.get('rows_words') or NOT_HELD}",
            "",
            _claim_opening(row, verdict),
            "",
            f"Execution status: {row['execution_status'] or 'not recorded'}. Statistical verdict: "
            f"{row['verdict'] or 'not recorded'}. Claim assessment: "
            f"{row['claim_assessment'].get('value') or 'not recorded'}.",
            "",
            (verdict.get("headline") or {}).get("text")
            or "No headline is recorded for this result.",
            "",
            f"Next step: {_next_step(row['next_step'])}",
            "",
        ]
    return out


def _section_data(objects: Mapping[str, Any]) -> list[str]:
    snapshot = _get(objects, SNAPSHOT)
    out = ["## 2. The data", ""]
    if not snapshot:
        return out + [NOT_HELD, ""]
    for source in _list(snapshot.get("sources")):
        out.append(
            f"- Source `{source.get('filename')}`: {source.get('rows')} rows, "
            f"{source.get('columns')} columns (private; sha256 {source.get('sha256')})."
        )
        attrs = source.get("attributes") or {}
        out.append(
            f"- Described as: design {attrs.get('design')}, sampling "
            f"{attrs.get('sampling')}, represents "
            f"{attrs.get('represents')}; stated by {attrs.get('stated_from')}; confirmed by "
            "the researcher: "
            f"{'yes' if attrs.get('confirmed') else 'no'}."
        )
    split = snapshot.get("split") or {}
    parts = split.get("parts") or {}
    if parts:
        out.append(
            f"- Split ({split.get('kind')}, {split.get('method')}): "
            + ", ".join(f"{k} {v} rows" for k, v in parts.items())
            + "."
        )
    meanings = {d.get("column"): d for d in _list(snapshot.get("dictionary"))}
    out += ["", "What each question column means, and who wrote it:", ""]
    rows = []
    for item in _list(snapshot.get("question_map")):
        column = item.get("column")
        meaning = meanings.get(column) or {}
        written = (meaning.get("origin") or {}).get("meaning") or "none"
        text = meaning.get("meaning") or "no column covers it"
        rows.append(
            (
                item.get("kind"),
                column or "none",
                item.get("coverage"),
                f"{MODEL}{text}" if written == "model" else text,
                written,
                item.get("note") or "",
            )
        )
    out += _table(["Asked", "Column", "Coverage", "Meaning", "Written by", "Note"], rows)
    limits = _list(snapshot.get("table_limits"))
    out += ["What is not known about the source:", ""]
    out += [f"- {limit}" for limit in limits] or [NOT_HELD]
    return out + [""]


def _section_known(objects: Mapping[str, Any]) -> list[str]:
    base = _get(objects, LITERATURE)
    out = ["## 3. What was already known", ""]
    if not base:
        return out + [NOT_HELD, ""]
    flow = base.get("prisma_flow") or {}
    out.append(
        f"- Records found {flow.get('identified')}, duplicates removed "
        f"{flow.get('duplicates_removed')}, screened "
        f"{flow.get('screened')}, excluded {flow.get('excluded')}, included {flow.get('included')}."
    )
    if base.get("screening_agreement") is not None:
        out.append(
            f"- Screening agreement (Cohen's kappa): {_num(base.get('screening_agreement'))}."
        )
    for cell in _list((base.get("evidence_map") or {}).get("cells")):
        out.append(
            f"- {cell.get('exposure')} and {cell.get('outcome')}: {cell.get('study_count')} "
            "studies, certainty "
            f"{cell.get('certainty')} ({'; '.join(_list(cell.get('certainty_reasons')))}); "
            "strongest design "
            f"{cell.get('strongest_design')}; directions "
            f"{canonical(cell.get('directions'))}; gaps: "
            f"{'; '.join(_list(cell.get('gaps'))) or 'none recorded'}."
        )
    restrictions = _list((base.get("evidence_map") or {}).get("restrictions"))
    out += [f"- Limit of the review: {text}" for text in restrictions[:2]]
    if bibtex := base.get("bibtex"):
        out += [
            "",
            "References the literature base holds, as they are:",
            "",
            "```bibtex",
            str(bibtex).strip(),
            "```",
        ]
    return out + [""]


def _section_hypotheses(objects: Mapping[str, Any]) -> list[str]:
    out = ["## 4. Hypotheses and rival explanations", ""]
    hypotheses = _plan_hypotheses(objects)
    if not hypotheses:
        return out + [NOT_HELD, ""]
    sets = {h.get("id"): h for h in _list(_get(objects, HYPOTHESES).get("hypotheses"))}
    for h in hypotheses:
        rule = h.get("decision_rule") or {}
        out += [
            f"**{h.get('id')}.** {MODEL}{h.get('statement')}",
            "",
            f"- Predicted direction: {rule.get('direction') or NOT_HELD}",
        ]
        cited = {
            r.get("statement"): r
            for r in _list((sets.get(h.get("id")) or {}).get("inquiry", {}).get("rivals"))
        }
        for rival in _list(h.get("rivals")):
            note = cited.get(rival.get("statement")) or {}
            evidence = f"; evidence cited: {', '.join(note.get('card_ids') or []) or 'none'}"
            out.append(
                f"- Rival ({rival.get('kind')}; columns "
                f"{', '.join(rival.get('columns') or []) or 'none'}; "
                f"{'adjusted for' if rival.get('handled') else 'not told apart by the design'}): "
                f"{MODEL}{rival.get('statement')}{evidence}"
            )
        out.append("")
    return out


def _section_design(objects: Mapping[str, Any], summary: Sequence[Mapping[str, Any]]) -> list[str]:
    plan, bundle, snapshot = _get(objects, PLAN), _get(objects, BUNDLE), _get(objects, SNAPSHOT)
    out = ["## 5. Design", ""]
    if not plan:
        return out + [NOT_HELD, ""]
    programs = {
        p.get("experiment_id"): p.get("program") or {}
        for p in _list((bundle.get("replication_package") or {}).get("programs"))
    }
    rows = []
    confirmation = ((snapshot.get("split") or {}).get("parts") or {}).get("confirmation")
    for h in _plan_hypotheses(objects):
        planned, main = h.get("program") or {}, _main_id(h)
        done = programs.get(main) or {}
        result = _main_result(bundle, main)
        forks = _list(((plan.get("robustness") or {}).get(h.get("id")) or {}).get("forks"))
        ran = [
            r
            for r in _list(bundle.get("robustness"))
            if r.get("hypothesis_id") == h.get("id") and r.get("kind") == "fork"
        ]
        rows += [
            (h.get("id"), "rows (confirmation)", _num(confirmation), _num(result.get("n_used"))),
            (h.get("id"), "family", planned.get("family"), done.get("family") or "not recorded"),
            (
                h.get("id"),
                "adjustment",
                ", ".join(planned.get("covariates") or []) or "none",
                ", ".join(done.get("covariates") or []) if done else "not recorded",
            ),
            (
                h.get("id"),
                "margin",
                _num((h.get("decision_rule") or {}).get("sesoi")),
                _num(done.get("sesoi")) if done else "not recorded",
            ),
            (h.get("id"), "forks", len(forks), len(ran)),
        ]
    out += _table(["Hypothesis", "Item", "Planned", "Done"], rows)
    out += ["Assumptions, who made each, and whether anyone confirmed it:", ""]
    arows = []
    for column, item in sorted(((snapshot.get("timeline") or {}).get("columns") or {}).items()):
        if item.get("value"):
            arows.append(
                (
                    f"{column}: measured {item.get('value')} (against the exposure)",
                    item.get("source"),
                    item.get("status"),
                )
            )
    for decision in _decisions(objects):
        if decision["kind"] in ("code_decision", "adjusted_on_agent_reason"):
            arows.append(
                (
                    decision["detail"],
                    decision["by"],
                    "not confirmed" if decision["by"] == "agent" else "set by code",
                )
            )
    for h in _plan_hypotheses(objects):
        rule = h.get("decision_rule") or {}
        arows.append(
            (
                f"{h.get('id')}: the margin that matters is {_num(rule.get('sesoi'))}",
                rule.get("sesoi_source_kind"),
                "stated",
            )
        )
    out += _table(["Assumption", "Made by", "Confirmed"], arows)
    out += ["What the plan expected before the lock:", ""]
    for h in _plan_hypotheses(objects):
        first = h.get("first_answer") or {}
        lines = (h.get("outlook") or {}).get("lines") or []
        if first:
            out.append(
                f"- {h.get('id')} first answer on {_num(first.get('n_used'))} "
                f"{first.get('label')} rows: "
                f"{_num(first.get('estimate'))} "
                f"{_interval(first.get('ci_low'), first.get('ci_high'))}."
            )
        out += [f"- {h.get('id')} outlook: {line}" for line in lines]
    return out + [""]


def _spec_rows(objects: Mapping[str, Any], hypothesis: Mapping[str, Any]) -> list[tuple[Any, ...]]:
    bundle = _get(objects, BUNDLE)
    hid = hypothesis.get("id")
    forks = {
        f.get("name"): f
        for f in _list(
            (((_get(objects, PLAN).get("robustness") or {}).get(hid)) or {}).get("forks")
        )
    }
    by_id = {(f.get("program") or {}).get("experiment_id"): f for f in forks.values()}
    result = _main_result(bundle, _main_id(hypothesis))
    est = result.get("estimate") or {}
    rows = [
        (
            "the plan",
            ", ".join((hypothesis.get("program") or {}).get("covariates") or []) or "none",
            _num(est.get("value")),
            _interval(est.get("ci_low"), est.get("ci_high")),
            _num(est.get("p_value")),
            _num(est.get("n_used")),
            est.get("metric"),
            "main",
        )
    ]
    for item in _list(bundle.get("robustness")):
        if item.get("hypothesis_id") != hid or item.get("kind") != "fork":
            continue
        fork = by_id.get(item.get("experiment_id")) or {}
        e = item.get("estimate") or {}
        rows.append(
            (
                fork.get("name") or str(item.get("experiment_id")).removeprefix(f"{hid}-fork-"),
                ", ".join((fork.get("program") or {}).get("covariates") or [])
                or ("none" if fork else "not recorded"),
                _num(e.get("value")),
                _interval(e.get("ci_low"), e.get("ci_high")),
                _num(e.get("p_value")),
                _num(e.get("n_used")),
                e.get("metric"),
                item.get("verdict"),
            )
        )
    return rows


def _section_results(objects: Mapping[str, Any], summary: Sequence[Mapping[str, Any]]) -> list[str]:
    bundle = _get(objects, BUNDLE)
    out = ["## 6. Results", ""]
    if not bundle:
        return out + [NOT_HELD, ""]
    for row in summary:
        hid = row["hypothesis_id"]
        out += [
            f"### {hid}",
            "",
            f"Main estimate: {_num(row['estimate'])}, 95% interval "
            f"{_interval(row['ci_low'], row['ci_high'])}, "
            f"p {_num(row['p'])}, {_num(row['rows_used'])} rows, margin {_num(row['margin'])}.",
            "",
            "The estimate under every specification (the answer may hang on a column):",
            "",
        ]
        hypothesis = next(h for h in _plan_hypotheses(objects) if h.get("id") == hid)
        out += _table(
            [
                "Specification",
                "Adjusted for",
                "Estimate",
                "95% interval",
                "p",
                "Rows",
                "Metric",
                "Verdict",
            ],
            _spec_rows(objects, hypothesis),
        )
        verdict = _main_verdict(bundle, _main_id(hypothesis))
        if verdict.get("adjustment_note"):
            out += [str(verdict["adjustment_note"]), ""]
        diag = _main_result(bundle, _main_id(hypothesis)).get("diagnostics") or []
        out += ["Diagnostics of the main program:", ""] + _table(
            ["Check", "Value", "Problem"],
            [(d.get("check"), _num(d.get("value")), "yes" if d.get("bad") else "no") for d in diag],
        )
        sens = verdict.get("confounding_sensitivity") or {}
        ident = verdict.get("identification") or {}
        robust = sens.get("robustness") or {}
        evalue = (sens.get("benchmark_evalue") or {}).get("largest") or {}
        if sens:
            out += [
                "Sensitivity to an unmeasured cause:",
                "",
                f"- Robustness value {_num(robust.get('rv_q'))}; to make the result "
                f"insignificant {_num(robust.get('rv_qa'))}.",
                f"- E-value of the largest measured covariate: {_num(evalue.get('evalue'))}.",
                f"- Identification: {ident.get('reason') or NOT_HELD}",
                "",
            ]
    reproduced = bundle.get("replicator_report") or {}
    out += ["The second computation:", ""]
    for h in _plan_hypotheses(objects):
        result = _main_result(bundle, _main_id(h))
        fields = _list((result.get("second_path") or {}).get("fields"))
        matched = len([f for f in fields if f.get("status") == "match"])
        out.append(
            f"- {h.get('id')}: {_second_computation(result)}; "
            f"{matched} of {len(fields)} fields match."
        )
    if not reproduced:
        replicated = NOT_HELD
    elif reproduced.get("all_equal"):
        replicated = "every saved result reproduced exactly."
    else:
        replicated = "not every saved result reproduced."
    out += [f"- Replicator: {replicated}", ""]
    return out


def _section_meaning(
    objects: Mapping[str, Any], summary: Sequence[Mapping[str, Any]], pkg: Mapping[str, Any]
) -> list[str]:
    bundle = _get(objects, BUNDLE)
    out = ["## 7. What the result means and does not", ""]
    for row in summary:
        verdict = _main_verdict(bundle, f"{row['hypothesis_id']}-main")
        assessment = verdict.get("assessment") or {}
        out += [
            f"- {row['hypothesis_id']}: {_claim_opening(row, verdict)}",
            f"  - Reason: {assessment.get('reason') or NOT_HELD}",
            f"  - Freshness: {row['freshness'] or 'not recorded'}; second computation: "
            f"{row['second_computation']}.",
        ]
    for entry in (bundle.get("grade") or {}).values():
        out.append(f"- Grade {entry.get('grade')}.")
    out += ["", "Open questions, each with its owner:", ""]
    out += [f"- ({q['owner']}) {q['question']}" for q in pkg.get("open_questions") or []] or [
        NOT_HELD
    ]
    out += ["", "What a next study needs:", ""]
    studies = _list(_get(objects, RESULT).get("results", {}).get("next_study"))
    out += [
        f"- {s.get('statement')} (candidate {s.get('candidate_id')}, tier "
        f"{s.get('confirmation_tier')})"
        for s in studies
    ] or [NOT_HELD]
    missing = _list(
        ((_get(objects, RESULT).get("quality") or {}).get("validation") or {}).get("missing_items")
    )
    if missing:
        out += ["", "What the result package says it still lacks:", ""] + [
            f"- {m.get('item')}: {m.get('action')}" for m in missing
        ]
    return out + [""]


def _section_provenance(objects: Mapping[str, Any], pkg: Mapping[str, Any]) -> list[str]:
    lock, bundle = _get(objects, LOCK), _get(objects, BUNDLE)
    out = ["## 8. Provenance", ""]
    if lock:
        out += [
            f"- Lock: locked by {lock.get('locked_by')} at {lock.get('locked_at')}; plan "
            f"hash {lock.get('spec_hash')}; "
            f"program hash {lock.get('program_hash')}; split digest {lock.get('split_digest')}.",
        ]
    for source in pkg.get("inputs") or []:
        out.append(
            f"- Source `{source['name']}`: sha256 {source['sha256']} ({source['rows']} rows, "
            "private; not in this package)."
        )
    replication = bundle.get("replication_package") or {}
    out += [
        f"- Program `{p.get('experiment_id')}`: sha256 {p.get('program_sha256')}."
        for p in _list(replication.get("programs"))
    ]
    if replication.get("library_versions"):
        out.append(f"- Libraries: {canonical(replication['library_versions'])}.")
    out += ["", "Pinned members:", ""] + [
        f"- {name}: {sha}"
        for name, sha in sorted(pkg.get("pinned", {}).items())
        if isinstance(sha, str)
    ]
    out += [
        "",
        f"Package hash: {pkg.get('package_hash')}.",
        "",
        "To reproduce: recompute each program of the lock on the source with the same "
        "sha256, with the seeds "
        "of the replication package, and compare each result with the one in the bundle.",
        "",
    ]
    return out


def report_md(objects: Mapping[str, Any], manifest: Mapping[str, Any]) -> str:
    """The report of the package, top to bottom, with no model call. Text a model wrote is marked
    ``Model-written:``; every number is read from an object."""
    summary = manifest.get("summary") or []
    lines = ["# Research report", ""]
    for part in (
        _section_answer(objects, summary),
        _section_data(objects),
        _section_known(objects),
        _section_hypotheses(objects),
        _section_design(objects, summary),
        _section_results(objects, summary),
        _section_meaning(objects, summary, manifest),
        _section_provenance(objects, manifest),
    ):
        lines += part
    return "\n".join(lines).rstrip() + "\n"

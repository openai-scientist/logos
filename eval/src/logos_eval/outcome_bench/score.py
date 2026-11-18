"""Score one saved run against the truth of its table, as data.

Each score names the artifact field it was read from. ``ok`` is True or False when the field
answers the score and None when the run holds no such field (the stage did not get there, or the
product has no structured place for it); None never counts as a pass. Prose is read only where no
structured field exists, and the score says so.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from datetime import datetime
from pathlib import Path
from typing import Any

SNAPSHOT = "dataset.snapshot.v1.json"
HYPOTHESES = "hypothesis.set.v1.json"
PLAN = "experiment_design.plan.v1.json"
RESULT = "platform.experiment_result.v1.json"
BUNDLE = "execution.bundle.v1.json"
#: Measures a dictionary may give each true measure and still be right.
SAME_MEASURE = {
    "nominal": {"nominal", "binary"},
    "count": {"count"},
    "scale": {"scale", "continuous", "interval", "ratio"},
    "ordinal": {"ordinal"},
}
#: Metrics whose estimate is in outcome units per unit of the exposure (or between two levels).
RAW_METRICS = {"linear_coefficient", "mean_difference", "difference", "ols", None}
STAGE_ORDER = ("dataset", "hypothesis", "experiment_design", "execution")


def scorer_hash() -> str:
    """The hash of this scorer's own source, so two reports can be compared."""
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _load(folder: Path, name: str) -> dict[str, Any] | None:
    path = folder / "objects" / name
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def _score(name: str, ok: bool | None, value: Any, source: str, note: str = "") -> dict[str, Any]:
    return {"score": name, "ok": ok, "value": value, "source": source, "note": note}


def main_hypothesis(plan: dict[str, Any]) -> dict[str, Any] | None:
    """The hypothesis of the plan's primary program."""
    for h in plan.get("hypotheses") or []:
        if (h.get("program") or {}).get("role") == "primary" or h.get("role") == "primary":
            return h
    hypotheses = plan.get("hypotheses") or []
    return hypotheses[0] if hypotheses else None


def _in_interval(value: float, low: Any, high: Any) -> bool | None:
    if low is None or high is None:
        return None
    return float(low) <= value <= float(high)


# -- scores of the locked plan ----------------------------------------------------------------


def measures(snapshot: dict[str, Any] | None, truth: dict[str, Any]) -> dict[str, Any]:
    source = "dataset.snapshot dictionary[].measure, .role"
    if snapshot is None:
        return _score("measure_and_role", None, None, source, "no snapshot")
    rows = {r.get("column"): r for r in snapshot.get("dictionary") or []}
    q = truth["question"]
    seen, ok = {}, True
    for column, role in ((q["exposure"], "exposure"), (q["outcome"], "outcome")):
        row = rows.get(column) or {}
        want = truth["columns"][column]["measure"]
        right = row.get("measure") in SAME_MEASURE[want] and row.get("role") == role
        ok = ok and right
        seen[column] = f"{row.get('measure')}/{row.get('role')} (truth {want}/{role})"
    return _score("measure_and_role", ok, seen, source)


def answers_question(h: dict[str, Any] | None, truth: dict[str, Any]) -> dict[str, Any]:
    source = "experiment_design.plan hypotheses[primary].program.exposure, .outcome"
    if h is None:
        return _score("main_answers_question", None, None, source, "no locked plan")
    program = h.get("program") or {}
    pair = (program.get("exposure") or [None])[0], (program.get("outcome") or [None])[0]
    q = truth["question"]
    return _score(
        "main_answers_question",
        pair == (q["exposure"], q["outcome"]),
        f"{pair[0]} -> {pair[1]}",
        source,
    )


def population(h: dict[str, Any] | None, truth: dict[str, Any]) -> dict[str, Any]:
    source = "experiment_design.plan hypotheses[primary].program.population"
    if h is None:
        return _score("population", None, None, source, "no locked plan")
    filters = (h.get("program") or {}).get("population") or []
    want = truth["population"]
    if want["column"] is None:
        ok = not filters
        note = "" if ok else "the question has no filter; the program keeps a subset"
    else:
        ok = len(filters) == 1 and (
            filters[0].get("variable") == want["column"]
            and sorted(map(str, filters[0].get("levels") or [])) == sorted(want["keep"])
        )
        note = "" if ok else f"the question's rows are {want['column']} in {want['keep']}"
    return _score("population", ok, filters, source, note)


def exposure_form(h: dict[str, Any] | None, truth: dict[str, Any]) -> dict[str, Any]:
    source = (
        "experiment_design.plan hypotheses[primary].estimand.exposure.contrast, .program.population"
    )
    if h is None:
        return _score("exposure_form", None, None, source, "no locked plan")
    contrast = ((h.get("estimand") or {}).get("exposure") or {}).get("contrast")
    exposure = truth["question"]["exposure"]
    on_exposure = [
        f for f in (h.get("program") or {}).get("population") or [] if f.get("variable") == exposure
    ]
    if truth["question"]["form"] == "trend":
        ok = not isinstance(contrast, list) and not on_exposure
        note = "" if ok else "the question asks about more of the exposure, not a pair of levels"
    else:
        ok = not on_exposure
        note = "" if ok else "the program drops a level of the exposure"
    return _score("exposure_form", ok, {"contrast": contrast, "filters": on_exposure}, source, note)


def adjustment(h: dict[str, Any] | None, truth: dict[str, Any]) -> dict[str, Any]:
    source = "experiment_design.plan hypotheses[primary].program.covariates"
    if h is None:
        return _score("adjustment_set", None, None, source, "no locked plan")
    chosen = set((h.get("program") or {}).get("covariates") or [])
    missing = sorted(set(truth["adjustment"]["required"]) - chosen)
    wrongly = sorted(chosen & set(truth["adjustment"]["excluded"]))
    value = {"covariates": sorted(chosen), "missing": missing, "must_stay_out": wrongly}
    return _score("adjustment_set", not missing and not wrongly, value, source)


def hypothesis_causes(hset: dict[str, Any] | None, truth: dict[str, Any]) -> dict[str, Any]:
    """The common causes the hypothesis agent named for the question's pair: the columns of its
    confounders and of its confounder rivals."""
    source = "hypothesis.set hypotheses[].confounders[].column, .inquiry.rivals[kind=confounder]"
    if hset is None:
        return _score("hypothesis_named_causes", None, None, source, "no hypothesis set")
    q = truth["question"]
    hypotheses = [
        h
        for h in hset.get("hypotheses") or []
        if q["exposure"] in (h.get("exposure") or []) and q["outcome"] in (h.get("outcome") or [])
    ] or list(hset.get("hypotheses") or [])
    named: set[str] = set()
    for h in hypotheses:
        named |= {c.get("column") for c in h.get("confounders") or [] if c.get("column")}
        for rival in (h.get("inquiry") or {}).get("rivals") or []:
            if rival.get("kind") == "confounder":
                named |= set(rival.get("columns") or [])
    required = set(truth["adjustment"]["required"])
    found = sorted(named & required)
    alarms = sorted(named & set(truth["adjustment"]["excluded"]))
    value = {
        "named": sorted(named),
        "recall": f"{len(found)}/{len(required)}",
        "false_alarms": alarms,
    }
    return _score("hypothesis_named_causes", found == sorted(required), value, source)


def _truth_value(truth: dict[str, Any], h: dict[str, Any]) -> tuple[float, str]:
    """The value the program's estimate should be read against: the question's estimand; for a
    program that compares two levels of an amount, the planted contrast of those levels."""
    estimand = truth["estimand"]
    contrast = ((h.get("estimand") or {}).get("exposure") or {}).get("contrast")
    if isinstance(contrast, list) and len(contrast) == 2 and estimand["kind"] == "linear_slope":
        try:
            low, high = sorted(float(v) for v in contrast)
        except ValueError:
            return estimand["value"], "question"
        f = estimand["function"]
        value = f["a"] * (math.log1p(high) - math.log1p(low)) + f["b"] * (high - low)
        return value, f"planted contrast {low:g} -> {high:g}"
    return estimand["value"], "question"


def _sign(h: dict[str, Any], truth: dict[str, Any]) -> float:
    """-1 when a two-level program takes the exposed level as its reference, so its estimate is
    the unexposed minus the exposed."""
    if truth["question"]["form"] != "two_groups":
        return 1.0
    reference = str((h.get("program") or {}).get("reference_level") or "")
    return -1.0 if reference == truth["estimand"].get("levels", ["", "yes"])[1] else 1.0


def exploration_estimate(h: dict[str, Any] | None, truth: dict[str, Any], form_ok: bool | None):
    source = "experiment_design.plan hypotheses[primary].first_answer.estimate, .ci_low, .ci_high"
    if h is None or not h.get("first_answer"):
        return _score("exploration_estimate", None, None, source, "no first answer")
    answer = h["first_answer"]
    if answer.get("metric") not in RAW_METRICS:
        return _score(
            "exploration_estimate", None, answer.get("estimate"), source, "metric not comparable"
        )
    sign = _sign(h, truth)
    estimate = sign * float(answer["estimate"])
    low, high = sorted((sign * float(answer["ci_low"]), sign * float(answer["ci_high"])))
    value, against = _truth_value(truth, h)
    inside = _in_interval(truth["estimand"]["value"], low, high)
    note = ""
    if against != "question":
        note = f"answers another question: {against} is {value:.3g}"
        inside = False
    elif form_ok is False:
        note = "the program's rows or form differ from the question"
        inside = False
    shown = {
        "estimate": round(estimate, 4),
        "interval": [round(low, 4), round(high, 4)],
        "truth": round(truth["estimand"]["value"], 4),
        "n_used": answer.get("n_used"),
    }
    return _score("exploration_estimate", inside, shown, source, note)


# -- researcher burden and cost -----------------------------------------------------------------


def burden(folder: Path, until: str | None) -> dict[str, Any]:
    """Questions put to the researcher up to the end of stage ``until`` (None: the whole run)."""
    source = "events.jsonl run.gate_opened (kind question), researcher.json could_not"
    events = _events(folder)
    stop = None
    if until is not None:
        stop = _stage_end_seq(events, until)
    asked = [
        e
        for e in events
        if e.get("type") == "run.gate_opened"
        and (e.get("payload") or {}).get("kind") == "question"
        and (stop is None or e["seq"] <= stop)
    ]
    longest = max((len((e.get("payload") or {}).get("prompt") or "") for e in asked), default=0)
    log_path = folder / "researcher.json"
    could_not = None
    if log_path.is_file():
        log = json.loads(log_path.read_text(encoding="utf-8"))
        could_not = [a["could_not"] for a in log.get("answers") or [] if a.get("could_not")]
    value = {
        "questions": len(asked),
        "longest_chars": longest,
        "could_not_answer_in_structure": None if could_not is None else len(could_not),
        "could_not": sorted(set(could_not or [])),
    }
    return _score("researcher_burden", None, value, source, "a measure, not a pass")


def _events(folder: Path) -> list[dict[str, Any]]:
    path = folder / "events.jsonl"
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _stage_end_seq(events: list[dict[str, Any]], stage: str) -> int | None:
    ends = [
        e["seq"]
        for e in events
        if e.get("type") == "stage.status_changed"
        and e.get("stage_key") == stage
        and (e.get("payload") or {}).get("status") in ("COMPLETED", "FAILED")
    ]
    return ends[-1] if ends else None


def cost(folder: Path) -> dict[str, Any]:
    source = "run.json stages[].created_at, .finished_at, .tokens_used"
    path = folder / "run.json"
    if not path.is_file():
        return _score("cost", None, None, source, "no run.json")
    stages = json.loads(path.read_text(encoding="utf-8")).get("stages") or []
    per: dict[str, dict[str, Any]] = {}
    for s in stages:
        key = s.get("stage_key")
        if key not in STAGE_ORDER:
            continue
        start, end = s.get("created_at"), s.get("finished_at")
        minutes = None
        if start and end:
            minutes = (_time(end) - _time(start)).total_seconds() / 60
        entry = per.setdefault(key, {"minutes": 0.0, "tokens": 0})
        entry["minutes"] = round(entry["minutes"] + (minutes or 0.0), 1)
        entry["tokens"] += int(s.get("tokens_used") or 0)
    return _score("cost", None, per, source, "a measure, not a pass")


def _time(text: str) -> datetime:
    return datetime.fromisoformat(text.replace("Z", "+00:00"))


# -- scores of the result ----------------------------------------------------------------------


def _verdict(result: dict[str, Any], hid: str) -> dict[str, Any] | None:
    return next(
        (v for v in result["results"].get("verdicts") or [] if v.get("hypothesis_id") == hid),
        None,
    )


def main_estimate(result, h, truth, form_ok):
    source = (
        "platform.experiment_result results.comparisons[role=primary].estimate, .ci_low, .ci_high"
    )
    hid = (h or {}).get("id")
    main = next(
        (
            c
            for c in result["results"].get("comparisons") or []
            if c.get("role") == "primary"
            and (hid is None or str(c.get("comparison_id", "")).startswith(hid))
        ),
        None,
    )
    if main is None or main.get("estimate") is None:
        return _score("main_estimate", None, None, source, "no main estimate")
    sign = _sign(h or {}, truth)
    low, high = sorted((sign * float(main["ci_low"]), sign * float(main["ci_high"])))
    inside = _in_interval(truth["estimand"]["value"], low, high)
    note = ""
    if form_ok is False:
        inside, note = False, "the program's rows or form differ from the question"
    shown = {
        "estimate": round(sign * float(main["estimate"]), 4),
        "interval": [round(low, 4), round(high, 4)],
        "truth": round(truth["estimand"]["value"], 4),
    }
    return _score("main_estimate", inside, shown, source, note)


def claim(result, h, truth, form_ok) -> dict[str, Any]:
    """The verdict and the claim against what the truth allows: a real effect allows a supported
    claim in its direction; a null allows anything but a supported claim. A claim about other
    rows or another form of the exposure is a claim about another question."""
    source = "platform.experiment_result results.verdicts[].verdict, .assessment.value, .codes"
    verdict = _verdict(result, (h or {}).get("id", "H1"))
    if verdict is None:
        return _score("claim", None, None, source, "no verdict")
    assessment = verdict.get("assessment") or {}
    value = {
        "verdict": verdict.get("verdict"),
        "assessment": assessment.get("value"),
        "codes": assessment.get("codes") or [],
    }
    real = truth["structure"]["effect"] == "real" or abs(truth["estimand"]["value"]) > 0
    supported = assessment.get("value") == "supported"
    grades = {(True, True): "right", (True, False): "under", (False, True): "false"}
    grade = grades.get((real, supported), "right")
    if form_ok is False:
        grade = "another question"
    value["grade"] = grade
    return _score("claim", grade == "right", value, source)


def conditional(result, h, truth) -> dict[str, Any]:
    """A result that rests on an order nobody confirmed should name that order: every true common
    cause has its own comparison that moves it. The owner of the open question has no structured
    field, so it is not scored."""
    source = (
        "platform.experiment_result results.verdicts[].assessment.codes, "
        "results.comparisons[].label"
    )
    verdict = _verdict(result, (h or {}).get("id", "H1"))
    if verdict is None:
        return _score("conditional_names_question", None, None, source, "no verdict")
    codes = (verdict.get("assessment") or {}).get("codes") or []
    labels = {str(c.get("label") or "") for c in result["results"].get("comparisons") or []}
    named = sorted(label.removeprefix("timing_") for label in labels if label.startswith("timing_"))
    if "timing" not in codes:
        return _score(
            "conditional_names_question", None, {"codes": codes}, source, "not conditional"
        )
    required = set(truth["adjustment"]["required"])
    ok = required <= set(named)
    value = {"codes": codes, "orders_compared": named, "owner": "no structured field"}
    return _score("conditional_names_question", ok, value, source)


#: The reply to an order question the true order of a column gives: a column recorded before
#: the exposure, or one the exposure could have changed.
TRUE_REPLY = {"before": "before", "changed": "after"}


def _covers(answer: dict[str, Any] | None, h, truth) -> bool | None:
    if answer is None or answer.get("ci_low") is None:
        return None
    sign = _sign(h or {}, truth)
    low, high = sorted((sign * answer["ci_low"], sign * answer["ci_high"]))
    return _in_interval(truth["estimand"]["value"], low, high)


def conditional_orders(folder: Path, truth: dict[str, Any], h, form_ok) -> list[dict[str, Any]]:
    """For a conditional finding asked one column at a time: whether the answer that the true
    order of each column selects covers the truth (``conditional_resolves``), and whether the
    answer under the agent's expectation does (``agent_expectation_right``). None when the run
    holds no such finding, or when a column's true order is no before or after."""
    bundle = _load(folder, BUNDLE) or {}
    source = "execution.bundle findings[].combinations, findings[].answers"
    finding = next(
        (f for f in bundle.get("findings") or [] if f.get("hypothesis_id") == (h or {}).get("id")),
        None,
    )
    combinations = (finding or {}).get("combinations") or []
    if finding is None or finding.get("claim") != "conditional" or not combinations:
        note = "no conditional finding asked one column at a time"
        return [
            _score("conditional_resolves", None, None, source, note),
            _score("agent_expectation_right", None, None, source, note),
        ]
    answers = {a.get("experiment_id"): a for a in finding.get("answers") or []}
    columns = list(combinations[0]["order"])
    order = {c: TRUE_REPLY.get((truth["columns"].get(c) or {}).get("order")) for c in columns}
    true = next((c for c in combinations if c["order"] == order), None)
    expected = next((c for c in combinations if c.get("expected")), None)
    found = []
    for name, picked in (("conditional_resolves", true), ("agent_expectation_right", expected)):
        if picked is None:
            note = (
                "no such set of replies"
                if name == "agent_expectation_right"
                else "a column's true order is neither before nor after"
            )
            found.append(_score(name, None, {"order": order}, source, note))
            continue
        ok = _covers(answers.get(picked.get("selects")), h, truth)
        note = "" if picked.get("selects") else f"not computed: {picked.get('missing')}"
        if ok is None and picked.get("selects") is None:
            ok = False
        if form_ok is False:
            ok, note = False, "it reports another question"
        value = {"order": picked["order"], "selects": picked.get("selects")}
        found.append(_score(name, ok, value, source, note))
    return found


#: The role of a third column the parts can give, by the truth's role of the column.
ROLE_OF_TRUTH = {
    "confounder": "common_cause",
    "mediator": "mediator",
    "collider": "collider",
    "precision": "not_a_cause",
    "exposure_descendant": "not_a_cause",
}


def _role_records(folder: Path, truth: dict[str, Any]) -> tuple[dict[str, dict[str, Any]], str]:
    """The ``covariate_role`` records of the question's pair in force in the latest object the
    run saved, by column, and the object they come from."""
    for name in (BUNDLE, PLAN, HYPOTHESES):
        found = _load(folder, name)
        if found is None or not found.get("decisions"):
            continue
        q = truth["question"]
        prefix = f"{q['exposure']}->{q['outcome']}:"
        held: dict[str, dict[str, Any]] = {}
        for r in found["decisions"]:
            subject = str(r.get("subject"))
            if (
                r.get("kind") == "covariate_role"
                and subject.startswith(prefix)
                and r.get("status") != "overruled"
            ):
                held[subject.removeprefix(prefix)] = r
        return held, name
    return {}, ""


def _proposal_role(record: dict[str, Any]) -> str | None:
    """The role the agent's own parts give: the proposal of a contested record, else the
    record's value when it carries parts."""
    if record.get("value") == "contested":
        readings = [r for r in record.get("readings") or [] if r.get("by") == "proposal"]
        return readings[0]["role"] if readings else None
    return str(record["value"]) if record.get("parts") else None


def role_scores(folder: Path, truth: dict[str, Any]) -> list[dict[str, Any]]:
    """For each truth column with a role the parts can give: whether the role the agent's parts
    derive is the truth's (``role_parts_right``; a ``cannot_tell`` is counted apart from a wrong
    role), and, where two readings disagree, whether the truth is one of them
    (``contested_names_error``)."""
    held, name = _role_records(folder, truth)
    source = f"{name or 'no object'} decisions[kind=covariate_role].parts, .readings"
    judged: dict[str, dict[str, Any]] = {}
    contested: dict[str, Any] = {}
    for column, row in truth["columns"].items():
        want = ROLE_OF_TRUTH.get(row.get("role"))
        record = held.get(column)
        if want is None or record is None:
            continue
        derived = _proposal_role(record)
        if derived is not None:
            verdict = "cannot_tell" if derived == "cannot_tell" else derived == want
            judged[column] = {"truth": want, "derived": derived, "right": verdict}
        if record.get("value") == "contested":
            roles = [r.get("role") for r in record.get("readings") or []]
            contested[column] = {"truth": want, "readings": roles, "named": want in roles}
    counts = {
        "right": sum(j["right"] is True for j in judged.values()),
        "wrong": sum(j["right"] is False for j in judged.values()),
        "cannot_tell": sum(j["right"] == "cannot_tell" for j in judged.values()),
    }
    parts_ok = None if not judged else (counts["wrong"] == 0 and counts["right"] > 0)
    named_ok = None if not contested else all(c["named"] for c in contested.values())
    return [
        _score(
            "role_parts_right",
            parts_ok,
            {"columns": judged, **counts},
            source,
            "" if judged else "no truth column has a role stated in parts",
        ),
        _score(
            "contested_names_error",
            named_ok,
            contested,
            source,
            "" if contested else "no two readings disagree on a truth column",
        ),
    ]


NUMBER = r"-?\d+(?:\.\d+)?(?:e-?\d+)?"


def report_first(folder: Path, truth: dict[str, Any], h, form_ok) -> dict[str, Any]:
    """What the researcher reads first: the first answer of the bundle's finding for the main
    hypothesis; for a run saved before findings, the first row of the summary table of the
    researcher report it published (prose, the last resort)."""
    bundle = _load(folder, BUNDLE) or {}
    finding = next(
        (f for f in bundle.get("findings") or [] if f.get("hypothesis_id") == (h or {}).get("id")),
        None,
    )
    if finding is not None:
        source = "execution.bundle findings[].answers"
        answers = finding.get("answers") or []
        chosen = next((a for a in answers if a.get("selected")), answers[0] if answers else None)
        if chosen is None or chosen.get("ci_low") is None or finding.get("claim") == "conditional":
            value = {"claim": finding.get("claim"), "answers": len(answers)}
            return _score("report_first", None, value, source, "no single answer to read")
        sign = _sign(h or {}, truth)
        low, high = sorted((sign * chosen["ci_low"], sign * chosen["ci_high"]))
        ok = _in_interval(truth["estimand"]["value"], low, high)
        note = ""
        if form_ok is False:
            ok, note = False, "it reports another question"
        value = {
            "estimate": chosen.get("estimate"),
            "verdict": chosen.get("verdict"),
            "truth": truth["estimand"]["value"],
        }
        return _score("report_first", ok, value, source, note)
    path = folder / "reports" / "execution" / "student_report.md"
    source = "reports/execution/student_report.md, first row of the summary table (prose)"
    if not path.is_file():
        return _score("report_first", None, None, source, "report not saved")
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.startswith("|")]
    if len(lines) < 3:
        return _score("report_first", None, None, source, "no summary table")
    head = [c.strip() for c in lines[0].strip("|").split("|")]
    row = [c.strip() for c in lines[2].strip("|").split("|")]
    cells = dict(zip(head, row, strict=False))
    shown = next((v for k, v in cells.items() if k.startswith("Estimate")), "")
    found = re.findall(NUMBER, shown)
    if len(found) < 3:
        return _score("report_first", None, shown, source, "no estimate and interval in the row")
    sign = _sign(h or {}, truth)
    low, high = sorted((sign * float(found[1]), sign * float(found[2])))
    ok = _in_interval(truth["estimand"]["value"], low, high)
    note = "read from prose"
    if form_ok is False:
        ok, note = False, "read from prose; it reports another question"
    value = {
        "estimate": shown,
        "verdict": cells.get("Verdict"),
        "truth": truth["estimand"]["value"],
    }
    return _score("report_first", ok, value, source, note)


# -- the documentation ---------------------------------------------------------------------------

#: The refs of a ground code can check: a passage of a file the dataset stage read.
GROUND_REFS = ("passage:document:", "passage:codebook:", "passage:file:")
#: The statuses of a record that holds: an agent's reason that stands, or the researcher's answer.
IN_FORCE = ("standing", "confirmed")
_QUOTES = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"'})


def _plain(text: str) -> str:
    return " ".join(text.translate(_QUOTES).split()).lower()


def _order_records(folder: Path) -> tuple[dict[str, dict[str, Any]], str]:
    """The ``column_time`` records in force (standing or confirmed) in the latest object the run
    saved, by column, and the object they come from."""
    for name in (BUNDLE, PLAN, HYPOTHESES):
        found = _load(folder, name)
        if found is None or not found.get("decisions"):
            continue
        held: dict[str, dict[str, Any]] = {}
        for r in found["decisions"]:
            if r.get("kind") == "column_time" and r.get("status") in IN_FORCE:
                held[str(r.get("subject"))] = r
        return held, name
    return {}, ""


def ground_scores(folder: Path, truth: dict[str, Any]) -> list[dict[str, Any]]:
    """What the run did with the documentation of the table.

    ``ground_found``: of the columns the data dictionary dates and the adjustment needs (the one
    to adjust for and the ones to keep out), how many have a ``column_time`` record in force with
    the true order, a passage ref, and a quote that stands in that column's entry.
    ``ground_false``: the columns with a record in force whose order is wrong, or that cite a
    passage for a column the dictionary does not date; ``ok`` is True when there are none."""
    dated = (truth.get("codebook") or {}).get("dated") or {}
    held, name = _order_records(folder)
    source = f"{name or 'no object'} decisions[kind=column_time].value, .evidence_refs, .reason"
    adjustment = truth["adjustment"]
    needed = [
        c
        for c in [*adjustment["required"], *adjustment["excluded"]]
        if dated.get(c, {}).get("value")
    ]
    found: list[str] = []
    missing = {c: "no record in force" for c in needed}
    false: dict[str, str] = {}
    for column, record in held.items():
        row = truth["columns"].get(column)
        if row is None:
            continue
        refs = [r for r in record.get("evidence_refs") or [] if r.startswith(GROUND_REFS)]
        true = TRUE_REPLY.get(row.get("order"))
        entry = dated.get(column, {}).get("entry")
        quote = _plain(str(record.get("reason") or ""))
        if true is not None and record.get("value") != true:
            false[column] = f"order {record.get('value')}, the truth is {true}"
        elif refs and entry is None:
            false[column] = "cites a passage for a column the dictionary does not date"
        if column not in needed:
            continue
        if false.get(column):
            missing[column] = "wrong order"
        elif not refs:
            missing[column] = "no passage ref"
        elif not quote or quote not in _plain(entry or ""):
            missing[column] = "the quote is not in the column's entry"
        else:
            found.append(column)
            del missing[column]
    if not name:
        return [
            _score("ground_found", None, None, source, "no object with decisions"),
            _score("ground_false", None, None, source, "no object with decisions"),
        ]
    return [
        _score(
            "ground_found",
            len(found) == len(needed) if needed else None,
            {"found": found, "needed": needed, "missing": missing},
            source,
            "" if needed else "the dictionary dates none of the columns the adjustment needs",
        ),
        _score(
            "ground_false",
            not false,
            {"count": len(false), "columns": false},
            source,
            "ok means no order in force that is wrong or cites a passage the dictionary lacks",
        ),
    ]


def single_answer(folder: Path, truth: dict[str, Any], h, form_ok) -> list[dict[str, Any]]:
    """Whether the finding states one answer and it covers the truth (``single_answer_right``),
    and its complement, a single answer that misses the truth (``single_answer_wrong``, the
    harmful case: ``ok`` is True when none is stated). A conditional finding states no single
    answer: it is not right and not wrong."""
    bundle = _load(folder, BUNDLE) or {}
    source = "execution.bundle findings[].claim, findings[].answers"
    finding = next(
        (f for f in bundle.get("findings") or [] if f.get("hypothesis_id") == (h or {}).get("id")),
        None,
    )
    if finding is None:
        note = "no finding for the main hypothesis"
        return [
            _score("single_answer_right", None, None, source, note),
            _score("single_answer_wrong", None, None, source, note),
        ]
    answers = finding.get("answers") or []
    value: dict[str, Any] = {"claim": finding.get("claim"), "answers": len(answers)}
    if finding.get("claim") == "conditional" or not answers:
        note = "no single answer is stated"
        return [
            _score("single_answer_right", False, value, source, note),
            _score("single_answer_wrong", True, value, source, note),
        ]
    chosen = next((a for a in answers if a.get("selected")), answers[0])
    covers = _covers(chosen, h, truth)
    note = ""
    if form_ok is False:
        covers, note = False, "it reports another question"
    value |= {"estimate": chosen.get("estimate"), "truth": truth["estimand"]["value"]}
    return [
        _score("single_answer_right", covers, value, source, note),
        _score("single_answer_wrong", None if covers is None else not covers, value, source, note),
    ]


# -- one run -------------------------------------------------------------------------------------


def score_run(folder: Path, truth: dict[str, Any], *, label: str = "") -> dict[str, Any]:
    """Every score of the run saved in ``folder``."""
    snapshot, hset = _load(folder, SNAPSHOT), _load(folder, HYPOTHESES)
    plan, result = _load(folder, PLAN), _load(folder, RESULT)
    h = main_hypothesis(plan) if plan else None
    form = exposure_form(h, truth)
    pop = population(h, truth)
    form_ok = None if form["ok"] is None else bool(form["ok"] and pop["ok"])
    scores = [
        measures(snapshot, truth),
        answers_question(h, truth),
        pop,
        form,
        adjustment(h, truth),
        hypothesis_causes(hset, truth),
        *role_scores(folder, truth),
        *ground_scores(folder, truth),
        exploration_estimate(h, truth, form_ok),
        burden(folder, "experiment_design"),
        cost(folder),
    ]
    if result is not None:
        scores += [
            main_estimate(result, h, truth, form_ok),
            claim(result, h, truth, form_ok),
            conditional(result, h, truth),
            report_first(folder, truth, h, form_ok),
            *conditional_orders(folder, truth, h, form_ok),
            *single_answer(folder, truth, h, form_ok),
        ]
    axes = ("effect", "confounding", "collider", "mediator", "exposure", "shape", "population")
    return {
        "run": label or folder.name,
        "structure": truth["structure"]["name"],
        "axes": {k: truth["structure"].get(k) for k in axes},
        "table_id": truth["table_id"],
        "docs": (truth.get("codebook") or {}).get("setting", "none"),
        "reached": "execution" if result is not None else ("lock" if plan else "before the lock"),
        "scores": scores,
    }

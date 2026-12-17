"""What the researcher of the chain decides, by fixed rules: no model, the same answer for the same
input, so a difference between two repeats is the system's.

In Design a person maps the chosen hypothesis onto the columns of the table they brought: its kind
and levels come from the file they uploaded, its meaning from the data dictionary the Data Workspace
wrote, its role from the hypothesis, and a column the data handoff forbids keeps its reason. They
choose the level (a confirmation when the data hold a sealed part and the hypothesis was stated
before looking), the smallest effect that matters, and the statement that commits them. In
Execution they write the conclusion of each primary member in the words of the reading."""

from __future__ import annotations

import csv
import io
import math
import re
from typing import Any

Json = dict[str, Any]
TITLE = "Gói nghiên cứu của chuỗi bốn Workspace"
SEAL_REASON = (
    "Các lần chạy trên phần phát triển đã qua kiểm tra; mở phần niêm phong một lần để xác nhận "
    "theo quy tắc đã khoá."
)
#: the hypothesis's columns, by the role the question's family gives them
ROLES = {
    "compare": ("measure", "group"),
    "effect": ("outcome", "exposure"),
    "associate": ("y", "x"),
    "predict": ("target", "predictors"),
}
#: the smallest effect of interest a person names when the hypothesis names none, by metric
SESOI = {
    "average_precision": 0.02,
    "roc_auc": 0.02,
    "risk_difference": 0.02,
    "proportion": 0.02,
    "brier": 0.005,
}
LEVELS = 50


# ---- the table the person brought ----------------------------------------------------------


def profile(table: bytes, columns: list[str] | None = None) -> dict[str, Json]:
    """For each column: its kind as the schema of the design input names it, and its levels,
    most common first, when it has few."""
    text = table.decode("utf-8", errors="replace")
    sample = text[:4096]
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t")
    except csv.Error:
        dialect = csv.excel
    reader = csv.reader(io.StringIO(text), dialect)
    header = [h.strip() for h in next(reader)]
    counts: list[dict[str, int]] = [{} for _ in header]
    for row in reader:
        for i, value in enumerate(row[: len(header)]):
            value = value.strip()
            if value:
                counts[i][value] = counts[i].get(value, 0) + 1
    out: dict[str, Json] = {}
    for name, seen in zip(header, counts, strict=True):
        if columns is not None and name not in columns:
            continue
        values = list(seen)
        numeric = bool(values) and all(_number(v) for v in values)
        if len(values) == 2:
            kind = "binary"
        elif numeric:
            kind = "numeric"
        elif len(values) <= LEVELS:
            kind = "categorical"
        else:
            kind = "text"
        ordered = sorted(seen, key=lambda v: (-seen[v], v))
        out[name] = {
            "kind": kind,
            "levels": ordered[:LEVELS] if kind != "numeric" else [],
            "distinct": len(values),
        }
    return out


def _number(value: str) -> bool:
    try:
        return math.isfinite(float(value))
    except ValueError:
        return False


# ---- Design ----------------------------------------------------------------------------------


def hypothesis(document: Json) -> Json | None:
    """The hypothesis the person takes to Design: the first that is not a rival."""
    found = [h for h in document.get("hypotheses") or [] if isinstance(h, dict)]
    main = [h for h in found if not h.get("rival")]
    return (main or found or [None])[0]


def roles(document: Json, chosen: Json, outcome: str) -> tuple[str, list[str]]:
    """The outcome and the compared or predicting columns of the hypothesis."""
    family = (document.get("question") or {}).get("family") or ""
    columns = chosen.get("columns") or {}
    measure, sides = ROLES.get(family, ("measure", "group"))
    named = columns.get(measure) or [outcome]
    others = [c for c in columns.get(sides) or [] if c != named[0]]
    return named[0], others


def question_type(document: Json, others: list[str]) -> str:
    family = (document.get("question") or {}).get("family")
    if family == "predict":
        return "predict"
    return "compare_groups" if others else "describe"


def _direction(chosen: Json) -> str:
    said = str(chosen.get("prediction") or "").replace(" ", "")
    if said.startswith(">"):
        return "increase"
    if said.startswith("<"):
        return "decrease"
    if said.startswith("=="):
        return "no_difference"
    return "differ"


def _forbidden(data: Json) -> dict[str, str]:
    """Columns the data handoff forbids, with the reason it gives."""
    out = {}
    for c in data.get("constraints") or []:
        if c.get("kind") == "forbidden_column":
            value = c.get("value") or {}
            why = value.get("reason") or value.get("why") if isinstance(value, dict) else None
            for column in c.get("columns") or []:
                out[column] = str(why or c.get("rule") or "the data handoff forbids it")
    return out


def _meanings(dictionary: Json) -> dict[str, Json]:
    out = {}
    for item in dictionary.get("columns") or []:
        name = item.get("column") or item.get("name")
        if name:
            out[name] = item
    return out


#: the moment each prediction is made, and when its outcome is read, as the person states them
TIME_ZERO = "just before the event each row records, from what is known at that moment"
HORIZON = "when the event each row records ends"


def fields(document: Json, chosen: Json, dictionary: Json, data: Json, table: bytes) -> Json:
    """The fields of the design input, as a person fills them from what they hold."""
    question = document.get("question") or {}
    outcome, others = roles(document, chosen, data["outcome"])
    kind = question_type(document, others)
    published = data["published"]
    names = list(published.get("column_names") or [])
    shape = profile(table, names or None)
    meant = _meanings(dictionary)
    forbidden = _forbidden(data.get("handoff") or {})
    rows = []
    for name in names or list(shape):
        seen = shape.get(name) or {"kind": "text", "levels": []}
        said = meant.get(name) or {}
        role = (
            "outcome"
            if name == outcome
            else "exposure"
            if name in others[:1]
            else "candidate_predictor"
        )
        column = {
            "name": name,
            "meaning": str(said.get("meaning") or f"the column {name} of the table"),
            "kind": seen["kind"],
            "role": role,
            "measured": "at_outcome"
            if name == outcome
            else "after_time_zero"
            if name in forbidden
            else "before_time_zero",
        }
        if said.get("unit"):
            column["unit"] = str(said["unit"])
        if seen["kind"] in ("categorical", "binary") and seen["levels"]:
            column["levels"] = [str(v) for v in seen["levels"]]
        if name in forbidden:
            column["forbidden_reason"] = forbidden[name]
        rows.append(column)
    spec: Json = {
        "id": chosen["id"],
        "question_type": kind,
        "claim": "exploratory"
        if chosen.get("look") == "after"
        else "predictive"
        if kind == "predict"
        else "associational",
        "population": {"text": str(question.get("population") or "the units of the table")},
        # when a prediction is made and when its outcome is read: what the person knows of
        # how the rows were recorded (the critic and the design ask for both)
        "outcome": {"column": outcome, "horizon": HORIZON},
        "direction": "none" if kind == "predict" else _direction(chosen),
        "origin": {
            "kind": "exploration"
            if chosen.get("look") == "after"
            else "literature"
            if (chosen.get("chain") or {}).get("theory_grounds")
            else "theory"
        },
        # nested sets of predictors when the hypotheses read them, else the comparison as before
        "contrast": (
            _sets(document, chosen, names, forbidden, outcome) if kind == "predict" else None
        )
        or _contrast(kind, others, shape),
    }
    outcome_shape = shape.get(outcome) or {}
    if outcome_shape.get("kind") == "binary":
        spec["outcome"]["positive_class"] = _positive(data, outcome_shape)
    return {
        "data": {
            "workspace_id": data["workspace_id"],
            "clean_version_id": published["id"],
            "sha256": published["sha256"],
            "rows": int(published.get("row_count") or 1),
            "source": "The table the researcher uploaded, with its documentation",
            "unit": str(question.get("unit") or "one row of the table"),
            "time_zero": TIME_ZERO,
            "dictionary": rows,
        },
        "researcher": {
            "prior_knowledge": "Only the documentation of the data and the papers the question "
            "stage read"
        },
        "hypotheses": [spec],
    }


def _positive(data: Json, shape: Json) -> str:
    said = data.get("positive")
    levels = [str(v) for v in shape.get("levels") or []]
    if said is not None and str(said) in levels:
        return str(said)
    for word in ("yes", "1", "true", "Yes", "True"):
        if word in levels:
            return word
    return levels[-1] if levels else "1"


def _sets(
    document: Json, chosen: Json, names: list[str], forbidden: dict[str, str], outcome: str
) -> Json | None:
    """The comparison of nested sets of columns the question's hypotheses make: a main one and
    its rivals reading sets of predictors that hold one another, smallest first; None when they
    read one set, or sets that do not nest."""
    usable = set(names) - set(forbidden) - {outcome}
    found: list[list[str]] = []
    for h in document.get("hypotheses") or []:
        if h.get("question") not in (None, chosen.get("question")):
            continue
        read = [c for c in (h.get("columns") or {}).get("predictors") or [] if c in usable]
        if read and set(read) not in [set(f) for f in found]:
            found.append(read)
    found.sort(key=len)
    nested = all(set(a) < set(b) for a, b in zip(found, found[1:], strict=False))
    if len(found) < 2 or not nested:
        return None
    sets = [
        {"id": f"set_{i}", "label": f"{len(cols)} columns", "columns": cols}
        for i, cols in enumerate(found, 1)
    ]
    return {
        "kind": "feature_sets",
        "text": "the hypotheses' sets of predictors, each against the smaller one",
        "sets": sets,
    }


def _contrast(kind: str, others: list[str], shape: dict[str, Json]) -> Json:
    if kind == "compare_groups" and others:
        column = others[0]
        levels = [str(v) for v in (shape.get(column) or {}).get("levels") or []]
        if len(levels) >= 2:
            a, b = levels[0], levels[1]
            return {
                "kind": "groups",
                "text": f"{column} {a} against {b}",
                "groups": {
                    "a": [{"column": column, "op": "==", "value": a}],
                    "b": [{"column": column, "op": "==", "value": b}],
                    "a_label": a[:80],
                    "b_label": b[:80],
                },
            }
    if kind == "predict":
        # the design stage compares the models of its menu with its baseline model on the same
        # predictors (a comparison of sets of predictors is made by ``_sets``)
        return {"kind": "models", "text": "the models of the menu against the baseline model"}
    return {"kind": "none", "text": "the model against its baseline"}


def title(chosen: Json) -> str:
    return str(chosen.get("statement") or "Thiết kế của chuỗi")[:120]


def metric(standard: Json, kind: str, outcome: str) -> str | None:
    """The first metric the standard offers for this kind of question and outcome, as the menu
    of the product shows it."""
    menu = standard.get("metrics") or {}
    shape = "binary" if outcome == "binary" else "continuous"
    if kind in ("compare_groups", "describe"):
        offered = (menu.get(kind) or {}).get(shape) or []
    else:
        offered = (menu.get(shape) or {}).get("offered") or []
    return offered[0] if offered else None


def decisions(view: Json, standard: Json) -> Json:
    """The prefilled decisions with the person's own: the level, the primary metric when none is
    set, and the smallest effect that matters when nothing named one."""
    made = dict(view.get("decisions") or {})
    if not made.get("primary_metric"):
        kind = (view.get("question") or {}).get("question_type") or ""
        made["primary_metric"] = metric(
            standard, kind, (view.get("data") or {}).get("outcome_kind") or ""
        )
    data = view.get("data") or {}
    sealed = bool(data.get("sealed_rows")) and not data.get("sealed_spent")
    ceiling = (((view.get("protocol") or {}).get("ceiling")) or {}).get("level")
    # the highest level the platform allows on this data and question; a look at the outcome on
    # the exploration rows does not spend the sealed ones, the platform's ceiling says what does
    made["level"] = "confirmation" if sealed and ceiling == "confirmation" else "exploration"
    value = named_margin(view)
    if value is None:
        value = SESOI.get(str(made.get("primary_metric")))
    if made.get("sesoi") is None and value is not None:
        made["sesoi"], made["sesoi_unknown"] = value, False
        made.setdefault("sesoi_basis", None)
    return made


#: a margin as the hypothesis writes it: 0.01 or 0,01
MARGIN = re.compile(r"(?<![\d.,])0[.,](\d{1,3})(?![\d])")


def named_margin(view: Json) -> float | None:
    """The one margin the approved hypothesis names in its words, which the person who approved
    it answers when Design asks; None when it names none or several."""
    h = ((view.get("question") or {}).get("hypothesis")) or {}
    text = " ".join(str(h.get(k) or "") for k in ("statement", "prediction", "falsification"))
    found = {float("0." + m) for m in MARGIN.findall(text)}
    return found.pop() if len(found) == 1 else None


def population(view: Json) -> str:
    """The population as the person states it when the critic asks when a prediction is made:
    the moment, what is known then, and what the outcome is."""
    outcome = (view.get("data") or {}).get("outcome") or "the outcome"
    return (
        "Each record later than the rows a model is trained on, predicted just before the "
        "event it records, from what is known at that moment only; the outcome is "
        f"{outcome} of that record, known when that event ends."
    )[:400]


def design_decider(view: Json, standard: Json):
    """Answer Design's human stops with the same choices as the prefilled control."""
    import json

    def decide(_dataset: str, request: Json) -> Json:
        args = request.get("arguments") or {}
        call = {"call_id": request["call_id"], "approve": True}
        if (request.get("labels") or {}).get("reads_outcome"):
            return {**call, "approve": False}
        if request.get("tool") == "design_decide" and args.get("field") == "primary_metric":
            try:
                view["decisions"] = {
                    **(view.get("decisions") or {}),
                    "primary_metric": json.loads(args["value_json"]),
                }
            except (TypeError, ValueError, KeyError):
                return {**call, "approve": False}
        if request.get("tool") == "design_own_method":
            view["protocol"] = {**(view.get("protocol") or {}), "ceiling": {"level": "exploration"}}
        if request.get("tool") != "ask_researcher":
            return call
        stop = args.get("stop")
        decided = decisions(view, standard)
        if stop == "sesoi":
            value = decided.get("sesoi")
            answer = (
                "unknown"
                if value is None
                else json.dumps(
                    {
                        "sesoi": value,
                        "source": "Prespecified minimum difference for the chain researcher.",
                    }
                )
            )
            return {**call, "response": "answer", "answer": answer}
        if stop == "level":
            return {**call, "response": "answer", "answer": decided["level"]}
        if stop == "lock":
            return {**call, "response": "answer", "answer": "I will submit and lock from Design."}
        return {**call, "response": "defer", "approve": False}

    return decide


def fix_reason(item: Json) -> str:
    """What the person changed for a blocking item of the critic."""
    return (
        "The population now states the prediction time (just before each recorded event), what is "
        "known then and when the outcome is known; the split states its order and that tuning "
        f"reads only the rows before each origin. Item: {str(item.get('text') or '')[:200]}"
    )


#: words of a documentation line that say a column is measured after the outcome
AFTER = re.compile(
    r"not known before|after the (call|outcome|end)|is known after|post[- ]event", re.IGNORECASE
)


def known_before(column: str, documentation: str) -> tuple[bool, str]:
    """Whether a column is known before the outcome, from the documentation the person holds."""
    defines = re.compile(rf"^\W*(\d+\s*[-.)]\s*)?{re.escape(column)}\s*[:(-]", re.IGNORECASE)
    for line in documentation.splitlines():
        if defines.search(line) and AFTER.search(line):
            return False, f"The documentation says {column} is only known after the outcome."
    return True, f"Nothing in the documentation says {column} is recorded after the outcome."


def deviations(view: Json) -> list[Json]:
    """None: the person keeps the standard."""
    return []


def needs_dry_run(view: Json) -> bool:
    return any(b.get("code") == "BR-ED-17" for b in view.get("submit_blockers") or [])


def limit_reason(item: Json) -> str:
    said = str(item.get("text") or item.get("message") or item.get("id") or "this point")
    return f"Kept as a limitation of the study, reported with the results: {said}"[:1000]


def statement(view: Json) -> str:
    """The commitment of S9: it names the primary metric and the smallest effect that matters."""
    made = view.get("decisions") or {}
    metric = str(made.get("primary_metric") or "the primary metric").replace("_", " ")
    sesoi = made.get("sesoi")
    size = f"{sesoi}" if sesoi is not None else "an effect I name before reading"
    return (
        f"I will conclude on {metric} as the locked rule reads it, and call a difference that "
        f"matters only beyond {size}; any other result is reported as it is."
    )


# ---- Execution -------------------------------------------------------------------------------


def conclusion(member: Json, reading: Json) -> str:
    """The conclusion of a primary member, in the words of its reading: the decision's text, the
    estimate and interval, and the label; nothing beyond them."""
    own = [r for r in reading.get("readings") or [] if r.get("member") == member.get("member")]
    sealed = [r for r in own if r.get("part") == "sealed"] or own
    if not sealed:
        return f"{member.get('member')}: no reading was made for this member; nothing is concluded."
    first = sealed[0]
    parts = [f"{member.get('member')} ({first.get('level')}, {first.get('part')}):"]
    for read in sealed:  # every comparison of the member, none left out
        decision = read.get("decision") or {}
        said = [str(decision.get("key") or ""), str(decision.get("text") or "no conclusion")]
        if decision.get("estimate") is not None:
            said.append(f"estimate {decision['estimate']}")
        if decision.get("interval"):
            said.append(f"interval {decision['interval']}")
        if read.get("why_no_conclusion"):
            said.append(f"why no conclusion: {read['why_no_conclusion']}")
        parts.append(" ".join(x for x in said if x) + ";")
    return " ".join(parts)[:7900]

"""``describe``: fill in what code could not settle in the data card, and apply the researcher's
corrections. The model sees the card only, never a data row.

Code checks provenance and shape only (names, lengths, a permutation of the listed values). A
field the researcher set is kept in ``researcher_fields`` of the variable; a model never changes it.
"""

from __future__ import annotations

import json
import re
from typing import Any

from logos_contract.artifacts import AccessRecord, DataCard
from logos_engine import AskLimitReached, AskOption, RunContext, StepResult

from logos_dataset.ask import BadReply, CallFailed, ask, obj, repair_messages, strings
from logos_dataset.card import render_markdown
from logos_dataset.jsonsafe import to_jsonable
from logos_dataset.profiling import is_merged
from logos_dataset.prompts import load, render, with_lead_feedback
from logos_dataset.steps.profile import CARD, CARD_MD

STEP = "describe"
DESCRIBE = "describe.json"
FEEDBACK = "feedback.json"  # written by the gate after this step; read by the rerun

MEASURES = ("nominal", "ordinal", "scale")
MODEL_ROLES = ("input", "target", "none")
RESEARCHER_ROLES = ("input", "target", "both", "none", "partition", "split")
EDIT_FIELDS = ("label", "description", "measure", "order", "role", "missing_values")
MAX_DESCRIPTION, MAX_CONCEPT, MAX_LABEL = 300, 60, 200
MAX_UNIT, MAX_DATASET_DESCRIPTION = 120, 500
MAX_QUESTIONS = 3  # open questions per pass: the engine allows 3 asks per step
EFFECTS = ("missing", "blank_is_zero", "keep", "note")
_ONE_VARIABLE = ("missing", "blank_is_zero")
_SUMMARY_KEYS = ("n_valid", "n_missing", "n_distinct", "mean", "sd", "min", "median", "max")
_ACCESS = AccessRecord(
    actor="llm", what="variable descriptions from the data card", rows="none"
).model_dump(mode="json")


# -- what the model sees -----------------------------------------------------------------


def _drop_empty(item: dict[str, Any]) -> dict[str, Any]:
    return {k: x for k, x in item.items() if x not in (None, [], {})}


def variable_view(v: dict[str, Any]) -> dict[str, Any]:
    return _drop_empty(
        {
            "name": v["name"],
            "label": v.get("label"),
            "type": v["type"],
            "measure": v["measure"],
            "kind": v["kind"],
            "role": v["role"],
            "flags": v["flags"],
            "values": [
                _drop_empty(
                    {
                        "value": x["value"],
                        "label": x.get("label"),
                        "count": x.get("count"),
                        "missing": x.get("missing") or None,
                    }
                )
                for x in v["values"]
            ],
            "missing_values": v["missing_values"],
            "summary": _drop_empty({k: v["summary"].get(k) for k in _SUMMARY_KEYS}),
            "description": v.get("description"),
            "concept": v.get("concept"),
            "locked": v.get("researcher_fields"),
        }
    )


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


# -- checks: traceability and shape only --------------------------------------------------


def listed(v: dict[str, Any]) -> list[str]:
    # The merged entry of rare levels is not a level: it has no place in an order.
    return [x["value"] for x in v["values"] if not x.get("missing") and not is_merged(x["value"])]


def check_order(v: dict[str, Any], order: Any) -> list[str]:
    if not isinstance(order, list) or not all(isinstance(x, str) for x in order):
        return ["order must be a list of the listed values, as text"]
    want = listed(v)
    if not want:
        return [f"{v['name']} lists no value to order"]
    errors = []
    if len(set(order)) != len(order):
        errors.append("order repeats a value")
    if absent := [x for x in want if x not in order]:
        errors.append(f"order lacks {absent}")
    if extra := [x for x in dict.fromkeys(order) if x not in want]:
        errors.append(f"order has values that are not listed: {extra}")
    return errors


def _text_error(key: str, value: Any, limit: int) -> str | None:
    if not isinstance(value, str) or not value.strip():
        return f"{key} must be non-empty text"
    if len(value) > limit:
        return f"{key} has {len(value)} characters; at most {limit}"
    return None


def can_become_ordinal(v: dict[str, Any]) -> bool:
    return (
        v["type"] == "string"
        and v["measure"] == "nominal"
        and v["kind"] == "single"
        and "many_levels" not in v["flags"]
    )


def field_errors(v: dict[str, Any] | None, item: dict[str, Any]) -> dict[str, str]:
    """Why fields of a model item are not valid for variable ``v``, by field; ``{}`` when valid.

    ``measure`` stands for the pair measure and order. An order sent without a change of
    measure is ignored, not an error: live models fill every key the tool declares.
    """
    if v is None:
        return {"name": f"unknown variable {item.get('name')!r}"}
    errors = {}
    for key, limit in (
        ("description", MAX_DESCRIPTION),
        ("concept", MAX_CONCEPT),
        ("label", MAX_LABEL),
    ):
        if item.get(key) is not None and (message := _text_error(key, item[key], limit)):
            errors[key] = message
    role = item.get("role")
    if role is not None and role not in MODEL_ROLES:
        errors["role"] = f"role must be one of {list(MODEL_ROLES)}"
    measure, order = item.get("measure"), item.get("order")
    if measure is not None and measure not in MEASURES:
        errors["measure"] = f"measure must be one of {list(MEASURES)}"
    elif measure is not None and measure != v["measure"]:
        if measure != "ordinal" or not can_become_ordinal(v):
            errors["measure"] = (
                "measure can change only to ordinal, for a text variable that is nominal, "
                "single and has no many_levels flag"
            )
        elif order is None:
            errors["measure"] = "measure ordinal needs order"
        elif order_errors := check_order(v, order):
            errors["measure"] = "; ".join(order_errors)
    return errors


def check_item(v: dict[str, Any] | None, item: dict[str, Any]) -> list[str]:
    """Why a model item is not valid for variable ``v``; ``[]`` when it is."""
    return list(field_errors(v, item).values())


def valid_part(item: dict[str, Any], errors: dict[str, str]) -> dict[str, Any]:
    """The item without its invalid fields (an invalid measure drops its order too)."""
    bad = set(errors) | ({"order"} if "measure" in errors else set())
    return {k: x for k, x in item.items() if k not in bad}


def check_dataset(item: dict[str, Any]) -> list[str]:
    errors = []
    for key, limit in (
        ("unit_of_observation", MAX_UNIT),
        ("description", MAX_DATASET_DESCRIPTION),
    ):
        if item.get(key) is not None and (message := _text_error(key, item[key], limit)):
            errors.append(message)
    if item.get("unit_of_observation") is None and item.get("description") is None:
        errors.append("nothing to apply: give unit_of_observation or description")
    return errors


# -- hints and open questions -------------------------------------------------------------

_ZERO = r"(?:\b0\b|zero)"
_BLANK = r"(?:leave|left)\s+(?:it\s+)?blank"
_BLANK_ZERO = re.compile(rf"{_BLANK}.{{0,40}}?{_ZERO}|{_ZERO}.{{0,40}}?{_BLANK}", re.I | re.S)
_NON_ANSWER = re.compile(r"don['’]?t know|not sure|prefer not|not applicable|^n/?a$", re.I)


def _straight(text: str) -> str:
    return text.replace("’", "'")


def non_answer_levels(v: dict[str, Any]) -> list[dict[str, Any]]:
    """Listed levels of a nominal or ordinal variable that read like "I don't know"."""
    if v["measure"] == "scale":
        return []
    return [
        x
        for x in v.get("values", [])
        if not x.get("missing")
        and any(
            _NON_ANSWER.search(_straight(str(t)).strip()) for t in (x["value"], x.get("label")) if t
        )
    ]


def hints(views: list[dict[str, Any]]) -> list[str]:
    """Facts for the model about variables it may want to ask the researcher about."""
    found = []
    for v in views:
        text = " ".join(str(t) for t in (v.get("label"), v.get("description")) if t)
        if _BLANK_ZERO.search(text):
            found.append(f"- {v['name']}: its label says a zero answer is left blank: {text!r}")
        for x in non_answer_levels(v):
            shown = x["value"] + (f" ({x['label']})" if x.get("label") else "")
            found.append(f"- {v['name']}: level {shown} is not an answer and is not a missing code")
    return found


def _same(text: str) -> str:
    return " ".join(text.lower().split())


def check_open_question(known: set[str], item: Any) -> list[str]:
    """Why an open question cannot be asked; ``[]`` when it can."""
    if not isinstance(item, dict):
        return ["not an object"]
    errors = []
    variables, options = item.get("variables"), item.get("options")
    if (
        not isinstance(variables, list)
        or not variables
        or not all(isinstance(x, str) for x in variables)
    ):
        return ["variables must list the variable names"]
    if unknown := [x for x in variables if x not in known]:
        return [f"unknown variable {unknown}"]
    for key in ("question", "why"):
        if message := _text_error(key, item.get(key), MAX_LABEL * 2):
            errors.append(message)
    if not isinstance(options, list) or not 2 <= len(options) <= 3:
        return [*errors, "options must hold 2 or 3 entries"]
    ids = []
    for o in options:
        if not isinstance(o, dict) or any(
            _text_error(k, o.get(k), MAX_LABEL) for k in ("id", "label")
        ):
            return [*errors, "each option needs a non-empty id and label"]
        ids.append(o["id"])
        if o.get("effect") not in EFFECTS:
            errors.append(f"effect must be one of {list(EFFECTS)}")
        elif o["effect"] in _ONE_VARIABLE and len(variables) != 1:
            errors.append(f"effect {o['effect']} needs exactly one variable")
    if len(set(ids)) != len(ids) or "other" in ids:
        errors.append("option ids must be unique and not 'other'")
    if item.get("recommended") not in ids:
        errors.append("recommended must be the id of one of the options")
    return errors


def _question_key(item: dict[str, Any]) -> tuple[frozenset[str], frozenset[str]]:
    return frozenset(item["variables"]), frozenset(o["effect"] for o in item["options"])


def new_questions(
    items: list[Any], known: set[str], settled: list[dict[str, Any]], gaps: list[str]
) -> list[dict[str, Any]]:
    """The valid questions not settled yet, at most ``MAX_QUESTIONS``; the rest become gaps.

    A question is settled when a decision has its text or its set of variables."""
    texts = {_same(d["question"]) for d in settled}
    scopes = {frozenset(d["variables"]) for d in settled}
    kept: list[dict[str, Any]] = []
    for i, item in enumerate(items, 1):
        if errors := check_open_question(known, item):
            gaps.append(f"describe: open question {i} dropped: {'; '.join(errors)}")
            continue
        scope = frozenset(item["variables"])
        if _same(item["question"]) in texts or scope in scopes:
            continue
        if len(kept) == MAX_QUESTIONS:
            gaps.append(f"describe: open question {i} not asked: at most {MAX_QUESTIONS} are asked")
            continue
        texts.add(_same(item["question"]))
        scopes.add(scope)
        kept.append(item)
    return kept


# -- apply -------------------------------------------------------------------------------


def reorder(v: dict[str, Any], order: list[str]) -> None:
    """Listed values in the given order, missing codes last."""
    by_value = {x["value"]: x for x in v["values"] if not x.get("missing")}
    v["values"] = [by_value[x] for x in order] + [x for x in v["values"] if x.get("missing")]


def _lock(v: dict[str, Any], field: str) -> None:
    v["researcher_fields"] = sorted({*(v.get("researcher_fields") or []), field})


def apply_model(v: dict[str, Any], item: dict[str, Any]) -> None:
    """Set the fields of a valid model item, except a field the researcher set."""
    locked = set(v.get("researcher_fields") or [])
    for key in ("description", "concept"):
        if item.get(key) is not None and key not in locked:
            v[key] = item[key].strip()
    if item.get("label") is not None and not v.get("label") and "label" not in locked:
        v["label"], v["label_source"] = item["label"].strip(), "llm"
    if item.get("role") is not None and "role" not in locked:
        v["role"] = item["role"]
    if item.get("measure") not in (None, v["measure"]) and not {"measure", "order"} & locked:
        v["measure"], v["measure_source"] = item["measure"], "llm"
        reorder(v, item["order"])


def check_edit(v: dict[str, Any] | None, field: str, value: Any) -> list[str]:
    """Why a researcher edit is not valid: the same name, length and permutation checks."""
    if v is None:
        return ["unknown variable"]
    if field not in EDIT_FIELDS:
        return [f"field must be one of {list(EDIT_FIELDS)}"]
    if field in ("label", "description"):
        message = _text_error(field, value, MAX_LABEL if field == "label" else MAX_DESCRIPTION)
        return [message] if message else []
    if field == "measure":
        if value not in MEASURES:
            return [f"measure must be one of {list(MEASURES)}"]
        if (
            value == "scale"
            and v["type"] == "string"
            and "numeric_with_text_codes" not in v["flags"]
        ):
            return ["a text variable cannot be scale"]
        return []
    if field == "role":
        return (
            [] if value in RESEARCHER_ROLES else [f"role must be one of {list(RESEARCHER_ROLES)}"]
        )
    if field == "order":
        return check_order(v, value)
    return _check_missing_values(v, value)


def _check_missing_values(v: dict[str, Any], codes: Any) -> list[str]:
    if not isinstance(codes, list) or not all(isinstance(x, str) for x in codes):
        return ["missing_values must be a list of listed values, as text"]
    known = {x["value"]: x for x in v["values"]}
    if unknown := [c for c in codes if c not in known]:
        return [f"{unknown} are not listed values; only a listed value can be marked missing"]
    changed = [x for x in known.values() if bool(x.get("missing")) != (x["value"] in codes)]
    if any(x.get("count") is None for x in changed):
        return ["a changed value has a count below min_cell; the valid count cannot be recomputed"]
    return []


def apply_edit(v: dict[str, Any], field: str, value: Any) -> str | None:
    """Apply a valid researcher edit. Returns a gap text when the card stays less complete."""
    if field == "label":
        v["label"], v["label_source"] = value.strip(), "researcher"
    elif field == "description":
        v["description"] = value.strip()
    elif field == "measure":
        v["measure"], v["measure_source"] = value, "researcher"
    elif field == "role":
        v["role"] = value
    elif field == "order":
        reorder(v, value)
    else:
        _lock(v, field)
        return _set_missing(v, value)
    _lock(v, field)
    return None


def _set_missing(v: dict[str, Any], codes: list[str]) -> str:
    moved = 0
    for x in v["values"]:
        now = x["value"] in codes
        if bool(x.get("missing")) != now:
            moved += x["count"] if now else -x["count"]
            x["missing"] = now
    v["values"] = [x for x in v["values"] if not x["missing"]] + [
        x for x in v["values"] if x["missing"]
    ]
    v["missing_values"], v["missing_source"] = codes, "researcher"
    v["summary"]["n_valid"] -= moved
    v["summary"]["n_missing"] += moved
    for key in ("mean", "sd", "min", "p25", "median", "p75", "max"):
        v["summary"][key] = None
    return (
        f"describe: {v['name']}: missing values changed by the researcher; "
        "the counts are recomputed, the other statistics are not"
    )


# -- model calls -------------------------------------------------------------------------


_TEXT = {"type": "string"}
_OPEN_QUESTIONS = {
    "type": "array",
    "items": obj(
        {
            "variables": strings("the variables the question is about"),
            "question": _TEXT,
            "options": {
                "type": "array",
                "items": obj(
                    {
                        "id": _TEXT,
                        "label": _TEXT,
                        "effect": {"type": "string", "enum": list(EFFECTS)},
                    },
                    ["id", "label", "effect"],
                ),
            },
            "recommended": _TEXT,
            "why": _TEXT,
        },
        ["variables", "question", "options", "recommended", "why"],
    ),
}
VARIABLES_SCHEMA = obj(
    {
        "open_questions": _OPEN_QUESTIONS,
        "variables": {
            "type": "array",
            "items": obj(
                {
                    "name": _TEXT,
                    "description": _TEXT,
                    "concept": _TEXT,
                    "label": _TEXT,
                    "measure": {"type": "string", "enum": ["nominal", "ordinal", "scale"]},
                    "order": strings(
                        "only with measure ordinal for a nominal variable: every listed "
                        "non-missing value, lowest first"
                    ),
                    "role": {"type": "string", "enum": ["input", "target", "none"]},
                },
                ["name"],
            ),
        },
    },
    ["variables"],
)
DATASET_SCHEMA = obj({"unit_of_observation": _TEXT, "description": _TEXT}, ["unit_of_observation"])


class _Log:
    """What the step records in ``describe.json`` and in the card's gaps."""

    def __init__(self) -> None:
        self.replies: list[Any] = []
        self.errors: list[str] = []
        self.repairs: list[Any] = []
        self.edits: list[Any] = []
        self.gaps: list[str] = []
        self.open_questions: list[Any] = []


def _call(
    client: Any,
    messages: list[dict[str, Any]],
    log: _Log,
    label: str,
    schema: dict[str, Any] = VARIABLES_SCHEMA,
):
    """``(reply, text, None)`` or ``(None, None, error)``; every outcome is logged."""
    try:
        data, raw = ask(client, messages, schema)
    except (CallFailed, BadReply) as exc:
        log.errors.append(f"{label}: {exc}")
        return None, None, exc
    log.replies.append({"call": label, "reply": data})
    return data, raw, None


def _apply_items(
    by_name: dict[str, dict[str, Any]], allowed: set[str], items: Any
) -> dict[str, list[str]]:
    """Apply the valid items; return the errors of the invalid ones by variable name."""
    if not isinstance(items, list):
        return {n: ["the reply has no list 'variables'"] for n in sorted(allowed)}
    invalid: dict[str, list[str]] = {}
    for item in items:
        if not isinstance(item, dict):
            continue
        name = item.get("name")
        v = by_name.get(name) if name in allowed else None
        errors = field_errors(v, item)
        if v is not None:
            apply_model(v, valid_part(item, errors))
        if errors:
            invalid[str(name)] = list(errors.values())
        else:
            invalid.pop(str(name), None)
    return invalid


def _describe_batch(
    client: Any,
    data: dict[str, Any],
    names: list[str],
    notes: str,
    log: _Log,
    settled: list[dict[str, Any]] | None = None,
) -> None:
    template = load("describe")
    by_name = {v["name"]: v for v in data["variables"]}
    label = f"describe {names[0]}..{names[-1]}"
    views = [variable_view(by_name[n]) for n in names]
    messages = [
        {"role": "system", "content": template["system"]},
        {
            "role": "user",
            "content": render(
                template["user"],
                dataset=_json({"title": data["title"], "description": data.get("description")}),
                notes=notes or "none",
                hints="\n".join(hints(views)) or "none",
                settled=_settled(settled or []),
                variables=_json(views),
            ),
        },
    ]
    reply, raw, failure = _call(client, messages, log, label)
    if isinstance(failure, CallFailed):
        log.gaps.append(f"describe: variables {names[0]}..{names[-1]} not described")
        return
    if reply is not None and isinstance(reply.get("open_questions"), list):
        log.open_questions.extend(reply["open_questions"])
    if reply is None:
        pending = {n: [str(failure)] for n in names}
    else:
        pending = _apply_items(by_name, set(names), reply.get("variables"))
    if not pending:
        return
    errors = "\n".join(f"- {n}: {'; '.join(e)}" for n, e in pending.items())
    repair = render(template["repair"], errors=errors)
    again, _, failure = _call(
        client, repair_messages(messages, raw, repair), log, label + " repair"
    )
    log.repairs.append({"call": label, "errors": pending})
    if again is None:
        remaining = {n: [*e, f"repair failed: {failure}"] for n, e in pending.items()}
    else:
        retried = _apply_items(by_name, set(pending), again.get("variables"))
        answered = {i.get("name") for i in again.get("variables") or [] if isinstance(i, dict)}
        remaining = {
            n: retried.get(n, [*pending[n], "not corrected"])
            for n in pending
            if n in retried or n not in answered
        }
    for name, errs in remaining.items():
        log.gaps.append(f"describe: {name}: {'; '.join(errs)}")


def _dataset_fields(client: Any, data: dict[str, Any], log: _Log) -> None:
    template = load("describe")
    views = [
        _drop_empty({"name": v["name"], "label": v.get("label"), "concept": v.get("concept")})
        for v in data["variables"]
    ]
    messages = [
        {"role": "system", "content": template["dataset_system"]},
        {
            "role": "user",
            "content": render(
                template["dataset_user"],
                dataset=_json({"title": data["title"], "description": data.get("description")}),
                n_rows=data["n_rows"],
                variables=_json(views),
            ),
        },
    ]
    reply, raw, failure = _call(client, messages, log, "describe dataset", DATASET_SCHEMA)
    errors = check_dataset(reply) if reply is not None else [str(failure)]
    if errors and not isinstance(failure, CallFailed):
        repair = render(template["repair"], errors="\n".join(f"- {e}" for e in errors))
        reply, _, failure = _call(
            client,
            repair_messages(messages, raw, repair),
            log,
            "describe dataset repair",
            DATASET_SCHEMA,
        )
        log.repairs.append({"call": "describe dataset", "errors": errors})
        errors = check_dataset(reply) if reply is not None else [str(failure)]
    if errors:
        log.gaps.append("describe: dataset: unit of observation and description not written")
        return
    if reply.get("unit_of_observation") and data.get("unit_source") != "researcher":
        data["unit_of_observation"] = reply["unit_of_observation"].strip()
        data["unit_source"] = "llm"
    if reply.get("description") and not data.get("description"):
        data["description"] = reply["description"].strip()


def _settled(decisions: list[dict[str, Any]]) -> str:
    return (
        "\n".join(
            f"- {d['question']} -> {d['label']}" + (f" ({d['note']})" if d["note"] else "")
            for d in decisions
        )
        or "none"
    )


def _levels_in(v: dict[str, Any], text: str) -> list[str]:
    """Values of the listed levels whose value or label the text names."""
    text = _straight(text)
    return [
        x["value"]
        for x in v["values"]
        if not x.get("missing")
        and not is_merged(x["value"])
        and any(
            re.search(rf"(?<!\w){re.escape(_straight(str(t)))}(?!\w)", text, re.I)
            for t in (x["value"], x.get("label"))
            if t
        )
    ]


def apply_answer(
    v: dict[str, Any], effect: str | None, option_label: str, by: str, log: _Log
) -> None:
    """Apply what the chosen option does to the one variable it is about."""
    if effect == "blank_is_zero":
        v["blank_means"] = "0"
    elif effect == "missing":
        levels = _levels_in(v, option_label)
        codes = [*v["missing_values"], *(x for x in levels if x not in v["missing_values"])]
        if not levels:
            log.gaps.append(f"describe: {v['name']}: no listed level is named in {option_label!r}")
        elif errors := _check_missing_values(v, codes):
            log.gaps.append(f"describe: {v['name']}: answer not applied: {'; '.join(errors)}")
        else:
            _set_missing(v, codes)
            v["missing_source"] = "researcher" if by == "researcher" else "llm"
            if by == "researcher":
                _lock(v, "missing_values")
            log.gaps.append(
                f"describe: {v['name']}: missing values set by an answer; "
                "the counts are recomputed, the other statistics are not"
            )


def _with_variables(question: str, names: list[str], by_name: dict[str, Any]) -> str:
    """The question as the researcher sees it, naming each variable it is about. Live: "How
    should 'I'm not sure' be treated?" did not say which of 172 columns it meant."""
    missing = [n for n in names if n not in question]
    if not missing:
        return question
    about = "; ".join(
        f"{n} ({' '.join(str(by_name[n].get('label') or '').split())[:120]})"
        if by_name[n].get("label")
        else n
        for n in missing
    )
    return f"{question}\nVariable: {about}"


def _ask_open_questions(ctx: RunContext, data: dict[str, Any], log: _Log) -> None:
    """Ask the researcher each valid open question (in light mode) and write the answers on the
    card. In auto mode ``ctx.ask`` applies the model's recommended option."""
    by_name = {v["name"]: v for v in data["variables"]}
    for item in new_questions(log.open_questions, set(by_name), data["decisions"], log.gaps):
        effects = {o["id"]: o["effect"] for o in item["options"]}
        options = [AskOption(id=o["id"], label=o["label"].strip()) for o in item["options"]]
        try:
            asked = _with_variables(item["question"].strip(), item["variables"], by_name)
            answer = ctx.ask(asked, options, item["recommended"], item["why"])
        except AskLimitReached:
            log.gaps.append(f"describe: question not asked: {item['question'].strip()}")
            break
        if len(item["variables"]) == 1:
            apply_answer(
                by_name[item["variables"][0]],
                effects.get(answer.option_id),
                answer.label,
                answer.by,
                log,
            )
        data["decisions"].append(
            {
                "question": item["question"].strip(),
                "variables": item["variables"],
                "option": answer.option_id,
                "label": answer.label,
                "note": answer.text,
                "by": answer.by,
            }
        )


# -- the step ----------------------------------------------------------------------------


def _gate_feedback(ctx: RunContext) -> dict[str, Any]:
    """What the gate sent back in the pass before this one, else ``{}``."""
    if not ctx.exists(STEP, FEEDBACK):
        return {}
    doc = ctx.read_json(STEP, FEEDBACK)
    return doc if doc.get("attempt") == ctx.attempt - 1 else {}


def _named(text: str, names: list[str]) -> list[str]:
    return [n for n in names if re.search(rf"(?<!\w){re.escape(n)}(?!\w)", text)]


def _apply_edits(data: dict[str, Any], edits: Any, log: _Log) -> None:
    by_name = {v["name"]: v for v in data["variables"]}
    for edit in edits if isinstance(edits, list) else []:
        if not isinstance(edit, dict):
            continue
        name, field, value = edit.get("name"), str(edit.get("field")), edit.get("value")
        v = by_name.get(name)
        if errors := check_edit(v, field, value):
            log.gaps.append(f"describe: {name}: edit of {field} not applied: {'; '.join(errors)}")
        elif gap := apply_edit(v, field, value):
            log.gaps.append(gap)
            log.edits.append({"name": name, "field": field})
        else:
            log.edits.append({"name": name, "field": field})


def _stale(gap: str, names: list[str] | None) -> bool:
    """A gap of an earlier describe pass that this pass writes again (``None``: all of them)."""
    if not gap.startswith("describe:"):
        return False
    return names is None or any(gap.startswith(f"describe: {n}:") for n in names)


def run(ctx: RunContext) -> StepResult:
    feedback = _gate_feedback(ctx)
    data = ctx.read_json(STEP if feedback and ctx.exists(STEP, CARD) else "profile", CARD)
    names = [v["name"] for v in data["variables"]]
    notes = str(feedback.get("text") or "").strip()
    scope = (_named(notes, names) or names) if notes else names
    log = _Log()
    data.setdefault("decisions", [])
    if feedback:
        data["gaps"] = [g for g in data["gaps"] if not _stale(g, None if scope == names else scope)]
        _apply_edits(data, feedback.get("edits"), log)
    if not feedback or notes:  # an edit alone needs no model
        # A pause while a question waits reruns the step: start from the replies saved before
        # the first question instead of calling the model again.
        saved = ctx.load_step_state(STEP)
        if saved is not None:
            data, log.__dict__ = saved["data"], saved["log"]
        else:
            client = ctx.llm("stage")
            size = ctx.settings.describe_batch
            for start in range(0, len(scope), size):
                ctx.checkpoint()
                _describe_batch(
                    client,
                    data,
                    scope[start : start + size],
                    with_lead_feedback(notes, ctx),
                    log,
                    data["decisions"],
                )
            ctx.checkpoint()
            _dataset_fields(client, data, log)
            ctx.save_agent_state(STEP, {"data": data, "log": log.__dict__})
        _ask_open_questions(ctx, data, log)
        ctx.clear_agent_state(STEP)
    data["gaps"] = list(dict.fromkeys([*data["gaps"], *log.gaps]))
    if log.replies and _ACCESS not in data["access"]:
        data["access"].append(_ACCESS)
    card = DataCard.model_validate(data)
    return StepResult(
        outputs={
            CARD: to_jsonable(card.model_dump(mode="json")),
            CARD_MD: render_markdown(card),
            DESCRIBE: to_jsonable(
                {
                    "replies": log.replies,
                    "errors": log.errors,
                    "repairs": log.repairs,
                    "edits": log.edits,
                    "gaps": log.gaps,
                }
            ),
        }
    )

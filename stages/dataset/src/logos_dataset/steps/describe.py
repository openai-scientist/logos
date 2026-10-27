"""``describe``: fill in what code could not settle in the data card, and apply the researcher's
corrections. The model sees the card only, never a data row.

Code checks provenance and shape only (names, lengths, a permutation of the listed values). A
field the researcher set is kept in ``researcher_fields`` of the variable; a model never changes it.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from io import BytesIO
from typing import TYPE_CHECKING, Any

import pandas as pd
from logos_contract.artifacts import AccessRecord, DataCard, Summary, Variable
from logos_engine import (
    AskLimitReached,
    AskOption,
    Finish,
    RunContext,
    StepResult,
    run_call_blocking,
)
from logos_tables.masks import occurs
from logos_tables.profiling import is_merged, summarize
from pydantic import BaseModel, Field

from logos_dataset import local
from logos_dataset.ask import (
    REPAIRS,
    SUBMIT,
    keep,
    kept,
    obj,
    repair_errors,
    repair_problems,
    strings,
)
from logos_dataset.card import render_markdown
from logos_dataset.jsonsafe import to_jsonable
from logos_dataset.local import LocalTable
from logos_dataset.prompts import load, render, with_lead_feedback
from logos_dataset.reading import Loaded
from logos_dataset.steps.fetch import DATASET as FETCH_DATASET
from logos_dataset.steps.fetch import STEP as FETCH_STEP
from logos_dataset.steps.ingest import INGEST, TABLE
from logos_dataset.steps.profile import CARD, CARD_MD

if TYPE_CHECKING:
    from logos_dataset.settings import DatasetSettings

STEP = "describe"
PUBLIC_CAVEAT = (
    "public dataset: others may have analysed it; a confirmatory result is not a first test "
    "of the hypothesis"
)
DESCRIBE = "describe.json"
FEEDBACK = "feedback.json"  # written by the gate after this step; read by the rerun

MEASURES = ("nominal", "ordinal", "scale")
MODEL_ROLES = ("input", "target", "none")
RESEARCHER_ROLES = ("input", "target", "both", "none", "partition", "split")
EDIT_FIELDS = ("label", "description", "measure", "order", "role", "missing_values", "design")
DESIGN_SLOTS = ("weight", "cluster", "strata")
_DESIGN_GAP = re.compile(r"^describe: .+: rows with no (weight|cluster|strata) are left out of ")
MAX_DESCRIPTION, MAX_CONCEPT, MAX_LABEL = 300, 60, 200
MAX_UNIT, MAX_DATASET_DESCRIPTION = 120, 500
MAX_VARIABLE_UNIT = 40
MAX_QUESTIONS = 3  # open questions per pass: the engine allows 3 asks per step
EFFECTS = ("missing", "blank_is_zero", "keep", "note")
_ONE_VARIABLE = ("missing", "blank_is_zero")
_SUMMARY_KEYS = ("n_valid", "n_missing", "n_distinct", "mean", "sd", "min", "median", "max")
ACCESS = AccessRecord(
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
        ("unit", MAX_VARIABLE_UNIT),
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


def check_edit(
    v: dict[str, Any] | None, field: str, value: Any, table: Tables | None = None
) -> list[str]:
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
    if field == "design":
        return check_design(v, value)
    return _check_missing_values(v, value, table)


def check_design(v: dict[str, Any], slot: Any) -> list[str]:
    """Why a variable cannot fill a survey design slot (``None`` clears the variable's slot)."""
    if slot is None:
        return []
    if slot not in DESIGN_SLOTS:
        return [f"design must be one of {list(DESIGN_SLOTS)} or null"]
    if slot == "weight":
        low = v["summary"].get("min")
        if v["type"] != "numeric" or low is None or low <= 0:
            return ["a weight must be numeric with every valid cell above 0"]
        return []
    distinct = v["summary"].get("n_distinct")
    if v["kind"] != "single" or distinct is None or distinct < 2:
        return [f"a {slot} must be a single-answer variable with at least 2 distinct values"]
    return []


def apply_design(data: dict[str, Any], v: dict[str, Any], slot: str | None) -> None:
    """Put the variable in a design slot, replacing the slot's earlier variable and the variable's
    earlier slot; ``None`` only clears the variable's slot. The key stays absent while no slot is
    set."""
    design = {k: x for k, x in (data.get("design") or {}).items() if x and x != v["name"]}
    if slot is not None:
        design[slot] = v["name"]
    if design:
        data["design"] = {k: design.get(k) for k in DESIGN_SLOTS}
    else:
        data.pop("design", None)


def design_gaps(data: dict[str, Any]) -> list[str]:
    """A design variable with empty cells: those rows are left out of every analysis."""
    by_name = {v["name"]: v for v in data["variables"]}
    gaps = []
    for slot in DESIGN_SLOTS:
        name = (data.get("design") or {}).get(slot)
        if name in by_name and by_name[name]["summary"].get("n_missing"):
            gaps.append(f"describe: {name}: rows with no {slot} are left out of every analysis")
    return gaps


@dataclass
class Table:
    """The loaded data and settings, to recompute a statistic after a researcher's edit."""

    loaded: Loaded
    settings: DatasetSettings

    def column(self, v: dict[str, Any]) -> pd.Series:
        return self.loaded.frame.iloc[:, v["position"]]

    def absent(self, v: dict[str, Any], codes: list[str]) -> list[str]:
        """The codes that occur in no cell of the column."""
        column = self.column(v)
        return [c for c in codes if not occurs(column, c)]

    def summary(self, v: dict[str, Any]) -> Summary:
        return summarize(self.column(v), Variable.model_validate(v), self.loaded, self.settings)


Tables = Table | LocalTable


def _check_missing_values(v: dict[str, Any], codes: Any, table: Tables | None = None) -> list[str]:
    if not isinstance(codes, list) or not all(isinstance(x, str) for x in codes):
        return ["missing_values must be a list of listed values, as text"]
    known = {x["value"]: x for x in v["values"]}
    # a scale with its column at hand recomputes its counts from the column, not the listed ones
    recompute = v["measure"] == "scale" and table is not None
    if recompute:
        absent = table.absent(v, codes)
        # a scale lists no values: any code that is a number found in the column is allowed
        if unknown := [
            c for c in codes if c not in known and not (_is_number(c) and c not in absent)
        ]:
            return [f"{unknown} are neither listed values nor numbers found in the column"]
    elif unknown := [c for c in codes if c not in known]:
        return [f"{unknown} are not listed values; only a listed value can be marked missing"]
    changed = [x for x in known.values() if bool(x.get("missing")) != (x["value"] in codes)]
    if not recompute and any(x.get("count") is None for x in changed):
        return ["a changed value has a count below min_cell; the valid count cannot be recomputed"]
    return []


def _is_number(code: str) -> bool:
    try:
        float(code)
    except ValueError:
        return False
    return True


def apply_edit(
    v: dict[str, Any], field: str, value: Any, table: Tables | None = None
) -> str | None:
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
        return _set_missing(v, value, table)
    _lock(v, field)
    return None


def _set_missing(v: dict[str, Any], codes: list[str], table: Tables | None = None) -> str:
    recompute = table is not None and v["measure"] == "scale"
    moved = 0
    for x in v["values"]:
        now = x["value"] in codes
        if bool(x.get("missing")) != now:
            if not recompute:
                moved += x["count"] if now else -x["count"]
            x["missing"] = now
    v["values"] = [x for x in v["values"] if not x["missing"]] + [
        x for x in v["values"] if x["missing"]
    ]
    v["missing_values"], v["missing_source"] = codes, "researcher"
    if recompute:
        v["summary"] = table.summary(v).model_dump(mode="json")
        return (
            f"describe: {v['name']}: missing values changed by the researcher; "
            "the counts and statistics are recomputed"
        )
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
                    "unit": _TEXT,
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


class Log:
    """What the step records in ``describe.json`` and in the card's gaps."""

    def __init__(self) -> None:
        self.replies: list[Any] = []
        self.errors: list[str] = []
        self.repairs: list[Any] = []
        self.edits: list[Any] = []
        self.gaps: list[str] = []
        self.open_questions: list[Any] = []
        self.units: dict[str, str] = {}  # the unit the model gave a variable, by name


class BatchAnswer(BaseModel):
    """An accepted answer for a batch of variables. A replay does not run the check again, so
    what the step applies and what it records as gaps are here."""

    reply: dict[str, Any]
    items: list[dict[str, Any]] = Field(default_factory=list)  # valid fields only; apply in order
    dropped: dict[str, list[str]] = Field(default_factory=dict)  # errors by variable name


class DatasetAnswer(BaseModel):
    unit_of_observation: str | None = None
    description: str | None = None


def _merged(
    earlier: dict[str, Any], items: list[dict[str, Any]], invalid: dict[str, list[str]]
) -> tuple[list[dict[str, Any]], dict[str, list[str]]]:
    """The items to apply and the errors to record, with the valid fields an earlier, rejected
    try gave (``kept``): they are applied first, so the last try's fields win, and a variable
    that was valid before is no gap because the last try broke or left it out."""
    present = {item["name"] for item in items}
    dropped = dict(invalid)
    for name, entry in earlier.items():
        if not entry["errors"]:
            dropped.pop(name, None)
        elif name not in present and name not in dropped:
            dropped[name] = entry["errors"]
    return [entry["part"] for entry in earlier.values()] + items, dropped


def _batch_check(by_name: dict[str, dict[str, Any]], allowed: set[str], repair: str):
    """The check of one batch. A try before the last is rejected when any item is invalid, and
    its valid fields are kept; the last try adds its valid fields and returns the errors of the
    others in ``dropped``."""

    def validate(args: dict[str, Any], trace: Any) -> tuple[BatchAnswer | None, list[str]]:
        items: list[dict[str, Any]] = []
        entries: dict[str, Any] = {}
        invalid: dict[str, list[str]] = {}
        if isinstance(args.get("variables"), list):
            for item in args["variables"]:
                if not isinstance(item, dict):
                    continue
                name = item.get("name")
                v = by_name.get(name) if isinstance(name, str) and name in allowed else None
                errors = field_errors(v, item)
                if v is not None:
                    items.append(valid_part(item, errors))
                    entries[name] = {"part": items[-1], "errors": list(errors.values())}
                if errors:
                    invalid[str(name)] = list(errors.values())
                else:
                    invalid.pop(str(name), None)
        else:
            invalid = {n: ["the reply has no list 'variables'"] for n in sorted(allowed)}
        if invalid and not trace.final:
            keep(trace, entries)
            return None, repair_problems(repair, invalid)
        items, dropped = _merged(kept(trace), items, invalid)
        return BatchAnswer(reply=args, items=items, dropped=dropped), []

    return validate


def describe_batch(
    ctx: Any,
    client: Any,
    data: dict[str, Any],
    names: list[str],
    notes: str,
    log: Log,
    settled: list[dict[str, Any]] | None = None,
) -> None:
    template = load("describe")
    by_name = {v["name"]: v for v in data["variables"]}
    label = f"describe {names[0]}..{names[-1]}"
    views = [variable_view(by_name[n]) for n in names]
    user = render(
        template["user"],
        dataset=_json({"title": data["title"], "description": data.get("description")}),
        notes=notes or "none",
        hints="\n".join(hints(views)) or "none",
        settled=_settled(settled or []),
        variables=_json(views),
    )
    result = run_call_blocking(
        ctx,
        "describe",
        role="stage",
        system=template["system"],
        task=user,
        finish=Finish(
            BatchAnswer,
            lambda output, trace: [],
            validate=_batch_check(by_name, set(names), template["repair"]),
            parameters=VARIABLES_SCHEMA,
        ),
        repairs=REPAIRS,
        finish_name=SUBMIT,
        llm=client,
    )
    for problems in result.trace.rejections:
        if errors := repair_errors(problems):
            log.repairs.append({"call": label, "errors": errors})
    answer = result.output
    if answer is None:
        log.errors.append(f"{label}: {result.reason}")
        earlier = kept(result.trace)  # what a rejected try gave before the call stopped
        if not earlier and result.stopped == "rejected":  # no try could be read
            log.gaps.extend(f"describe: {n}: {'; '.join(result.problems)}" for n in names)
            return
        if not earlier:
            log.gaps.append(f"describe: variables {names[0]}..{names[-1]} not described")
            return
        items, dropped = _merged(earlier, [], {})
        answer = BatchAnswer(reply={}, items=items, dropped=dropped)
        log.gaps.extend(f"describe: {name}: not described" for name in names if name not in earlier)
    else:
        log.replies.append({"call": label, "reply": answer.reply})
    if isinstance(answer.reply.get("open_questions"), list):
        log.open_questions.extend(answer.reply["open_questions"])
    for item in answer.items:
        apply_model(by_name[item["name"]], item)
        if isinstance(item.get("unit"), str) and item["unit"].strip():
            log.units[item["name"]] = item["unit"].strip()
    for name, errors in answer.dropped.items():
        log.gaps.append(f"describe: {name}: {'; '.join(errors)}")


def _dataset_check(repair: str):
    def validate(args: dict[str, Any], trace: Any) -> tuple[DatasetAnswer | None, list[str]]:
        if errors := check_dataset(args):
            return None, repair_problems(repair, errors)
        answer = DatasetAnswer(
            unit_of_observation=args.get("unit_of_observation"),
            description=args.get("description"),
        )
        return answer, []

    return validate


def dataset_fields(ctx: Any, client: Any, data: dict[str, Any], log: Log) -> None:
    template = load("describe")
    views = [
        _drop_empty({"name": v["name"], "label": v.get("label"), "concept": v.get("concept")})
        for v in data["variables"]
    ]
    user = render(
        template["dataset_user"],
        dataset=_json({"title": data["title"], "description": data.get("description")}),
        n_rows=data["n_rows"],
        variables=_json(views),
    )
    result = run_call_blocking(
        ctx,
        "describe-dataset",
        role="stage",
        system=template["dataset_system"],
        task=user,
        finish=Finish(
            DatasetAnswer,
            lambda output, trace: [],
            validate=_dataset_check(template["repair"]),
            parameters=DATASET_SCHEMA,
        ),
        repairs=REPAIRS,
        finish_name=SUBMIT,
        llm=client,
    )
    for problems in result.trace.rejections:
        if errors := [e for found in repair_errors(problems).values() for e in found]:
            log.repairs.append({"call": "describe dataset", "errors": errors})
    answer = result.output
    if answer is None:
        log.errors.append(f"describe dataset: {result.reason}")
        log.gaps.append("describe: dataset: unit of observation and description not written")
        return
    log.replies.append({"call": "describe dataset", "reply": answer.model_dump()})
    if answer.unit_of_observation and data.get("unit_source") != "researcher":
        data["unit_of_observation"] = answer.unit_of_observation.strip()
        data["unit_source"] = "llm"
    if answer.description and not data.get("description"):
        data["description"] = answer.description.strip()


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
    v: dict[str, Any], effect: str | None, option_label: str, by: str, log: Log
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


def _ask_open_questions(ctx: RunContext, data: dict[str, Any], log: Log) -> None:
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


def _table(ctx: RunContext) -> Tables:
    if local.is_local(ctx):
        return LocalTable(ctx)
    frame = pd.read_parquet(BytesIO(ctx.read_bytes("ingest", TABLE)))
    return Table(Loaded.from_report(frame, ctx.read_json("ingest", INGEST)), ctx.settings)


def _apply_edits(data: dict[str, Any], edits: Any, log: Log, table: Tables | None = None) -> None:
    by_name = {v["name"]: v for v in data["variables"]}
    designed = False
    for edit in edits if isinstance(edits, list) else []:
        if not isinstance(edit, dict):
            continue
        name, field, value = edit.get("name"), str(edit.get("field")), edit.get("value")
        v = by_name.get(name)
        if errors := check_edit(v, field, value, table):
            log.gaps.append(f"describe: {name}: edit of {field} not applied: {'; '.join(errors)}")
        elif field == "design":
            apply_design(data, v, value)
            designed = True
            log.edits.append({"name": name, "field": field})
        elif gap := apply_edit(v, field, value, table):
            log.gaps.append(gap)
            log.edits.append({"name": name, "field": field})
        else:
            log.edits.append({"name": name, "field": field})
    if designed:
        data["gaps"] = [g for g in data["gaps"] if not _DESIGN_GAP.match(g)]
        log.gaps.extend(g for g in design_gaps(data) if g not in log.gaps)


def _stale(gap: str, names: list[str] | None) -> bool:
    """A gap of an earlier describe pass that this pass writes again (``None``: all of them)."""
    if not gap.startswith("describe:"):
        return False
    return names is None or any(gap.startswith(f"describe: {n}:") for n in names)


def add_public_caveat(ctx: RunContext, data: dict[str, Any]) -> None:
    """A dataset the run imported from a public repository carries a caveat on the card."""
    if ctx.exists(FETCH_STEP, FETCH_DATASET) and PUBLIC_CAVEAT not in data["caveats"]:
        data["caveats"].append(PUBLIC_CAVEAT)


def run(ctx: RunContext) -> StepResult:
    feedback = _gate_feedback(ctx)
    data = ctx.read_json(STEP if feedback and ctx.exists(STEP, CARD) else "profile", CARD)
    names = [v["name"] for v in data["variables"]]
    notes = str(feedback.get("text") or "").strip()
    scope = (_named(notes, names) or names) if notes else names
    log = Log()
    data.setdefault("decisions", [])
    if feedback:
        data["gaps"] = [g for g in data["gaps"] if not _stale(g, None if scope == names else scope)]
        edits = feedback.get("edits")
        _apply_edits(data, edits, log, _table(ctx) if edits else None)
        log.gaps.extend(g for g in design_gaps(data) if g not in log.gaps)
    if not feedback or notes:  # an edit alone needs no model
        client = ctx.llm("stage")
        size = ctx.settings.describe_batch
        # A pause while a question waits reruns the step: every finished call is replayed.
        for start in range(0, len(scope), size):
            ctx.checkpoint()
            describe_batch(
                ctx,
                client,
                data,
                scope[start : start + size],
                with_lead_feedback(notes, ctx),
                log,
                data["decisions"],
            )
        ctx.checkpoint()
        dataset_fields(ctx, client, data, log)
        _ask_open_questions(ctx, data, log)
    data["gaps"] = list(dict.fromkeys([*data["gaps"], *log.gaps]))
    add_public_caveat(ctx, data)
    if log.replies and ACCESS not in data["access"]:
        data["access"].append(ACCESS)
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

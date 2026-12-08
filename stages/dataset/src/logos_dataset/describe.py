"""``describe``: model calls that fill in what code could not settle in the data card. The model
sees the card and the lines of the documentation that name each column, never a data row.

Code checks provenance and shape only (names, lengths, a permutation of the listed values). A
field the researcher set is kept in ``researcher_fields`` of the variable; a model never changes it.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, get_args

from logos_contract.artifacts import AccessRecord
from logos_contract.artifacts.dataset import Measure
from logos_engine import Finish
from logos_engine.framing import frame, nonce_for
from logos_engine.harness.calls import CallSpec, FanOut, call_blocking, fan_out_blocking
from logos_engine.harness.tool_rules import ToolRule, violations
from pydantic import BaseModel, Field

from logos_dataset.ask import (
    REPAIRS,
    SUBMIT,
    drop_empty,
    keep,
    kept,
    obj,
    prompt_json,
    repair_errors,
    repair_problems,
    strings,
)
from logos_dataset.card import listed_levels
from logos_dataset.data.kind_library import NAMES as KIND_NAMES
from logos_dataset.data.kind_library import prompt_list
from logos_dataset.prompts import load, render
from logos_dataset.workspace import TIME_AXES, variable_shown

#: Every measure a variable may hold, as the contract names them. A model may propose a nominal
#: text variable as ordinal, which changes nothing but a gap of the card; and it judges what the
#: whole numbers of a column the profile read by code are (``WHOLE_NUMBER_MEASURES``), with its
#: reason, which the card then holds as the model's reading.
MEASURES: tuple[str, ...] = get_args(Measure)
#: What a column of whole numbers can be: an ordered scale of labels (a 1 to 5 item), a count or
#: amount (sessions, visits, children), a bounded score in points (a 0 to 20 grade) or codes
#: with no order.
WHOLE_NUMBER_MEASURES = ("ordinal", "count", "scale", "nominal")
MAX_MEASURE_REASON = 200
MODEL_ROLES = ("input", "target", "none")
MAX_DESCRIPTION, MAX_CONCEPT, MAX_LABEL = 300, 60, 200
MAX_UNIT, MAX_DATASET_DESCRIPTION = 120, 500
MAX_VARIABLE_UNIT = 40
# the value statistics of a column are not read here: the description comes before the rows are
# split, and the file's statistics hold the confirmation rows
_SUMMARY_KEYS = ("n_valid", "n_missing", "n_distinct")
_IDENTIFIER_KEYS = ("n_valid", "n_missing", "n_distinct")
ACCESS = AccessRecord(
    actor="llm", what="variable descriptions from the data card", rows="none"
).model_dump(mode="json")


# -- what the model sees -----------------------------------------------------------------


def variable_view(v: dict[str, Any]) -> dict[str, Any]:
    return drop_empty(
        {
            "name": v["name"],
            "label": v.get("label"),
            "type": v["type"],
            "measure": v["measure"],
            "measure_source": v.get("measure_source"),
            "kind": v["kind"],
            "role": v["role"],
            "flags": v["flags"],
            "values": [
                drop_empty(
                    {
                        "value": x["value"],
                        "label": x.get("label"),
                        "missing": x.get("missing") or None,
                    }
                )
                for x in v["values"]
            ],
            "missing_values": v["missing_values"],
            # the lowest and highest id are one row each, so an identifier shows no value of it
            "summary": drop_empty(
                {
                    k: v["summary"].get(k)
                    for k in (_IDENTIFIER_KEYS if v["kind"] == "identifier" else _SUMMARY_KEYS)
                }
            ),
            "description": v.get("description"),
            "concept": v.get("concept"),
            "locked": v.get("researcher_fields"),
        }
    )


# -- checks: traceability and shape only --------------------------------------------------


def listed(v: dict[str, Any]) -> list[str]:
    # The merged entry of rare levels is not a level: it has no place in an order.
    return listed_levels(v)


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


def proposed_order(v: dict[str, Any], item: dict[str, Any]) -> list[str] | None:
    """The order a model proposes for a column's labels, lowest first, or None when it proposes
    none a researcher could confirm: only a change of the column to ordinal proposes an order,
    and only an order that lists each of the column's labels once, at least two of them."""
    order = item.get("order")
    if item.get("measure") != "ordinal" or v["measure"] == "ordinal":
        return None
    if not isinstance(order, list) or len(order) < 2 or check_order(v, order):
        return None
    return list(order)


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


@dataclass(frozen=True)
class Item:
    """What a rule of a described variable checks: the variable of the card (None when the name is
    not one) and the item a model sent for it."""

    v: dict[str, Any] | None
    item: dict[str, Any]


def _length(key: str, limit: int, blank_is_absent: bool = False) -> Callable[[Item], str | None]:
    def check(s: Item) -> str | None:
        value = s.item.get(key)
        if value is None or (blank_is_absent and isinstance(value, str) and not value.strip()):
            return None
        return _text_error(key, value, limit)

    return check


def _one_of(key: str, allowed: tuple[str, ...]) -> Callable[[Item], str | None]:
    def check(s: Item) -> str | None:
        value = s.item.get(key)
        return f"{key} must be one of {list(allowed)}" if value not in (None, *allowed) else None

    return check


def whole_numbers(v: dict[str, Any]) -> bool:
    """A single numeric column whose measure code read from the values alone: code only proposes
    it, and the meaning of the column says what the numbers are."""
    return (
        v["type"] == "numeric"
        and v["kind"] == "single"
        and v["measure"] in WHOLE_NUMBER_MEASURES
        and v.get("measure_source") == "code"
    )


def _measure(s: Item) -> str | None:
    assert s.v is not None
    measure = s.item.get("measure")
    if measure is not None and measure not in MEASURES:
        return f"measure must be one of {list(MEASURES)}"
    changed = measure is not None and measure != s.v["measure"]
    if not changed:
        return None
    if whole_numbers(s.v):
        if measure not in WHOLE_NUMBER_MEASURES:
            return f"measure of a column of whole numbers is one of {list(WHOLE_NUMBER_MEASURES)}"
        reason = s.item.get("measure_reason")
        if not isinstance(reason, str) or not reason.strip():
            return "a change of measure of a column of whole numbers needs measure_reason"
        return _text_error("measure_reason", reason, MAX_MEASURE_REASON)
    if measure != "ordinal" or not can_become_ordinal(s.v):
        return (
            "measure can change only to ordinal, for a text variable that is nominal, "
            "single and has no many_levels flag, or between ordinal, count, scale and nominal "
            "for a column of whole numbers"
        )
    return None


def _order(s: Item) -> str | None:
    assert s.v is not None
    measure, order = s.item.get("measure"), s.item.get("order")
    if measure is None or measure == s.v["measure"] or whole_numbers(s.v):
        return None  # an order sent without a change of measure is ignored; numbers hold theirs
    if order is None:
        return "measure ordinal needs order"
    return "; ".join(check_order(s.v, order)) or None


#: The hard rules of a described variable, each with the field it is about: the prompt prints them
#: and the same list checks every item.
FIELD_RULES: tuple[tuple[str, ToolRule], ...] = (
    (
        "description",
        ToolRule(
            f"description: at most {MAX_DESCRIPTION} characters.",
            _length("description", MAX_DESCRIPTION),
            "shorten the description",
        ),
    ),
    (
        "concept",
        ToolRule(
            f"concept: at most {MAX_CONCEPT} characters.",
            _length("concept", MAX_CONCEPT),
            "shorten the concept",
        ),
    ),
    (
        "label",
        ToolRule(
            f"label: at most {MAX_LABEL} characters.",
            _length("label", MAX_LABEL),
            "shorten the label",
        ),
    ),
    (
        "unit",
        ToolRule(
            f"unit: at most {MAX_VARIABLE_UNIT} characters.",
            # live models fill every declared key and send "" for a column with no unit; the
            # card keeps only a unit with text, so a blank one is the unit left out
            _length("unit", MAX_VARIABLE_UNIT, blank_is_absent=True),
            "shorten the unit or leave it out",
        ),
    ),
    (
        "role",
        ToolRule("role: input, target or none.", _one_of("role", MODEL_ROLES), "use a listed role"),
    ),
    (
        "time_axis",
        ToolRule(
            "time_axis: before, concurrent, after or unknown.",
            _one_of("time_axis", TIME_AXES),
            "use a listed time axis",
        ),
    ),
    (
        "measure",
        ToolRule(
            "Propose measure ordinal only for a text variable that is nominal, single, and has no "
            "many_levels flag. For a numeric column whose measure code read from the values "
            "(a proposal), send the measure its meaning gives: ordinal for an ordered "
            "scale of labels, count for a count or amount, scale for a score in points within "
            "bounds (a 0 to 20 grade), nominal for codes with no order, "
            f"with measure_reason (at most {MAX_MEASURE_REASON} characters) when it differs.",
            _measure,
            "leave measure out unless the variable can become ordinal, or give measure_reason",
        ),
    ),
    (
        "measure",
        ToolRule(
            "order must list every listed non-missing value exactly once, from lowest to highest, "
            "and comes only with a change of measure to ordinal.",
            _order,
            "send every listed value once, lowest first",
        ),
    ),
    (
        "semantic_type",
        ToolRule(
            f"semantic_type: one of {prompt_list()}. Code keeps the limits of each kind and checks "
            "that it fits the values; it never reads a number you write.",
            _one_of("semantic_type", KIND_NAMES),
            "use a kind of the list, or other",
        ),
    ),
)
NAME_RULE = ToolRule(
    "Use only the variable names given in the card.",
    lambda s: f"unknown variable {s.item.get('name')!r}" if s.v is None else None,
    "use a name of the card, as written",
)
RULES: tuple[ToolRule, ...] = (NAME_RULE, *(rule for _, rule in FIELD_RULES))


def field_errors(v: dict[str, Any] | None, item: dict[str, Any]) -> dict[str, str]:
    """Why fields of a model item are not valid for variable ``v``, by field; ``{}`` when valid.

    ``measure`` stands for the pair measure and order. An order sent without a change of
    measure is ignored, not an error: live models fill every key the tool declares.
    """
    subject = Item(v, item)
    if v is None:
        return {"name": NAME_RULE.check(subject) or ""}
    errors: dict[str, str] = {}
    for key, rule in FIELD_RULES:
        if key not in errors and (problem := rule.check(subject)):
            errors[key] = problem
    return errors


def valid_part(item: dict[str, Any], errors: dict[str, str]) -> dict[str, Any]:
    """The item without its invalid fields (an invalid measure drops its order and reason too)."""
    bad = set(errors) | ({"order", "measure_reason"} if "measure" in errors else set())
    return {k: x for k, x in item.items() if k not in bad}


def _dataset_length(key: str, limit: int) -> Callable[[dict[str, Any]], str | None]:
    def check(item: dict[str, Any]) -> str | None:
        return None if item.get(key) is None else _text_error(key, item[key], limit)

    return check


#: The hard rules of the dataset-level fields: the prompt prints them and the same list checks the
#: answer.
DATASET_RULES: tuple[ToolRule, ...] = (
    ToolRule(
        f"unit_of_observation: what one row is, at most {MAX_UNIT} characters, for example "
        '"one survey respondent".',
        _dataset_length("unit_of_observation", MAX_UNIT),
        "shorten the unit of observation",
    ),
    ToolRule(
        f"description: what the dataset holds, at most {MAX_DATASET_DESCRIPTION} characters.",
        _dataset_length("description", MAX_DATASET_DESCRIPTION),
        "shorten the description",
    ),
    ToolRule(
        "Give unit_of_observation or description.",
        lambda item: (
            "nothing to apply: give unit_of_observation or description"
            if item.get("unit_of_observation") is None and item.get("description") is None
            else None
        ),
        "send at least one of the two fields",
    ),
)


def check_dataset(item: dict[str, Any]) -> list[str]:
    return [problem for _, problem in violations(DATASET_RULES, item)]


#: The two calls that describe the card: a batch of variables, and the dataset as a whole. A call
#: that gives no valid answer leaves the fields as code read them and records the gap.
#: A batch of columns that takes longer than 80 seconds is a gateway that hangs (a batch of
#: ``describe_batch`` columns answers well inside that when six wait side by side, while one of
#: about 20 columns from a slower model can take up to 140; a gateway that hangs gives up only at
#: 120): the call is cut, its columns get a gap, and the stage goes on.
CALL = CallSpec(
    "describe",
    RULES,
    "the variables keep what code read and the card records a gap",
    timeout_s=80,
)
DATASET_CALL = CallSpec(
    "describe-dataset",
    DATASET_RULES,
    "the dataset keeps no unit of observation or description and the card records a gap",
    timeout_s=45,
)


# -- apply -------------------------------------------------------------------------------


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
    # A measure changes the number of parameters, the power and the family later stages choose.
    # A model's ordinal for text is only a proposal: the measure stays as profiled (see
    # describe_batch). For whole numbers code could only guess from the values, so the model's
    # reading of what they are, with its reason, is the measure, marked as the model's until the
    # researcher confirms it.
    measure = item.get("measure")
    if measure not in (None, v["measure"]) and whole_numbers(v) and "measure" not in locked:
        v["measure"], v["measure_source"] = measure, "llm"
        v["measure_reason"] = item["measure_reason"].strip()


# -- model calls -------------------------------------------------------------------------


_TEXT = {"type": "string"}
VARIABLES_SCHEMA = obj(
    {
        "variables": {
            "type": "array",
            "items": obj(
                {
                    "name": _TEXT,
                    "description": _TEXT,
                    "concept": _TEXT,
                    "label": _TEXT,
                    "unit": _TEXT,
                    "measure": {"type": "string", "enum": list(MEASURES)},
                    "measure_reason": {
                        "type": "string",
                        "description": "why the whole numbers are this measure, read from the "
                        "name, meaning, unit and values",
                    },
                    "order": strings(
                        "only with measure ordinal for a nominal variable: every listed "
                        "non-missing value, lowest first"
                    ),
                    "role": {"type": "string", "enum": ["input", "target", "none"]},
                    "time_axis": {"type": "string", "enum": list(TIME_AXES)},
                    "semantic_type": {"type": "string", "enum": list(KIND_NAMES)},
                },
                ["name"],
            ),
        },
    },
    ["variables"],
)
DATASET_SCHEMA = obj({"unit_of_observation": _TEXT, "description": _TEXT}, ["unit_of_observation"])


class Log:
    """What the model calls answered, what failed, and the gaps the card records."""

    def __init__(self) -> None:
        self.replies: list[Any] = []
        self.errors: list[str] = []
        self.repairs: list[Any] = []
        self.gaps: list[str] = []
        self.units: dict[str, str] = {}  # the unit the model gave a variable, by name
        self.time_axes: dict[str, str] = {}  # the time axis the model gave a variable, by name
        self.answered: set[str] = set()  # the variables a valid item of a reply covered
        self.refused_units: set[str] = set()  # a unit was sent and refused: no unit is no answer
        self.kinds: dict[str, str] = {}  # the kind the model named for a variable, by name
        self.orders: dict[str, list[str]] = {}  # the order the model proposed, lowest first

    def merge(self, other: Log) -> None:
        """Add what ``other`` recorded after what this log holds, as if its calls had run next."""
        self.replies += other.replies
        self.errors += other.errors
        self.repairs += other.repairs
        self.gaps += other.gaps
        self.units.update(other.units)
        self.time_axes.update(other.time_axes)
        self.answered |= other.answered
        self.refused_units |= other.refused_units
        self.kinds.update(other.kinds)
        self.orders.update(other.orders)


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
        for name in sorted(allowed - set(entries) - set(invalid)):
            invalid[name] = [
                "the reply does not describe it; give at least its name and description"
            ]
        if invalid and not trace.final:
            keep(trace, entries)
            return None, repair_problems(repair, invalid)
        items, dropped = _merged(kept(trace), items, invalid)
        return BatchAnswer(reply=args, items=items, dropped=dropped), []

    return validate


#: What the model reads of a column no line of the documentation names.
NO_DOCUMENTATION = "none: no line of the documentation names this column"


def batch_request(
    ctx: Any,
    client: Any,
    data: dict[str, Any],
    names: list[str],
    notes: str,
    documentation: dict[str, list[str]] | None = None,
) -> dict[str, Any]:
    """The arguments of the call that describes ``names`` (all but the system prompt, which is
    the same for every batch): what a model reads is only the columns of the batch, each with the
    lines of the documentation that name it (``documentation``, by column, bounded by the
    caller)."""
    template = load("describe")
    by_name = {v["name"]: v for v in data["variables"]}
    label = f"describe {names[0]}..{names[-1]}"
    min_cell = ctx.settings.min_cell
    held = documentation or {}
    views = [
        {
            **variable_view(variable_shown(by_name[n], min_cell)),
            "documentation": held.get(n) or NO_DOCUMENTATION,
        }
        for n in names
    ]
    nonce = nonce_for(ctx, label)
    user = render(
        template["user"],
        dataset=frame(
            prompt_json({"title": data["title"], "description": data.get("description")}), nonce
        ),
        notes=notes or "none",
        variables=frame(prompt_json(views), nonce),
    )
    return {
        "whole": True,
        "role": "stage",
        "task": user,
        "finish": Finish(
            BatchAnswer,
            lambda output, trace: [],
            validate=_batch_check(by_name, set(names), template["repair"]),
            parameters=VARIABLES_SCHEMA,
        ),
        "repairs": REPAIRS,
        "finish_name": SUBMIT,
        "llm": client,
    }


def system_prompt() -> str:
    return load("describe")["system"]


def describe_batch(
    ctx: Any,
    client: Any,
    data: dict[str, Any],
    names: list[str],
    notes: str,
    log: Log,
    documentation: dict[str, list[str]] | None = None,
) -> None:
    result = call_blocking(
        ctx,
        CALL,
        system=system_prompt(),
        **batch_request(ctx, client, data, names, notes, documentation),
    )
    record_batch(result, data, names, log)


def describe_batches(
    ctx: Any,
    client: Any,
    data: dict[str, Any],
    batches: list[list[str]],
    notes: str,
    logs: list[Log],
    documentation: dict[str, list[str]] | None = None,
) -> None:
    """Describe every batch: the calls wait for the model ``describe_parallel`` at a time, and the
    answers go into ``data`` and each batch's log in the order of the batches."""

    def request(names: list[str]) -> dict[str, Any]:
        ctx.checkpoint()
        return batch_request(ctx, client, data, names, notes, documentation)

    answers = fan_out_blocking(
        ctx,
        FanOut(CALL, request, concurrency="describe_parallel"),
        batches,
        system=system_prompt(),
    )
    for names, answer, log in zip(batches, answers, logs, strict=True):
        record_batch(answer, data, names, log)


def not_described(name: str) -> str:
    """The gap of a column the model gave no description: one per column, so a column described
    later, by the model or by the agent's own reading, drops exactly its own."""
    return f"describe: {name}: not described"


def record_batch(result: Any, data: dict[str, Any], names: list[str], log: Log) -> None:
    """What a model answered for the batch ``names``: the fields it gave go into ``data`` and the
    ``log``; an answer that did not pass is a gap."""
    by_name = {v["name"]: v for v in data["variables"]}
    label = f"describe {names[0]}..{names[-1]}"
    if result is None:  # the call ran out of time
        log.gaps.extend(not_described(n) for n in names)
        return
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
            log.gaps.extend(not_described(n) for n in names)
            return
        items, dropped = _merged(earlier, [], {})
        answer = BatchAnswer(reply={}, items=items, dropped=dropped)
        log.gaps.extend(not_described(name) for name in names if name not in earlier)
    else:
        log.replies.append({"call": label, "reply": answer.reply})
    proposed: dict[str, list[str]] = {}
    for item in answer.items:  # in order: the last try's fields win
        v = by_name[item["name"]]
        apply_model(v, item)
        log.answered.add(item["name"])
        order = proposed_order(v, item)
        if order is not None:
            proposed[item["name"]] = order
        elif "measure" in item:
            proposed.pop(item["name"], None)
        if isinstance(item.get("unit"), str) and item["unit"].strip():
            log.units[item["name"]] = item["unit"].strip()
        if item.get("time_axis") in TIME_AXES:
            log.time_axes[item["name"]] = item["time_axis"]
        if item.get("semantic_type") in KIND_NAMES:
            log.kinds[item["name"]] = item["semantic_type"]
    log.orders.update(proposed)
    for name, order in proposed.items():
        log.gaps.append(
            f"describe: {name}: a model read the values as ordered ({', '.join(order)}); the "
            f"measure stays {by_name[name]['measure']}, as profiled, until the researcher sets it"
        )
    for name, errors in answer.dropped.items():
        log.gaps.append(f"describe: {name}: {'; '.join(errors)}")
        if any(error.startswith("unit") for error in errors):
            log.refused_units.add(name)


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


NO_PROSE = "none: the documentation has no text about the dataset as a whole"


def dataset_request(
    ctx: Any, client: Any, data: dict[str, Any], prose: str | None = None
) -> dict[str, Any]:
    """The arguments of the call that writes the dataset-level fields (all but the system prompt):
    the title, the variables, and the prose of the documentation about the dataset (``prose``)."""
    template = load("describe")
    nonce = nonce_for(ctx, "describe-dataset")
    views = [
        drop_empty({"name": v["name"], "label": v.get("label"), "concept": v.get("concept")})
        for v in data["variables"]
    ]
    user = render(
        template["dataset_user"],
        dataset=frame(
            prompt_json({"title": data["title"], "description": data.get("description")}), nonce
        ),
        n_rows=data["n_rows"],
        documentation=frame(prose or NO_PROSE, nonce),
        variables=frame(prompt_json(views), nonce),
    )
    return {
        "whole": True,
        "role": "stage",
        "task": user,
        "finish": Finish(
            DatasetAnswer,
            lambda output, trace: [],
            validate=_dataset_check(template["repair"]),
            parameters=DATASET_SCHEMA,
        ),
        "repairs": REPAIRS,
        "finish_name": SUBMIT,
        "llm": client,
    }


def dataset_fields(
    ctx: Any, client: Any, data: dict[str, Any], log: Log, prose: str | None = None
) -> None:
    result = call_blocking(
        ctx,
        DATASET_CALL,
        system=load("describe")["dataset_system"],
        **dataset_request(ctx, client, data, prose),
    )
    _record_dataset(result, data, log)


def _record_dataset(result: Any, data: dict[str, Any], log: Log) -> None:
    if result is None:  # the call ran out of time
        log.gaps.append("describe: dataset: unit of observation and description not written")
        return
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
    if not data.get("unit_of_observation"):
        log.gaps.append("describe: dataset: the unit of observation was not written")

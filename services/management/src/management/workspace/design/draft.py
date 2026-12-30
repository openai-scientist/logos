"""A first draft of the design fields of an approved Hypothesis handoff.

``POST /design/handoff/{link_id}/designs`` takes the fields the Design Input Standard asks of the
stages before the design (the data part, each hypothesis's design fields, what the researcher
knew). Most of them are already said by the handoff and the Data Card it pins; this reads them
there so the researcher reviews a draft instead of typing the standard by hand. Nothing here is
decided: every value is a suggestion the researcher can change, and ``build_input`` still checks
the result against the snapshot and the publication."""

from __future__ import annotations

import re
from typing import Any
from uuid import UUID

from logos_question.design_input import asked_of
from logos_question.handoff import read_snapshot
from logos_question.objects import Handed
from sqlalchemy.ext.asyncio import AsyncSession

from management.datasets.models import DatasetVersion
from management.workspace import objects
from management.workspace.design import facts as design_facts
from management.workspace.design import intake
from management.workspace.models import Workspace

#: the hypothesis column that names the outcome, by question family (as ``design_input.build``)
OUTCOME_ROLE = {"associate": "y", "compare": "measure", "predict": "target", "effect": "outcome"}
QUESTION_TYPE = {
    "predict": "predict",
    "compare": "compare_groups",
    "describe": "describe",
    "associate": "explore",
    "effect": "explore",
}
CLAIM = {
    "predict": "predictive",
    "describe": "descriptive",
    "associate": "associational",
    "compare": "associational",
}
#: directions told by a size of the association itself: a prediction has no such size
SIZED = ("< size", "> -size")
DATA_ROLE = {
    "outcome": "outcome",
    "unit": "unit_key",
    "identifier": "id",
    "time": "time",
    "other": "other",
}


async def drafts(db: AsyncSession, workspace: Workspace, link_id: str) -> list[dict[str, Any]]:
    """For each snapshot of an accepted link: its hash, its hypotheses and a draft of the fields."""
    link, snapshots = await intake.received(db, workspace, link_id)
    out = []
    for snapshot in snapshots:
        document = read_snapshot(snapshot)
        fields = await draft_fields(db, workspace, snapshot, document)
        numeric = _numeric(fields["data"])
        baselines = _baselines(document, numeric)
        out.append(
            {
                "sha256": snapshot.document_sha256,
                # false: the study changed since, and a design from this one is refused
                "current": await intake.snapshot_current(db, link, snapshot),
                "hypotheses": [
                    {
                        "id": h["id"],
                        "statement": h.get("statement"),
                        "look": h.get("look"),
                        "prediction": _prediction(h),
                        "refuted_if": h.get("refuted_if"),
                        # the explanation the others are tested against, shown as such
                        "rival": bool(h.get("rival")),
                        "predictors": _read(h, document, numeric),
                        "baseline": baselines.get(h["id"], []),
                        # an association read as a prediction: said to the researcher, who agrees
                        "as_prediction": as_prediction(h, document, numeric),
                    }
                    for h in document.get("hypotheses") or []
                ],
                "fields": fields,
            }
        )
    return out


def _prediction(h: dict[str, Any]) -> str | None:
    """The prediction ``design_input.build`` falls back to, so the researcher reviews that one."""
    test = h.get("test") or {}
    return h.get("prediction") or test.get("supports") or test.get("direction") or None


def _predictors(h: dict[str, Any]) -> list[str]:
    columns = h.get("columns") or {}
    return list(columns.get("predictors") or columns.get("x") or [])


def _held_equal(h: dict[str, Any], document: dict[str, Any]) -> list[str]:
    """The columns an association is adjusted for: known already when it is read as a prediction."""
    exposures = set(_predictors(h))
    return [c for c in asked_of(document, h).get("confounders") or [] if c not in exposures]


def _numeric(data: dict[str, Any] | None) -> frozenset[str]:
    return frozenset(
        c["name"] for c in (data or {}).get("dictionary") or [] if c["kind"] == "numeric"
    )


def by_amount(h: dict[str, Any], document: dict[str, Any], numeric: frozenset[str]) -> bool:
    """Whether the hypothesis relates one amount to the outcome: ``design_input.build`` compares
    more against less of it, so it is tested as the association it claims."""
    family = (document.get("question") or {}).get("family")
    columns = h.get("columns") or {}
    exposed = [*(columns.get("exposure") or []), *(columns.get("x") or [])]
    return (
        family in ("associate", "effect")
        and len(exposed) == 1
        and exposed[0] in numeric
        and len(columns.get(OUTCOME_ROLE[family]) or []) == 1
    )


def as_prediction(h: dict[str, Any], document: dict[str, Any], numeric: frozenset[str]) -> bool:
    """Whether an association that is of no single amount is tested by what its columns add to a
    prediction of the outcome from the columns held equal: as an exploration the hypothesis lost
    its outcome and could never be confirmed. It says nothing of the sign or of a cause, so the
    plan tells the change of claim and the researcher accepts it with a reason."""
    if by_amount(h, document, numeric):
        return False
    question = document.get("question") or {}
    columns = h.get("columns") or {}
    return bool(
        question.get("family") == "associate"
        and columns.get("x")
        and len(columns.get("y") or []) == 1
        and (h.get("prediction") or (h.get("test") or {}).get("direction")) not in SIZED
    )


def _read(h: dict[str, Any], document: dict[str, Any], numeric: frozenset[str]) -> list[str]:
    """Every column the compared models read: of an association, also those it holds equal."""
    added = _held_equal(h, document) if as_prediction(h, document, numeric) else []
    return [*_predictors(h), *added]


#: the words after which a statement names what the new columns are compared with
_AGAINST = re.compile(
    r"\b(?:over|beyond|on top of|against|versus|vs\.?|than|compared (?:with|to))\s+(.+)"
    r"|\badd(?:ing|s|ed)?\b.+?\bto\s+(.+)",
    re.IGNORECASE,
)
#: "a model with age" names age: the words between are not where the part ends
_MODEL_OF = re.compile(
    r"\b(model|baseline|regression)\s+(?:with|using|containing|of|on)\b", re.IGNORECASE
)
#: where that part of the statement ends; a comma may only go on to the next of a list
_ENDS = re.compile(
    r"[;:.](?:\s|$)|\b(?:by|predicts?|improves?|raises?|lowers?|reduces?|with|in|on|for|because)\b",
    re.IGNORECASE,
)
#: parts of a column name that say nothing of what the column is: general words, units, and the
#: small words a sentence has anyway
_COMMON = frozenset(
    "last next days type rate count total number score value flag level "
    "avg mean min max sum num pct per day week month year hour hours mins sec "
    "ms cm mm km kg mg ml dl kwh usd vnd "
    "a an and any at be each id if is it its no not of or so the up was".split()
)


def _listed(text: str) -> str:
    """``text`` up to its first comma, or the whole list when the commas are those of one ("age,
    sex and caffeine"): one more clause after a comma names nothing that is compared with."""
    parts = re.split(r",\s", text)
    for i, part in enumerate(parts[1:], start=1):
        if len(part.split()) > 6:
            break
        opens = re.match(r"\s*(?:and|or)\b", part, re.IGNORECASE)
        if (opens and i > 1) or (not opens and re.search(r"\b(?:and|or)\b", part, re.IGNORECASE)):
            return " ".join(parts[: i + 1])
    return parts[0]


def _named_baseline(h: dict[str, Any]) -> list[str]:
    """The predictors the statement names as already there ("... over contract alone"), so the
    researcher starts from the comparison the hypothesis makes. Empty when it names none, or all."""
    predictors = _predictors(h)
    # the smaller models the study says it must do better than: the largest is the closest one
    if against := (h.get("test") or {}).get("against"):
        known = [column for column in predictors if column in set(against[-1].get("columns") or [])]
        if known:
            return known if len(known) < len(predictors) else []
    found = _AGAINST.search(_MODEL_OF.sub(r"\1", str(h.get("statement") or "")))
    if not found:
        return []
    words = set(re.findall(r"[a-z]+", _listed(_ENDS.split(found[1] or found[2])[0]).lower()))
    named = [
        column
        for column in predictors
        if any(
            len(part) >= 2 and part not in _COMMON and part in words
            for part in re.findall(r"[a-z]+", column.lower())
        )
    ]
    return named if len(named) < len(predictors) else []


def _baselines(document: dict[str, Any], numeric: frozenset[str]) -> dict[str, list[str]]:
    """Each hypothesis's baseline columns. Rival hypotheses over the same columns make the same
    comparison, so one that does not name it takes what the others name when they agree."""
    hypotheses = document.get("hypotheses") or []
    if (document.get("question") or {}).get("family") != "predict":
        return {
            h["id"]: _held_equal(h, document)
            for h in hypotheses
            if as_prediction(h, document, numeric)
        }
    named = {h["id"]: _named_baseline(h) for h in hypotheses}
    out = {}
    for h in hypotheses:
        same = {
            tuple(named[o["id"]])
            for o in hypotheses
            if named[o["id"]] and set(_predictors(o)) == set(_predictors(h))
        }
        out[h["id"]] = named[h["id"]] or (list(same.pop()) if len(same) == 1 else [])
    return out


async def draft_fields(
    db: AsyncSession, workspace: Workspace, snapshot: Handed, document: dict[str, Any]
) -> dict[str, Any]:
    question = document.get("question") or {}
    family = question.get("family")
    data, contract = await _data_part(db, workspace, snapshot, family)
    numeric = _numeric(data)
    return {
        "data": data,
        "hypotheses": [
            _hypothesis(h, question, document, contract, numeric)
            for h in document.get("hypotheses") or []
        ],
        "researcher": _researcher(document),
    }


async def _data_part(
    db: AsyncSession, workspace: Workspace, snapshot: Handed, family: str | None
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    binding = snapshot.data_handoff
    if binding is None:
        return None, {}
    row = await objects.creation(db, workspace.project_id, binding.object_id, binding.version)
    if row is None:
        return None, {}
    payload = (row.payload or {}).get("data") or {}
    published_id = payload.get("dataset_version_id")
    version = await db.get(DatasetVersion, UUID(published_id)) if published_id else None
    if version is None:
        return None, {}
    contract = payload.get("research_contract") or {}
    facts = contract.get("facts") or payload.get("facts") or {}
    described = {d.get("column"): d for d in contract.get("dictionary") or []}
    roles = {**(facts.get("roles") or {}), **{k: v.get("role") for k, v in described.items()}}
    known_before = facts.get("known_before") or {}
    distinct = facts.get("distinct") or {}
    forbidden = {
        column: ((c.get("value") or {}).get("reason") or c.get("rule"))
        for c in contract.get("constraints") or []
        if c.get("kind") == "forbidden_column"
        for column in c.get("columns") or []
    }
    rows = int(version.row_count)
    dictionary = [
        _column(name, described.get(name) or {}, roles.get(name), known_before.get(name),
                distinct.get(name), forbidden.get(name), family,
                binary_outcome=contract.get("positive_class") is not None)
        for name in version.column_names or []
    ]  # fmt: skip
    unit_keys = [c["name"] for c in dictionary if c["role"] == "unit_key"]
    times = [c["name"] for c in dictionary if c["role"] == "time"]
    time_order = next((t for t in times if (distinct.get(t) or 0) > 1), None)
    datasheet = (contract.get("context") or {}).get("datasheet") or {}
    seal = facts.get("seal") or {}
    data: dict[str, Any] = {
        "workspace_id": binding.workspace_id,
        "clean_version_id": published_id,
        "sha256": version.sha256,
        "rows": rows,
        "source": _text(
            f"{payload.get('dataset') or 'Dataset'} v{payload.get('version_number') or '?'}, "
            "the published Data Card"
        ),
        "unit": _text(datasheet.get("unit_of_observation"), "one row of the dataset"),
        "unit_keys": unit_keys,
        "one_row_per_unit": (distinct.get(unit_keys[0]) == rows) if len(unit_keys) == 1 else None,
        "time_zero": f"The snapshot recorded in {times[0]}" if times else None,
        "time_order_column": time_order,
        "dictionary": dictionary,
    }
    # the split of the published rows; the frozen facts count the rows before cleaning
    part = (version.source_details or {}).get("seal_part") or {}
    if method := part.get("method") or seal.get("method"):
        kept = part.get("confirmation_rows")
        data["sealed"] = {
            "method": str(method),
            "rows": int((seal.get("confirmation_rows") if kept is None else kept) or 0),
            "opened": bool(seal.get("rows_seen"))
            or await design_facts.seal_opened(
                db, workspace.project_id, part.get("seal_id") or seal.get("id")
            ),
        }
    return data, contract


def _column(
    name: str,
    described: dict[str, Any],
    role: str | None,
    known_before: bool | None,
    distinct: int | None,
    forbidden: str | None,
    family: str | None,
    *,
    binary_outcome: bool = False,
) -> dict[str, Any]:
    design_role = DATA_ROLE.get(role or "") or (
        ("candidate_predictor" if family == "predict" else "covariate")
        if role == "measure"
        else "other"
    )
    if design_role == "time":
        kind = "date"
    elif design_role in ("unit_key", "id"):
        kind = "id"
    elif distinct == 2 or (design_role == "outcome" and binary_outcome):
        kind = "binary"
    elif described.get("unit") or distinct is None or distinct > 10:
        kind = "numeric"
    else:
        kind = "categorical"
    if design_role == "outcome":
        measured = "at_outcome"
    elif design_role == "time":
        measured = "at_time_zero"
    elif known_before is True:
        measured = "before_time_zero"
    elif known_before is False:
        measured = "after_time_zero"
    else:
        measured = "unknown"
    column: dict[str, Any] = {
        "name": name,
        "meaning": _text(described.get("meaning"), f"The column {name}"),
        "kind": kind,
        "unit": described.get("unit"),
        "role": design_role,
        "measured": measured,
        "sensitive": role == "identifier",
    }
    if forbidden:
        column["forbidden_reason"] = forbidden
    return column


def _hypothesis(
    h: dict[str, Any],
    question: dict[str, Any],
    document: dict[str, Any],
    contract: dict[str, Any],
    numeric: frozenset[str],
) -> dict[str, Any]:
    family = question.get("family")
    columns = h.get("columns") or {}
    named = columns.get(OUTCOME_ROLE.get(family or ""), []) if family else []
    outcome = (named[0] if named else None) or contract.get("outcome")
    added = as_prediction(h, document, numeric)
    amount = by_amount(h, document, numeric)
    question_type = (
        "predict"
        if added
        else "compare_groups"
        if amount
        else QUESTION_TYPE.get(family or "", "explore")
    )
    predictors = _predictors(h)
    if question_type == "predict":
        contrast = {
            "kind": "models",
            "text": _text(
                f"A model with {', '.join(predictors)} against a baseline without them"
                if predictors
                else None,
                "The proposed model against a baseline",
            ),
        }
    elif amount:
        # said in full: read from the question alone, a column it calls the exposure and its
        # hypothesis calls x counts as two, and the plan is refused
        amount_of = [*(columns.get("exposure") or []), *(columns.get("x") or [])][0]
        contrast = {
            "kind": "amount",
            "text": f"More against less of {amount_of}",
            "exposure": {"column": amount_of},
        }
    elif question_type == "compare_groups":
        contrast = {"kind": "groups", "text": "The groups the hypothesis compares"}
    else:
        contrast = {"kind": "none", "text": "No comparison"}
    chain = h.get("chain") or {}
    if h.get("look") == "after":
        origin = {"kind": "exploration"}
    elif chain.get("theory_grounds"):
        origin = {"kind": "literature"}
    else:
        origin = {"kind": "theory"}
    prediction = _prediction(h)
    spec: dict[str, Any] = {
        "id": h["id"],
        "question_type": question_type,
        "claim": "predictive" if added else CLAIM.get(family or "", "exploratory"),
        "population": {
            "text": _text(
                question.get("population"),
                ((document.get("intake") or {}).get("scope") or "The units of the dataset"),
            )
        },
        "contrast": contrast,
        "direction": _direction(prediction, question_type, h.get("statement")),
        "origin": origin,
    }
    if added:
        # the size that matters is one of the association (points per hour), not of the error
        spec["sesoi_suggestion"] = None
    if outcome and question_type not in ("explore", "cluster"):
        spec["outcome"] = {"column": outcome, "positive_class": contract.get("positive_class")}
        if horizon := _horizon(outcome):
            spec["outcome"]["horizon"] = horizon
    if isinstance(chain.get("mechanism"), str) and chain["mechanism"].strip():
        spec["mechanism"] = chain["mechanism"].strip()
    return spec


_UNITS = {"d": "days", "w": "weeks", "m": "months", "y": "years"}


def _horizon(column: str) -> str | None:
    """When an outcome named for a window is read: ``churn_next_30d`` is read within 30 days."""
    found = re.search(r"next_?(\d+)\s*([dwmy])", column.lower())
    return f"Within {found[1]} {_UNITS[found[2]]} of the snapshot" if found else None


#: "study hours add less than one point of improvement": a claim of a small change, whatever
#: words of a direction stand beside it
_SMALL = re.compile(
    r"\b(?:adds?|gains?|improves?|reduces?|lowers?|raises?|increases?|decreases?|changes?|differs?|by)"
    r"\s+(?:less|no more|not more|fewer)\s+than\b",
    re.IGNORECASE,
)


def _direction(prediction: Any, question_type: str, statement: Any = None) -> str:
    # read before the words of a direction: guessed as "increase", it was answered as if it
    # claimed the improvement it denies. "no_difference" is read on both sides of the size that
    # matters, so it holds whichever way the measure runs
    if question_type == "predict" and _SMALL.search(str(statement or "")):
        return "no_difference"
    # "the lower confidence bound" names an end of an interval, not a direction
    text = re.sub(
        r"\b(?:lower|upper)\b(?=(?:\W+\w+){0,4}?\W+(?:bound|limit|end)\b)",
        "",
        str(prediction or "").lower(),
    )
    if re.search(r"(>|increase|higher|improv|raise|gain|better|exceed|above)", text):
        return "increase"
    if re.search(r"(<|decrease|lower|reduc|declin|worse|drop)", text):
        return "decrease"
    if re.search(r"(differ|!=|≠)", text):
        return "differ"
    return "increase" if question_type == "predict" else "none"


def _researcher(document: dict[str, Any]) -> dict[str, Any]:
    intake_ = document.get("intake") or {}
    purpose = document.get("purpose") or {}
    looked = any(h.get("look") == "after" for h in document.get("hypotheses") or [])
    known = (
        "The published Data Card and the exploration recorded in the Data and Hypothesis stages"
        if looked
        else "The published Data Card and the hypothesis handoff; no outcome was looked at"
    )
    out: dict[str, Any] = {"prior_knowledge": known}
    if isinstance(purpose.get("if_a"), str) and purpose["if_a"].strip():
        out["intended_use"] = purpose["if_a"].strip()
    elif isinstance(intake_.get("problem"), str) and intake_["problem"].strip():
        out["intended_use"] = intake_["problem"].strip()
    return out


def _text(value: Any, fallback: str = "") -> str:
    text = " ".join(str(value).split()) if isinstance(value, str) else ""
    return text if len(text) >= 3 else fallback

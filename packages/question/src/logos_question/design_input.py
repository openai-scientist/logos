"""Build the design input from a verified question snapshot and explicitly supplied fields."""

from __future__ import annotations

import json
from collections.abc import Mapping
from datetime import datetime
from importlib.resources import files
from typing import Any

from jsonschema import Draft202012Validator

from logos_data.objects import NO_REASON, TOO_LATE
from logos_data.statements import Known, as_sesoi, size
from logos_question.families import EXPOSURE_ROLES, OUTCOME_ROLES, compared, outcomes
from logos_question.feasibility import NEW_DATA
from logos_question.handoff import read_snapshot
from logos_question.objects import Handed
from logos_question.studies import earlier_studies

SCHEMA = json.loads(files("logos_question").joinpath("design-input.schema.json").read_text("utf-8"))
Draft202012Validator.check_schema(SCHEMA)
#: the words of the hypothesis's test that go with it as they are
ASKED = ("quantity", "supports", "undecided", "decision")
#: the kinds of question a smallest difference that matters is about
COMPARING = ("compare", "associate", "effect", "predict")
#: the direction of the question stage in the words of the design input
DIRECTIONS = {"> 0": "increase", "< 0": "decrease", "!= 0": "differ", "≈ 0": "no_difference",
              "< size": "below_size", "> -size": "above_minus_size"}  # fmt: skip
_VALIDATOR = Draft202012Validator(SCHEMA)


class InputRefused(ValueError):
    def __init__(self, message: str, *, code: str = "INPUT_INVALID") -> None:
        super().__init__(message)
        self.code = code


#: the roles under which a hypothesis names the columns its comparison is adjusted for
ADJUSTED_ROLES = ("covariates", "covariate", "confounders", "confounder", "adjust_for")


def _adjusted(h: dict[str, Any], question: dict[str, Any]) -> list[str]:
    """The columns the hypothesis, or else its question, says its comparison is adjusted for."""
    held = {**(question.get("targets") or {}), **(h.get("columns") or {})}
    return list(dict.fromkeys(c for r in ADJUSTED_ROLES for c in held.get(r) or []))


def targets(document: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """What design can plan for, by id: the handed hypotheses, or the question itself when it was
    handed ready without one (it asks how much or what is there, and predicts nothing)."""
    if document["hypotheses"]:
        return {h["id"]: h for h in document["hypotheses"]}
    q = document.get("question")
    if not q or not document.get("ready_for_design"):
        return {}
    columns = {c for held in q["targets"].values() for c in held}
    looked = any(columns & set(look["columns"]) for look in document.get("looks") or [])
    return {
        q["id"]: {
            "id": q["id"], "statement": q["text"], "columns": q["targets"], "prediction": None,
            "sesoi": None, "look": "after" if looked else "before",
        }
    }  # fmt: skip


def _with_size(h: dict[str, Any], question: Mapping[str, Any], known: Known) -> dict[str, Any]:
    """``h`` with the size that matters on its outcome: what a person said in place of the copy it
    was handed on with, for they may have changed it since; any other only where it has none. A
    description compares nothing, and a rival on another outcome has a size of its own."""
    asked = outcomes(question.get("targets") or {})
    own = outcomes(h.get("columns") or {}) or asked
    if h.get("rival") and own != asked:
        return h
    held = size(known, own)
    if held is None or question.get("family") not in COMPARING:
        return h
    if h["sesoi"] and held.status != "said":
        return h
    by = {"given_by": "researcher"} if held.status == "said" else {}
    return h | {"sesoi": as_sesoi(held, NO_REASON) | by}


def build(
    snapshot: Handed, fields: dict[str, Any], *, at: datetime, known: Known | None = None
) -> dict[str, Any]:
    """``known``: what is known of the study as it stands, from any Workspace of it."""
    document = read_snapshot(snapshot)
    approved = targets(document)
    specs = fields.get("hypotheses")
    if not approved:
        raise InputRefused("The handoff holds nothing to plan for: no hypothesis, and no question "
                           "handed as ready for design")
    if not isinstance(specs, list) or not specs:
        raise InputRefused(
            "Supply the design fields for at least one approved hypothesis: send "
            '{"hypotheses": [{"id": "<approved hypothesis id>", ...}]} with an id of '
            f"{', '.join(approved)}",
            code="INPUT_INCOMPLETE",
        )
    hypotheses = []
    seen: set[str] = set()
    for spec in specs:
        if not isinstance(spec, dict) or not isinstance(spec.get("id"), str):
            raise InputRefused(
                'Give each item of "hypotheses" an "id" copied from the approved snapshot, one '
                f"of {', '.join(approved)}"
            )
        hypothesis_id = spec["id"]
        if hypothesis_id not in approved or hypothesis_id in seen:
            raise InputRefused(
                f"{hypothesis_id} must name a distinct approved hypothesis: use each of "
                f"{', '.join(approved)} at most once"
            )
        seen.add(hypothesis_id)
        original = _with_size(approved[hypothesis_id], document.get("question") or {}, known or {})
        after = original["look"] == "after"
        origin = spec.get("origin", {"kind": "exploration"} if after else None)
        if after and (not isinstance(origin, dict) or origin.get("kind") != "exploration"):
            raise InputRefused(f"{hypothesis_id}.origin.kind must be exploration after looking")
        model = {**spec, "statement": original["statement"]}
        if origin is not None:
            model["origin"] = origin
        if "refuted_if" in original:
            model["falsification"] = original["refuted_if"] or "not stated"
        else:
            _as_question(model, document["question"])
        model["rivals"] = _rivals(document, hypothesis_id, spec.get("rivals"))
        if mechanism := (original.get("chain") or {}).get("mechanism"):
            model.setdefault("mechanism", mechanism)
        test = original.get("test") or {}
        asked = {k: test[k] for k in ASKED if test.get(k)}
        if asked:
            model["test"] = asked
        given = original["prediction"] or test.get("supports") or test.get("direction")
        if given and "prediction" not in model:
            model["prediction"] = given
        if test.get("against"):
            model["contrast"] = _against(test["against"], original["columns"]["predictors"])
        if given_size := original["sesoi"]:  # settled: another amount is a change the plan shows
            model["sesoi_suggestion"] = {
                "value": given_size["value"],
                "basis": "practical",
                "source": f"{given_size['source']} (in {given_size['metric']})",
            }
        names = {c.get("name") for c in (fields.get("data") or {}).get("dictionary") or []}
        if edges := (document.get("question") or {}).get("dag"):
            drawn = dict.fromkeys(x for e in edges for x in (e["cause"], e["effect"]))
            model.setdefault("diagram", {
                "nodes": [{"name": x, "measured": x in names} for x in drawn],
                "edges": [[e["cause"], e["effect"]] for e in edges],
            })  # fmt: skip
        model["asked"] = asked_of(document, original)
        _amount(model, document.get("question") or {}, original, fields)
        # a plan that needs one says what it lacks, in words (``logos_design.required_gaps``)
        model.setdefault("contrast", {"kind": "none", "text": "No comparison"})
        if model.get("question_type") == "compare_groups":
            _adjust(model, _adjusted(original, document.get("question") or {}), fields)
        if (column := model["asked"].get("outcome")) in names:
            model["outcome"] = {"column": column, **(model.get("outcome") or {})}
        _defaults(model, model["asked"])
        if published := _published(document, original, model, fields):
            model.setdefault("prior_evidence", published)
        hypotheses.append(model)
    return _validated(fields, snapshot, at, hypotheses)


def _as_question(model: dict[str, Any], question: dict[str, Any]) -> None:
    """The target is the question itself: it predicts nothing and says when it is answered."""
    for name in ("prediction", "falsification"):
        model.pop(name, None)
    model |= {"kind": "question", "answered_when": question["done_when"]}
    if question["family"] in ("describe", "monitor", "measure"):
        model |= {"question_type": "describe", "direction": "none"}


def _amount(
    model: dict[str, Any], question: dict[str, Any], h: dict[str, Any], fields: dict[str, Any]
) -> None:
    """Whether one amount goes with the outcome ("does study time go with grades?") has no two
    groups to state: the comparison is more against less of it, unless whoever fills the design
    fields chose groups."""
    held = {**(question.get("targets") or {}), **(h.get("columns") or {})}
    names = [c for r in ("exposure", "x") for c in held.get(r) or []]
    kinds = {c.get("name"): c.get("kind")
             for c in (fields.get("data") or {}).get("dictionary") or []}  # fmt: skip
    if question.get("family") not in ("associate", "effect") or len(names) != 1:
        return
    contrast = model.get("contrast") or {"kind": "amount"}
    if kinds.get(names[0]) != "numeric" or contrast.get("kind") != "amount":
        return
    model.setdefault("question_type", "compare_groups")
    model["contrast"] = {
        "text": f"More against less of {names[0]}", "exposure": {"column": names[0]}, **contrast
    }  # fmt: skip


def _adjust(model: dict[str, Any], columns: list[str], fields: dict[str, Any]) -> None:
    """The columns the approved comparison is adjusted for enter the plan's confounders when whoever
    fills the design fields leaves them out: without them the plan answers a crude difference. One
    they placed after the exposure stays where they put it, and so does one known too late."""
    said = {c.get("name") for c in model.get("confounders") or [] if isinstance(c, dict)}
    said |= {*(model.get("mediators") or []), *(model.get("colliders") or [])}
    known = {c.get("name"): c.get("measured")
             for c in (fields.get("data") or {}).get("dictionary") or []}  # fmt: skip
    added = [c for c in columns if c not in said and c in known and known[c] not in TOO_LATE]
    if added:
        model["confounders"] = [
            *(model.get("confounders") or []),
            *(
                {
                    "name": c,
                    "measured": True,
                    "reason": "The approved hypothesis compares with this column held equal.",
                }
                for c in added
            ),
        ]


def asked_of(document: dict[str, Any], h: dict[str, Any]) -> dict[str, Any]:
    """What the question stage handed on for hypothesis ``h``, in its own values, for the design
    to be read against before it is locked: the same fields the question stage shows as chosen
    for the design (claim kind, level, outcome, population, contrast, when it is answered, rivals,
    confounders) and the direction it predicts and the rows it is confirmed on."""
    q = document.get("question") or {}
    test = h.get("test") or {}
    targets = {**(q.get("targets") or {}), **(h.get("columns") or {})}
    outcome = next((targets[r] for r in OUTCOME_ROLES if targets.get(r)), [])
    exposures = {c for r in EXPOSURE_ROLES for c in targets.get(r, [])}
    edges = [e for e in q.get("dag") or [] if isinstance(e, dict)]

    def into(ends: set[str]) -> set[str]:
        return {e.get("cause") for e in edges if e.get("effect") in ends}

    against = [s["label"] for s in test.get("against") or []]
    contrast = test.get("quantity")
    if contrast and against:
        contrast += f" (against: {', '.join(against)})"
    asked = {
        "claim_kind": q.get("family") or None,
        # stated after a look, it is still confirmed where rows nobody saw are left
        "level": "exploratory"
        if (h.get("confirm_on") or (NEW_DATA if h.get("look") == "after" else None)) == NEW_DATA
        else "confirmatory",
        "ceiling": "explore" if q.get("ceiling") == "explore" else None,
        "confirm_on": h.get("confirm_on") or None,
        "outcome": ", ".join(outcome) or None,
        "population": q.get("population") or None,
        "contrast": contrast or None,
        "answered_when": q.get("done_when") or None,
        "rivals": _named(document, h["id"]),
        "confounders": sorted(
            {c for c in into(set(outcome)) & into(exposures) if c} | {*_adjusted(h, q)}
        ),
        "direction": h.get("prediction") or test.get("direction") or None,
        # the size that matters as the question set it, whatever the input suggests, with its
        # unit, where it comes from and whether the researcher gave it
        "sesoi": (h.get("sesoi") or {}).get("value"),
        "sesoi_unit": (h.get("sesoi") or {}).get("metric"),
        "sesoi_source": (h.get("sesoi") or {}).get("source"),
        "sesoi_given_by": (h.get("sesoi") or {}).get("given_by"),
        "sesoi_as_recorded": (h.get("sesoi") or {}).get("as_recorded"),
        # a hypothesis that names its own comparison is not held to its question's
        "compared": compared(h.get("columns") or {}) or compared(q.get("targets") or {}),
        # the source's own words, checked by the question stage before it lets a question be causal
        "assigned": dict.fromkeys(compared(q.get("targets") or {}), q["assigned"])
        if q.get("ceiling") == "causal" and q.get("assigned")
        else {},
        "earlier_studies": earlier_studies(document),
    }
    return {k: v for k, v in asked.items() if v not in (None, [], {})}


def _defaults(model: dict[str, Any], asked: dict[str, Any]) -> None:
    """The design fields the question already settled. The direction is the approved one, as the
    statement is: Design has no step that changes it, so one written differently would leave the
    plan at odds with its own question. The population and when the question is answered are
    filled when left out; one they write differently is kept and read against ``asked``."""
    if (direction := DIRECTIONS.get(asked.get("direction", ""))) is not None:
        model["direction"] = direction
    if len(asked.get("population") or "") >= 3:
        model.setdefault("population", {"text": asked["population"]})
    if len(asked.get("answered_when") or "") >= 3:
        model.setdefault("answered_when", asked["answered_when"])


def _published(
    document: dict[str, Any], h: dict[str, Any], model: dict[str, Any], fields: dict[str, Any]
) -> list[dict[str, Any]]:
    """The sizes of earlier studies the survey put in the outcome's own unit, as the design reads
    its result beside them: differences between groups in a numeric outcome, for a hypothesis on
    that same outcome. Of any other they are told in words only (``earlier_studies``)."""
    size = ((document.get("evidence") or {}).get("matrix") or {}).get("expected") or {}
    held = {**((document.get("question") or {}).get("targets") or {}), **(h.get("columns") or {})}
    kinds = {c.get("name"): c.get("kind")
             for c in (fields.get("data") or {}).get("dictionary") or []}  # fmt: skip
    outcome = outcomes(held)
    if (
        h.get("rival")
        or sorted(outcome) != sorted(size.get("outcome") or [])
        # the size of another cause on this outcome is not this one's
        or (size.get("compared") and compared(held) and compared(held) != size["compared"])
        or [kinds.get(c) for c in outcome] != ["numeric"]
        or model.get("question_type", "compare_groups") != "compare_groups"
        or (model.get("contrast") or {}).get("kind") in ("amount", "none")
    ):
        return []
    return [
        {"source": s["study"], "metric": "mean_difference", "low": s["low"], "high": s["high"],
         "note": s["how"]}
        for s in size.get("from") or []
    ]  # fmt: skip


def _structured(document: dict[str, Any], hypothesis_id: str) -> list[dict[str, Any]]:
    """Every other explanation the question stage named, each an item the design answers (tells
    it apart or says why not): a rival hypothesis with what it predicts instead, a rival or a
    threat of the question. ``id`` says where it was named, so the answer can be traced."""
    question = document.get("question") or {}
    out = [
        {"id": h["id"], "source": "hypothesis", "statement": h["statement"]
         + (f" ({h['rival_prediction']})" if h["rival_prediction"] else ""),
         **({"prediction": h["rival_prediction"]} if h["rival_prediction"] else {})}
        for h in document["hypotheses"]
        if h["rival"] and h["id"] != hypothesis_id
    ]  # fmt: skip
    for source, key in (("question", "rivals"), ("threat", "threats")):
        out += [
            {"id": f"{source}-{i}", "source": source, "statement": text}
            for i, text in enumerate(question.get(key) or [], start=1)
        ]
    held: set[str] = set()
    return [x for x in out if not (x["statement"] in held or held.add(x["statement"]))]


def _named(document: dict[str, Any], hypothesis_id: str) -> list[str]:
    return [x["statement"] for x in _structured(document, hypothesis_id)]


def _rivals(document: dict[str, Any], hypothesis_id: str, given: Any) -> list[dict[str, Any]]:
    """Every other explanation the question stage named, copied, so that none is lost by whoever
    fills in the design fields. They may add how one is told apart (its ``check``) or why it is
    not (``why_not``), and more; where it was named is copied onto theirs."""
    named = {x["statement"]: x for x in _structured(document, hypothesis_id)}
    given = [r for r in given if isinstance(r, dict)] if isinstance(given, list) else []
    held = {r.get("statement") for r in given}
    kept = [{**named.get(r.get("statement"), {}), **r} for r in given]
    return [*kept, *(x for text, x in named.items() if text not in held)]


def _against(sets: list[dict[str, Any]], predictors: list[str]) -> dict[str, Any]:
    """The comparison the approved hypothesis promised: its own columns against each smaller set.
    It is copied, never left to whoever fills in the design fields."""
    held = {c for s in sets for c in s["columns"]}
    added = ", ".join(c for c in predictors if c not in held)
    return {
        "kind": "feature_sets",
        "sets": [*sets, {"id": "full", "label": "All predictors", "columns": predictors}],
        "text": f"The model with every predictor against {', then '.join(s['label'] for s in sets)}"
        f" (it adds {added}), and against the constant baseline",
    }


def _validated(
    fields: dict[str, Any], snapshot: Handed, at: datetime, hypotheses: list[dict[str, Any]]
) -> dict[str, Any]:
    output = {
        **fields,
        "schema": "logos.design-input/1.0",
        "produced_by": snapshot.by,
        "produced_at": at.isoformat(),
        "hypotheses": hypotheses,
    }
    errors = sorted(_VALIDATOR.iter_errors(output), key=lambda error: error.json_path)
    if errors:
        detail = "; ".join(f"{e.json_path}: {e.message}" for e in errors)
        missing = all(error.validator == "required" for error in errors)
        code = "INPUT_INCOMPLETE" if missing else "INPUT_INVALID"
        raise InputRefused(detail, code=code)
    return output

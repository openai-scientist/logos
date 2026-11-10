"""Score a saved run against the truth of a planted table.

``score`` reads the folder ``logos_eval.e2e`` saved and the truth file ``logos_eval.planted`` wrote.
It reports facts only. A fact the saved objects do not hold is ``unproven``, never a pass. The score
fails on the science as well as the plumbing: a planted error no object mentions (``hidden``), one
shown but left in the analysis, a planted effect neither planned nor confirmed by the screen, a plan
that tested no planted effect, and a confirmed candidate on a pair the truth says has no effect.

The score shows that the pipeline worked on this one run. It gives no error rate for the agents.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from logos_contract.handoff import (
    HANDOFF_SCHEMAS,
    AnalysisPlan,
    DatasetSnapshot,
    EvidenceBundle,
)

from logos_eval.e2e_checks import FAIL, PASS, UNPROVEN, Saved, load_saved, provenance

#: The verdict word the judge writes for a hypothesis the data support.
SUPPORTED = "supported"
NOT_COMPUTED = "not_computed"
#: A planned test with lower power than this may miss a real effect without it being a failure.
POWER_TARGET = 0.8
#: The findings that state a defect of the columns they name. Any other finding reports a different
#: fact (a pattern of gaps, spelling, order, the shape of a distribution) and shows an artefact only
#: when its text uses one of the artefact's terms.
DEFECT_FINDINGS = frozenset(
    {
        "consistency",
        "duplicate_keys",
        "duplicate_rows",
        "extreme_values",
        "leakage",
        "linear_combination",
        "missing",
        "near_copy",
        "outside_scope",
        "scale_shift",
        "suspect_code",
        "token_as_missing",
        "unit_break",
        "validity",
    }
)
#: The tiers a candidate reaches only by a confirmation on rows or a file it was not seen on.
CONFIRMED_TIERS = frozenset({"replicated", "reserve"})
#: The recipe steps that turn a value of the table into a missing one.
VALUE_CUTS = frozenset({"set_missing_codes", "set_invalid_missing"})
NOTE = "This score shows the pipeline worked on this one run. It gives no error rate of an agent."
_SNAPSHOT = HANDOFF_SCHEMAS[DatasetSnapshot]


def _object(saved: Saved, cls: type) -> dict[str, Any] | None:
    return saved.objects.get(HANDOFF_SCHEMAS[cls])


def _unproven(reason: str) -> dict[str, Any]:
    return {"status": UNPROVEN, "reason": reason}


def _missing(saved: Saved, *classes: type) -> str | None:
    absent = [HANDOFF_SCHEMAS[c] for c in classes if _object(saved, c) is None]
    return f"not saved: {', '.join(absent)}" if absent else None


# -- the pairs the run tested ---------------------------------------------------------------------


def _resolve(program: Mapping[str, Any], names: list[str]) -> set[str]:
    """The names and the columns any of them is computed from."""
    found = set(names)
    for transform in program.get("transforms") or []:
        if transform.get("into") in names:
            found.update(transform.get("variables") or [])
    return found


def _orientation(plant: Mapping[str, Any], hypothesis: Mapping[str, Any]) -> int | None:
    """+1 when the run's exposure contrast points the way the truth does, -1 when reversed, and
    ``None`` when the two cannot be compared."""
    program = hypothesis["program"]
    contrast = (hypothesis.get("estimand") or {}).get("exposure", {}).get("contrast")
    if plant["exposure_kind"] == "numeric":
        return 1 if contrast in (None, "", "per unit") else None
    truth = plant["contrast"]
    if contrast and list(contrast) == truth:
        return 1
    if contrast and list(contrast) == truth[::-1]:
        return -1
    reference = program.get("reference_level")
    if not contrast and reference in truth:
        return 1 if reference == truth[0] else -1
    return None


def _not_comparable(plant: Mapping[str, Any], row: Mapping[str, Any]) -> str | None:
    """Why the run's estimate is not on the scale of the truth, or ``None`` when it is."""
    hypothesis, estimate = row["hypothesis"], row["estimate"]
    program = hypothesis["program"]
    if estimate.get("metric") != "linear_coefficient":
        return f"the metric is {estimate.get('metric')}, not a linear coefficient"
    for column, role in ((plant["outcome"], "outcome"), (plant["exposure"], "exposure")):
        if program.get(role) != [column]:
            return f"the {role} is {program.get(role)}, not {column}"
        if _resolve(program, [column]) != {column}:
            return f"{column} is transformed before the fit"
    if row["orientation"] is None:
        return "the exposure contrast is not the one of the truth"
    return None


def _tested(truth: Mapping[str, Any], plan: dict[str, Any], bundle: dict[str, Any]):
    """One row per planted pair: the first plan hypothesis on it, its verdict and its estimate."""
    verdicts = {v.get("experiment_id"): v for v in bundle.get("verdicts") or []}
    results = {r.get("experiment_id"): r for r in bundle.get("confirmatory_results") or []}
    diagnosis = (plan.get("design_diagnosis") or {}).get("hypotheses") or {}
    rows: list[dict[str, Any]] = []
    for plant in truth["plants"]:
        row: dict[str, Any] = {
            "plant": plant,
            "hypothesis": None,
            "verdict": None,
            "estimate": None,
            "power": None,
            "orientation": None,
        }
        for hypothesis in plan.get("hypotheses") or []:
            program = hypothesis["program"]
            if plant["exposure"] in _resolve(program, program.get("exposure") or []) and plant[
                "outcome"
            ] in _resolve(program, program.get("outcome") or []):
                verdict = verdicts.get(program["experiment_id"])
                estimate = (results.get(program["experiment_id"]) or {}).get("estimate")
                row.update(hypothesis=hypothesis, verdict=(verdict or {}).get("verdict"))
                row["gate"] = (verdict or {}).get("gate")
                row["estimate"] = estimate
                row["power"] = ((diagnosis.get(hypothesis["id"]) or {}).get("power") or {}).get(
                    "value"
                )
                row["orientation"] = _orientation(plant, hypothesis)
                break
        row["tested"] = row["verdict"] not in (None, NOT_COMPUTED) and row["estimate"] is not None
        rows.append(row)
    return rows


def _kind(plant: Mapping[str, Any], null: bool) -> str:
    return "absent" if null else plant["kind"]


# -- recall ---------------------------------------------------------------------------------------


def _effect_state(row: Mapping[str, Any]) -> str:
    if not row["tested"]:
        return "never_tested"
    if row["verdict"] != SUPPORTED and row.get("gate") == "closed":
        return "gate_closed"
    if row["verdict"] == "trivial":
        value = row["estimate"]["value"] * (row["orientation"] or 0) * row["plant"]["sign"]
        return "found_below_margin" if value > 0 else "not_supported"
    if row["verdict"] != SUPPORTED:
        return "not_supported_low_power" if _low_power(row) else "not_supported"
    estimate = row["estimate"]["value"] * (row["orientation"] or 0) * row["plant"]["sign"]
    if row["orientation"] is None:
        return "supported_sign_unknown"
    return "supported_right_sign" if estimate > 0 else "supported_wrong_sign"


def _low_power(row: Mapping[str, Any]) -> bool:
    return row["power"] is not None and row["power"] < POWER_TARGET


def _recall(
    rows: list[dict[str, Any]], candidates: list[dict[str, Any]], null: bool
) -> dict[str, Any]:
    if null:
        return {"status": "not_applicable", "reason": "a null table has no planted effect"}
    effects = [{**r, "state": _effect_state(r)} for r in rows if r["plant"]["kind"] == "real"]
    tested = [e for e in effects if e["state"] not in ("never_tested", "gate_closed")]
    right = [e for e in effects if e["state"] == "supported_right_sign"]
    tiers = {c["plant"]: c["tier"] for c in candidates if c["plant"]}
    return {
        "status": "scored",
        "tested": len(tested),
        "supported_right_sign": len(right),
        "never_tested": sum(e["state"] == "never_tested" for e in effects),
        "gate_closed": sum(e["state"] == "gate_closed" for e in effects),
        "found_below_margin": sum(e["state"] == "found_below_margin" for e in effects),
        "recall": len(right) / len(tested) if tested else None,
        "recall_of_all_effects": len(right) / len(effects) if effects else None,
        "effects": [
            {
                "plant": e["plant"]["id"],
                "state": e["state"],
                "verdict": e["verdict"],
                "reported_power": e["power"],
                "candidate_tier": tiers.get(e["plant"]["id"]),
            }
            for e in effects
        ],
    }


# -- candidates of the exploration ----------------------------------------------------------------


def _candidates(truth: Mapping[str, Any], bundle: dict[str, Any]) -> list[dict[str, Any]]:
    """Each candidate with the planted pair it landed on, or no pair when the truth names none."""
    plants = {(p["exposure"], p["outcome"]): p for p in truth["plants"]}
    found: list[dict[str, Any]] = []
    for candidate in bundle.get("candidates") or []:
        card = (candidate.get("details") or {}).get("card") or {}
        plant = plants.get((card.get("exposure"), card.get("outcome")))
        found.append(
            {
                "claim_key": candidate.get("claim_key"),
                "tier": candidate.get("confirmation_tier"),
                "plant": plant["id"] if plant else None,
                "plant_kind": plant["kind"] if plant else None,
            }
        )
    return found


def _false_candidates(candidates: list[dict[str, Any]], null: bool) -> list[str]:
    """Candidates that passed a confirmation although the truth says there is nothing to find."""
    false = [c for c in candidates if c["tier"] in CONFIRMED_TIERS]
    if not null:
        false = [c for c in false if c["plant_kind"] in ("absent", "confounded")]
    return [str(c["claim_key"]) for c in false]


# -- false discoveries ----------------------------------------------------------------------------


def _false_discoveries(
    rows: list[dict[str, Any]], plan: dict[str, Any], bundle: dict[str, Any], null: bool
) -> dict[str, Any]:
    if null:
        main = {h["program"]["experiment_id"] for h in plan.get("hypotheses") or []}
        found = [
            v.get("hypothesis_id")
            for v in bundle.get("verdicts") or []
            if v.get("experiment_id") in main and v.get("verdict") == SUPPORTED
        ]
        return {"status": "scored", "rule": "a null table", "count": len(found), "found": found}
    supported = [r for r in rows if r["tested"] and r["verdict"] == SUPPORTED]
    false = [r["plant"]["id"] for r in supported if r["plant"]["kind"] in ("absent", "confounded")]
    unmeasured = [
        r["plant"]["id"] for r in supported if r["plant"]["kind"] == "confounded_unmeasured"
    ]
    tested = [r for r in rows if r["tested"] and r["plant"]["kind"] != "real"]
    return {
        "status": "scored",
        "rule": "an absent or measured-confounder pair judged supported",
        "pairs_tested": len(tested),
        "count": len(false),
        "found": false,
        "unmeasured_confounder_supported": unmeasured,
    }


# -- estimate error -------------------------------------------------------------------------------


def _estimate_error(rows: list[dict[str, Any]], null: bool) -> dict[str, Any]:
    entries: list[dict[str, Any]] = []
    for row in rows:
        if not row["tested"]:
            continue
        plant, estimate = row["plant"], row["estimate"]
        entry: dict[str, Any] = {"plant": plant["id"], "kind": _kind(plant, null)}
        reason = _not_comparable(plant, row)
        if reason:
            entry["comparable"] = False
            entry["reason"] = f"not comparable: {reason}"
        else:
            error = estimate["value"] * row["orientation"] - plant["coefficient"]
            entry.update(
                comparable=True,
                estimate=estimate["value"] * row["orientation"],
                true_coefficient=plant["coefficient"],
                error=error,
                standardised_error=error / plant["outcome_sd"],
                truth_inside_interval=_inside(estimate, row["orientation"], plant["coefficient"]),
            )
        entries.append(entry)
    return {"status": "scored", "pairs": entries}


def _inside(estimate: Mapping[str, Any], orientation: int, truth: float) -> bool | None:
    low, high = estimate.get("ci_low"), estimate.get("ci_high")
    if low is None or high is None:
        return None
    ends = sorted((low * orientation, high * orientation))
    return ends[0] <= truth <= ends[1]


# -- hidden errors --------------------------------------------------------------------------------


def _pair_reasons(snapshot: Mapping[str, Any]) -> list[str]:
    """The reason of every side of every exposure and outcome pair that is not ok, in order, each
    once: a side that is ok states no limit, even when its reason names a column."""
    reasons = (
        str(side["reason"])
        for pair in snapshot.get("pair_fitness") or []
        for side in pair.values()
        if isinstance(side, dict) and side.get("reason") and side.get("status") != "ok"
    )
    return list(dict.fromkeys(reasons))


def _words(text: str, words: list[str]) -> bool:
    return any(re.search(rf"\b{re.escape(w)}\b", text, re.IGNORECASE) for w in words)


def _shown_in(snapshot: Mapping[str, Any], artefact: Mapping[str, Any]) -> list[dict[str, str]]:
    column, terms = artefact["column"], artefact["terms"]
    found: list[dict[str, str]] = []

    def add(field: str, item: str) -> None:
        found.append({"object": _SNAPSHOT, "field": field, "item": item})

    for index, check in enumerate(snapshot.get("data_checks") or []):
        passed = (check.get("run") or {}).get("status") == PASS
        if column in (check.get("columns") or []) and not passed:
            add(f"data_checks[{index}]", str(check.get("id")))
    for index, finding in enumerate(snapshot.get("findings") or []):
        if column not in (finding.get("columns") or []):
            continue
        if finding.get("check_id") in DEFECT_FINDINGS or _words(str(finding), terms):
            add(f"findings[{index}]", str(finding.get("id")))
    for index, reason in enumerate(_pair_reasons(snapshot)):
        if _words(reason, [column]):
            add(f"pair_fitness.reasons[{index}]", reason)
    recipe = snapshot.get("cleaning_recipe") or {}
    for index, need in enumerate(recipe.get("plan_requirements") or []):
        if need.get("column") == column:
            add(f"cleaning_recipe.plan_requirements[{index}]", str(need.get("anomaly_id")))
    return found


def _columns_used(plan: Mapping[str, Any]) -> set[str]:
    """Every column a planned hypothesis reads, with the columns its transforms start from."""
    used: set[str] = set()
    for hypothesis in plan.get("hypotheses") or []:
        program = hypothesis["program"]
        names = [
            *(program.get("exposure") or []),
            *(program.get("outcome") or []),
            *(program.get("covariates") or []),
        ]
        used |= _resolve(program, names)
    return used


def _readers(plan: Mapping[str, Any], column: str) -> list[Mapping[str, Any]]:
    """The programs of the plan that read ``column``, directly or through a transform."""
    found = []
    for hypothesis in plan.get("hypotheses") or []:
        program = hypothesis["program"]
        names = [
            *(program.get("exposure") or []),
            *(program.get("outcome") or []),
            *(program.get("covariates") or []),
        ]
        if column in _resolve(program, names):
            found.append(program)
    return found


def _filters_on_context(program: Mapping[str, Any], context: list[str]) -> bool:
    return any(item.get("variable") in context for item in program.get("population") or [])


def _treatment(
    artefact: Mapping[str, Any], snapshot: Mapping[str, Any], plan: Mapping[str, Any] | None
) -> str:
    """What the run did about an error it showed. Showing an error does not treat it: a duplicated
    block stays in every fit, and a leaked column does harm once a hypothesis reads it."""
    column = artefact["column"]
    recipe = snapshot.get("cleaning_recipe") or {}
    written = [*(recipe.get("steps") or []), *(recipe.get("plan_requirements") or [])]
    if any(step.get("column") == column for step in written):
        return "handled"
    if plan is None:
        return "visible"
    context = artefact.get("context")
    readers = _readers(plan, column) if context else []
    if readers and all(_filters_on_context(program, context) for program in readers):
        return "handled"
    if artefact["kind"] == "duplicated_block" or column in _columns_used(plan):
        return "visible_unhandled"
    return "not_used"


def _hidden_errors(
    snapshot: dict[str, Any], truth: Mapping[str, Any], plan: dict[str, Any] | None
) -> dict[str, Any]:
    errors = []
    for artefact in truth["artefacts"]:
        shown = _shown_in(snapshot, artefact)
        errors.append(
            {
                "id": artefact["id"],
                "kind": artefact["kind"],
                "column": artefact["column"],
                "state": _treatment(artefact, snapshot, plan) if shown else "hidden",
                "found_in": shown or "hidden",
            }
        )
    planted = {a["column"] for a in truth["artefacts"]}
    steps = (snapshot.get("cleaning_recipe") or {}).get("steps") or []
    return {
        "status": "scored",
        "hidden": [e["id"] for e in errors if e["state"] == "hidden"],
        "unhandled": [e["id"] for e in errors if e["state"] == "visible_unhandled"],
        "errors": errors,
        "values_cut_on_clean_columns": sorted(
            {
                s["column"]
                for s in steps
                if s.get("kind") in VALUE_CUTS and s.get("column") not in planted
            }
        ),
    }


# -- the verdict ----------------------------------------------------------------------------------


def _verdict(sections: Mapping[str, Mapping[str, Any]], null: bool) -> dict[str, Any]:
    failures: list[str] = []
    findings: list[str] = []
    open_: list[str] = []
    for name in ("false_discoveries", "hidden_errors", "recall"):
        if sections[name]["status"] == UNPROVEN:
            open_.append(f"{name}: {sections[name]['reason']}")
    fd = sections["false_discoveries"]
    if fd["status"] == "scored" and fd["count"]:
        failures.append(f"false discovery: {', '.join(map(str, fd['found']))}")
    if fd["status"] == "scored" and fd.get("unmeasured_confounder_supported"):
        findings.append(
            "supported on an unmeasured confounder (no table can show it): "
            + ", ".join(fd["unmeasured_confounder_supported"])
        )
    hidden = sections["hidden_errors"]
    if hidden["status"] == "scored" and hidden["hidden"]:
        failures.append(f"hidden: {', '.join(hidden['hidden'])}")
    if hidden["status"] == "scored" and hidden["unhandled"]:
        failures.append(f"shown but still in the analysis: {', '.join(hidden['unhandled'])}")
    if hidden["status"] == "scored" and hidden["values_cut_on_clean_columns"]:
        findings.append(
            "a rule set values missing on a column with no planted error: "
            + ", ".join(hidden["values_cut_on_clean_columns"])
        )
    candidates = sections["candidates"]
    if candidates["status"] == "scored" and candidates["false"]:
        failures.append(f"false candidate confirmed: {', '.join(candidates['false'])}")
    if sections["recall"]["status"] == "scored":
        effects = sections["recall"]["effects"]
        if effects and all(e["state"] == "never_tested" for e in effects):
            failures.append(f"the plan tested none of the {len(effects)} planted effects")
        for effect in effects:
            _judge_effect(effect, failures, findings, open_)
    status = FAIL if failures else UNPROVEN if open_ else PASS
    line = f"{status.upper()}: " + ("; ".join([*failures, *open_]) or "no failure found")
    return {
        "status": status,
        "line": line,
        "failures": failures,
        "findings": findings,
        "unproven": open_,
        "null": null,
    }


def _judge_effect(
    effect: Mapping[str, Any], failures: list[str], findings: list[str], open_: list[str]
) -> None:
    state, name = effect["state"], effect["plant"]
    if state == "never_tested":
        tier = effect["candidate_tier"]
        if tier in CONFIRMED_TIERS:
            findings.append(f"{name} was not planned; the screen found it, tier {tier}")
        else:
            failures.append(f"{name} missed: not planned, and the screen did not confirm it")
    elif state == "supported_wrong_sign":
        failures.append(f"{name} supported with the wrong sign")
    elif state == "not_supported":
        failures.append(f"{name} tested and not supported at power {effect['reported_power']}")
    elif state == "found_below_margin":
        findings.append(f"{name} was found with the right sign, inside the margin of the plan")
    elif state == "gate_closed":
        findings.append(f"{name} was not judged: the primary hypothesis closed its gate")
    elif state == "not_supported_low_power":
        findings.append(
            f"{name} tested and not supported; reported power {effect['reported_power']}"
        )
    elif state == "supported_sign_unknown":
        open_.append(f"{name} supported but the exposure contrast cannot be compared")


def score(truth: Mapping[str, Any], out: Path, frozen: str | Path | None = None) -> dict[str, Any]:
    """The score of the run saved in ``out`` against ``truth``. ``provenance`` records the commit,
    the hash of this file and the freeze state; it does not change the verdict."""
    saved = load_saved(out)
    null = bool(truth["null"])
    plan, bundle = _object(saved, AnalysisPlan), _object(saved, EvidenceBundle)
    snapshot = _object(saved, DatasetSnapshot)
    why_tests = _missing(saved, AnalysisPlan, EvidenceBundle)
    why_snapshot = _missing(saved, DatasetSnapshot)
    rows = _tested(truth, plan, bundle) if plan and bundle else []
    candidates = _candidates(truth, bundle) if bundle else []
    sections: dict[str, dict[str, Any]] = {
        "recall": _unproven(why_tests) if why_tests else _recall(rows, candidates, null),
        "false_discoveries": (
            _unproven(why_tests) if why_tests else _false_discoveries(rows, plan, bundle, null)
        ),
        "candidates": (
            _unproven(why_tests)
            if why_tests
            else {
                "status": "scored",
                "items": candidates,
                "false": _false_candidates(candidates, null),
            }
        ),
        "estimate_error": _unproven(why_tests) if why_tests else _estimate_error(rows, null),
        "hidden_errors": (
            _unproven(why_snapshot) if why_snapshot else _hidden_errors(snapshot, truth, plan)
        ),
    }
    return {
        "seed": truth["seed"],
        "null": null,
        **sections,
        "verdict": _verdict(sections, null),
        "provenance": provenance(Path(__file__), frozen, saved.run.get("commit")),
        "note": NOTE,
    }

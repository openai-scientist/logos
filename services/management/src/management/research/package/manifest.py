"""The package manifest: what the members are, what each hypothesis came to, who decided what,
and what stays open. Pure: plain dicts in, a dict out."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from logos_contract.artifacts import SettledPremise
from logos_contract.handoff_finding import ResearchFinding

from management.research.package.common import (
    BUNDLE,
    EXPLORATORY_LABEL,
    FILE_ROLES,
    LOCK,
    OBJECT_ROLES,
    PACKAGE_SCHEMA,
    PLAN,
    SNAPSHOT,
    as_dict,
    as_list,
    decision_records,
    freshness,
    get,
    is_number,
    main_id,
    main_result,
    main_verdict,
    plan_hypotheses,
    second_computation,
    sha256_of,
)
from management.research.package.data import unanswered_origin
from management.research.package.figures import shape_of
from management.research.package.finding import findings_of, settling_questions

#: The owner of a plan gap, by its kind; a kind not listed is the researcher's to answer.
_GAP_OWNERS = {
    "rival_not_adjusted": "next study",
    "rival_without_column": "next study",
    "adjustment_chosen": "researcher",
}
QUESTION_LEAD = {
    "researcher": "Will the researcher settle this: ",
    "data owner": "Can the data owner say more on this: ",
    "next study": "Can a next study settle this: ",
}

#: Who can answer a limit the snapshot recorded under one dimension of how well the columns fit
#: the question.
_FITNESS_OWNERS = {
    "measurement": "researcher",
    "generalisation": "data owner",
    "cluster": "data owner",
    "missing": "data owner",
    "positivity": "next study",
}


def _summary(objects: Mapping[str, Any], run_mode: str | None) -> list[dict[str, Any]]:
    bundle = get(objects, BUNDLE)
    rows = []
    for hypothesis in plan_hypotheses(objects):
        program = hypothesis.get("program") or {}
        rule = hypothesis.get("decision_rule") or {}
        main = main_id(hypothesis)
        verdict, result = main_verdict(bundle, main), main_result(bundle, main)
        estimate = result.get("estimate") or {}
        assessment = verdict.get("assessment") or {}
        outcome = as_list(program.get("outcome"))
        rows.append(
            {
                "hypothesis_id": hypothesis.get("id"),
                "statement": hypothesis.get("statement"),
                "exposure": as_list(program.get("exposure")),
                "outcome": as_list(program.get("outcome")),
                "family": program.get("family"),
                "covariates": as_list(program.get("covariates")),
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
                    "codes": as_list(assessment.get("codes")),
                },
                "next_step": verdict.get("next_step"),
                "freshness": freshness(verdict) if verdict else None,
                "second_computation": second_computation(result),
                **_practical(result, outcome),
                **_straight_line(bundle, hypothesis.get("id")),
                **({"label": EXPLORATORY_LABEL} if run_mode == "exploratory" else {}),
            }
        )
    return rows


#: What of each tree node the package keeps: where it sits, what it was, how it ended and its
#: one plain sentence. Estimates and diagnostics stay in the bundle, which is a member.
_TREE_NODE_KEYS = (
    "node_id",
    "parent_id",
    "stage",
    "kind",
    "hypothesis_id",
    "status",
    "reason_code",
    "line",
)


def _research_tree(objects: Mapping[str, Any]) -> dict[str, Any]:
    """The experiment tree the Execution bundle holds: the rows it read, how many nodes were
    tried and how each ended, the multiplicity across every test, and each node's line. Empty
    when the bundle holds no tree."""
    tree = as_dict(get(objects, BUNDLE).get("research_tree"))
    if not tree:
        return {}
    return {
        "rows": tree.get("rows"),
        "counts": tree.get("counts"),
        "multiplicity": tree.get("multiplicity"),
        "nodes": [
            {key: node.get(key) for key in _TREE_NODE_KEYS}
            for node in map(as_dict, as_list(tree.get("nodes")))
        ],
    }


def _practical(result: Mapping[str, Any], outcome: list[Any]) -> dict[str, Any]:
    """The change between two exposure levels of the practical scale, when the result holds
    one: the levels, the change and its interval."""
    scale = as_dict(result.get("practical_scale"))
    found = [c for c in as_list(scale.get("contrasts")) if is_number(as_dict(c).get("value"))]
    if not found:
        return {}
    pick = next((c for c in found if c.get("id") == "interquartile"), found[0])
    scale = result.get("practical_scale") or {}
    return {
        "practical_scale": {
            "exposure": scale.get("exposure"),
            "outcome": outcome,
            "metric": scale.get("metric"),
            "contrast": pick.get("label"),
            "from": pick.get("from"),
            "to": pick.get("to"),
            "change": pick.get("value"),
            "ci_low": pick.get("ci_low"),
            "ci_high": pick.get("ci_high"),
            **({"odds_ratio": pick["odds_ratio"]} if pick.get("odds_ratio") else {}),
        }
    }


def _straight_line(bundle: Mapping[str, Any], hid: Any) -> dict[str, Any]:
    """The result of the straight-line check of the exposure's shape, when the stage ran it."""
    check = (shape_of(bundle, hid).get("straight_line")) or {}
    if not check:
        return {}
    return {
        "straight_line_check": {
            "departs": check.get("departs"),
            "squared_coefficient": check.get("squared_coefficient"),
            "p_value": check.get("p_value"),
            "alpha": check.get("alpha"),
        }
    }


def _records(objects: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Each decision record of the run as the manifest lists it: who, what, why and its status."""
    return [
        {
            "kind": "record",
            "by": r.by,
            "record_kind": r.kind,
            **r.model_dump(mode="json", exclude={"kind", "by"}),
        }
        for r in decision_records(objects)
    ]


def _decisions(objects: Mapping[str, Any], open_seal: bool = False) -> list[dict[str, Any]]:
    plan, lock, bundle = get(objects, PLAN), get(objects, LOCK), get(objects, BUNDLE)
    # the records the objects carry first; the plan and the bundle carry none yet, so their
    # decisions are read from their own fields
    found: list[dict[str, Any]] = _records(objects)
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
        for item in as_list(entry.get("code_decided")):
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
    for entry in as_list(bundle.get("envelope_log")):
        if entry.get("kind") == "unseal":
            found.append(
                {
                    "kind": "unseal",
                    "by": entry.get("approved_by"),
                    "at": entry.get("unsealed_at"),
                    # the run's stored seal says whether anything was sealed; who approved the
                    # unseal does not
                    "open_seal": open_seal,
                    "detail": f"{len(as_list(entry.get('entries')))} "
                    + (
                        "results, open with no unseal step"
                        if open_seal
                        else "sealed results opened"
                    ),
                }
            )
    for item in [
        *as_list(bundle.get("claim_rejections")),
        *as_list(bundle.get("claim_acceptances")),
    ]:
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


def _fitness_owners(snapshot: Mapping[str, Any]) -> dict[str, str]:
    """The owner of each limit the snapshot states word for word under a dimension of its pair
    fitness; a limit stated nowhere else keeps the owner of its source."""
    found: dict[str, str] = {}
    for pair in as_list(snapshot.get("pair_fitness")):
        for dimension, owner in _FITNESS_OWNERS.items():
            reason = (pair.get(dimension) or {}).get("reason")
            if reason:
                found[str(reason)] = owner
    return found


def _selections(findings: Mapping[str, ResearchFinding]) -> list[dict[str, Any]]:
    """The researcher's selection in force of each finding, as a decision record of the
    manifest: from the run, or from the order they settled on the file in another run."""
    return [
        {
            "kind": "record",
            "by": f.selection.by,
            "record_kind": f.selection.kind,
            **f.selection.model_dump(mode="json", exclude={"kind", "by"}),
        }
        for f in findings.values()
        if f.selection is not None
    ]


def _open_questions(
    objects: Mapping[str, Any], findings: Mapping[str, ResearchFinding]
) -> list[dict[str, str]]:
    snapshot, plan, bundle = get(objects, SNAPSHOT), get(objects, PLAN), get(objects, BUNDLE)
    # the limits of the table as the findings re-evaluated them against the plan: a limit that a
    # later record settled is no question; the snapshot's raw texts stand only when no finding
    # exists to re-evaluate them
    table_limits = (
        list(
            dict.fromkeys(
                x.text for f in findings.values() for x in f.limits if x.source == "table"
            )
        )
        if findings
        else [str(text) for text in as_list(snapshot.get("table_limits"))]
    )
    asked: list[tuple[str, str, str]] = [
        (text, "data owner", "snapshot.table_limits") for text in table_limits
    ]
    asked += [
        (
            str(gap.get("text")),
            _GAP_OWNERS.get(str(gap.get("kind")), "researcher"),
            "plan.open_gaps",
        )
        for gap in as_list(plan.get("open_gaps"))
    ]
    for hypothesis_id, entry in sorted((plan.get("robustness") or {}).items()):
        decisive = getattr(findings.get(hypothesis_id), "decisive", None)
        # a column the finding asks is asked once, there; once selected, it is not open at all
        asked_once = set(decisive.columns) if decisive else set()
        for column in as_list(entry.get("timing_unconfirmed")):
            if column in asked_once:
                continue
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
            for note in as_list(entry.get("notes"))
        ]
    asked += [
        (
            f"origin of the data, {part}: not stated by the researcher",
            "researcher",
            "snapshot.origin",
        )
        for part in unanswered_origin(snapshot)
    ]
    for finding in findings.values():
        if finding.decisive is not None and finding.selection is None:
            asked.append(
                (f"{finding.hypothesis_id}: {finding.decisive.question}", "researcher", "finding")
            )
        asked += [
            (found["text"], found["owner"], "interpretation.rests_on")
            for found in settling_questions(finding, bundle)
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
            {"question": QUESTION_LEAD[owner] + text, "owner": owner, "source": source}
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
        for s in as_list(get(objects, SNAPSHOT).get("sources"))
    ]


def _role(path: str, schema: str | None) -> str:
    if schema in OBJECT_ROLES:
        return "core"
    if schema in FILE_ROLES:
        return FILE_ROLES[schema]
    return "report" if path.endswith(".md") else "other"


def manifest(
    objects: Mapping[str, Any],
    files: Sequence[Mapping[str, Any]],
    *,
    generated_at: str | None = None,
    answers: Sequence[Mapping[str, Any]] = (),
    premises: Sequence[SettledPremise] = (),
    run_mode: str | None = None,
    limits: Sequence[Mapping[str, Any]] = (),
    open_seal: bool = False,
) -> dict[str, Any]:
    """The package manifest. ``objects`` are the parsed member objects by schema id; ``files``
    describe every member (``path``, ``schema``, ``sha256``, ``size_bytes``, ``media_type``).
    The findings carry the selection in force (``findings_of`` with the run's ``answers`` and the
    researcher's ``premises``), so a selection changes the decisions, the open questions and the
    hash. ``package_hash`` covers everything but ``generated_at``, so two builds of one evidence
    and one set of the researcher's answers agree. ``limits`` are the rows each accepted stage
    stated for itself (``StatedLimit`` dumps); the manifest lists them when there are any.
    A package of an exploratory run carries ``EXPLORATORY_LABEL`` on itself and on every
    claim of its summary."""
    findings = findings_of(objects, answers, premises)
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
        **({"label": EXPLORATORY_LABEL} if run_mode == "exploratory" else {}),
        "schema": PACKAGE_SCHEMA,
        "pinned": pinned,
        "files": members,
        "inputs": _inputs(objects),
        **({"run_mode": run_mode} if run_mode else {}),
        "summary": _summary(objects, run_mode),
        **({"research_tree": tree} if (tree := _research_tree(objects)) else {}),
        "decisions": [*_decisions(objects, open_seal), *_selections(findings)],
        "open_questions": _open_questions(objects, findings),
        **({"stated_limits": [dict(x) for x in limits]} if limits else {}),
    }
    return {
        **body,
        "package_hash": sha256_of(body),
        **({"generated_at": generated_at} if generated_at else {}),
    }

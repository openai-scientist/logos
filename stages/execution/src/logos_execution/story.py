"""The story of the stage: the verdict of each hypothesis with its estimate, its grade, its
computation, the limits that bear on its claim and the notes that do not, the certainty cell, the
numbers of every other specification of each hypothesis and the margin its plan set, Table 1 and
the candidates with their tier. Code builds it from the objects the judging steps saved.
Before the unseal there is no verdict and no estimate in the workspace, so the story then holds
the decisions and nothing else."""

from __future__ import annotations

import logging
import re
from typing import Any

from logos_analysis.verdict import direction_of
from logos_contract.artifacts import IndexedExperiment, StageStory, Validity
from logos_engine.harness import StoryBuilder, Workspace, analysis_name

from logos_execution import branches, explore, handoff, programs, tree
from logos_execution.names import ENGINE_KEY
from logos_execution.report import rerun_code
from logos_execution.report.judge import metric_mismatch
from logos_execution.report.replication_code import replay_command
from logos_execution.workspace import (
    base_seed,
    hypothesis_of,
    limits_of,
    listing,
    lock_of,
    mapping,
    plan_of,
    sealed,
    snapshot_of,
)

logger = logging.getLogger(__name__)

STEPS = (
    ("explore", "Research tree"),
    ("results", "Findings and results"),
    ("diagnostics", "Diagnostics"),
    ("robustness", "Robustness"),
    ("verify", "Independent verification"),
    ("code", "Code of the analyses"),
    ("sample", "The sample"),
    ("candidates", "Later candidates"),
)
#: Where a line of the decision log stands, by a part of its action name.
_DECISION_STEPS = {
    "explore": "explore",
    "look": "explore",
    "unseal": "results",
    "claim": "results",
    "finding": "results",
    "interpret": "results",
    "verify": "verify",
    "recompute": "verify",
    "candidate": "candidates",
}

#: The kind of validity a reason of the grade limits, by the words the reason starts with. A reason
#: that starts with none of them limits the statistical conclusion.
_REASON_KIND = (
    ("observational data", Validity.internal),
    ("unconfirmed timing label", Validity.internal),
    ("inconsistent", Validity.internal),
    ("missing-data sensitivity", Validity.internal),
    ("the negative control", Validity.internal),
)
_ESTIMATE_FIELDS = ("value", "ci_low", "ci_high", "p_value", "n_used")


_SCALED = frozenset({"value", "ci_low", "ci_high", "ci90_low", "ci90_high", "se"})


def _unit(estimate: dict[str, Any], field: str) -> str:
    """The scale of an estimate's number, as the result states it (``log_odds_ratio``, ...), so a
    reading cannot pass a coefficient off as a change in the outcome itself."""
    return str(estimate.get("metric") or "") if field in _SCALED else ""


def _marginal_unit(marginal: dict[str, Any], field: str) -> str:
    if field not in _SCALED:
        return ""
    return f"average marginal effect ({marginal.get('kind') or 'change'}), on the probability scale"


def _kind(reason: str) -> Validity:
    return next(
        (kind for start, kind in _REASON_KIND if reason.startswith(start)),
        Validity.statistical_conclusion,
    )


def _verdict(b: StoryBuilder, verdict: dict[str, Any], grade: dict[str, Any], result: dict) -> None:
    hid = verdict["hypothesis_id"]
    source = f"verdict:{verdict['experiment_id']}"
    p = f"v.{hid}"
    name = b.fact(f"{p}.id", hid, f"hypothesis:{hid}")
    b.fact(f"{p}.verdict", verdict["verdict"], source)
    if cell := verdict.get("certainty_cell"):
        b.fact(f"{p}.certainty_cell", cell, source)
    if estimate := result.get("estimate"):
        for field in _ESTIMATE_FIELDS:
            b.fact(f"{p}.{field}", estimate.get(field), source, unit=_unit(estimate, field))
    if grade:
        b.fact(f"{p}.grade", grade["grade"], source)
        if computation := grade.get("computation"):
            b.fact(f"{p}.computation", computation, source)
        for i, reason in enumerate(grade["reasons"]):
            mark = b.fact(f"{p}.grade_reason.r{i}", reason, source)
            b.limitation(
                _kind(reason), f"A limit that bears on the claim of {name}: {mark}", source
            )
        for i, note in enumerate(grade.get("notes") or []):
            mark = b.fact(f"{p}.grade_note.n{i}", note, source)
            b.limitation(_kind(note), f"A limit of {name} that leaves its claim: {mark}", source)


#: Parts of a result that are not numbers a reader quotes: the second computation repeats the
#: estimate, the diagnostics are checks, ``planned`` repeats the main result.
_NOT_QUOTED = frozenset({"second_path", "diagnostics", "planned", "program", "rival", "fields"})
_KEY_PART = re.compile(r"[A-Za-z0-9_:-]+")
_DEPTH = 3


def _numbers(value: dict[str, Any], depth: int = _DEPTH):
    """Each number of ``value`` with its dotted path, through nested objects (not lists), so a fact
    a result gains later is quotable without this code naming it."""
    for key, item in value.items():
        if key in _NOT_QUOTED or not _KEY_PART.fullmatch(str(key)):
            continue
        if isinstance(item, bool):
            continue
        if isinstance(item, int | float):
            yield str(key), item
        elif isinstance(item, dict) and depth > 1:
            for path, number in _numbers(item, depth - 1):
                yield f"{key}.{path}", number


def _specifications(b: StoryBuilder, ws: Workspace, main_ids: set[str]) -> None:
    """The numbers of every specification of a hypothesis, under ``v.<hid>.r.<id>``: its forks,
    sensitivity analyses, replications and the tests run after the unseal, and every number of
    the main result beyond its estimate, which ``_verdict`` names already. A text after the
    unseal quotes them by their marks; the margin the plan set is ``v.<hid>.margin``."""
    for hypothesis in plan_of(ws).hypotheses:
        rule = hypothesis.get("decision_rule") or {}
        if isinstance(rule.get("sesoi"), int | float):
            b.fact(
                f"v.{hypothesis['id']}.margin",
                rule["sesoi"],
                f"plan:{hypothesis['id']}",
                unit=str(rule.get("sesoi_unit") or ""),
            )
            # who set the margin, so a text never calls an agent's proposal the researcher's
            by = str(rule.get("sesoi_set_by") or "")
            b.fact(
                f"v.{hypothesis['id']}.margin_set_by",
                "the researcher"
                if by == "researcher" and not rule.get("sesoi_unconfirmed")
                else "the agent, as a proposal the researcher did not confirm"
                if by == "agent"
                else by or "not recorded",
                f"plan:{hypothesis['id']}",
            )
    tests = [*listing(ws, "rival_tests"), *listing(ws, "post_hoc")]
    entries = [*handoff.all_results(ws).values(), *tests]
    for entry in entries:
        hid, rid = entry.get("hypothesis_id"), entry.get("id") or entry.get("experiment_id")
        if not hid or not rid or not _KEY_PART.fullmatch(str(rid).replace(".", "")):
            continue
        own = {k: v for k, v in entry.items() if not (rid in main_ids and k == "estimate")}
        for path, number in _numbers(own):
            head, _, field = path.rpartition(".")
            unit = ""
            if head == "estimate" and isinstance(entry.get("estimate"), dict):
                unit = _unit(entry["estimate"], field)
            elif head == "marginal_effect" and isinstance(entry.get("marginal_effect"), dict):
                unit = _marginal_unit(entry["marginal_effect"], field)
            b.fact(f"v.{hid}.r.{rid}.{path}", number, f"result:{rid}", unit=unit)
        # the refit without each covariate is a list, which ``_numbers`` leaves out
        without = (entry.get("unmeasured_confounding") or {}).get("without") or {}
        for i, fit in enumerate(without.get("fits") or []):
            for field in ("value", "ci_low", "ci_high"):
                if isinstance(fit, dict) and isinstance(fit.get(field), int | float):
                    unit = _unit(entry.get("estimate") or {}, field)
                    key = f"v.{hid}.r.{rid}.without.w{i}.{field}"
                    b.fact(key, fit[field], f"result:{rid}", unit=unit)
    for hid, found in mapping(ws, "evalues").items():
        if isinstance(found, dict):
            for path, number in _numbers(found):
                b.fact(f"v.{hid}.evalue.{path}", number, f"evalue:{hid}")


def _words(value: Any) -> str:
    return "" if value is None else str(value).replace("_", " ")


def _number(value: Any) -> Any:
    """A number of Table 1, which is kept as its size and its sign."""
    if isinstance(value, dict) and "abs" in value:
        return -value["abs"] if value.get("negative") else value["abs"]
    return value


def _group_table(b: StoryBuilder, hid: str, table: dict[str, Any], label: str) -> None:
    rows = []
    for group in table.get("groups") or []:
        for column in group.get("columns") or []:
            q = {k: _number(v) for k, v in (column.get("quantiles") or {}).items()}
            head = [group.get("label"), column.get("column"), _words(column.get("role"))]
            if column.get("kind") == "numeric":
                mean, sd = _number(column.get("mean")), _number(column.get("sd"))
                rows.append(
                    [*head, "", column.get("n"), mean, sd, q.get("median"), q.get("p25"),
                     q.get("p75")]
                )  # fmt: skip
            rows += [
                [*head, level.get("label"), level.get("count"), level.get("share"), None, None,
                 None, None]
                for level in column.get("levels") or []
            ]  # fmt: skip
    b.table(
        f"table_one.{hid}",
        f"The rows analysed for {{{{v.{hid}.id}}}}, by exposure group",
        ["group", "column", "role", "level", "rows", "mean or share", "sd", "median",
         "lower quartile", "upper quartile"],
        rows,
        rows_label=label,
        sources=[f"table_one:{hid}"],
    )  # fmt: skip


def _references(rule: dict[str, Any], hid: str, estimate: dict[str, Any]) -> list[dict[str, Any]]:
    """The lines an estimate is read against, from the locked rule of its hypothesis: the value of
    no effect and the smallest effect of interest on the predicted side. None for an estimate on
    another scale than the rule's."""
    if not rule or metric_mismatch(estimate, rule):
        return []
    null = rule.get("null_value")
    null = null if isinstance(null, int | float) else 0.0
    source = f"locked decision rule of {hid}"
    found = [{"axis": "x", "value": null, "label": "no effect", "source": source}]
    if isinstance(margin := rule.get("sesoi"), int | float):
        direction = direction_of(rule)
        sides = [margin] if direction == ">0" else [-margin] if direction == "<0" else []
        sides = sides or [-margin, margin]
        found += [
            {
                "axis": "x",
                "value": null + side,
                "label": "smallest effect of interest",
                "source": str(rule.get("sesoi_source") or source),
            }
            for side in sides
        ]
    return found


#: What a row of the robustness plot is, by the kind of its run.
_ROLES = {
    "fork": "fork",
    "replication": "fork",
    "post_hoc": "post hoc",
    "negative_control": "negative control",
    "missing_data_sensitivity": "sensitivity",
    "freedman_lane": "sensitivity",
    "data_doubt_fork": "sensitivity",
}


def _results(b: StoryBuilder, bundle: Any, label: str, plan: Any) -> None:
    """The finding cards, the effect plot, the statistical tables, the checks, the robustness runs
    and the second computation, from the evidence bundle."""
    wire = bundle.model_dump(mode="json")
    b.at("results")
    cards = []
    for found in wire.get("findings") or []:
        reading = (found.get("reading") or {}).get("answer") or {}
        cards.append(
            [
                found.get("hypothesis_id"),
                found.get("question"),
                _words(found.get("claim_kind")),
                _words(found.get("claim")),
                reading.get("text") or found.get("reading_missing"),
                [limit.get("text") for limit in found.get("limits") or []],
            ]
        )
        b.evidence(str(found.get("hypothesis_id")), reading.get("refs") or [])
    b.table(
        "finding_cards",
        "Each finding, the claim it reaches and its limits",
        ["hypothesis", "question", "relation", "claim", "reading", "limits"],
        cards,
        rows_label=label,
        sources=["bundle.findings"],
    )
    computed = wire.get("confirmatory_results") or []
    effects = []
    for result in computed:
        e = result.get("estimate") or {}
        effects.append(
            [
                analysis_name(result.get("experiment_id")),
                _words(e.get("metric")),
                e.get("value"),
                e.get("ci_low"),
                e.get("ci_high"),
                e.get("p_value"),
                e.get("n_used"),
            ]
        )
    b.table(
        "estimates",
        "The estimates of the planned analyses",
        ["analysis", "measure", "estimate", "lower", "upper", "p", "rows"],
        effects,
        rows_label=label,
        sources=["bundle.confirmatory_results"],
    )
    rules = {
        h["program"]["experiment_id"]: (h["id"], h.get("decision_rule") or {})
        for h in plan.hypotheses
    }
    for i, (name, metric, value, low, high, _, _) in enumerate(effects):
        if value is not None:
            hid, rule = rules.get(computed[i].get("experiment_id"), ("", {}))
            b.figure(
                "effect",
                {"analysis": i},
                "The estimate of a planned analysis with its interval",
                chart="interval",
                rows=[{"label": name, "value": value, "low": low, "high": high, "role": "locked"}],
                unit=metric,
                rows_label=label,
                sources=[str(computed[i].get("experiment_id"))],
                references=_references(rule, hid, computed[i].get("estimate") or {}),
            )
    b.table(
        "verdicts",
        "The statistical verdict of each analysis, beside whether it ran",
        ["analysis", "ran", "verdict", "p", "adjusted p", "alpha", "claim ceiling", "statement"],
        [
            [
                analysis_name(v.get("experiment_id")),
                _words((v.get("execution_status") or {}).get("state")),
                _words(v.get("verdict")),
                v.get("p"),
                v.get("p_adjusted"),
                v.get("alpha"),
                _words(v.get("claim_ceiling")),
                v.get("statement"),
            ]
            for v in wire.get("verdicts") or []
        ],
        rows_label=label,
        sources=["bundle.verdicts"],
    )
    b.at("diagnostics")
    b.table(
        "diagnostics",
        "The checks of each analysis",
        ["analysis", "check", "value", "reading", "what it measures"],
        [
            [
                analysis_name(d.get("experiment_id")),
                _words(d.get("check")),
                d.get("value"),
                "bad" if d.get("bad") else "fine",
                d.get("measures"),
            ]
            for d in wire.get("diagnostics") or []
        ],
        rows_label=label,
        sources=["bundle.diagnostics"],
    )
    b.at("robustness")
    runs = []
    for r in wire.get("robustness") or []:
        e = r.get("estimate") or {}
        runs.append(
            [
                analysis_name(r.get("experiment_id")),
                _words(r.get("kind")),
                e.get("value"),
                e.get("ci_low"),
                e.get("ci_high"),
                e.get("n_used"),
                _words(r.get("verdict")),
            ]
        )
    b.table(
        "robustness",
        "The other specifications, run beside the planned one",
        ["analysis", "kind", "estimate", "lower", "upper", "rows", "verdict"],
        runs,
        rows_label=label,
        sources=["bundle.robustness"],
    )
    drawn = [
        (r, _ROLES.get(str(raw.get("kind")), "fork"))
        for r, raw in zip(runs, wire.get("robustness") or [], strict=True)
        if r[2] is not None
    ]
    if drawn:
        b.figure(
            "robustness",
            {"specifications": len(drawn)},
            "The estimate of each other specification with its interval",
            id="robustness_plot",
            chart="interval",
            rows=[
                {"label": r[0], "value": r[2], "low": r[3], "high": r[4], "role": role}
                for r, role in drawn
            ],
            rows_label=label,
            sources=["bundle.robustness"],
        )
    b.at("verify")
    b.table(
        "second_computation",
        "Each number of the planned analyses beside the second computation of it",
        ["analysis", "number", "published", "recomputed", "result"],
        [
            [
                analysis_name(result.get("experiment_id")),
                _words(f.get("field")),
                f.get("published"),
                f.get("recomputed"),
                _words(f.get("status")),
            ]
            for result in computed
            for f in (result.get("second_path") or {}).get("fields") or []
        ],
        rows_label=label,
        sources=["bundle.confirmatory_results"],
    )
    b.table(
        "replays",
        "Whether running each released analysis again gave the same answer",
        ["analysis", "same answer"],
        [
            [analysis_name(e.get("entry_id")), "yes" if e.get("equal") else "no"]
            for e in (wire.get("replicator_report") or {}).get("entries") or []
        ],
        sources=["bundle.replicator_report"],
    )


def _explored(b: StoryBuilder, tree: dict[str, Any] | None) -> None:
    """The search on the exploration rows that chose what was confirmed."""
    if not tree:
        return
    b.at("explore")
    for contrast in tree.get("contrasts") or []:
        hid = contrast.get("hypothesis_id")
        rows = []
        for node in contrast.get("nodes") or []:
            dropped, added = node.get("covariates_dropped"), node.get("covariates_added")
            changed = [f"without {c}" for c in dropped or []] + [f"with {c}" for c in added or []]
            label = _words(node.get("fork")) or ", ".join(changed) or "the planned columns"
            rows.append(
                {
                    "label": f"{hid}: {label}",
                    "value": node.get("estimate"),
                    "low": node.get("ci_low"),
                    "high": node.get("ci_high"),
                }
            )
        if rows:
            b.figure(
                "research_tree",
                {"hypothesis": hid},
                "The estimates of the search on the exploration rows",
                chart="interval",
                rows=rows,
                unit=_words(contrast.get("metric")),
                rows_label="exploration",
                sources=["research_tree"],
            )


def _rerun(ws: Workspace, data: str) -> str | None:
    """The script that runs the analyses again: the locked programs that gave an estimate and the
    registry programs of the search, as they ran. An analysis the agent's own code computed ran
    in the sandbox, so the script names it and does not run it. None when nothing can be run."""
    plan, seed = plan_of(ws), base_seed(lock_of(ws))
    results = handoff.all_results(ws)
    merge = branches.separation_rows(plan)
    runs: list[dict[str, Any]] = []
    not_run: list[dict[str, str]] = []
    for slot in programs.slots(plan):
        estimate = (results.get(slot.entry_id) or {}).get("estimate")
        if slot.kind not in (programs.MAIN, programs.FORK) or not estimate:
            continue
        program = branches.merged(
            ws, slot.program["experiment_id"], IndexedExperiment.model_validate(slot.program)
        )
        runs.append(
            {
                "id": slot.entry_id,
                "hypothesis_id": slot.hypothesis_id,
                "program": program.model_dump(mode="json", by_alias=True),
                "seed": seed + slot.index,
                "rows": "locked",
                "kind": slot.kind,
                "merge_rare_below": merge,
                "published": rerun_code.published_of(estimate),
            }
        )
    searched = tree.state(ws)
    for node in searched["nodes"]:
        if not node.get("ok") or not node.get("estimate"):
            continue
        if node.get("approach") != "registry":
            not_run.append(
                {"id": str(node["node_id"]), "reason": "its own code ran in the sandbox"}
            )
            continue
        hypothesis = hypothesis_of(plan, node["hypothesis_id"]) or {}
        runs.append(
            {
                "id": str(node["node_id"]),
                "hypothesis_id": node["hypothesis_id"],
                "program": node.get("program") or hypothesis.get("program"),
                "seed": explore._seed(str(node["node_id"])),
                "rows": searched["rows"]["part"],
                "kind": programs.FORK,
                "merge_rare_below": None,
                "published": rerun_code.published_of(node["estimate"]),
            }
        )
    if not runs:
        return None
    limits = limits_of(ws)
    return rerun_code.rerun_script(data, runs, not_run, limits.min_cell, limits.permutation_k)


def _code(b: StoryBuilder, ws: Workspace) -> None:
    """The script that runs the analyses again, the command that replays the locked estimates and
    the code the agent wrote for an analysis."""
    b.at("code")
    sources = snapshot_of(ws).sources
    data = str((sources[0] if sources else {}).get("filename") or "your_table.csv")
    if script := _rerun(ws, data):
        b.code(
            "rerun",
            "Running the analyses again on your copy of the data",
            rerun_code.RERUN_FILE,
            script,
            "that the locked programs and the registry programs of the search give the published "
            "numbers with the pipeline's own code; it needs your copy of the data, the LOGOS "
            "packages and the snapshot and plan of the research package",
        )
    b.code(
        "replay",
        "Replaying the locked estimates with the second computation",
        "replay.sh",
        replay_command(data),
        "the locked estimates, computed again by code that shares nothing with the pipeline; it "
        "needs your copy of the data and the objects of the research package",
        language="shell",
    )
    for hypothesis in plan_of(ws).hypotheses:
        for chosen in hypothesis.get("chosen_analyses") or []:
            if written := (chosen.get("method") or {}).get("code"):
                b.code(
                    "analysis",
                    "The code the assistant wrote for an analysis of the plan",
                    "analysis.py",
                    str(written),
                    "an analysis chosen in the plan, on the rows the run released",
                )


def _table_one(b: StoryBuilder, record: dict[str, Any], label: str) -> None:
    b.at("sample")
    for hid, table in sorted((record.get("hypotheses") or {}).items()):
        source = f"table_one:{hid}"
        name = b.fact(f"v.{hid}.id", hid, f"hypothesis:{hid}")
        for i, group in enumerate(table.get("groups") or []):
            b.fact(f"table_one.{hid}.g{i}.n", group["n"], source, unit="rows")
        b.fact(f"table_one.{hid}.suppressed", table.get("suppressed"), source, unit="groups")
        b.figure(
            "table_one",
            {"hypothesis": hid, **table},
            f"Rows in each exposure group of the analysis of {name}",
            chart="bar",
            rows=[
                {"label": str(g.get("label")), "value": g.get("n")}
                for g in table.get("groups") or []
            ],
            unit="rows",
            rows_label=label,
            sources=[f"table_one:{hid}"],
        )
        _group_table(b, hid, table, label)


def build_story(ws: Workspace) -> StageStory:
    b = StoryBuilder(ENGINE_KEY, ws, STEPS, _DECISION_STEPS)
    plan = plan_of(ws)
    mains = {h["program"]["experiment_id"] for h in plan.hypotheses}
    grades, results = mapping(ws, "grades"), handoff.all_results(ws)
    #: The rows the planned analyses read.
    label = "exploration" if plan.row_mode == "explore" else "confirmation"
    b.at("results")
    for verdict in listing(ws, "verdicts"):
        if verdict["experiment_id"] in mains:
            _verdict(
                b,
                verdict,
                grades.get(verdict["experiment_id"], {}),
                results.get(verdict["experiment_id"]) or {},
            )
    if not sealed(ws):
        # nothing below reads or states a confirmatory number before the unseal
        b.at("robustness")
        _specifications(b, ws, mains)
        try:
            bundle = handoff.build_bundle(ws)
        except Exception:  # noqa: BLE001  # a story of an unfinished stage holds what it can
            logger.info("the story is built without the evidence bundle", exc_info=True)
        else:
            _results(b, bundle, label, plan)
            _explored(b, bundle.model_dump(mode="json").get("research_tree"))
        _code(b, ws)

    if record := ws.get("table_one"):
        _table_one(b, record, label)
        for i, gap in enumerate(record.get("gaps") or []):
            mark = b.fact(f"table_one.gap.g{i}", gap, "table_one")
            b.limitation(
                Validity.external,
                f"The table of the sample's characteristics is missing a part: {mark}",
                "table_one",
            )

    b.at("candidates")
    found, _ = handoff.candidates_of(ws)
    rows = []
    for i, candidate in enumerate(found):
        source = f"candidate:{candidate.details['experiment_id']}"
        b.fact(f"candidate.c{i}.id", candidate.details["experiment_id"], source)
        b.fact(f"candidate.c{i}.tier", candidate.confirmation_tier.value, source)
        b.fact(f"candidate.c{i}.p_adjusted", candidate.details["p_adjusted"], source)
        rows.append(
            {
                "id": candidate.details["experiment_id"],
                "hypothesis_id": candidate.details["hypothesis_id"],
                "claim_key": candidate.claim_key,
                "tier": candidate.confirmation_tier.value,
                "estimate": candidate.details["result"]["estimate"],
                "p_adjusted": candidate.details["p_adjusted"],
            }
        )
    if rows:
        b.figure(
            "candidates",
            {"candidates": rows},
            "Candidates found after the unseal, with the tier each one earned",
            chart="table",
            rows=[
                {
                    "analysis": analysis_name(r["id"]),
                    "tier": _words(r["tier"]),
                    "estimate": (r["estimate"] or {}).get("value"),
                    "adjusted p": r["p_adjusted"],
                }
                for r in rows
            ],
            rows_label=label,
            sources=["candidates"],
        )
    return b.build()

"""The one place the session of the Engineer ends in published files.

Every way the session stops comes here with what really happened (``SessionEnd``): the agent
finished (``done``), said it cannot go on (``cannot``) or left work open (``open``), the stage cap
or its time ran out, the agent stopped for want of progress, or the model calls failed. Each is
stored in the workspace (``session_end``), so the files and the report read the same state, and
each but ``done`` is a stated gap of the package. A part that cannot be built is a gap of its own;
the bundle alone, which every hand-off needs, is not left out.

The stage builds its files here by the functions of ``handoff.py`` and ``report/``; the round's
variant (``explore.py``) is chosen by ``explore.output_for``. This is the single call site of that
assembly."""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass
from typing import Any

from logos_contract.artifacts import STATED_LIMITS_FILE, StatedLimit
from logos_contract.handoff_decisions import Decision
from logos_engine import RunContext, StepResult
from logos_engine.decisions import of_workspace
from logos_engine.harness import Actor, Workspace

from logos_execution import explore, handoff, live_events, names, prelude, story, tree
from logos_execution.report import result_package
from logos_execution.tools.acceptance import REJECTED, open_hypotheses
from logos_execution.tools.unseal import UNSEAL_DECLINED
from logos_execution.workspace import listing, mapping, put, sealed

logger = logging.getLogger(__name__)

KEY = "session_end"
#: How a session ends: the agent's own word, then what stopped it.
DONE, CANNOT, OPEN = "done", "cannot", "open"
BUDGET, TIME, NO_PROGRESS, ERROR = "budget", "time", "no_progress", "error"

_SAID = {
    DONE: "",
    CANNOT: "the Engineer could not go on: {note}",
    OPEN: "the Engineer left work open: {note}",
    BUDGET: "the stage's token cap was spent before the Engineer finished",
    TIME: "the Engineer's time for the session was spent before it finished",
    NO_PROGRESS: "the Engineer stopped for want of progress: {note}",
    ERROR: "the session ended on an error: {note}",
}


@dataclass(frozen=True)
class SessionEnd:
    reason: str
    note: str = ""
    #: ``run_agent``'s own stop (finished, tokens, time, error, rejected, no_progress).
    stopped: str = "finished"


def _gaps(ws: Workspace) -> list[str]:
    return [*prelude.blind_gaps(ws), *result_package.package_gaps(ws)]


#: (file, schema, build) of every output but the primary: a round that explores builds its own.
OUTPUTS = [
    (
        names.RECORDS_FILE,
        names.RECORDS,
        explore.output_for(handoff.build_records, explore.build_records),
    ),
    (
        names.RESULTS_FILE,
        names.RESULTS,
        explore.output_for(handoff.build_results_md, explore.build_results_md),
    ),
    (
        names.FINDING_FILE,
        names.FINDING,
        explore.output_for(handoff.build_finding_md, explore.build_finding_md),
    ),
    (names.STORY_FILE, names.STORY, explore.output_for(story.build_story)),
    (explore.TREE_FILE, explore.TREE_SCHEMA, explore.tree_json),
    (explore.TREE_MD_FILE, explore.TREE_MD_SCHEMA, explore.tree_markdown),
]
PRIMARY = (names.BUNDLE_FILE, names.BUNDLE, explore.build_bundle)


def output_schemas() -> dict[str, str]:
    return {
        PRIMARY[0]: PRIMARY[1],
        **{name: schema for name, schema, _ in OUTPUTS},
        names.TRACE_FILE: names.TRACE,
        result_package.PACKAGE_FILE: result_package.PACKAGE_SCHEMA,
    }


def _body(built: Any) -> Any:
    return built.model_dump(mode="json") if hasattr(built, "model_dump") else built


def session_gaps(end: SessionEnd) -> list[str]:
    said = _SAID[end.reason].format(note=end.note.strip() or "no reason given")
    return [said] if said else []


def open_claims(ws: Workspace) -> list[str]:
    """The final claims the researcher has not accepted: the verdict and the assessment stand as
    code computed them, and the package says the claim is still open."""
    if sealed(ws) or ws.get("blind_end") or tree.explore_round(ws) or ws.get("verdicts") is None:
        return []
    rejected = {r["hypothesis_id"]: r["teach_back"] for r in listing(ws, REJECTED)}
    found = []
    for hid in open_hypotheses(ws):
        if hid not in rejected:
            said = "is not accepted by the researcher; it stays open"
            found.append(f"the final claim of {hid} {said}")
            continue
        words = " ".join(rejected[hid].split())
        said = f' and wrote: "{words}"' if words else ""
        found.append(f"the researcher rejected the final claim of {hid}{said}; it stays open")
    return found


def kept_blocking_points(records: list[Decision]) -> list[StatedLimit]:
    """The points this stage's review called blocking that the agent answered by keeping its
    record: the run goes on, and the package says the review did not clear them."""
    return [
        StatedLimit(
            stage=names.ENGINE_KEY,
            item="review",
            label="the review",
            reason=f"a blocking review point was kept by the agent: {' '.join(c.issue.split())}",
        )
        for r in records
        for c in r.challenges
        if c.stage == names.ENGINE_KEY and c.severity == "blocking" and c.state == "kept"
    ]


def assemble(ctx: RunContext, ws: Workspace, end: SessionEnd) -> StepResult:
    """Write the files of the package from the workspace as it stands and return the gaps."""
    put(ws, KEY, asdict(end), Actor.code)
    stated = session_gaps(end)
    if stated:
        ws.put(result_package.STOP, {"kind": end.reason, "reason": stated[0]}, Actor.code)
    gaps = [*stated, *open_claims(ws)]
    limits = [
        StatedLimit(stage=names.ENGINE_KEY, item="session", label="the session", reason=gap)
        for gap in gaps
    ]
    limits += kept_blocking_points(of_workspace(ws))
    if sealed(ws) and (words := ws.get(UNSEAL_DECLINED)):
        limits.append(
            StatedLimit(
                stage=names.ENGINE_KEY,
                item="unseal",
                label="opening the results",
                reason=f'the researcher did not open the results and said: "{words}"',
            )
        )
    ctx.write(STATED_LIMITS_FILE, [x.model_dump(mode="json") for x in limits])
    name, _, build = PRIMARY
    body = _body(build(ws))
    ctx.write(name, body)
    live_events.after_output(ws, name, body)
    for out_name, _, build in OUTPUTS:
        try:
            built = build(ws)
        except Exception as error:  # noqa: BLE001  # one part that fails is a gap, not the package
            logger.exception("output %s was not made", out_name)
            gaps.append(f"{out_name} was not made ({type(error).__name__}: {error})")
            continue
        if built is not None:
            body = _body(built)
            ctx.write(out_name, body)
            live_events.after_output(ws, out_name, body)
    if not tree.explore_round(ws) or not mapping(ws, "finding_choice").get("chosen"):
        # the package is built last: it lists the files written before it and points at the trace.
        # An explore round whose researcher chose findings hands over none: the round that tests
        # them makes it. An explore round that chose none ends with this one, every analysis in it
        # exploratory.
        try:
            package, _ = result_package.assemble(
                ws, explore.build_bundle(ws) if tree.explore_round(ws) else None
            )
        except Exception as error:  # noqa: BLE001  # the package that fails is a gap; the rest stands
            logger.exception("the result package was not made")
            package = None
            gaps.append(
                f"{result_package.PACKAGE_FILE} was not made ({type(error).__name__}: {error})"
            )
        if package is not None:
            ctx.write(result_package.PACKAGE_FILE, package)
    own = result_package.package_gaps(ws) if tree.explore_round(ws) else []
    gaps = list(dict.fromkeys([*gaps, *own, *explore.gaps_for(_gaps)(ws)]))
    return StepResult(gaps=gaps)

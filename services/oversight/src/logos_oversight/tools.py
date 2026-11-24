"""The tools of the PI."""

import asyncio
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
from logos_contract import ConsultationRequest, NoteDraft, TraceStep
from logos_contract.handoff import NextStepKind
from logos_engine import Finish
from logos_engine.harness.project import NO_VIEWS

from logos_oversight.agent import PiTool, ToolError, pi_tool
from logos_oversight.facts import PiFacts
from logos_oversight.guards import (
    DROPPED_NOTE,
    MAX_HANDOFF,
    MAX_SOURCE_REPAIRS,
    Draft,
    GuardError,
    SourceError,
    check,
)
from logos_oversight.harness import PiHarness
from logos_oversight.llm import Meter
from logos_oversight.notes import NOTE_KINDS
from logos_oversight.workspace import ArtifactError, Workspace

OPENALEX = "https://api.openalex.org/works"
HF_DATASETS = "https://huggingface.co/api/datasets"
#: Words a model adds to a dataset query that make the Hub's name search match nothing.
_QUERY_NOISE = re.compile(r"\b(hugging\s*face|hf|hub|datasets?|benchmarks?)\b", re.IGNORECASE)
#: Seconds before the one retry of a lookup that hit a rate limit or a transient failure.
RETRY_DELAY = 2.0
#: Records one call of `project_records` returns at most.
RECORDS_PAGE = 20
#: A known risk of a proposal is cut at this length.
MAX_RISK_CHARS = 480


@dataclass
class Session:
    """Everything one consultation's agents share."""

    req: ConsultationRequest
    ws: Workspace
    meter: Meter
    trace: list[TraceStep] = field(default_factory=list)
    transport: httpx.AsyncBaseTransport | None = None
    #: The consultation's folder (journal, outputs, events); the harness is built from it.
    folder: Path | None = None
    harness: PiHarness | None = None
    facts: PiFacts = field(default_factory=PiFacts)
    #: How many times the close note failed the source check.
    source_refusals: int = 0

    @property
    def notes(self) -> list[NoteDraft]:
        """The notes written so far by `write_note`; they live in the harness workspace."""
        return self.harness.notes() if self.harness else []

    def need_harness(self) -> PiHarness:
        if self.harness is None:
            raise ToolError("this consultation has no harness: nothing can be recorded")
        return self.harness


def _object(value: Any) -> Any:
    """Models sometimes pass a nested object as a JSON string; accept both."""
    if isinstance(value, str):
        try:
            return json.loads(value)
        except ValueError:
            return value
    return value


def _schema(properties: dict[str, Any], required: list[str] | None = None) -> dict[str, Any]:
    return {"type": "object", "properties": properties, "required": required or []}


# -- shared read and verify tools ---------------------------------------------------------


def read_tools(s: Session) -> list[PiTool]:
    async def list_artifacts(_: dict) -> str:
        return s.ws.catalog()

    async def read_artifact(args: dict) -> str:
        artifact_id = str(args.get("artifact_id") or "")
        offset = args.get("offset") or 0
        section = args.get("section")
        if section is not None and not isinstance(section, str):
            raise ToolError("`section` must be a string such as H2, a heading, or a JSON key")
        try:
            return await s.ws.read(
                artifact_id, args.get("section"), int(offset) if str(offset).isdigit() else 0
            )
        except ArtifactError as exc:
            raise ToolError(str(exc)) from exc

    async def read_notebook(args: dict) -> str:
        kind = args.get("kind")
        lines = [
            f"- {e.at:%Y-%m-%d %H:%M} {e.actor}/{e.kind}"
            + (f" (entry {e.entry_id})" if e.entry_id else "")
            + (f" [{e.stage_key}]" if e.stage_key else "")
            + f": {e.text}"
            for e in s.req.notebook
            if not kind or e.kind == kind
        ]
        lines += [f"- (this consultation) pi/{n.kind}: {n.text}" for n in s.notes]
        return "\n".join(lines) or "(no notebook entries)"

    async def search_literature(args: dict) -> str:
        query = str(args.get("query") or "").strip()
        if not query:
            raise ToolError("query is required")
        limit = min(int(args.get("limit") or 6), 10)
        params = {
            "search": query,
            "per-page": limit,
            "select": "display_name,publication_year,cited_by_count,doi,primary_location",
        }
        if s.req.settings.contact_email:
            params["mailto"] = s.req.settings.contact_email
        data = await _get_json(s, OPENALEX, params)
        rows = []
        for w in data.get("results", []):
            venue = ((w.get("primary_location") or {}).get("source") or {}).get("display_name")
            rows.append(
                f"- {w.get('display_name')} ({w.get('publication_year')}; "
                f"cited {w.get('cited_by_count')}; {venue or 'venue unknown'}) {w.get('doi') or ''}"
            )
        return "\n".join(rows) or f"No works found for {query!r}."

    async def check_dataset(args: dict) -> str:
        query = str(args.get("query") or "").strip()
        if "/" not in query:  # an owner/name id is exact; only a free name gets cleaned
            query = " ".join(_QUERY_NOISE.sub(" ", query).split())
        if not query:
            raise ToolError("query is required: the dataset's name, e.g. 'cifar10'")
        params = {"search": query, "limit": 8, "full": "true", "sort": "downloads", "direction": -1}
        data = await _get_json(s, HF_DATASETS, params)
        rows = []
        for d in data if isinstance(data, list) else []:
            tags = d.get("tags") or []
            license_ = next((t.split(":", 1)[1] for t in tags if t.startswith("license:")), "?")
            rows.append(
                f"- {d.get('id')}: downloads={d.get('downloads')}, likes={d.get('likes')}, "
                f"license={license_}, gated={d.get('gated')}, private={d.get('private')}"
            )
        if not rows:
            return (
                f"No HuggingFace dataset matches {query!r}. The Hub searches dataset ids; try a "
                "shorter name. Absence here does not show that the dataset is unavailable: "
                "many originals live on Zenodo, GitHub or a project page."
            )
        return "\n".join(rows) + (
            "\nMost downloaded first. A community mirror may carry another license than the "
            "original; license=? means the card declares none."
        )

    return [
        pi_tool(
            "list_artifacts",
            "List the run's artifacts you can read: id, schema, version, role, stage, size.",
            _schema({}),
            list_artifacts,
            lambda a, o: f"listed {o.count(chr(10)) + 1 if o else 0} artifacts",
        ),
        pi_tool(
            "read_artifact",
            "Read an artifact. Without `section` you get an overview (hypothesis list, table of "
            "contents, or the first page). `section` is a hypothesis id (H2), a Markdown section "
            "title, or a JSON key. Long text is paged; pass `offset` to continue.",
            _schema(
                {
                    "artifact_id": {"type": "string"},
                    "section": {"type": "string"},
                    "offset": {"type": "integer"},
                },
                ["artifact_id"],
            ),
            read_artifact,
            lambda a, o: (
                f"read {a.get('artifact_id')}"
                + (f" section {a.get('section')!r}" if a.get("section") else "")
                + (" (error)" if o.startswith("error") else "")
            ),
        ),
        pi_tool(
            "read_notebook",
            "Read the run's lab notebook: earlier decisions, lessons, risks, researcher "
            "directives and overrides. Optional filter `kind`.",
            _schema({"kind": {"type": "string"}}),
            read_notebook,
            lambda a, o: "read the notebook" + (f" ({a.get('kind')})" if a.get("kind") else ""),
        ),
        pi_tool(
            "search_literature",
            "Search scholarly literature (OpenAlex) to check novelty, a cited claim, or a known "
            "baseline. Returns titles, years, citation counts and DOIs.",
            _schema({"query": {"type": "string"}, "limit": {"type": "integer"}}, ["query"]),
            search_literature,
            lambda a, o: f"searched literature for {a.get('query')!r}",
        ),
        pi_tool(
            "check_dataset",
            "Check on the HuggingFace Hub that a dataset exists and is usable: id, downloads, "
            "license, gated. `query` is the dataset's name only (e.g. 'cifar10', 'defects4j').",
            _schema({"query": {"type": "string"}}, ["query"]),
            check_dataset,
            lambda a, o: f"checked datasets for {a.get('query')!r}",
        ),
    ]


async def _get_json(s: Session, url: str, params: dict[str, Any]) -> Any:
    """GET a public API; a rate limit or a transient failure is retried once."""
    for attempt in (1, 2):
        try:
            async with httpx.AsyncClient(timeout=20, transport=s.transport) as client:
                response = await client.get(url, params=params)
        except httpx.HTTPError as exc:
            if attempt == 1:
                await asyncio.sleep(RETRY_DELAY)
                continue
            raise ToolError(f"{url} unreachable ({type(exc).__name__})") from exc
        if attempt == 1 and (response.status_code == 429 or response.status_code >= 500):
            await asyncio.sleep(RETRY_DELAY)
            continue
        break
    if response.status_code != 200:
        raise ToolError(f"{url} answered HTTP {response.status_code}")
    try:
        return response.json()
    except ValueError as exc:
        raise ToolError(f"{url} returned invalid JSON") from exc


# -- PI-only tools -----------------------------------------------------------------------

#: Arguments of `decide` besides `decision`.
TOP_LEVEL = (
    "rationale",
    "confidence",
    "options_considered",
    "evidence",
    "assumptions",
    "would_change_my_mind",
    "escalate",
    "handoff",
    "brief",
    "directives_applied",
    "notebook",
)

DECIDE_PARAMETERS = _schema(
    {
        "decision": {
            "type": "object",
            "description": "The decision; its format is given in your instructions for this kind.",
        },
        "rationale": {"type": "string"},
        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
        "options_considered": {"type": "array", "items": {"type": "object"}},
        "evidence": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"ref": {"type": "string"}, "point": {"type": "string"}},
            },
        },
        "assumptions": {"type": "array", "items": {"type": "string"}},
        "would_change_my_mind": {"type": "array", "items": {"type": "string"}},
        "escalate": {
            "type": ["object", "null"],
            "properties": {"reason_code": {"type": "string"}, "message": {"type": "string"}},
        },
        "handoff": {"type": "array", "items": {"type": "string"}},
        "brief": {"type": "string"},
        "directives_applied": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"entry_id": {"type": "string"}, "how": {"type": "string"}},
            },
        },
    },
    ["decision", "rationale", "confidence", "brief"],
)


EXTERNAL_TOOLS = ("search_literature", "check_dataset")


def views_tools(s: Session) -> list[PiTool]:
    """Read-only views of the project the Platform attached: the brief and the records. Each call
    is a `read_views` action of the harness."""

    async def project_brief(args: dict) -> str:
        await s.need_harness().read("project_brief", {})
        views = await s.ws.project_views()
        if views is None:
            return json.dumps(NO_VIEWS)
        return json.dumps(
            {
                "available": True,
                "brief": views.brief,
                "items_cut": views.brief_cut,
                "gaps": views.gaps,
                "claims": [
                    {"claim_key": c.claim_key, "status": c.status, "tests": c.tests}
                    for c in views.claims
                ],
            },
            ensure_ascii=False,
        )

    async def project_records(args: dict) -> str:
        await s.need_harness().read("project_records", {k: v for k, v in args.items() if v})
        views = await s.ws.project_views()
        if views is None:
            return json.dumps(NO_VIEWS)
        offset = int(args["offset"]) if str(args.get("offset") or "").isdigit() else 0
        found = [
            r
            for r in views.records
            if (not args.get("claim_key") or r.claim_key == args["claim_key"])
            and (not args.get("hypothesis_id") or args["hypothesis_id"] in r.hypothesis_ids)
        ]
        page = found[offset : offset + RECORDS_PAGE]
        end = offset + len(page)
        return json.dumps(
            {
                "available": True,
                "total": len(found),
                "records": [
                    r.model_dump(mode="json", exclude_none=True, exclude_defaults=True)
                    for r in page
                ],
                **({"next_offset": end} if end < len(found) else {}),
            },
            ensure_ascii=False,
        )

    return [
        pi_tool(
            "project_brief",
            "The brief of the project: what earlier runs tested, the claims by status and the "
            "open work. It holds no estimate.",
            _schema({}),
            project_brief,
            lambda a, o: "read the project brief",
        ),
        pi_tool(
            "project_records",
            "Records of earlier work in this project, newest last, filtered by claim key or "
            "hypothesis id. Read again with `offset` when the answer has next_offset.",
            _schema(
                {
                    "claim_key": {"type": "string"},
                    "hypothesis_id": {"type": "string"},
                    "offset": {"type": "integer"},
                }
            ),
            project_records,
            lambda a, o: "read project records",
        ),
    ]


def pi_tools(s: Session) -> list[PiTool]:
    async def write_note(args: dict) -> str:
        kind, text = args.get("kind"), str(args.get("text") or "").strip()
        if refusal := await s.need_harness().write_note(kind, text):
            raise ToolError(refusal)
        return "noted"

    async def propose_next_step(args: dict) -> str:
        keys = _object(args.get("claim_keys"))
        risks = _object(args.get("known_risks")) or []
        if not isinstance(keys, list) or not isinstance(risks, list):
            raise ToolError("`claim_keys` and `known_risks` must be lists of strings")
        try:
            step = NextStepKind(args.get("next_step"))
        except ValueError:
            raise ToolError(
                f"`next_step` must be one of {[k.value for k in NextStepKind]}"
            ) from None
        refusal, remarks = await s.need_harness().propose(
            [str(k) for k in keys],
            step,
            str(args.get("reason") or "").strip(),
            [str(r).strip()[:MAX_RISK_CHARS] for r in risks if str(r).strip()][:MAX_HANDOFF],
        )
        if refusal:
            raise ToolError(refusal)
        return "proposed " + step.value + "".join(f"\nreviewer: {r}" for r in remarks)

    async def read_explorations(args: dict) -> str:
        return json.dumps(
            [e.model_dump(mode="json", exclude_none=True) for e in s.req.explorations],
            ensure_ascii=False,
        )

    async def rank_next_research(args: dict) -> str:
        if refusal := await s.need_harness().rank(_object(args.get("ranking"))):
            raise ToolError(refusal)
        return "ranked"

    # After the charter the engines have verified sources and datasets; live v2 runs showed the
    # PI repeating experiment_design's dataset validator at stage outcomes.
    external = () if s.req.kind == "charter" else EXTERNAL_TOOLS
    tools = [
        *(t for t in read_tools(s) if t.name not in external),
        *views_tools(s),
        pi_tool(
            "write_note",
            "Add an entry to the lab notebook for later decisions (lesson, risk, observation, "
            "question). One or two sentences. A digit is allowed only inside a "
            "{{record:<id>}} or {{claim:<claim key>}} token.",
            _schema(
                {"kind": {"type": "string", "enum": NOTE_KINDS}, "text": {"type": "string"}},
                ["kind", "text"],
            ),
            write_note,
            lambda a, o: f"noted a {a.get('kind')}",
            mutates=True,
        ),
    ]
    if s.req.kind == "stage_outcome":
        tools.append(
            pi_tool(
                "propose_next_step",
                "Propose the next step for the claims of the claim ledger, before you decide. "
                "Name at least one claim key. `replicate` needs a claim with a supported "
                "verdict and an independent snapshot. Say in `reason` why you depart from "
                "the computed next step. List every open blocking finding id in "
                "`known_risks`, with how the next stage controls it.",
                _schema(
                    {
                        "claim_keys": {"type": "array", "items": {"type": "string"}},
                        "next_step": {"type": "string", "enum": [k.value for k in NextStepKind]},
                        "reason": {"type": "string"},
                        "known_risks": {"type": "array", "items": {"type": "string"}},
                    },
                    ["claim_keys", "next_step"],
                ),
                propose_next_step,
                lambda a, o: f"proposed {a.get('next_step')}",
                mutates=True,
            )
        )
    if s.req.kind == "stage_outcome" and s.req.explorations:
        tools.append(
            pi_tool(
                "read_explorations",
                "The exploration notes of this run: each question asked over the exploration rows "
                "and its answer (columns, the first rows, the row count). They are exploratory "
                "evidence; no confirmation row is in them.",
                _schema({}),
                read_explorations,
                lambda a, o: "read the exploration notes",
            )
        )
    if s.req.kind == "close" and s.req.next_research:
        tools.append(
            pi_tool(
                "rank_next_research",
                "Put the next research list code built in your order, best first, before you "
                "decide. Name every proposal id of the list once; you may not add or remove a "
                "proposal. Give each one reason line with no digit. The researcher picks.",
                _schema(
                    {
                        "ranking": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "proposal_id": {"type": "string"},
                                    "reason": {"type": "string"},
                                },
                                "required": ["proposal_id", "reason"],
                            },
                        }
                    },
                    ["ranking"],
                ),
                rank_next_research,
                lambda a, o: "ranked the next research list",
                mutates=True,
            )
        )
    return tools


def pi_finish(s: Session) -> Finish[Draft]:
    """The `decide` tool: the decision is checked by code; problems go back to the agent."""

    async def validate(args: dict[str, Any], _trace: Any) -> tuple[Draft | None, list[str]]:
        decision = args["decision"] = _object(args.get("decision"))
        if not isinstance(decision, dict):
            return None, ["`decision` must be an object with an `action`"]
        # Seen live: models nest the other arguments inside `decision`; lift them out.
        for key in TOP_LEVEL:
            if key in decision and key not in args:
                args[key] = _object(decision.pop(key))
        try:
            try:
                draft = await check(args, s.req, s.ws, noted=len(s.notes), facts=s.facts)
            except SourceError as exc:
                s.source_refusals += 1
                if s.source_refusals <= MAX_SOURCE_REPAIRS:
                    return None, [f"decision rejected: {exc}"]
                # The repair budget is spent: the close completes without the note.
                draft = await check(
                    args, s.req, s.ws, noted=len(s.notes), facts=s.facts, sources=False
                )
                draft.decision = draft.decision.model_copy(update={"note": DROPPED_NOTE})
                draft.note_dropped = True
        except GuardError as exc:
            return None, [f"decision rejected: {exc}"]
        except ArtifactError as exc:
            return None, [f"decision could not be checked: {exc}"]
        if s.harness is not None:
            text = json.dumps(args, sort_keys=True, default=str)
            if refusal := await s.harness.check_decision(text):
                return None, [f"decision rejected: {refusal}"]
            draft.proposal = s.harness.proposal()
            if draft.proposal is not None and draft.decision.action == "accept":
                risks = [*draft.handoff, *draft.proposal.known_risks]
                draft.handoff = list(dict.fromkeys(risks))[:MAX_HANDOFF]
        return draft, []

    return Finish(
        schema=Draft,  # type: ignore[arg-type] # a raw schema is sent; validate replaces the model
        check=lambda output, trace: [],
        validate=validate,
        parameters=DECIDE_PARAMETERS,
    )


def decide_summary(args: dict[str, Any]) -> str:
    return f"decided {(args.get('decision') or {}).get('action')}"

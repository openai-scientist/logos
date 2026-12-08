"""Public data: search repositories for a reason the contract names, and import an open dataset
when the run has none.

A search sees the case problem, the requirement labels and the data card's title, never a value
or a row: a model turns them into queries for public repositories, so those queries leave the
machine. Coverage, ranks and ids come from code. Every search is recorded, a failed one too. The
reasons: ``no_dataset`` (the run came without data: the found dataset replaces it),
``coverage_gap`` (requirements of the question map that no column covers) and
``representativeness`` (a self-selected or unknown sample). Only a ``no_dataset`` candidate can
be imported, only when it is open access with a file under the size cap; a candidate that needs
an account or an agreement is never downloaded. An imported dataset is marked tentative: the
researcher's checkpoint is the acceptance of the fitness verdict.
"""

from __future__ import annotations

import copy
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import httpx
from logos_connectors.licence import classify
from logos_contract import DatasetImport
from logos_contract.actions import ActionGroup, ActionType, Level, Presence
from logos_contract.artifacts.discovery import (
    DATASET_DATA_SUGGESTIONS,
    Candidate,
    Candidates,
    DataSuggestions,
    Purpose,
)
from logos_contract.runs import ArtifactRef
from logos_discovery.own import is_own_dataset
from logos_discovery.pipeline import DiscoveryError, discover, public_client
from logos_discovery.render import render, render_candidates
from logos_discovery.sources.datacite import Record, lookup
from logos_engine import ProviderError, ProviderUnavailable, StageCapReached, StepError, Tool
from logos_engine.context import RunContext
from logos_engine.framing import frame, nonce_for
from logos_engine.harness import (
    Actor,
    HarnessTool,
    Workspace,
    answered_by,
    current_workspace,
    policy_for,
)
from logos_engine.harness.tool_rules import (
    ToolRule,
    accepted,
    describe,
    observation,
    violations,
)
from logos_engine.i18n import bind_sentence
from logos_engine.publish import PlatformClosed, PlatformError
from logos_tables.reading import TableError
from pydantic import BaseModel, Field

from logos_dataset import names
from logos_dataset.case import read_case
from logos_dataset.prelude import Planned, read_sources
from logos_dataset.tools import data_source
from logos_dataset.tools.common import enum_of, on, refuse
from logos_dataset.workspace import (
    PRIMARY,
    limits_of,
    put,
    question_rows,
    sources_of,
)

#: The sentence that makes approving an import the researcher's statement about the dataset's
#: terms: the import sends it as theirs, so the question always carries it.
CONFIRMS_TERMS = (
    "Approving records that you read these terms and that they allow the Platform to keep a copy "
    "of the file."
)
bind_sentence(
    "vi",
    CONFIRMS_TERMS,
    "Khi chọn Đồng ý, bạn xác nhận rằng mình đã đọc các điều khoản này và chúng cho phép Platform "
    "giữ một bản sao của tệp.",
)

SEARCH_PUBLIC_DATA = ActionType(name="dataset.search_public_data", group=ActionGroup.read_compute)
PUBLIC_SEARCH_EVENT = "dataset.public_search"
PUBLIC_IMPORT_EVENT = "dataset.public_import"
IMPORT_PUBLIC_DATA = ActionType(
    name="dataset.import_public_data", group=ActionGroup.content_judgment
)

Reason = Literal["no_dataset", "coverage_gap", "representativeness"]
PURPOSES: dict[str, Purpose] = {
    "no_dataset": "primary",
    "coverage_gap": "missing_construct",
    "representativeness": "replication",
}
NOTES = {
    "coverage_gap": (
        "The researcher already has a dataset that does not measure the concepts listed. Look "
        "for public datasets that measure them for a comparable population."
    ),
    "representativeness": (
        "The researcher's dataset comes from a self-selected sample. Look for public datasets "
        "of the same population drawn by probability sampling, to check how far the results "
        "carry over."
    ),
}
UNSAMPLED = ("self_selected", "convenience", "unknown")
_UNSAFE = re.compile(r"[^A-Za-z0-9._-]")
_REFUSALS = {
    "IMPORT_HOST_NOT_ALLOWED": "The Platform does not download from this repository.",
    "DATASET_TOO_LARGE": "The file is too large for the Platform.",
    "IMPORT_DOWNLOAD_FAILED": "The Platform could not download the file.",
    "DATASET_FILE_TYPE_NOT_ALLOWED": "The Platform does not take this file type.",
    "RUN_HAS_DATASET": (
        "A dataset was attached to this run while it ran; start a new run with that dataset."
    ),
    "IMPORT_LICENCE_NOT_REDISTRIBUTABLE": (
        "The terms of this dataset forbid copying it to the Platform."
    ),
    "IMPORT_LICENCE_UNCONFIRMED": "The Platform has no record of terms that allow copying it.",
}


def is_open_licence(text: str | None) -> bool:
    """An open licence: public domain or attribution, with no non-commercial or no-derivatives
    clause. An unknown licence is not open. The Platform's import gate reads the same classes, so
    a candidate called open here is one the Platform takes."""
    return classify(text) in ("open", "attribution")


def public_data(ws: Any) -> dict[str, Any]:
    return dict(ws.get("public_data") or {"searches": [], "imported": None})


def searches(ws: Any, reason: str | None = None) -> list[dict[str, Any]]:
    return [s for s in public_data(ws)["searches"] if reason is None or s["reason"] == reason]


def gap_labels(ws: Any) -> list[str]:
    """Labels of the requirements of the question map that no column covers and that another
    dataset could supply: a quantity the question measures. A population no column narrows is not
    one: the result then speaks for the whole table, a limit the card states, and a search for the
    population's name finds other people's surveys, not what this table lacks."""
    rows = question_rows(ws)
    return list(
        dict.fromkeys(
            r["requirement"]
            for r in rows
            if r.get("coverage") == "gap" and r.get("kind") != "population"
        )
    )


def searched_gaps(ws: Any) -> set[str]:
    """The gap requirements a coverage_gap search covered and that search did not fail."""
    return {g for s in searches(ws, "coverage_gap") if s.get("error") is None for g in s["gaps"]}


def search_gaps(ws: Any) -> list[str]:
    """The card's gaps of the public data search: each failed search, and each gap requirement no
    search covered."""
    failed = [
        f"public data search {s['id']} ({s['reason']}) failed: {s['error']}"
        for s in searches(ws)
        if s.get("error")
    ]
    if not limits_of(ws).discover:
        return failed
    done = searched_gaps(ws)
    return failed + [
        f"public data search: no search found datasets for the gap {gap}"
        for gap in gap_labels(ws)
        if gap not in done
    ]


def search_record(ws: Any) -> dict[str, Any]:
    """What each search of public data looked for and what it found, for the snapshot: the brief
    of the search, every candidate it listed, which of them a run could import (open, with a file)
    and the outcome, ``failed``, ``nothing_usable`` or ``found``. Empty when no search ran."""
    state = public_data(ws)
    done = []
    for s in state["searches"]:
        found = s.get("candidates") or {}
        brief = found.get("brief") or {}
        listed = found.get("candidates") or []
        usable = [c["candidate_id"] for c in listed if c.get("access") == "open" and c.get("file")]
        done.append(
            {
                "id": s["id"],
                "reason": s["reason"],
                "gaps": s.get("gaps") or [],
                "looked_for": {
                    "concepts": [c["name"] for c in brief.get("concepts") or []],
                    **{k: brief.get(k) for k in ("unit", "population", "geography", "years")},
                    "queries": brief.get("queries") or [],
                },
                "outcome": "failed"
                if s.get("error")
                else ("found" if usable else "nothing_usable"),
                "error": s.get("error"),
                "found": [
                    {
                        k: c.get(k)
                        for k in (
                            "candidate_id",
                            "title",
                            "repository",
                            "doi",
                            "source_url",
                            "license",
                            "access",
                            "fit",
                        )
                    }
                    for c in listed
                ],
                "importable": usable,
            }
        )
    imported = state.get("imported")
    return {"searches": done, "imported": imported} if done or imported else {}


def latest_search(ws: Any) -> dict[str, Any] | None:
    """The last search that found datasets for a run without one."""
    done = [s for s in searches(ws, "no_dataset") if s.get("candidates") is not None]
    return done[-1] if done else None


def latest_candidates(ws: Any) -> Candidates | None:
    found = latest_search(ws)
    return None if found is None else Candidates.model_validate(found["candidates"])


# -- search_public_data ------------------------------------------------------------------------


class SearchArgs(BaseModel):
    reason: Reason = Field(
        description="no_dataset: the run has no data; coverage_gap: requirements of the question "
        "map that no column covers; representativeness: the sample is self-selected or unknown."
    )
    gaps: list[str] = Field(
        default_factory=list,
        description="For coverage_gap: the labels of the gap requirements this search is for.",
    )
    note: str = Field("", description="What the search should take into account.")


_SEARCH_SUMMARY = (
    "Search public repositories for datasets, for a reason the contract names: no_dataset when "
    "the run has no data, coverage_gap for gap requirements of the question map, "
    "representativeness when the sample is self-selected or unknown. The search reads repository "
    "metadata only and is recorded, also when it fails. Code ranks the candidates and says which "
    "can be imported."
)
_SEARCH_EXAMPLE = 'search_public_data(reason="coverage_gap", gaps=["hours of sleep"])'


@dataclass(frozen=True)
class _Search:
    ws: Any
    reason: Any
    gaps: list[str]


def _search_on(call: _Search) -> str | None:
    if limits_of(call.ws).discover:
        return None
    return "public data search is turned off in the settings of this stage"


def _search_passes(call: _Search) -> str | None:
    limits = limits_of(call.ws)
    if limits.discover and len(searches(call.ws, call.reason)) >= limits.discover_passes:
        return f"the run already searched {limits.discover_passes} time(s) for {call.reason}"
    return None


def _data_matches_reason(call: _Search) -> str | None:
    has_data = bool(sources_of(call.ws))
    if call.reason == "no_dataset" and has_data:
        return "the run has a dataset; search only for a coverage gap or representativeness"
    if call.reason != "no_dataset" and not has_data:
        return "the run has no dataset yet; search with reason no_dataset"
    return None


def _gaps_named(call: _Search) -> str | None:
    if call.reason != "coverage_gap":
        return None
    known = gap_labels(call.ws)
    if not call.gaps:
        return f"name the gap requirements in gaps; the gaps are: {known or 'none'}"
    if unknown := [g for g in call.gaps if g not in known]:
        return f"these are not gap requirements of the question map: {', '.join(unknown)}"
    return None


def _sample_unsure(call: _Search) -> str | None:
    if call.reason != "representativeness":
        return None
    sampling = (call.ws.get("source_attributes") or {}).get("sampling")
    if sampling in UNSAMPLED:
        return None
    return "the sample is not recorded as self_selected, convenience or unknown"


SEARCH_RULES = (
    ToolRule(
        "Public data search is turned on in the settings of the stage.",
        _search_on,
        "do not search; ask the researcher for a dataset",
    ),
    ToolRule(
        "The run searches at most discover_passes times for each reason.",
        _search_passes,
        "work from the candidates already found",
    ),
    ToolRule(
        "The reason no_dataset is for a run without a dataset; a run with one searches only for a "
        "coverage_gap or for representativeness.",
        _data_matches_reason,
        "use the reason that fits the run",
    ),
    ToolRule(
        "A coverage_gap search names in gaps the gap requirements of the question map.",
        _gaps_named,
        "name gap requirements from the question map",
    ),
    ToolRule(
        "A representativeness search needs a sample recorded as self_selected, convenience or "
        "unknown.",
        _sample_unsure,
        "state the source attributes first, or search for another reason",
    ),
)


def search_refusal(ws: Any, args: dict[str, Any]) -> str | None:
    found = violations(SEARCH_RULES, _Search(ws, args.get("reason"), args.get("gaps") or []))
    return found[0][1] if found else None


def _search_schema(ws: Workspace) -> dict[str, Any]:
    schema = copy.deepcopy(SearchArgs.model_json_schema())
    enum_of(schema["properties"]["gaps"]["items"], gap_labels(ws))
    return schema


def _problem(ws: Any, ctx: RunContext, reason: str) -> dict[str, Any]:
    intent = ws.get("intent") or {}
    problem: dict[str, Any] = {
        "problem": intent.get("problem") or intent.get("objective"),
        "domains": intent.get("domains") or [],
    }
    if reason == "no_dataset":
        case = read_case(ctx)
        problem["context"] = case.context
        problem["constraints"] = case.constraints
        return problem
    card = ws.get("data_card") or {}
    problem["dataset"] = card.get("title")
    if card.get("unit_of_observation"):
        problem["unit_of_observation"] = card["unit_of_observation"]
    requirements = {
        r["requirement"]: {"label": r["requirement"], "kind": r["kind"], "coverage": r["coverage"]}
        for r in question_rows(ws)
    }  # one row per column: one entry per requirement
    problem["requirements"] = list(requirements.values())
    return problem


def _concepts(ws: Any, args: SearchArgs) -> list[str] | None:
    if args.reason == "coverage_gap":
        return list(dict.fromkeys(args.gaps))
    if args.reason == "representativeness":
        kinds = ("exposure", "outcome")
        return list(
            dict.fromkeys(r["requirement"] for r in question_rows(ws) if r["kind"] in kinds)
        )
    return None


def _not_importable(candidate: Candidate, max_bytes: int) -> str | None:
    if not candidate.doi:
        return (
            f"{candidate.candidate_id} has no DOI, so it cannot be cited; it is listed as a "
            "suggestion and never imported"
        )
    if candidate.access != "open":
        why = candidate.access_note or "it needs an account, a registration or an agreement"
        return f"{candidate.candidate_id} is not open access ({why}); it is never downloaded"
    if candidate.file is None:
        return f"{candidate.candidate_id} has no file the Platform can download"
    size = candidate.file.size_bytes or 0
    if size > max_bytes:
        return f"{candidate.candidate_id} is {size} bytes, above the cap of {max_bytes}"
    if classify(candidate.license) == "no_redistribution":
        # Refused before the researcher is asked: no answer of theirs can waive another party's
        # terms, and the Platform refuses such a file whatever the request says.
        return (
            f"{candidate.candidate_id} is under terms that forbid copying it to the Platform "
            f"({candidate.license}); the researcher can download it and add it with a local runner"
        )
    return None


def _view(candidate: Candidate, max_bytes: int, importable: bool, nonce: str) -> dict[str, Any]:
    """What the agent sees of a candidate. The title comes from the repository record and ``why``
    and ``limits`` are a model's reading of it, so all three are framed. The id, the licence and
    the numbers stay as they are: code compares them."""
    shown = {
        "id": candidate.candidate_id,
        "title": frame(candidate.title, nonce),
        "repository": candidate.repository,
        "access": candidate.access,
        "license": candidate.license,
        "open_license": is_open_licence(candidate.license),
        "fit": candidate.fit,
        "coverage": candidate.coverage,
        "rows": candidate.n_rows,
        "columns": candidate.n_columns,
        "concept_columns": candidate.concept_columns,
        "why": frame(candidate.why, nonce),
        "limits": frame(candidate.limits, nonce),
    }
    if importable:
        shown["not_importable"] = _not_importable(candidate, max_bytes)
    return shown


def _own_left_out(ws: Any, found: Candidates) -> Candidates:
    card = ws.get("data_card") or {}
    title, citation = card.get("title") or "", (card.get("source") or {}).get("citation")
    kept = [c for c in found.candidates if not is_own_dataset(c, title=title, citation=citation)]
    return found.model_copy(update={"candidates": kept})


def _search_public_data(ctx: RunContext, raw: Any) -> dict[str, Any]:
    args = raw if isinstance(raw, SearchArgs) else SearchArgs.model_validate(raw)
    ws = current_workspace()
    if found := violations(SEARCH_RULES, _Search(ws, args.reason, args.gaps)):
        return observation(found)
    limits = limits_of(ws)
    record: dict[str, Any] = {
        "id": f"S{len(searches(ws)) + 1}",
        "reason": args.reason,
        "purpose": PURPOSES[args.reason],
        "gaps": list(args.gaps),
        "note": args.note.strip(),
        "candidates": None,
        "error": None,
    }
    note = " ".join(x for x in (NOTES.get(args.reason, ""), args.note.strip()) if x) or None
    ctx.emit(
        PUBLIC_SEARCH_EVENT,
        {"search_id": record["id"], "outcome": "started"},
        "Searching public repositories for a dataset.",
        check=False,
    )
    try:
        found = discover(
            ctx,
            _problem(ws, ctx, args.reason),
            purpose=PURPOSES[args.reason],
            note=note,
            concepts=_concepts(ws, args),
            widen=args.reason == "no_dataset",
            per_source=limits.discover_per_source,
            max_shown=limits.discover_max_shown,
            max_bytes=limits.discover_max_bytes,
        )
    except DiscoveryError as exc:
        record["error"] = f"the search could not start: {exc}"
    except StageCapReached:
        record["error"] = "the stage token cap was reached during the search"
    except ProviderUnavailable:
        raise
    except ProviderError as exc:
        record["error"] = f"a model call failed: {type(exc).__name__}"
    else:
        if args.reason != "no_dataset":
            found = _own_left_out(ws, found)
        record["candidates"] = found.model_dump(mode="json", by_alias=True)
    state = public_data(ws)
    put(ws, "public_data", {**state, "searches": [*state["searches"], record]}, Actor.agent)
    _show(ctx, ws)
    if record["error"]:
        ctx.emit(
            PUBLIC_SEARCH_EVENT,
            {"search_id": record["id"], "outcome": "failed"},
            "The public dataset search could not finish.",
            check=False,
        )
        return {"search": record["id"], "recorded": True, "error_of_search": record["error"]}
    count = len(found.candidates)
    ctx.emit(
        PUBLIC_SEARCH_EVENT,
        {"search_id": record["id"], "outcome": "completed", "candidate_count": count},
        f"Found {count} public dataset {'candidate' if count == 1 else 'candidates'}.",
        check=False,
    )
    importable = args.reason == "no_dataset"
    nonce = nonce_for(ctx, f"dataset.search_public_data.{record['id']}")
    return accepted(
        search=record["id"],
        candidates=[
            _view(c, limits.discover_max_bytes, importable, nonce) for c in found.candidates
        ],
        gaps_of_search=found.gaps,
    )


def _show(ctx: RunContext, ws: Any) -> None:
    """Publish the candidates now, so the researcher reads them while the run goes on."""
    for name, schema, build in SHOWN:
        body = build(ws)
        if body is not None:
            ctx.upload_blocking(name, schema, body)


# -- import_public_dataset ---------------------------------------------------------------------


class ImportArgs(BaseModel):
    candidate_id: str = Field(description="The id of a candidate of the last no_dataset search.")
    reason: str = Field(
        min_length=12,
        description="Which dataset this is (title, repository) and why it serves the question.",
    )


_IMPORT_SUMMARY = (
    "Import a candidate of the last no_dataset search as the run's primary source, through the "
    "Platform. Only an open-access candidate with a file under the size cap; a dataset without "
    "an open licence needs the researcher's approval. The imported dataset is tentative until the "
    "researcher accepts the fitness verdict."
)
_IMPORT_EXAMPLE = (
    'import_public_dataset(candidate_id="C1", reason="Stack Overflow survey 2025 on Zenodo: '
    'it holds the pay and experience the question asks about")'
)


@dataclass(frozen=True)
class _Import:
    ws: Any
    candidate_id: Any

    @property
    def pending(self) -> Candidate | None:
        held = public_data(self.ws).get("pending")
        return None if held is None else Candidate.model_validate(held["candidate"])

    @property
    def listed(self) -> list[Candidate] | None:
        found = latest_candidates(self.ws)
        return None if found is None else found.candidates

    @property
    def candidate(self) -> Candidate | None:
        if (held := self.pending) is not None:
            return held
        return next((c for c in self.listed or [] if c.candidate_id == self.candidate_id), None)


def _no_dataset_yet(call: _Import) -> str | None:
    return "the run already has a dataset" if sources_of(call.ws) else None


def _pending_first(call: _Import) -> str | None:
    # The Platform attached this dataset to the run; reading it failed. Only it can follow.
    held = call.pending
    if sources_of(call.ws) or held is None or call.candidate_id == held.candidate_id:
        return None
    cid = held.candidate_id
    return f"the Platform already attached {cid} to this run; import {cid} again"


def _searched(call: _Import) -> str | None:
    if sources_of(call.ws) or call.pending is not None or call.listed is not None:
        return None
    return "search first: search_public_data with reason no_dataset"


def _from_the_search(call: _Import) -> str | None:
    listed = call.listed
    if sources_of(call.ws) or call.pending is not None or listed is None or call.candidate:
        return None
    ids = [c.candidate_id for c in listed]
    return f"unknown candidate {call.candidate_id}; the candidates are {ids}"


def _importable(call: _Import) -> str | None:
    candidate = call.candidate
    if sources_of(call.ws) or call.pending is not None or candidate is None:
        return None
    return _not_importable(candidate, limits_of(call.ws).discover_max_bytes)


IMPORT_RULES = (
    ToolRule(
        "The run has no dataset yet.",
        _no_dataset_yet,
        "work with the dataset the run has",
    ),
    ToolRule(
        "When the Platform has already attached a candidate to the run, only that candidate is "
        "imported again.",
        _pending_first,
        "import the candidate the Platform attached",
    ),
    ToolRule(
        "A no_dataset search came first.",
        _searched,
        "call search_public_data with reason no_dataset",
    ),
    ToolRule(
        "The candidate is a candidate of the last no_dataset search.",
        _from_the_search,
        "name an id from the candidates of the last search",
    ),
    ToolRule(
        "The candidate is open access, has a file under the size cap and terms that do not "
        "forbid a copy; a candidate that needs an account, a registration or an agreement is "
        "never downloaded.",
        _importable,
        "pick another candidate, or ask the researcher for an upload",
    ),
)


def import_refusal(ws: Any, args: dict[str, Any]) -> tuple[str | None, Candidate | None]:
    """Why the candidate cannot be imported (or None), and the candidate."""
    call = _Import(ws, args.get("candidate_id"))
    found = violations(IMPORT_RULES, call)
    if not found:
        return None, call.candidate
    # only a candidate that was found is named with the reason it cannot be imported
    return found[0][1], call.candidate if found[0][0] is IMPORT_RULES[-1] else None


def _import_schema(ws: Workspace) -> dict[str, Any]:
    schema = copy.deepcopy(ImportArgs.model_json_schema())
    call = _Import(ws, None)
    if (held := call.pending) is not None:
        ids = [held.candidate_id]
    else:
        ids = [c.candidate_id for c in call.listed or []]
    enum_of(schema["properties"]["candidate_id"], ids)
    return schema


def import_hint(args: Any) -> Level | None:
    """A public import asks the present researcher: the record is text from outside the run, and
    the file becomes the run's primary source. While the researcher is away an open-licence import
    goes on, so a run without data can continue; a dataset without an open licence always asks."""
    ws = current_workspace()
    _, candidate = import_refusal(ws, args.model_dump())
    if candidate is None:
        return None
    present = policy_for(ws.ctx.request).presence is Presence.present
    if present or not is_open_licence(candidate.license):
        return Level.must_ask
    return None


#: Column names a question about an import names at most.
_COLUMNS_NAMED = 12


def _columns_words(candidate: Any) -> str:
    """The candidate's columns as the repository's file header gave them, so the researcher can
    judge the fit before the import; when the header was not read, that they are read after it."""
    names = [c.name for c in candidate.columns]
    if not names:
        return "The repository lists no columns: they are read after the import."
    more = max(len(names), candidate.n_columns or 0) - _COLUMNS_NAMED
    listed = ", ".join(names[:_COLUMNS_NAMED]) + (f" and {more} more" if more > 0 else "")
    return f"Its columns: {listed}."


def import_words(args: Any) -> str:
    """The import in plain words for the researcher who approves it, written by code.

    Terms the Platform does not recognise are named as such, and approving is said to record that
    the researcher read them and that they allow the Platform to keep a copy: the import then sends
    that confirmation as the researcher's, so the question has to say it is one."""
    _, candidate = import_refusal(current_workspace(), args.model_dump())
    if candidate is None:
        return f"Import candidate {args.candidate_id} as the run's dataset."
    words = (
        f"Import {candidate.candidate_id} from {candidate.repository} as the run's dataset: "
        f'"{" ".join(candidate.title.split())}", licence {candidate.license or "not stated"}.'
    )
    words += " " + _columns_words(candidate)
    if classify(candidate.license) == "unknown":
        words += f" The Platform does not recognise these terms. {CONFIRMS_TERMS}"
    return words


def citation_of(candidate: Candidate) -> str | None:
    """Title, repository and DOI, written by code; None when the record has no DOI."""
    if not candidate.doi:
        return None
    doi = candidate.doi if candidate.doi.startswith("http") else f"https://doi.org/{candidate.doi}"
    return f"{candidate.title.rstrip('.')}. {candidate.repository}. {doi}"


def _doi_record(candidate: Candidate) -> Record | None:
    """What DataCite states of the candidate's DOI (only the DOI is sent), or None when it cannot
    be read or holds no dataset record; the citation then falls back to the repository's record."""
    try:
        with public_client() as client:
            found = lookup(client, data_source.normal_doi(candidate.doi or ""))
    except (httpx.HTTPError, OSError, ValueError, KeyError):
        return None
    return found if found is not None and found.kind == "Dataset" else None


def _stored_name(filename: str) -> str:
    """The name of the file the Platform serves, made safe: it stores an Excel workbook as the
    CSV of its first sheet, and the extension picks the reader."""
    name = _UNSAFE.sub("_", filename.replace("\\", "/").rsplit("/", 1)[-1]).replace("..", "_")
    if name.lower().endswith(".xlsx"):
        name = name[: -len(".xlsx")] + ".csv"
    return name if name[:1].isalnum() else f"file_{name}"


def _import_public_dataset(ctx: RunContext, raw: Any) -> dict[str, Any]:
    args = raw if isinstance(raw, ImportArgs) else ImportArgs.model_validate(raw)
    ws = current_workspace()
    call = _Import(ws, args.candidate_id)
    if found := violations(IMPORT_RULES, call):
        return observation(found)
    candidate = call.candidate
    assert candidate is not None
    assert candidate.file is not None  # an importable candidate has a file
    found = _doi_record(candidate)
    citation = data_source.citation_of(found) if found else citation_of(candidate)
    cid = candidate.candidate_id
    state = public_data(ws)
    pending = state.get("pending")
    if pending is None:
        unread = classify(candidate.license) == "unknown"
        if unread and answered_by() != "researcher":
            return refuse(
                f"the terms of {cid} ({candidate.license or 'not stated'}) are not ones the "
                "Platform recognises, and only the researcher can confirm them; pick another "
                "candidate, or ask the researcher for an upload"
            )
        body = DatasetImport(
            source=candidate.source,
            record_id=candidate.record_id,
            doi=candidate.doi,
            file_url=candidate.file.url,
            filename=candidate.file.filename,
            title=candidate.title,
            license=candidate.license,
            # The digests the repository published for this file, so the Platform can hold the
            # bytes it downloads to what the record says they are. A repository that publishes
            # none sends nothing, and the Platform records the file as unverifiable.
            published_sha256=candidate.file.published_sha256,
            published_md5=candidate.file.published_md5,
            # Only the researcher's approval of a question that said so (``import_words``)
            # confirms terms the Platform does not recognise; a default never does.
            licence_confirmed=unread and answered_by() == "researcher",
            citation=citation,
            source_url=candidate.source_url,
        )
        try:
            ref = ctx.import_dataset_blocking(body)
        except PlatformClosed:
            raise
        except PlatformError as exc:
            if exc.code not in _REFUSALS:
                raise
            return refuse(f"{_REFUSALS[exc.code]} Pick another candidate or ask for an upload.")
        searched = latest_search(ws)
        pending = {
            "candidate": candidate.model_dump(mode="json"),
            "search": searched["id"] if searched else None,
            "ref": ref.model_dump(mode="json", by_alias=True),
        }
        # recorded before the file is read: the run holds the dataset from now on
        put(ws, "public_data", {**state, "pending": pending}, Actor.agent)
    ref = ArtifactRef.model_validate(pending["ref"])
    try:
        data = ctx.download_blocking(ref)
    except PlatformClosed:
        raise
    except PlatformError as exc:
        return refuse(
            f"The Platform could not send the imported file ({exc.code}). "
            f"Call import_public_dataset for {cid} again."
        )
    planned = Planned(
        id=PRIMARY,
        role="primary",
        filename=_stored_name(candidate.file.filename),
        licence=candidate.license,
        location="platform",
        dataset_version_id=ref.artifact_id,
        origin="public",
        citation=citation,
        source_url=candidate.source_url,
        title=candidate.title,
        doi=candidate.doi,
    )
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / planned.filename
        path.write_bytes(data)
        try:
            read_sources(ctx, ws, [(planned, path)])
        except (TableError, StepError) as exc:
            return refuse(
                f"The imported file of {cid} could not be read: {exc}. It stays attached to the "
                "run, so no other candidate can be imported; call cannot_repair with this reason."
            )
    state = {k: v for k, v in public_data(ws).items() if k != "pending"}
    imported = {
        "candidate_id": cid,
        "search": pending["search"],
        "dataset_version_id": ref.artifact_id,
        "title": candidate.title,
        "license": candidate.license,
        "citation": citation,
        **({"creators": list(found.creators), "year": found.year} if found else {}),
    }
    put(ws, "public_data", {**state, "imported": imported}, Actor.agent)
    (source,) = [s for s in sources_of(ws) if s["id"] == PRIMARY]
    ctx.emit(
        PUBLIC_IMPORT_EVENT,
        {"candidate_id": cid, "search_id": pending["search"], "outcome": "completed"},
        "Imported the selected public dataset as the primary source.",
        check=False,
    )
    return accepted(
        imported=candidate.candidate_id,
        rows=source["rows"],
        columns=source["columns"],
        tentative=True,
        next="the dataset is the run's primary source now; repair the other items on it",
    )


# -- published files ---------------------------------------------------------------------------


def build_candidates(ws: Any) -> dict[str, Any] | None:
    found = latest_candidates(ws)
    return None if found is None else found.model_dump(mode="json", by_alias=True)


def build_candidates_markdown(ws: Any) -> str | None:
    found = latest_candidates(ws)
    return None if found is None else render(found)


def _suggested(ws: Any) -> list[tuple[dict[str, Any], Candidates]]:
    """The searches for a run that has data, with what each found."""
    return [
        (s, Candidates.model_validate(s["candidates"]))
        for s in public_data(ws)["searches"]
        if s["reason"] != "no_dataset" and s.get("candidates") is not None
    ]


def build_data_suggestions(ws: Any) -> dict[str, Any] | None:
    found = [c for _, c in _suggested(ws)]
    if not found:
        return None
    document = DataSuggestions(schema=DATASET_DATA_SUGGESTIONS, suggestions=found)
    return document.model_dump(mode="json", by_alias=True)


_HEADINGS = {
    "coverage_gap": "Search for what no column measures",
    "representativeness": "Search for a sample drawn by probability sampling",
}


def build_data_suggestions_markdown(ws: Any) -> str | None:
    found = _suggested(ws)
    if not found:
        return None
    lines = [
        "# Data suggestions",
        "",
        "Public datasets for what the run's own data does not cover, found from repository "
        "metadata only. They do not change the data card, and none was imported.",
        "",
    ]
    for search, candidates in found:
        heading = _HEADINGS[search["reason"]]
        if search["gaps"]:
            heading += ": " + ", ".join(search["gaps"])
        lines += [f"## {heading}", "", *render_candidates(candidates)]
        if candidates.gaps:
            lines += ["### Gaps of the search", "", *(f"- {gap}" for gap in candidates.gaps), ""]
    return "\n".join(lines)


SHOWN = [
    (names.CANDIDATES_FILE, names.CANDIDATES, build_candidates),
    (names.CANDIDATES_MARKDOWN_FILE, names.CANDIDATES_MARKDOWN, build_candidates_markdown),
    (names.DATA_SUGGESTIONS_FILE, names.DATA_SUGGESTIONS, build_data_suggestions),
    (
        names.DATA_SUGGESTIONS_MARKDOWN_FILE,
        names.DATA_SUGGESTIONS_MARKDOWN,
        build_data_suggestions_markdown,
    ),
]


def public_tools() -> list[HarnessTool]:
    return [
        HarnessTool(
            Tool(
                "search_public_data",
                describe(_SEARCH_SUMMARY, SEARCH_RULES, [_SEARCH_EXAMPLE]),
                SearchArgs,
                _search_public_data,
                mutates=True,
            ),
            SEARCH_PUBLIC_DATA.name,
            schema=_search_schema,
        ),
        HarnessTool(
            Tool(
                "import_public_dataset",
                describe(_IMPORT_SUMMARY, IMPORT_RULES, [_IMPORT_EXAMPLE]),
                ImportArgs,
                _import_public_dataset,
                mutates=True,
            ),
            IMPORT_PUBLIC_DATA.name,
            hint=on(ImportArgs, import_hint),
            describe=on(ImportArgs, import_words),
            schema=_import_schema,
        ),
    ]

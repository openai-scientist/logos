"""The run's research case: build it, change it while it is a draft, settle it, hand it to stages.

The case lives in `research_runs.research_case`. A settled case never changes.
Every function here replaces the stored dict instead of editing it in place, so SQLAlchemy sees
the change.
"""

import json
import re
from datetime import UTC, datetime
from uuid import UUID

from logos_contract import (
    Amendment,
    CaseDataset,
    Charter,
    Clarification,
    Inputs,
    Intent,
    IntentKind,
    Problem,
    Reference,
    ResearchCase,
    Seal,
)
from logos_contract.artifacts import DATASET_BRIEF, DATASET_DATA_CARD, DatasetBrief
from logos_contract.case import MAX_REFERENCES, TEXT_MAX, TEXT_MIN
from logos_contract.handoff import HANDOFF_SCHEMAS, DatasetSnapshot, HypothesisSet, ResearchQuestion
from pydantic import ValidationError
from sqlalchemy import select

from management.core.errors import APIError
from management.research.models import RunArtifact

#: The chosen question's source, as the case records it.
_PROBLEM_SOURCE = {
    "researcher_refined": "researcher",
    "proposed": "dataset_proposed",
}


#: Why a settled case refuses `PUT .../pi/charter` and any other silent change.
SETTLED_MESSAGE = (
    "This run's research case is settled. Change it with an amendment: "
    "POST .../case/amendments with the changes and a reason."
)

#: Researcher fields of an amendment; `problem` is the text only, `intent` is `{kind, text}`.
RESEARCHER_FIELDS = ("problem", "intent", "context", "constraints", "references", "domains")
CHARTER_FIELDS = tuple(f for f in Charter.model_fields if f != "profile") + ("profile",)
AMENDABLE_FIELDS = (*RESEARCHER_FIELDS, *CHARTER_FIELDS)
#: Fields only the Platform writes.
SYSTEM_FIELDS = ("dataset_version_id", "status", "version", "amendments", "clarifications")


def new_case(
    *,
    intent: Intent,
    problem: str | None,
    context: str,
    constraints: list[str],
    references: list[Reference],
    domains: list[str],
    dataset_version_id: UUID | None,
) -> ResearchCase:
    """A draft case from what the researcher typed. Raises the 422 the researcher can act on."""
    exploring = intent.kind == IntentKind.explore_dataset
    if exploring and dataset_version_id is None:
        raise APIError(
            422,
            "CASE_DATASET_REQUIRED",
            "Choose a dataset to explore, or pick another intent and state the research problem.",
        )
    if problem is None and not exploring:
        raise APIError(
            422,
            "CASE_PROBLEM_REQUIRED",
            "State the research problem, or pick the intent explore_dataset and choose a dataset.",
        )
    try:
        return ResearchCase(
            intent=intent,
            problem=Problem(text=problem, source="researcher") if problem is not None else None,
            context=context,
            constraints=constraints,
            references=references,
            domains=domains,
            dataset_version_id=str(dataset_version_id) if dataset_version_id else None,
        )
    except ValidationError as exc:
        error = exc.errors()[0]
        place = ".".join(str(part) for part in error["loc"])
        raise APIError(
            422, "VALIDATION_ERROR", f"The research case is not valid ({place}): {error['msg']}"
        ) from None


def load(run) -> ResearchCase:
    return ResearchCase.model_validate(run.research_case)


def _save(run, case: ResearchCase) -> None:
    run.research_case = case.model_dump(mode="json")


def _draft(run) -> ResearchCase:
    case = load(run)
    if case.status == "settled":
        raise APIError(
            409,
            "CASE_SETTLED",
            SETTLED_MESSAGE,
        )
    return case


def add_clarifications(run, clarifications: list[Clarification]) -> None:
    """Store the researcher's answers to the PI's open questions (a new case version)."""
    case = _draft(run)
    updated = case.model_copy(
        update={
            "clarifications": [*case.clarifications, *clarifications],
            "version": case.version + 1,
        }
    )
    _save(run, ResearchCase.model_validate(updated.model_dump(mode="json")))  # the size limit


def settled_from_start(case: ResearchCase) -> ResearchCase:
    """The case of a run that has nothing left to wait for (no PI, no dataset stage)."""
    return case.model_copy(update={"status": "settled"})


def write_charter(run, charter: Charter) -> None:
    """Store the PI's charter on a draft case (a new version)."""
    case = _draft(run)
    changed = {"charter": _with_domain(charter, case), "version": case.version + 1}
    _save(run, case.model_copy(update=changed))


def settle(run, *, problem: Problem | None = None, charter: Charter | None = None) -> None:
    """Freeze a draft case in one new version, with the problem or charter that completes it."""
    case = _draft(run)
    update: dict = {"status": "settled", "version": case.version + 1}
    if problem is not None:
        update["problem"] = problem
    if charter is not None:
        update["charter"] = _with_domain(charter, case)
    settled = case.model_copy(update=update)
    ResearchCase.model_validate(settled.model_dump(mode="json"))  # a settled case has a problem
    _save(run, settled)


def connection_provenance(source_type: str, details: dict | None) -> dict[str, str]:
    """What the stages may know of the connection a dataset version was read through: its kind,
    when it was read and whether the rows are a table, a query result or a series. The text of a
    query, the names it reads and the name of the connection stay on the Platform: a model never
    sees a statement the researcher wrote."""
    if source_type != "connection" or not details:
        return {}
    found = {
        "connection_kind": details.get("connection_kind"),
        "fetched_at": details.get("fetched_at"),
        "selection": (details.get("source") or {}).get("type"),
    }
    return {key: value for key, value in found.items() if value}


def public_provenance(source_type: str, details: dict | None) -> dict[str, str]:
    """What a public import states of itself: licence, citation, DOI and address. Public
    metadata of a repository record; a dataset of another kind has none to send."""
    if source_type != "public" or not details:
        return {}
    found = {key: details.get(key) for key in ("license", "citation", "doi", "source_url")}
    return {key: value for key, value in found.items() if isinstance(value, str) and value.strip()}


def with_data_reference(case: ResearchCase, source_type: str, details: dict | None) -> ResearchCase:
    """The case with the DOI of a public dataset as a data reference, which Writing cites and the
    literature stages skip. Unchanged when the dataset has no DOI or the list is full."""
    doi = public_provenance(source_type, details).get("doi")
    if not doi:
        return case
    return _with_reference(case, Reference(citation=doi, note=_DATA_NOTE, role="data", by="agent"))


_DATA_NOTE = "the dataset the run analyses"
_YEAR = re.compile(r"\b(?:19|20)\d{2}\b")
_AUTHOR = re.compile(r"^\W*[^\W\d_]{2,}")


def _with_reference(case: ResearchCase, reference: Reference) -> ResearchCase:
    """The case with ``reference`` added; unchanged when its DOI is already there or the list is
    full."""
    if len(case.references) >= MAX_REFERENCES or any(
        r.doi is not None and r.doi == reference.doi for r in case.references
    ):
        return case
    return case.model_copy(update={"references": [*case.references, reference]})


def _structured_head(source: dict) -> str | None:
    """ "Surname, year" (or "Surname et al., year") from the creators and the year the source
    holds as fields, or None when either is missing or no creator has a surname."""
    creators, year = source.get("creators"), source.get("year")
    if not (isinstance(creators, list) and creators and isinstance(year, int)):
        return None
    family = str(creators[0]).split(",")[0].strip()
    if not (_AUTHOR.match(family) and _YEAR.fullmatch(str(year))):
        return None
    return f"{family}{' et al.' if len(creators) > 1 else ''}, {year}"


def _leads(citation: str, head: str) -> bool:
    """True when the citation already starts with the surname of ``head`` and holds its year."""
    family, year = head.split(",")[0].removesuffix(" et al."), head.rsplit(" ", 1)[1]
    return citation.lstrip().lower().startswith(family.lower()) and year in citation


def snapshot_reference(source: dict | None) -> Reference | None:
    """The data reference the accepted snapshot's primary source supports, or None.

    Only a DOI the researcher confirmed, with a confirmed citation, a first author and a year
    (Writing matches the data paper on both). The first author and the year come from the
    structured creators and year the source holds, else from the citation text, which must then
    start with a surname. Nothing is made up: a proposed or missing part gives no reference."""
    states = (source or {}).get("states") or {}
    doi, citation = (source or {}).get("doi"), (source or {}).get("citation")
    if (
        (source or {}).get("by") == "agent"
        and states.get("citation") == "proposed"
        and not isinstance(doi, str)
        and isinstance(citation, str)
    ):
        # a citation the documentation gives in plain text, kept as written, with no DOI to match
        try:
            return Reference(citation=citation, note=_DATA_NOTE, role="data", by="agent")
        except ValidationError:
            return None
    # a source the agent stands behind (a DOI record, or a citation it read) is carried as the
    # agent's; any other source needs both parts confirmed
    held = ("proposed", "confirmed")
    agent = (source or {}).get("by") == "agent" and {
        states.get("doi"),
        states.get("citation"),
    } <= set(held)
    if not agent and (states.get("doi") != "confirmed" or states.get("citation") != "confirmed"):
        return None
    if not isinstance(doi, str) or not isinstance(citation, str):
        return None
    head = _structured_head(source or {})
    if head is None and not (_AUTHOR.match(citation) and _YEAR.search(citation)):
        return None
    if head is not None and not _leads(citation, head):
        citation = f"{head}. {citation}"
    wanted = doi.strip().lower()
    # the DOI follows a citation that does not carry it
    for text in (citation, f"{citation} doi:{doi.strip()}"):
        try:
            reference = Reference(
                citation=text, note=_DATA_NOTE, role="data", by="agent" if agent else None
            )
        except ValidationError:  # longer than a reference may be
            return None
        if reference.doi == wanted:
            return reference
    return None


#: Why no data reference was made: a closed set, never prose.
REFERENCE_GAPS = ("no_doi", "doi_unconfirmed", "lookup_failed", "no_structured_author")


def _gap_of(source: dict) -> str | None:
    """The code in ``REFERENCE_GAPS`` that says why ``snapshot_reference`` found nothing; None for
    data that has no DOI by nature (the researcher's own or unpublished data), which is no gap."""
    states = source.get("states") or {}
    if states.get("doi") == "none_by_nature":
        return None
    if not source.get("doi"):
        return "no_doi"
    if states.get("doi") != "confirmed":
        return "doi_unconfirmed"
    if source.get("datacite") == "failed":
        return "lookup_failed"
    return "no_structured_author"


def add_snapshot_reference(run, source: dict | None) -> str | None:
    """The data reference of the accepted dataset snapshot, added to the run's case when
    ``snapshot_reference`` finds one. The Platform's own record: the version stays. Returns the
    code (``REFERENCE_GAPS``) of why none was made, else None."""
    reference = snapshot_reference(source)
    if reference is None:
        return _gap_of(source or {})
    case = load(run)
    updated = _with_reference(case, reference)
    if updated != case:
        _save(run, updated)
    return None


async def snapshot_source(db, app_state, stage_run) -> dict | None:
    """The primary source of the dataset snapshot a stage run published; None when there is none
    or it cannot be read."""
    artifact = await db.scalar(
        select(RunArtifact)
        .where(
            RunArtifact.stage_run_id == stage_run.id,
            RunArtifact.schema_id == HANDOFF_SCHEMAS[DatasetSnapshot],
        )
        .order_by(RunArtifact.version.desc())
        .limit(1)
    )
    if artifact is None:
        return None
    try:
        body = b"".join([chunk async for chunk in app_state.file_store.open(artifact.storage_key)])
        sources = DatasetSnapshot.model_validate_json(body).sources
    except (OSError, ValueError):
        return None
    return next((s for s in sources if s.get("id") == "primary"), None)


def set_dataset(run, dataset: CaseDataset) -> None:
    """Bind the case to the dataset snapshot and data card the accepted dataset stage produced.
    This is the Platform's record, not a change of the question, so the version stays."""
    _save(run, load(run).model_copy(update={"dataset": dataset}))


#: Why the Platform amended a settled case itself: the researcher redid the dataset stage.
REDONE_REASON = (
    "The dataset stage was redone and accepted with another research question; "
    "the stages after it ran on the earlier problem."
)


#: Why the Platform amended a settled case itself: the hypothesis stage pinned its question.
PINNED_REASON = "The hypothesis stage pinned the question of a run that began without one."
OPEN_REASON = "The accepted hypothesis set leaves the question open."
REFINED_REASON = "The researcher approved a question refined in the hypothesis set."


def restate_problem(
    run, problem: Problem | None, reason: str = REDONE_REASON, *, approved: bool = False
) -> Amendment | None:
    """A settled case takes a new problem as a disclosed amendment (the dataset stage redone, or
    the hypothesis stage's pinned question); None when the problem did not change."""
    case = load(run)
    if case.problem == problem or (
        case.problem and case.problem.source == "researcher" and not approved
    ):
        return None
    amendment = Amendment(
        version=case.version + 1, fields=["problem"], reason=reason, at=datetime.now(UTC)
    )
    update = {
        "problem": problem,
        "version": amendment.version,
        "amendments": [*case.amendments, amendment],
    }
    _save(run, case.model_copy(update=update))
    return amendment


#: Intents a confirmatory posture fits.
CONFIRMATORY_INTENTS = (IntentKind.test, IntentKind.compare)


def posture_error(intent: Intent, charter: Charter | None) -> str | None:
    """Why the charter's risk posture does not fit the intent, or None when it does."""
    if charter is None or charter.risk_posture != "confirmatory":
        return None
    if intent.kind in CONFIRMATORY_INTENTS:
        return None
    return (
        f"risk_posture confirmatory needs the intent test or compare; this case's intent is "
        f"{intent.kind.value}. Use exploratory, or change the intent."
    )


def run_posture(run) -> str:
    """``exploratory`` or ``confirmatory``: the charter's posture when the PI wrote one, else
    the intent's (only a test or a compare is confirmatory)."""
    case = load(run)
    if case.charter is not None:
        return case.charter.risk_posture
    return "confirmatory" if case.intent.kind in CONFIRMATORY_INTENTS else "exploratory"


def profile_domain(case: ResearchCase) -> str | None:
    """The research domain engines and the PI use: the case's first domain, lower case."""
    return case.domains[0].strip().lower() if case.domains else None


def _with_domain(charter: Charter, case: ResearchCase) -> Charter:
    """The domain of the charter's profile comes from the case; the PI does not choose it."""
    profile = charter.profile.model_copy(update={"domain": profile_domain(case)})
    return charter.model_copy(update={"profile": profile})


#: Params that stage runs before research cases carried; a rerun of one must not send them again.
_REPLACED_PARAMS = ("topic", "objective", "domains")


def with_case(inputs: Inputs, run) -> Inputs:
    """A copy of `inputs` that carries the run's current case at `params.case`, and none of the
    params the case replaced."""
    params = {k: v for k, v in inputs.params.items() if k not in _REPLACED_PARAMS}
    return inputs.model_copy(update={"params": {**params, "case": run.research_case}})


def with_seal(inputs: Inputs, seal: Seal | None) -> Inputs:
    """A copy of `inputs` that carries the run's latest seal at `params.seal`; without a seal the
    stale one is dropped."""
    params = {k: v for k, v in inputs.params.items() if k != "seal"}
    if seal is not None:
        params["seal"] = seal.model_dump(mode="json", by_alias=True)
    return inputs.model_copy(update={"params": params})


def title(case: ResearchCase, dataset_name: str | None) -> str:
    if case.problem is not None:
        return case.problem.text
    return f"Explore dataset {dataset_name}" if dataset_name else "Explore dataset"


def explores_dataset(run) -> bool:
    """True when the run's problem comes from the dataset stage's chosen question."""
    return load(run).intent.kind == IntentKind.explore_dataset


async def problem_from_brief(db, app_state, stage_run) -> Problem | None:
    """The problem the accepted dataset stage settled on, read from its newest brief; None when
    the stage chose no question, so the run stays open and the hypothesis stage forms one.

    Raises 409 CASE_PROBLEM_MISSING when the stage left neither a readable brief nor a data card,
    or a brief that cannot be read; the stage then stays completed and the researcher redoes it."""
    artifact = await db.scalar(
        select(RunArtifact)
        .where(RunArtifact.stage_run_id == stage_run.id, RunArtifact.schema_id == DATASET_BRIEF)
        .order_by(RunArtifact.version.desc())
        .limit(1)
    )
    if artifact is None:
        card = await db.scalar(
            select(RunArtifact.id)
            .where(
                RunArtifact.stage_run_id == stage_run.id,
                RunArtifact.schema_id == DATASET_DATA_CARD,
            )
            .limit(1)
        )
        if card is not None:
            return None  # a valid snapshot with no chosen question: the open case
        raise APIError(
            409,
            "CASE_PROBLEM_MISSING",
            "The dataset stage left neither a chosen question nor a data card, so there is "
            "nothing to build the research on. Redo the dataset stage, then accept it.",
        )
    try:
        body = b"".join([chunk async for chunk in app_state.file_store.open(artifact.storage_key)])
        chosen = DatasetBrief.model_validate_json(body).chosen
        if chosen is None:
            return None
        return Problem(text=chosen.text, source=_PROBLEM_SOURCE[chosen.source])
    except (OSError, ValueError):  # pydantic's ValidationError is a ValueError
        raise APIError(
            409,
            "CASE_PROBLEM_MISSING",
            "The dataset stage left a brief that cannot be read, so the research problem is "
            "unknown. Redo the dataset stage, then accept it.",
        ) from None


async def pinned_question(db, app_state, stage_run) -> tuple[ResearchQuestion | None, str | None]:
    """The question the stage pinned in its newest hypothesis set, and why a question the set
    carries is left out. No question and no reason when the stage has no set or pinned none."""
    artifact = await db.scalar(
        select(RunArtifact)
        .where(
            RunArtifact.stage_run_id == stage_run.id,
            RunArtifact.schema_id == HANDOFF_SCHEMAS[HypothesisSet],
        )
        .order_by(RunArtifact.version.desc())
        .limit(1)
    )
    if artifact is None:
        return None, None
    try:
        body = b"".join([chunk async for chunk in app_state.file_store.open(artifact.storage_key)])
        found = json.loads(body).get("question")
        if found is None:
            return None, None
        question = ResearchQuestion.model_validate(found)
        text = " ".join(question.text.split())
        if not TEXT_MIN <= len(text) <= TEXT_MAX:
            return None, (
                f"the question has {len(text)} characters; the case holds {TEXT_MIN} to {TEXT_MAX}"
            )
        return question.model_copy(update={"text": text}), None
    except (OSError, ValueError, AttributeError) as error:
        return None, f"the question of the set could not be read: {type(error).__name__}"


def pin_problem(
    run, question: ResearchQuestion | None, *, approved_refinement: bool = False
) -> Amendment | None:
    """Apply the accepted set's question, clearing a prior pin when the new set leaves it open."""
    previous = load(run).problem
    if question is None:
        if previous is None or previous.source != "hypothesis_proposed" or previous.original_text:
            return None
        return restate_problem(run, None, OPEN_REASON)
    if previous and (previous.source == "researcher" or previous.original_text):
        if not approved_refinement or question.refines != previous.text or not question.reason:
            return None
        problem = Problem(
            text=question.text,
            source="hypothesis_proposed",
            original_text=previous.original_text or previous.text,
        )
        return restate_problem(run, problem, REFINED_REASON, approved=True)
    if question.refines:
        return None
    problem = Problem(text=question.text, source="hypothesis_proposed")
    return restate_problem(run, problem, PINNED_REASON)


def _invalid(message: str) -> APIError:
    return APIError(422, "CASE_AMENDMENT_INVALID", message)


def amend(run, changes: dict, reason: str) -> Amendment:
    """Change a settled case in one new version and record the amendment.

    `changes` sets researcher fields (`problem` is the text; `intent` is `{kind, text}`) and
    charter fields, by name. The whole new case is validated; nothing is stored when it is not
    valid. Raises 409 CASE_NOT_SETTLED on a draft."""
    case = load(run)
    if case.status != "settled":
        raise APIError(
            409,
            "CASE_NOT_SETTLED",
            "The research case is not settled yet. Amendments change a settled case; "
            "until then the charter and the dataset stage still shape it.",
        )
    reason = reason.strip()
    if len(reason) < TEXT_MIN:
        raise _invalid(f"State the reason for the change in at least {TEXT_MIN} characters.")
    if not changes:
        raise _invalid("Name at least one field to change.")
    for name in changes:
        if name in SYSTEM_FIELDS:
            raise _invalid(f"The field '{name}' cannot be amended: the Platform sets it.")
        if name not in AMENDABLE_FIELDS:
            raise _invalid(
                f"'{name}' is not a field of the research case. Amendable fields: "
                f"{', '.join(AMENDABLE_FIELDS)}."
            )
    if case.charter is None and (named := [n for n in changes if n in CHARTER_FIELDS]):
        raise _invalid(f"This run has no charter, so {', '.join(named)} cannot be amended.")
    data = case.model_dump(mode="json")
    before = {k: v for k, v in data.items() if k not in ("version", "amendments")}
    charter = dict(data["charter"] or {})
    for name, value in changes.items():
        if name == "problem":
            data["problem"] = {"text": value, "source": "researcher"}
            if case.problem and case.problem.original_text:
                data["problem"]["original_text"] = case.problem.original_text
        elif name in CHARTER_FIELDS:
            charter[name] = value
        else:
            data[name] = value
    if any(name in CHARTER_FIELDS for name in changes):
        data["charter"] = charter
    amendment = Amendment(
        version=case.version + 1, fields=list(changes), reason=reason, at=datetime.now(UTC)
    )
    data["version"] = amendment.version
    data["amendments"] = [*data["amendments"], amendment.model_dump(mode="json")]
    try:
        amended = ResearchCase.model_validate(data)
    except ValidationError as exc:
        error = exc.errors()[0]
        place = ".".join(str(part) for part in error["loc"])
        raise _invalid(f"The amended case is not valid ({place}): {error['msg']}") from None
    if error := posture_error(amended.intent, amended.charter):
        raise _invalid(error)
    if amended.charter is not None:
        amended = amended.model_copy(update={"charter": _with_domain(amended.charter, amended)})
    after = {k: v for k, v in amended.model_dump(mode="json").items() if k in before}
    if after == before:
        raise _invalid("Nothing changed: the new values equal the current ones.")
    _save(run, amended)
    return amendment

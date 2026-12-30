"""Verify an accepted Workspace link and adapt its research snapshot to design input."""

from dataclasses import dataclass
from datetime import datetime
from typing import Any
from uuid import UUID

from logos_data.statements import (
    timing,
)
from logos_design import fill as fill_design
from logos_design import inputs, load
from logos_design.critique import NEWER, NOT_INDEPENDENT
from logos_design.decide import offered_metrics
from logos_design.model import (
    DataFacts,
    DataLimit,
    Decisions,
    FamilyFacts,
    FamilyMember,
    QuestionFacts,
)
from logos_design.parts import same_unit
from logos_design.problems import DesignError
from logos_question import design_input
from logos_question.framing import HYPOTHESIS_WITHDRAWN
from logos_question.handoff import HandoffRefused, read_snapshot
from logos_question.objects import Handed
from logos_question.rules import QUESTION_WITHDRAWN
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from management.core.errors import APIError
from management.datasets.models import DatasetVersion
from management.workspace import kinds, links, objects, products, runs
from management.workspace.data_use import usable, use_of
from management.workspace.design.facts import as_used, dictionary_of
from management.workspace.models import StudyRecord, Workspace
from management.workspace.statements import known

HANDED = "question.handed"
#: said in the input of a plan that moves for what the shape asks and nobody chose yet
AGAIN = "To be chosen again"
WITHDRAWN = (HYPOTHESIS_WITHDRAWN, QUESTION_WITHDRAWN)
UNREVIEWED = f"{NOT_INDEPENDENT}: the question, as it was handed on."


@dataclass(frozen=True)
class ApprovedInput:
    document: dict[str, Any]
    provenance: dict[str, Any]
    refs: list[dict[str, Any]]
    family: FamilyFacts | None


def family_of(document: dict[str, Any], sha256: str) -> FamilyFacts | None:
    """The hypotheses a snapshot handed on together, the same for each plan of them; None when
    one came alone. A rival is told apart by the checks of the others' plans: it is no primary
    test, and its own plan explores."""
    members = [
        FamilyMember(id=h["id"], statement=h["statement"], primary=not h.get("rival"))
        for h in design_input.targets(document).values()
    ]
    return FamilyFacts(key=sha256[:16], members=members) if len(members) > 1 else None


async def received(
    db: AsyncSession, workspace: Workspace, link_id: str
) -> tuple[StudyRecord, list[Handed]]:
    link = await links.current(db, workspace.project_id, link_id)
    if link.payload["data"]["target"]["workspace_id"] != str(workspace.id):
        raise APIError(404, "NOT_FOUND", "Not a link to this Workspace: choose one in its inbox")
    if link.status != links.ACCEPTED:
        raise APIError(409, "HANDOFF_NOT_ACCEPTED", "Accept the link to this Workspace first")
    return link, await links.question_snapshots(db, workspace.project_id, link)


async def build_input(
    db: AsyncSession, workspace: Workspace, link_id: str, sha256: str, fields: dict[str, Any]
) -> ApprovedInput:
    link, snapshots = await received(db, workspace, link_id)
    transfer = link.payload["data"]
    approved = [
        (snapshot, item)
        for snapshot, item in zip(snapshots, transfer["decision"]["approved_items"], strict=True)
        if snapshot.document_sha256 == sha256
    ]
    if len(approved) != 1:
        there = ", ".join(s.document_sha256 for s in snapshots) or "none"
        raise APIError(
            409, "HANDOFF_UNAVAILABLE", f"No approved snapshot {sha256} on this link: {there}"
        )
    snapshot, item = approved[0]
    fields = await _with_pinned_data(db, workspace, snapshot, fields)
    try:
        result = design_input.build(
            snapshot, fields, at=datetime.fromisoformat(transfer["response"]["at"]),
            known=await known(db, workspace.project_id),
        )  # fmt: skip
    except design_input.InputRefused as error:
        status = 409 if error.code == "INPUT_INCOMPLETE" else 422
        raise APIError(status, error.code, str(error)) from error
    document = snapshot.document or {}
    result["hypotheses"] = [_read_as_prediction(h, document) for h in result["hypotheses"]]
    review = document.get("critique") or {}
    reviewed = review.get("state") in ("done", "repaired") and review.get("basis_sha256")
    source = await db.get(Workspace, link.workspace_id)
    data = await _verified_data(db, workspace, snapshot, result["data"])
    question_ref = objects.ref(HANDED, item["object_id"], item["version"])
    data_ref = objects.ref("data.handoff", data.object_id, data.version)
    source_run = await runs.run_of(db, source.id, transfer["source"]["run_id"])
    conditions = list(
        dict.fromkeys(
            ([] if reviewed else [UNREVIEWED])
            + source_run.data.get("conditions", [])
            + transfer["decision"].get("conditions", [])
        )
    )
    return ApprovedInput(
        result,
        {
            "link_id": link_id,
            "link_version": link.version,
            "document_sha256": sha256,
            "question": question_ref,
            "data": data_ref,
            "conditions": conditions,
        },
        [question_ref, data_ref, objects.ref(links.LINK, link_id, link.version)],
        family_of(document, sha256),
    )


def _read_as_prediction(h: dict[str, Any], document: dict[str, Any]) -> dict[str, Any]:
    """An association tested as a prediction, in the terms of that test. Its sign is not one of the
    measure ("fewer absences, higher score" expects a better prediction too), and its size is in
    another unit: kept in the words of what was asked, never offered as the size of the plan."""
    asked = h.get("asked") or {}
    if h.get("question_type") != "predict" or asked.get("claim_kind") != "associate":
        return h
    if h.get("direction") != "no_difference":
        h = {**h, "direction": "increase"}
    if (size := asked.get("sesoi")) is not None:
        handed = next((x for x in document.get("hypotheses") or [] if x["id"] == h["id"]), {})
        unit = (handed.get("sesoi") or {}).get("metric") or "in its own measure"
        contrast = asked.get("contrast") or "The association"
        asked = {k: v for k, v in asked.items() if not k.startswith("sesoi")}
        asked["contrast"] = f"{contrast} (the size that matters there: {size:g} {unit})"
        h = {**h, "asked": asked, "sesoi_suggestion": None}
    return h


def question_of(approved: ApprovedInput, doc: inputs.DesignInput, hid: str) -> QuestionFacts:
    source = approved.provenance["question"]
    question = inputs.question_of(doc, hid, source["id"], source["version"])
    return question.model_copy(update={"external": False, "family": approved.family})


def first_choices(
    question: QuestionFacts, data: DataFacts, doc: inputs.DesignInput, hid: str, *, agent: bool
) -> tuple[Decisions, list[dict[str, Any]], str]:
    """The choices a plan takes from its input, the proposals beside them, and the level asked
    for. ``agent``: whoever goes on is to say the size that matters, with its source, unless the
    researcher gave it in the unit the plan measures: then it is theirs already. In another unit
    it stays a proposal, its unit beside it."""
    standard = load()
    offered = [
        *standard.metrics(data.outcome_kind).get("offered", []),
        *standard.metrics("compare_groups").get(data.outcome_kind, []),
        *standard.metrics("describe").get(data.outcome_kind, []),
    ]
    decisions, proposals = inputs.prefilled(doc, hid, offered)
    if agent:
        given = doc.hypothesis(hid).asked
        theirs = given is not None and given.sesoi_given_by == "researcher"
        if theirs and given is not None:
            outcome = doc.data.column(given.outcome or "")
            unit = given.sesoi_unit if given.sesoi_as_recorded else outcome and outcome.unit
            metric = decisions.primary_metric
            if metric is None and decisions.groups is not None:
                # the one the plan takes when nobody names another (``fill``)
                usual, _ = offered_metrics("compare_groups", data, standard)
                metric = next(iter(usual), None)
            theirs = bool(same_unit(given.sesoi_unit, metric, unit))
        decisions = decisions.model_copy(
            update={"sesoi": given.sesoi, "sesoi_unknown": False} if theirs else
            {"sesoi": None, "sesoi_basis": None, "sesoi_source": None, "sesoi_unknown": False}
        )  # fmt: skip
    # the level starts where the data allow it: confirmation only under the ceiling. The level
    # asked for is kept, and the lowered one is the platform's, not a decision of the person
    asked = decisions.level
    if asked == "confirmation":
        try:
            ceiling = fill_design(question, data, decisions).protocol.ceiling
        except DesignError:
            ceiling = None
        if ceiling is not None and ceiling.level == "exploration":
            decisions = decisions.model_copy(update={"level": "exploration"})
    return decisions, proposals, asked


def with_conditions(data: DataFacts, approved: ApprovedInput) -> DataFacts:
    """The data with what the question was handed on with as its first limitations, in place of
    what one before it was handed on with."""
    first = [
        DataLimit(id=f"handoff-condition-{i}", kind="handoff_condition", text=text)
        for i, text in enumerate(approved.provenance["conditions"], start=1)
    ]
    own = [x for x in data.limitations if x.kind != "handoff_condition"]
    return data.model_copy(update={"limitations": [*first, *own]})


#: the data fields the platform fills from its own records, never from who writes the input
PLATFORM_DATA = ("workspace_id", "clean_version_id", "sha256", "rows", "source", "dictionary")
#: what a snapshot's data says once Data published a corrected version in its place
REPLACED = (
    "Data published a corrected version since: a plan made here reads the corrected one by itself, "
    "with the same question and size. Nobody attaches it or approves it again."
)


async def pinned_data(
    db: AsyncSession, workspace: Workspace, snapshot: Handed
) -> dict[str, Any] | None:
    """The data version the snapshot was built on, read from the platform's records: the data
    handoff the snapshot pins and the publication it names, with its ``status`` (``in_use``
    until Data publishes another in its place or withdraws it). None when the snapshot pins none."""
    binding = snapshot.data_handoff
    if binding is None:
        return None
    row = await objects.creation(db, workspace.project_id, binding.object_id, binding.version)
    published_id = row.payload["data"].get("dataset_version_id") if row is not None else None
    if row is None or row.object_kind != "data.handoff" or not published_id:
        return None
    version = await db.get(DatasetVersion, UUID(published_id))
    if version is None:
        return None
    contract = row.payload["data"].get("research_contract") or {}
    return {
        "workspace_id": binding.workspace_id,
        "clean_version_id": published_id,
        "sha256": version.sha256,
        "rows": version.row_count,
        "source": (contract.get("context") or {}).get("domain")
        or (contract.get("dataset_version") or {}).get("source"),
        "columns": list(version.column_names),
        "dictionary": dictionary_of(
            row.payload["data"], version.column_names, timing(await known(db, workspace.project_id))
        ),
        "status": use_of(version),
    }


async def _with_pinned_data(
    db: AsyncSession, workspace: Workspace, snapshot: Handed, fields: dict[str, Any]
) -> dict[str, Any]:
    """``fields`` with what the platform's records hold where they are left out, so nobody types
    it again: the data version, hash and rows, the source, the unit and the columns. A value
    given is kept, and an id or hash is checked against the records like the rest; when a column
    was measured is always the project's."""
    pinned = await pinned_data(db, workspace, snapshot)
    given = fields.get("data", {})
    if pinned is None or not isinstance(given, dict):
        return fields
    unit = ((snapshot.document or {}).get("question") or {}).get("unit") or None
    held = {k: pinned[k] for k in PLATFORM_DATA} | {"unit": unit}
    if isinstance(typed := given.get("dictionary"), list):
        when = {c["name"]: {k: c[k] for k in ("measured", "timing")}
                for c in pinned["dictionary"] if "timing" in c}  # fmt: skip
        given = given | {"dictionary": [
            {k: v for k, v in c.items() if k != "timing"} | when.get(c.get("name"), {})
            if isinstance(c, dict) else c
            for c in typed
        ]}  # fmt: skip
    return {**fields, "data": {**{k: v for k, v in held.items() if v is not None}, **given}}


async def _verified_data(
    db: AsyncSession, workspace: Workspace, snapshot: Handed, data: dict[str, Any]
) -> StudyRecord:
    binding = snapshot.data_handoff
    if binding is None:
        raise APIError(409, "INPUT_DATA_MISMATCH", "Hand the question on again with its data")
    row = await objects.creation(db, workspace.project_id, binding.object_id, binding.version)
    if (
        row is None
        or row.object_kind != "data.handoff"
        or str(row.workspace_id) != binding.workspace_id
    ):
        raise APIError(409, "INPUT_DATA_MISMATCH", "Hand the question on again with its data")
    manifest = products.verified(row)
    if binding.product_sha256 and (
        manifest is None or binding.product_sha256 != manifest["sha256"]
    ):
        raise APIError(409, "PRODUCT_INTEGRITY", links.STUDY_CHANGED)
    published_id = row.payload["data"].get("dataset_version_id")
    if data["workspace_id"] != binding.workspace_id or data["clean_version_id"] != published_id:
        raise APIError(
            409, "INPUT_DATA_MISMATCH",
            "Use the data version pinned by the snapshot: leave data.workspace_id and "
            "data.clean_version_id out and the platform fills them",
        )  # fmt: skip
    version = await usable(db, workspace.project_id, published_id, "design")
    if (
        version.sha256 != data["sha256"]
        or version.row_count != data["rows"]
        or (manifest is not None and manifest["result"].get("dataset_sha256") != version.sha256)
    ):
        raise APIError(
            409, "INPUT_DATA_MISMATCH",
            "Input does not match the publication: leave data.sha256 and data.rows out "
            "and the platform fills them",
        )  # fmt: skip
    if absent := {c["name"] for c in data["dictionary"]} - set(version.column_names):
        raise APIError(
            409, "INPUT_DATA_MISMATCH",
            f"The dictionary names columns that were not published: {', '.join(sorted(absent))}",
        )  # fmt: skip
    return row


# --- the question after it was accepted ---------------------------------------------------------


async def snapshot_current(db: AsyncSession, link: StudyRecord, snapshot: Handed) -> bool:
    """Whether the study still is what ``snapshot`` describes, so a design can be made from it."""
    source = await db.get(Workspace, link.workspace_id)
    check = kinds.kind_of(source.kind).handoff_current
    return check is None or await check(db, source, snapshot)


@dataclass(frozen=True)
class Newer:
    """The version of a question that came after the one a plan answers. ``target``: the
    hypothesis there (or the question itself) that took the place of the plan's, None when none
    did, or another kind of question did. ``changed``: the parts a
    reader is told differ."""

    row: StudyRecord
    snapshot: Handed
    target: dict[str, Any] | None
    changed: list[str]


def _parts(snapshot: Handed, target: dict[str, Any]) -> dict[str, Any]:
    """The parts of a question by the name a reader is told when one changed."""
    binding = snapshot.data_handoff
    return design_input.asked_of(snapshot.document or {}, target) | {
        "wording": target["statement"], "what refutes it": target.get("refuted_if"),
        "data version": binding and (binding.object_id, binding.version),
    }  # fmt: skip


async def _since(
    db: AsyncSession, question: QuestionFacts
) -> tuple[Handed, list[tuple[StudyRecord, Handed]], set[str], str | None] | None:
    """The snapshot ``question`` was taken from, those published after it, the ids its hypothesis
    and its question went by since, and why one of them was withdrawn. None: typed in by hand."""
    handed = await db.scalar(
        select(StudyRecord).where(
            StudyRecord.object_kind == HANDED, StudyRecord.kind == "object.committed",
            StudyRecord.object_id == question.object_id, StudyRecord.version == question.version,
        ).limit(1)
    )  # fmt: skip
    if handed is None:
        return None
    first = Handed.model_validate(handed.payload["data"])
    ids = {(question.hypothesis or {}).get("id"), first.question} - {None}
    later, withdrawn = [], None
    for row in await db.scalars(
        select(StudyRecord).where(
            StudyRecord.workspace_id == handed.workspace_id, StudyRecord.seq > handed.seq,
            StudyRecord.kind == "object.committed",
            StudyRecord.object_kind.in_(
                (HANDED, "question.question", "question.hypothesis", "question.decision")
            ),
        ).order_by(StudyRecord.seq)
    ):  # fmt: skip
        data = row.payload["data"]
        if row.object_kind == HANDED:
            later.append((row, Handed.model_validate(data)))
        elif row.object_kind != "question.decision":
            if ids & set(data.get("based_on") or []):
                ids.add(data["id"])
        elif data.get("stop") in WITHDRAWN and data.get("subject") in ids:
            withdrawn = data.get("reason") or "no reason was given"
    if later and (stopped := (later[-1][1].document or {}).get("stopped")):
        withdrawn = stopped.get("why")
    return first, later, ids, withdrawn


async def newer(
    db: AsyncSession, question: QuestionFacts, accepted: set[tuple[str, int]] | None = None
) -> Newer | None:
    """The newest version of the question a plan answers, when it is not the plan's own.
    ``accepted``: among these published ones only."""
    found = await _since(db, question)
    if found is None:
        return None
    first, later, ids, _ = found
    later = [x for x in later if accepted is None or (x[0].object_id, x[0].version) in accepted]
    if not later:
        return None
    row, snapshot = later[-1]
    if snapshot.document_sha256 == first.document_sha256:
        return None
    before = design_input.targets(first.document or {})
    there = design_input.targets(snapshot.document or {})
    mine = before.get((question.hypothesis or {}).get("id"))
    target = next((h for i, h in there.items() if i in ids), None)
    if target is None and mine is not None and not mine.get("rival"):
        # written anew, with no link to the one before: the one the question stands on is it
        one, other = ([h for h in x.values() if not h.get("rival")] for x in (before, there))
        target = other[0] if len(one) == len(other) == 1 else None
    if mine is None or target is None:
        return Newer(row, snapshot, None, [])
    old, new = _parts(first, mine), _parts(snapshot, target)
    changed = [k.replace("_", " ") for k in {**old, **new} if old.get(k) != new.get(k)]
    return Newer(row, snapshot, None if "claim kind" in changed else target, changed)


def what_changed(found: Newer) -> str:
    if found.target is None:
        return "It no longer asks what this plan tests."
    return f"What changed: {', '.join(found.changed)}." if found.changed else ""


async def newer_note(db: AsyncSession, question: QuestionFacts) -> str:
    """What a reader of a plan is told when its question was handed on again, changed; "" when it
    was not. It stops nothing: the plan answers the version it accepted."""
    found = await newer(db, question)
    if found is None:
        return ""
    return f"{NEWER} This plan answers the one before. {what_changed(found)}".strip()


async def ensure_stands(
    db: AsyncSession, question: QuestionFacts, provenance: dict[str, Any]
) -> None:
    """A plan may go on with the exact question it accepted, unless that one was withdrawn."""
    found = await _since(db, question)
    try:
        if found is None or found[0].document_sha256 != provenance["document_sha256"]:
            raise HandoffRefused("The question this plan accepted is not on the record as it was.")
        read_snapshot(found[0])
    except HandoffRefused as error:
        raise APIError(
            409, "HANDOFF_UNAVAILABLE", f"{error} Accept a new link from the Question Workspace."
        ) from error
    if found[3] is not None:
        raise APIError(
            409, "QUESTION_WITHDRAWN",
            f"The question of this plan was withdrawn: {found[3]}. To go on, hand on another one "
            "from the Question Workspace and accept its link here.",
        )  # fmt: skip


async def followed(
    db: AsyncSession, workspace: Workspace, question: QuestionFacts
) -> tuple[Newer, str] | None:
    """The newer version of its question a plan is to go on with, as its researcher accepted it
    here, with its link; None when they accepted none."""
    here = {}
    for link in await links.links_of(db, workspace.project_id):
        if (
            link["status"] == links.ACCEPTED
            and link["target"]["workspace_id"] == str(workspace.id)
        ):  # fmt: skip
            for i in link["decision"]["approved_items"]:  # the latest link comes first
                here.setdefault((i["object_id"], i["version"]), link["id"])
    found = await newer(db, question, set(here))
    return None if found is None else (found, here[found.row.object_id, found.row.version])


async def moved_fields(
    db: AsyncSession, workspace: Workspace, found: Newer, doc: dict[str, Any], spec: dict[str, Any]
) -> dict[str, Any]:
    """The design fields (``build_input``) for the newer version of the question of a plan made
    from the input ``doc``: the shape of the plan alone, as each choice is made again."""
    pinned, target = await pinned_data(db, workspace, found.snapshot) or {}, found.target or {}
    document = found.snapshot.document or {}
    question, held = document.get("question") or {}, doc["data"]
    # what the newer question compares, in its own words: no tool sets this text later, so with a
    # placeholder the reviewer asked for it at every round and nobody could answer
    said = [(target.get("test") or {}).get("quantity"), target.get("statement"), AGAIN]
    compared = next(x for x in said if len(x or "") >= 3)
    fields = {k: spec[k] for k in ("question_type", "claim", "primary") if k in spec} | {
        "id": target["id"], "direction": "none",
        "contrast": {"kind": spec["contrast"]["kind"], "text": compared},
    }  # fmt: skip
    if target.get("look") != "after":  # never taken for untouched when the one before was not
        fields["origin"] = {"kind": spec["origin"]["kind"]}
    if len(question.get("population") or "") < 3:
        fields["population"] = {"text": AGAIN}
    data = {k: v for k, v in held.items() if k not in (*PLATFORM_DATA, "unit") and v is not None}
    data["dictionary"] = as_used(
        pinned.get("dictionary") or [],
        [inputs.ColumnSpec.model_validate(c) for c in held.get("dictionary") or []],
    )
    if not question.get("unit") and held.get("unit"):
        data["unit"] = held["unit"]
    return {
        "data": data, "hypotheses": [fields],
        **{k: doc[k] for k in ("researcher", "constraints") if doc.get(k)},
    }  # fmt: skip

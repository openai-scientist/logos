"""The artifacts the stage publishes, built from the workspace.

The builders read the workspace loosely: the hand-off is built even when contract items are still
open, and the run's gaps say what is missing. The data card stays the primary artifact; the runner
and the later stages read it. It takes from the snapshot every field the snapshot states; the
verdict and its rules, the researcher's answers and the access records are not in the snapshot, so
those come from the workspace. The brief names the exact bytes of the card by their hash."""

from __future__ import annotations

from collections import Counter
from typing import Any

from logos_contract.artifacts import (
    AccessRecord,
    DataCard,
    DatasetBrief,
    Question,
    Split,
    SurveyDesign,
)
from logos_contract.disclosure import disclose
from logos_contract.erp import DATA_INTELLIGENCE, PROVENANCE, ErpSection
from logos_contract.handoff import DatasetSnapshot, Fitness, ResearcherAnswer
from logos_contract.handoff_dataset import MIXED_UNIT, SCALE_SHIFT
from logos_contract.handoff_decisions import FITNESS, ORIGIN_PART, QUESTION_COLUMN, Decision
from logos_engine import StepError, research_ledger
from logos_engine.erp import data_intelligence_whole, ledger_of
from logos_engine.harness import REVIEWERS_FAILED, Workspace, review_failure_lines
from logos_engine.harness.stage_review import STAGE_REVIEW_POINTS
from logos_engine.store import encode, sha256
from logos_tables.quality import suppress_together
from logos_tables.split import split_copy_rule, split_seed

from logos_dataset import (
    card_lines,
    confirmations,
    consequences,
    describe,
    ida_summary,
    impact,
    kinds,
    label_groups,
    ledger,
    method_notes,
    orders,
    outcome_floor,
    record,
    table_profile,
    variants,
)
from logos_dataset.brief import render_brief
from logos_dataset.card import render_markdown, without_small_changes
from logos_dataset.card_words import in_language
from logos_dataset.data.fitness import limit_records
from logos_dataset.derived import (
    bounds_from_data,
    cleaned_card,
    pair_fitness_of,
    sensitivity_requests,
    split_inputs,
    timeline_of,
    verdict,
)
from logos_dataset.figure import flow_svg
from logos_dataset.finding_text import with_code_answer, with_zero_answer
from logos_dataset.jsonsafe import to_jsonable
from logos_dataset.sensitive import marks_of
from logos_dataset.tools.data_source import DATA_SOURCE, uploaded
from logos_dataset.tools.fitness import signal_not_fit
from logos_dataset.tools.provenance import DOCS_READ, PROVENANCE_ASKED
from logos_dataset.tools.public import search_gaps, search_record
from logos_dataset.workspace import (
    DESIGN_FLAGS,
    PRIMARY,
    anomalies_of,
    card_shown,
    code_answers,
    current_leads,
    dictionary_of,
    findings_of,
    is_exploring,
    limits_of,
    outcome_column,
    population_counts,
    published_split,
    question_rows,
    seeks_research_question,
    sources_of,
    stated_limits,
    survey_answers,
    survey_design,
)

SNAPSHOT_ID = "dataset-snapshot"
#: The source mark of a label that is the dictionary's meaning, by the mark of that meaning.
_LABEL_FROM = {"model": "llm", "codebook": "codebook", "file": "file", "researcher": "researcher"}
_CARD_ROLE = {"outcome": "target", "exposure": "input", "covariate": "input", "filter": "input"}
#: Counts that can be small. The snapshot shows none of them between 1 and ``min_cell - 1``.
_SMALL = ("failing", "below", "above", "n_missing", "n_changed", "rows_checked")
#: What of a dictionary row stays in the workspace: the timeline publishes the time order, and the
#: decisions publish who read each attribute and why.
_WORKING_FIELDS = ("time_axis", "time_claim", "unit_claim", "source_marks", "reasons")
#: The fields of a dictionary row whose source a later stage may need: the snapshot row carries
#: ``origin``, the source mark of each (code, model, file, codebook or researcher).
_ORIGIN_FIELDS = ("type", "meaning", "unit", "role", "measure")


def _mark(row: dict[str, Any], field: str, records: list[Decision]) -> str | None:
    """Who the record in force names for one attribute of the row. A write the record refused
    (an agent's reading over the researcher's) leaves the row's own mark, so the origin never
    names a decider for a value they did not give."""
    found = ledger.in_force(records, ledger.ROW_KINDS[field], row["column"])
    if found is not None and found.value == row.get(field):
        return ledger.mark_of(found)
    return (row.get("source_marks") or {}).get(field)


def _published_row(row: dict[str, Any], records: list[Decision]) -> dict[str, Any]:
    origin = {f: mark for f in _ORIGIN_FIELDS if (mark := _mark(row, f, records))}
    return {
        **{k: v for k, v in row.items() if k not in _WORKING_FIELDS},
        **({"origin": origin} if origin else {}),
    }


_STALE_SPLIT_GAP = (
    "split: the split of this run was drawn for a table or a question that no longer stands, so "
    "none is published and the later stages have no parts to read"
)


# -- data_card.json and data_card.md ----------------------------------------------------------


NO_DATASET_CHOSEN = "NO_DATASET_CHOSEN"


def validation_licence_gaps(ws: Workspace) -> list[str]:
    """One gap per validation source with no recorded licence. The Platform sends the file of a
    validation source without one and the source is never joined, so the work goes on."""
    return [
        f"source {s['id']}: the licence of this validation source is not recorded"
        for s in sources_of(ws)
        if s["role"] == "validation" and not s.get("licence")
    ]


def _attributes_of(snapshot: DatasetSnapshot) -> dict[str, Any]:
    """The attributes the snapshot states of the primary source; empty before they are set."""
    return next((s.get("attributes") or {} for s in snapshot.sources if s["id"] == PRIMARY), {})


def _standing_split(ws: Workspace) -> dict[str, Any]:
    """The split the run stands on; empty before the run decides one and when it was drawn for a
    table or a question that no longer stands. The card and the snapshot both read this one, so no
    later stage draws from a split the card does not state."""
    stored: dict[str, Any] = ws.get("split") or {}
    return stored if stored.get("inputs") == split_inputs(ws) else {}


def _run_split(ws: Workspace) -> Split | None:
    """The split the run uses, as the card states it: the seal records this digest. None when none
    stands or when its counts are withheld and the card cannot state them."""
    stored = _standing_split(ws)
    if not stored:
        return None
    published = published_split(stored, limits_of(ws).min_cell)
    if not published["parts"]:
        return None
    sha = next(s["sha256"] for s in sources_of(ws) if s["id"] == PRIMARY)
    return Split(
        method=stored["method"],
        unit_column=stored.get("unit_column"),
        copy_rule=split_copy_rule(stored),
        seed=split_seed(sha),
        exploration_fraction=stored["fractions"].get("exploration", 0.0),
        n_exploration=published["parts"].get("exploration", 0),
        n_confirmation=published["parts"].get("confirmation", 0),
        n_reserve=published["parts"].get("reserve", 0),
        mask_sha256=stored["mask_digest"],
    )


def _card(ws: Workspace) -> DataCard:
    if ws.get("data_card") is None:
        # The run came without data and imported none: there is nothing to hand off.
        searched = bool((ws.get("public_data") or {}).get("searches"))
        raise StepError(
            NO_DATASET_CHOSEN,
            "No dataset was imported. "
            + (
                "The public datasets found are listed in candidates.md: request access to one, "
                "or upload your own dataset, then start a new run."
                if searched
                else "Upload a dataset, then start a new run."
            ),
        )
    cleaned = without_small_changes(cleaned_card(ws), ws.get("data_card"), limits_of(ws).min_cell)
    card = DataCard.model_validate(card_shown(ws, cleaned))
    card.split = _run_split(ws)
    snapshot = build_snapshot(ws)
    rows = {r["column"]: r for r in snapshot.dictionary}
    described: set[str] = set()
    for v in card.variables:
        row = rows.get(v.name)
        if row is None:
            continue
        # the dictionary owns the role: a model's role on the card counts for nothing
        v.role = _CARD_ROLE.get(row.get("role"), "none")
        if row.get("measure") == "ordinal" and v.measure != "ordinal":
            v.measure, v.measure_source = "ordinal", "code"
        if row.get("meaning"):  # the dictionary owns the meaning: a correction is made there
            v.description = row["meaning"]
            described.add(v.name)
            if not v.label:  # a column with no label of the file or the model shows its meaning
                v.label = row["meaning"][: describe.MAX_LABEL].strip()
                v.label_source = _LABEL_FROM.get(
                    (row.get("source_marks") or {}).get("meaning") or "code", "code"
                )
    placed = snapshot.timeline.columns if snapshot.timeline else {}
    gaps = [
        f"dictionary: {column}: {record.UNPLACED}"
        for column, claim in placed.items()
        if claim.status == "unknown"
        and rows[column].get("role") != "key"
        and not snapshot.timeline.placed_by_answer(column)
    ]
    if ws.get("split") and not _standing_split(ws):
        gaps.append(_STALE_SPLIT_GAP)
    gaps += validation_licence_gaps(ws)
    gaps += search_gaps(ws)
    requirements = snapshot.cleaning_recipe.get("plan_requirements") or []
    gaps += [f"plan: {p['what']}: {p['reason']}" for p in requirements]
    gaps += [
        f"{c['columns'][0]}: {c['flag']}"
        for c in snapshot.data_checks
        if c.get("kind") == "leakage_flag"
    ]
    if (attributes := _attributes_of(snapshot)) and not attributes.get("confirmed"):
        gaps.append(
            "source attributes: measurement, design, sampling, the larger set and whether the "
            "sample represents it are the agent's reading; the researcher has not confirmed them"
        )
    answers = survey_answers(ws)
    for v in card.variables:
        roles = [DESIGN_FLAGS[f].replace("strata", "stratum") for f in v.flags if f in DESIGN_FLAGS]
        if roles and v.name not in answers:
            gaps.append(
                f"survey design: {v.name} may be a {' or '.join(roles)} of the sample and the "
                "researcher has not said; analyses do not use it"
            )
    if design := survey_design(ws):
        card.design = SurveyDesign(**design)
    card.sensitive = marks_of(ws)
    # a column the dictionary now describes is no longer one the model left undescribed
    gone = {describe.not_described(n) for n in described}
    card.gaps = [g for g in dict.fromkeys([*card.gaps, *gaps]) if g not in gone]
    for entry in (ws.get("questions") or {}).get("access", []):
        access = AccessRecord.model_validate(entry)
        if access not in card.access:
            card.access.append(access)
    card.access += _early_reads(ws)
    return card


#: The checks of a unit problem that read the values of every numeric column before an outcome
#: is defined. They stay on the outcome: a measurement error is not an estimate.
_EARLY_READERS = (SCALE_SHIFT, MIXED_UNIT)


def _early_reads(ws: Workspace) -> list[AccessRecord]:
    """One record for each finding of ``_EARLY_READERS`` that names the column later defined as
    the outcome: the check read that column's values before the plan was locked. Only the name of
    the column, the column it was split by, the levels and the ratio or power are said."""
    outcome = outcome_column(ws)
    records = []
    for a in anomalies_of(ws):
        if a["kind"] not in _EARLY_READERS or not outcome or a["columns"][:1] != [outcome]:
            continue
        measure = (
            f"power of ten {a['power']}" if a["kind"] == SCALE_SHIFT else f"ratio {a['ratio']:.0f}"
        )
        levels = f", levels {', '.join(map(str, a['levels']))}" if a.get("levels") else ""
        records.append(
            AccessRecord(
                actor="code",
                what=f"check {a['kind']} read the values of {outcome} before the outcome was "
                "defined",
                rows="all",
                detail=f"{outcome} by {a['columns'][1]}{levels}; {measure}",
            )
        )
    return records


def build_data_card(ws: Workspace) -> dict[str, Any]:
    return to_jsonable(_card(ws).model_dump(mode="json"))


def build_final_card(ws: Workspace) -> dict[str, Any]:
    """The hand-off at the end of the run. A not_fit verdict raises its signal here, so it
    reaches the published metadata even when the agent never accepted the verdict."""
    signal_not_fit(ws)
    return build_data_card(ws)


def _accepted(
    ws: Workspace, computed: tuple[Fitness, list[str], list[str]] | None
) -> Decision | None:
    """The researcher's record of the verdict when it accepted the verdict code computes now. A
    verdict accepted before the question map, the split, the attributes or the recipe changed is
    no longer the one published, so its acceptance does not carry over; the verdict is never
    accepted for the researcher by anyone else."""
    found = ledger.in_force(ledger.held(ws), FITNESS, "table")
    if found is None or computed is None or found.by != "researcher":
        return None
    kind, reasons, rules = computed
    same = found.value == {"verdict": kind.value, "reasons": reasons, "rules": rules}
    return found if same else None


def build_data_card_markdown(ws: Workspace) -> str:
    """The card as text, with its fixed words in the language the run is read in."""
    return in_language(_data_card_text(ws), ws.ctx.language)


def _data_card_text(ws: Workspace) -> str:
    computed = verdict(ws)
    accepted = _accepted(ws, computed)
    snapshot = build_snapshot(ws)
    return render_markdown(
        _card(ws),
        fitness=computed,
        accepted_by="researcher" if accepted is not None else None,
        attributes=_attributes_of(snapshot),
        snapshot=snapshot,
        provenance=snapshot.origin.get("parts"),
        origin=snapshot.origin,
        asked_lines=card_lines.lines(ws.get(card_lines.LINES)),
        provided_by_author=snapshot.origin.get("provided_by") == "author",
        key_points=impact.key_points(
            snapshot.findings,
            record.question_columns(snapshot),
            limits_of(ws).top_findings,
            (ws.get(consequences.NOTES) or {}).get("notes"),
        ),
        variant_lines=variants.lines(ws.get(variants.PROPOSALS)),
        group_lines=label_groups.lines(ws.get(label_groups.PROPOSALS)),
        method_lines=method_notes.lines(ws.get(method_notes.NOTES)),
        fix_lines=kinds.lines(ws),
        order_lines=orders.lines(ws),
        confirm_lines=confirmations.lines(ws),
        meaning_sources=Counter(
            (row.get("source_marks") or {}).get("meaning", "code") for row in dictionary_of(ws)
        ),
    )


def build_flow_figure(ws: Workspace) -> str | None:
    """The participant-flow figure; None while there is no question or no split to draw."""
    if ws.get("data_card") is None:
        return None
    snapshot = build_snapshot(ws)
    if not record.question_columns(snapshot) or not snapshot.split:
        return None
    card = _card(ws)
    return flow_svg(
        record.row_flow(card, snapshot),
        record.missing_by_question(card, snapshot),
        card.min_cell,
        card.title,
    )


# -- dataset_snapshot.json --------------------------------------------------------------------


def _scrub(node: Any, min_cell: int) -> Any:
    """``node`` with every small count in ``_SMALL`` replaced by None."""
    if isinstance(node, dict):
        scrubbed = {k: _scrub(v, min_cell) for k, v in node.items()}
        small = suppress_together({k: v for k, v in scrubbed.items() if k in _SMALL}, min_cell)
        return {**scrubbed, **small}
    if isinstance(node, list):
        return [_scrub(v, min_cell) for v in node]
    return node


def _data_checks(ws: Workspace) -> list[dict]:
    stored = ws.get("data_checks") or {"checks": [], "runs": {}}
    listed: list[dict[str, Any]] = [
        {
            **c,
            "run": stored["runs"].get(c["id"]),
            **({"bound_from_data": taken} if (taken := bounds_from_data(ws, c)) else {}),
        }
        for c in stored["checks"]
    ]
    listed += [
        {
            "id": f"{w['kind']}:{'+'.join(w['columns'])}",
            "kind": w["kind"],
            "columns": w["columns"],
            "reason": w["reason"],
            **({"source_mark": "model"} if w["kind"] == "no_bound" else {}),
        }
        for w in ws.get("check_waivers") or []
    ]
    listed += [
        {
            "id": f"leakage:{f['column']}",
            "kind": "leakage_flag",
            "columns": [f["column"]],
            "flag": f["flag"],
        }
        for f in (ws.get("leakage") or {}).get("flags", [])
    ]
    # a column the data Workspace forbids (known only after the outcome) is a leakage flag here,
    # the one the hypothesis stage reads: the Workspace's decision, not this stage's guess
    flagged = {c for item in listed if item["kind"] == "leakage_flag" for c in item["columns"]}
    listed += [
        {
            "id": f"leakage:{column}",
            "kind": "leakage_flag",
            "columns": [column],
            "flag": "forbidden_by_data_workspace",
            "rule": c.get("rule"),
        }
        for c in research_contract(ws).get("constraints") or []
        if c.get("kind") == "forbidden_column"
        for column in c.get("columns") or []
        if column not in flagged
    ]
    return listed


def research_contract(ws: Workspace) -> dict[str, Any]:
    """The research contract of the data Workspace version this run reads, when it was published
    from one (``params["dataset"]["research_contract"]``); empty otherwise."""
    params = getattr(getattr(ws, "ctx", None), "params", None) or {}
    return dict((params.get("dataset") or {}).get("research_contract") or {})


def _verdict_of(
    computed: tuple[Fitness, list[str], list[str]] | None, accepted: bool
) -> dict[str, Any]:
    """The verdict of the whole table for the question: what code computes now, its reasons and
    rules, and whether the researcher accepted exactly this verdict. Empty before there is one."""
    if computed is None:
        return {}
    kind, reasons, rules = computed
    return {
        "verdict": kind.value,
        "reasons": reasons,
        "rules": rules,
        "accepted_by": "researcher" if accepted else None,
    }


def _with_kind(
    row: dict[str, Any],
    held: dict[str, dict[str, Any]],
    coded: dict[str, Any],
    standing: dict[str, list[str]],
) -> dict[str, Any]:
    """The row with the kind a model named for its column, once code found that it fits, and the
    coding of its ordered labels with its status and range."""
    column = row["column"]
    record = held.get(column) or {}
    found = {**row, "semantic_type": record["kind"]} if record.get("fit") else dict(row)
    if column in standing and row.get("type") == "string":
        found["measure"] = "ordinal"
    if (entry := coded.get(column)) and (
        not orders.in_force(entry)
        or [item["label"] for item in entry["labels"]] == standing.get(column)
    ):
        low, high = orders.value_range(entry)
        found["order_coding"] = {**entry, "range": {"min": low, "max": high}}
    return found


def _covered_rows(rows: list[dict[str, Any]], records: list[Decision]) -> list[dict[str, Any]]:
    """The rows of the question map, each with the column, the coverage and who answered for it
    from the record in force for that row."""
    out = []
    for subject, row in zip(ledger.row_subjects(rows), rows, strict=True):
        found = ledger.in_force(records, QUESTION_COLUMN, subject)
        out.append(
            row
            if found is None or found.value is None
            else {**row, **found.value, "coverage_by": found.by}
        )
    return out


#: The limits of data the author provided: how the package says where it came from, and the one
#: statement it cannot make for the author. Neither is a question.
_SOURCE_NOT_STATED = "source: the researcher did not state where the data came from"
_ETHICS_TO_COME = "ethics/consent statement: to be provided by the author"


def _read_for_upload(ws: Workspace) -> tuple[dict[str, str], dict[str, str]]:
    """What code read of an upload's documentation: each part's value, and the quote it rests on
    (a part a DOI record states has the record as its source and no quote)."""
    read = (ws.get(DOCS_READ) or {}).get("parts") or {}
    values = {part: said["value"] for part, said in read.items()}
    quotes = {part: said["quote"] for part, said in read.items()}
    held = ws.get(DATA_SOURCE) or {}
    values.update(held.get("fields") or {})
    return values, quotes


def _origin(records: list[Decision], ws: Workspace) -> dict[str, Any]:
    """Where the data came from, each part as the researcher's record in force states it. An upload
    is a way the file arrived, not a statement of where the data came from: the kind of data stays
    unstated until the documentation proposes a published source (a DOI, a citation, an address or
    a licence), when it is proposed as published with that passage; the parts a published dataset
    has are then the documentation's proposals, and none of them reads as none by nature, which
    belongs to data the researcher said is unpublished. Whatever the researcher said of the source
    in their own words stands over all of that."""
    parts = dict.fromkeys(r.subject for r in records if r.kind == ORIGIN_PART)
    found = {p: ledger.in_force(records, ORIGIN_PART, p) for p in parts}
    given = {p: r.value for p, r in found.items() if r is not None}
    if "data_kind" in given or not uploaded(ws):
        # the data are the author's own only when the researcher said so
        by_author = {"provided_by": "author"} if given.get("data_kind") == "own_unpublished" else {}
        return {**record.origin_of(given or None), **by_author}
    read, quotes = _read_for_upload(ws)
    proposed = {p: v for p, v in read.items() if p not in given and p in record.FIELDS}
    published = next((p for p in record.PUBLISHED_PARTS if p in proposed), None)
    own = {
        **given,
        **proposed,
        **(
            {"data_kind": "published", record.STATE_PREFIX + "data_kind": "proposed"}
            if published
            else {}
        ),
        **{record.STATE_PREFIX + p: "proposed" for p in proposed},
    }
    origin = record.origin_of(own)
    extra = [] if published else [_SOURCE_NOT_STATED]
    extra += [] if published or "ethics" in {*given, *proposed} else [_ETHICS_TO_COME]
    return {
        **origin,
        "quotes": {
            **{p: q for p, q in quotes.items() if p in proposed},
            **({"data_kind": quotes[published]} if published and published in quotes else {}),
        },
        # what the documentation said of a part the researcher then stated in their own words
        "superseded": {p: q for p, q in quotes.items() if p in given},
        "limits": [*origin["limits"], *extra],
    }


#: The parts of the origin that describe the source itself and go into its entry.
_OF_THE_SOURCE = (
    "licence",
    "citation",
    "source_url",
    "doi",
    "release",
    "data_kind",
    "availability",
    "ethics",
)


def _documented(source: dict[str, Any], origin: dict[str, Any]) -> dict[str, Any]:
    """What the source states of itself, from what the researcher confirmed of it and what its
    record holds, with who stands behind each: a part the researcher said wins over the record; a
    value only the record holds is proposed; a part nobody said is unknown and carries no value."""
    parts, said = origin["parts"], origin["states"]
    found: dict[str, Any] = {}
    states: dict[str, str] = {}
    for field in _OF_THE_SOURCE:
        text = parts[field]
        if text != record.NOT_STATED and said[field] != "unknown":
            found[field], states[field] = text, said[field]
        elif source.get(field):
            states[field] = "proposed"
        else:
            states[field] = "unknown"
    if "data_kind" not in found:
        published = bool(source.get("doi")) or source.get("origin") == "public"
        found["data_kind"] = "published" if published else "unknown"
        states["data_kind"] = "proposed" if published else "unknown"
    if found["data_kind"] not in record.NONE_BY_NATURE:  # these two are for unpublished data
        states = {k: v for k, v in states.items() if k not in ("availability", "ethics")}
    return {**found, "states": states}


def _datacite(ws: Workspace, origin: dict[str, Any]) -> dict[str, Any]:
    """The creators and the year DataCite states, as fields a citation is matched on, for the DOI
    the researcher confirmed; nothing for any other DOI, so the fields never belong to a paper."""
    held = ws.get(DATA_SOURCE) or {}
    confirmed = origin["parts"]["doi"]
    if str(held.get("doi")).lower() != confirmed.lower():
        return {}
    if held.get("lookup_failed"):
        return {"datacite": "failed"}
    if not (held.get("creators") and held.get("year")):
        return {}
    return {"creators": held["creators"], "year": held["year"]}


def _found_by_agent(
    ws: Workspace, source: dict[str, Any], origin: dict[str, Any]
) -> dict[str, Any]:
    """The source says the agent, not the researcher, stands behind its citation. A dataset the
    agent imported by its DOI takes its citation from the record of that DOI, with the creators
    and the year that record states."""
    if uploaded(ws):  # a citation its documentation gives is the agent's proposal, with its quote
        return {"by": "agent"} if origin["states"]["citation"] == "proposed" else {}
    if source.get("origin") != "public" or not source.get("doi"):
        return {}
    if origin["states"]["doi"] == "confirmed":
        return {}
    imported = (ws.get("public_data") or {}).get("imported") or {}
    held = {k: imported[k] for k in ("creators", "year") if imported.get(k)}
    if not held:  # the record of the DOI could not be read: the citation stays a proposal
        return {"by": "agent"}
    # what the DOI record states stands as confirmed from that record
    states = {**_documented(source, origin)["states"]}
    states.update({k: "confirmed" for k in ("doi", "citation", "source_url") if source.get(k)})
    return {"by": "agent", **held, "created_by": "; ".join(held["creators"]), "states": states}


def _findings_as_answered(ws: Workspace) -> list[dict[str, Any]]:
    """The findings with the closing sentence of a zero-outcome finding read from the researcher's
    answer, so the card and the snapshot never say a 0 they excluded still counts as real, and a
    suspect code with the reading they gave of it."""
    said = outcome_floor.answers(ws)
    codes = code_answers(ws)
    return [
        with_code_answer(
            with_zero_answer(f, said.get((f["columns"] or [""])[0])), codes.get(f["id"])
        )
        for f in findings_of(ws)
    ]


def _audit_gaps(ws: Workspace) -> dict[str, str]:
    gaps = dict(ws.get(REVIEWERS_FAILED) or {})
    if reason := ws.review_stop_reason():
        gaps["Dataset"] = reason
    return gaps


def researcher_answers(ws: Workspace) -> list[ResearcherAnswer]:
    """Every answer the researcher gave at a gate of this stage, "I don't know" included, with the
    question as the gate showed it, so a later stage reads what was asked and does not ask it
    again. An answer an agent gave in the researcher's place is not listed."""
    return [
        ResearcherAnswer(
            stage=ledger.STAGE,
            action=e.action if not e.action.endswith(".ask") else "",
            gate_id=e.gate_id,
            asked=asked,
            options=[o for o in e.options if o],
            chosen=e.chosen,
            typed=e.typed,
        )
        for e in ws.decision_entries()
        if e.answered_by == "researcher"
        and e.chosen
        and (asked := (e.proposal.split("\nRecommended:")[0] or e.proposal).strip())
    ]


def audit_gap_lines(ws: Workspace) -> list[str]:
    return review_failure_lines(ws.ctx, _audit_gaps(ws))


def _working_outcome(ws: Workspace) -> dict[str, str] | None:
    """The outcome an open case explored, and whether the researcher or the agent stands behind
    it; nothing in a closed case, whose outcome the question map holds, before one is named, or
    once the researcher refused it."""
    held = ws.get("outcome") or {}
    if not is_exploring(ws) or not held.get("column") or held.get("status") == "rejected":
        return None
    by = "researcher" if held.get("status") == "approved" else "agent"
    return {"column": held["column"], "by": by}


def build_snapshot(ws: Workspace) -> DatasetSnapshot:
    min_cell = limits_of(ws).min_cell
    records = ledger.held(ws)
    kinds_of = kinds.records(ws)
    outcome = outcome_column(ws)
    attributes = ws.get("source_attributes")
    # The later stages map the validation source's columns through its harmonisation pairs.
    harmonisation = ws.get("harmonisation")
    pairs_of = (
        {harmonisation["source_id"]: {k: harmonisation[k] for k in ("pairs", "absent")}}
        if harmonisation
        else {}
    )
    computed = verdict(ws)
    accepted = _accepted(ws, computed) is not None
    origin = {
        **_origin(records, ws),
        # whether the question of where the data came from was put to the researcher: an origin
        # not stated after "put" was left unanswered, after "not_put" it was never asked
        "question": "put" if (ws.get(PROVENANCE_ASKED) or {}).get("asked") else "not_put",
    }
    sources = [
        {
            **s,
            **(_documented(s, origin) if s["id"] == PRIMARY else {}),
            **(_datacite(ws, origin) if s["id"] == PRIMARY else {}),
            **(_found_by_agent(ws, s, origin) if s["id"] == PRIMARY else {}),
            **({"tentative": False} if accepted else {}),
            **({"attributes": attributes} if attributes and s["id"] == PRIMARY else {}),
            **({"harmonisation": pairs_of[s["id"]]} if s["id"] in pairs_of else {}),
        }
        for s in sources_of(ws)
    ]
    rows = [
        {
            **r,
            **(
                {"defined_outcome": True}
                if r["kind"] == "outcome" and outcome is not None and r.get("column") == outcome
                else {}
            ),
            **population_counts(ws, r),
        }
        for r in _covered_rows(question_rows(ws), records)
    ]
    pairs = pair_fitness_of(ws)
    profile = table_profile.published(ws, split_inputs(ws))
    coded, standing = orders.encodings(ws), confirmations.confirmed_orders(ws)
    snapshot = {
        "id": SNAPSHOT_ID,
        "version": 1,
        "sources": sources,
        "dictionary": [
            _with_kind(_published_row(r, records), kinds_of, coded, standing)
            for r in dictionary_of(ws)
        ],
        "cleaning_recipe": {
            **(ws.get("cleaning_recipe") or {}),
            "plan_requirements": ws.get("plan_requirements") or [],
        },
        "question_map": rows,
        "question_reading": ws.get("question_reading")
        or ({} if (ws.get("intent") or {}).get("objective") else None),
        "split": published_split(_standing_split(ws), min_cell),
        "source_roles": {s["id"]: s["role"] for s in sources_of(ws)},
        "table_limits": [
            *(computed[1] if computed else []),
            *card_lines.limits(ws.get(card_lines.LINES)),
            *stated_limits(ws),
            *ledger.review_limits(ws),
            *audit_gap_lines(ws),
            *(
                [
                    "Some leads were computed before the current split or cleaning recipe and "
                    "need to be recomputed."
                ]
                if len(current_leads(ws)) < len(ws.get("research_leads") or [])
                else []
            ),
        ],
        "limit_records": [
            r.model_dump(mode="json", exclude_none=True)
            for r in limit_records(
                computed[2] if computed else [],
                computed[1] if computed else [],
                rows,
                attributes or {},
                pairs,
                _standing_split(ws).get("arms"),
                ws.get("plan_requirements") or [],
            )
        ],
        "data_checks": _data_checks(ws),
        "sensitive_columns": ledger.sensitive_columns(records),
        "findings": _findings_as_answered(ws),
        "leads": current_leads(ws),
        "working_outcome": _working_outcome(ws),
        "sensitivity_requests": [r.model_dump(mode="json") for r in sensitivity_requests(ws)],
        "pair_fitness": [p.model_dump(mode="json") for p in pairs],
        "confirmations": [c.model_dump(mode="json") for c in confirmations.snapshot(ws)],
        "timeline": timeline.model_dump(mode="json") if (timeline := timeline_of(ws)) else None,
        "origin": origin,
        "table_profile": profile,
        "ida_summary": ida_summary.build(ws, profile),
        "fitness_verdict": _verdict_of(computed, accepted),
        "sensitive_assumed": ledger.sensitive_assumed(records),
        "public_search": search_record(ws),
        "decisions": [r.model_dump(mode="json") for r in records],
        "researcher_answers": [a.model_dump(mode="json") for a in researcher_answers(ws)],
        "review_points": list(ws.get(STAGE_REVIEW_POINTS) or []),
        "research_contract": research_contract(ws),
    }
    if failed := _audit_gaps(ws):
        snapshot["dataset_review"] = {"review_complete": False, "gaps": failed}
    snapshot["ledger"] = research_ledger.carry(ws, snapshot["limit_records"])
    built = DatasetSnapshot.model_validate(_scrub(to_jsonable(snapshot), min_cell))
    return built.model_copy(update={"erp_sections": _sections(built, ws.ctx.language)})


def _sections(snapshot: DatasetSnapshot, language: str) -> list[ErpSection]:
    """The sections of the result package this stage owns: what it understood of the data and
    where the data came from. Both read only the snapshot as it is published."""
    held = snapshot.model_dump(mode="json")
    ledger_ref = ledger_of(snapshot.decisions)
    return [
        ErpSection.build(
            DATA_INTELLIGENCE, data_intelligence_whole(snapshot, language), ledger_ref
        ),
        ErpSection.build(
            PROVENANCE,
            {
                # where the bytes are held is a fact of the run, not of where the data came from
                "sources": [
                    {k: v for k, v in s.items() if k != "location"} for s in held["sources"]
                ],
                "origin": held.get("origin") or {},
                "timeline": held.get("timeline"),
                "split": held.get("split") or {},
                "checks_run": held.get("ida_summary") or {},
                "access": held.get("public_search"),
            },
            ledger_ref,
        ),
    ]


# -- brief.json and brief.md ------------------------------------------------------------------


def _brief(ws: Workspace) -> DatasetBrief | None:
    """The candidate questions of an open case, for the hypothesis stage to consider."""
    doc = ws.get("questions")
    if not seeks_research_question(ws) or not doc:
        return None
    # the card goes up as the disclosure rule leaves it, and the brief names those bytes
    published = disclose(encode(build_data_card(ws)), "application/json", limits_of(ws).min_cell)
    return DatasetBrief(
        data_card_sha256=sha256(published.data),
        questions=[Question.model_validate(q) for q in doc["questions"]],
        domains=list((ws.get("intent") or {}).get("domains", [])),
        working_outcome=_working_outcome(ws),
    )


def build_brief(ws: Workspace) -> dict[str, Any] | None:
    brief = _brief(ws)
    return None if brief is None else to_jsonable(brief.model_dump(mode="json"))


def build_brief_markdown(ws: Workspace) -> str | None:
    brief = _brief(ws)
    return None if brief is None else render_brief(brief, _card(ws))

"""The cleaning of one data version: from findings to a clean version that can be explained.

``Cleaning`` holds the study record, the data version, its seal and its outcome, and the steps of
the Working Revision, which is the only store of steps: the core computes on them and never
stores one. A step is proposed (with the findings it answers and why), previewed (its measured
effect on the exploration rows when the content is sealed, and the row-locality signal), then
approved or rejected by a person; the platform commits each change as the next revision. Layer 2
learns no parameter from the data: a step that learns from other rows (a kind the catalogue knows
learns, or one the row-locality test catches) never enters a recipe. It is kept ``in_fold`` and
hands the design stage a binding constraint "learn inside the fold".

Every column declared an outcome is protected (``protected``): sealed, read only through the gate
and hidden from every step, as the outcome is. ``outcome`` is the first declared, the one the
cleaning and the analysis follow.

Cleaning is blind: a step records how many looks at the outcome a person or the agent saw when it
was proposed (``seen_looks``); one proposed after a look is labelled so, and its review needs a
reason.

Layer 2 is layer 1 plus the recipe: the approved steps in the Working Revision's order. Each
recipe is a ``CleanVersion`` whose identifier is the hash of layer 1's hash, the recipe and the
suite version. ``compare`` answers four questions about two versions: which steps differ, how
much they change, why, and who approved.

Findings are revised the same way: classified (error, signal) with a reason, or rejected with
evidence computed by code in the record, after which the rejected finding stays readable. A
finding the agent adds needs such evidence too."""

from __future__ import annotations

import copy
import json
import threading
from collections import OrderedDict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any
from uuid import uuid4

import numpy as np
import pandas as pd

from logos_data.kinds import words
from logos_data.masks import number_of
from logos_data.objects import (
    NO_REASON,
    CleanVersion,
    ColumnMeaning,
    Constraint,
    Coverage,
    DatasetVersion,
    Document,
    DocumentExtract,
    Evidence,
    Finding,
    Limitation,
    Look,
    PurposeView,
    Run,
    Seal,
    Status,
    Step,
    Stored,
)
from logos_data.params import SUITE_VERSION, Params
from logos_data.reads import (  # noqa: F401 - read by the stage
    current,
    date_orders_of,
    latest,
    latest_meanings,
    lineage,
    names,
    roles_of,
)
from logos_data.record import StudyRecord
from logos_dataset.coverage import CATALOGUE as ERROR_KINDS
from logos_dataset.coverage import (
    COVERS,
    columns_in_use,
    coverage,
    set_aside,
    suite_checks,
)
from logos_dataset.facts import FACTS
from logos_dataset.findings import CODE_KINDS
from logos_dataset.impact import (
    code_rows,
    examples,
    finding_change,
    findings_of,
    frame_change,
    impact,
)
from logos_dataset.layers import frame_sha256
from logos_dataset.mislabels import LabelIssues, label_issues
from logos_dataset.numbers import unknown, warn
from logos_dataset.profile import view_of
from logos_dataset.rebuild import recipe_sha256, tier1
from logos_dataset.recheck import READ, one_label, recheck, spelled
from logos_dataset.seal import (
    ORDER_UNSURE,
    UNITS_SPLIT,
    UNSEALED,
    SealGate,
    order_limitation,
    periods_now,
    rows_digest,
    seal_mask,
    seal_of,
    share_limitation,
    unit_columns,
    unit_limitation,
    units_split,
)
from logos_dataset.steps import (
    CATALOGUE,
    CODE,
    UNAVAILABLE,
    OutcomeUsed,
    StepRefused,
    apply_recipe,
    cell_key,
    code_locality,
    code_sha256,
    dates_read,
    locality,
    not_numbers,
    spec,
    two_numbers,
)
from logos_dataset.structured_text import map_once
from logos_dataset.suite import OUTCOME_CHECKS

LEARNS = "learns from the data"
#: The limitation that says how a class outcome is to be scored, and against what.
CLASS_METRIC = "class_outcome_metric"

#: Previews kept by what they were measured on: the approval card measures the step the agent
#: has just previewed, on the same rows, and the checks on 41 thousand rows take about a minute.
PREVIEWS_KEPT = 32
_previews: OrderedDict[str, dict[str, Any]] = OrderedDict()
_previews_lock = threading.Lock()
LEARNS_FROM_OTHER_ROWS = "learns_from_other_rows"
AFTER_SEEING = "proposed after seeing the outcome"
#: The declaration that a data version has no outcome (yet): code may then run on every column.
NO_OUTCOME = "no_outcome"
#: The limitations of a reading nobody confirmed: the event of the outcome, the order of a date.
EVENT_UNSURE = "event_not_confirmed"
OUTCOME_ASSUMED = "outcome_not_confirmed"
DATE_ORDER_ASSUMED = "date_order_not_confirmed"
#: The kind of the limitation a decision to keep a finding's columns as they are writes.
KEPT_AS_IS = "kept_as_is"
#: Findings about whole rows: the columns they list say how the rows were compared.
ROW_FINDINGS = frozenset({"exact_duplicates"})
#: The limitation of an outcome declared after code ran on a table that held it.
LATE_OUTCOME = "outcome_read_before_declared"
LATE_LOOK = "late_outcome"
AGENT_CHECK_VERSION = "agent"
#: said with evidence refused for having read the outcome: how to have evidence that did not
OUTCOME_FREE = (
    "Cite a document, a finding of the checks, or a run made before the outcome was loaded; a "
    "run after it counts as having read it, so without one propose the step with its reason and "
    "no evidence, and the researcher decides. For the reading of a finding, cite a quote of the "
    "source, the researcher's words, or a run of the critic or the checks that read no outcome"
)


#: The kind of the limitation an exit condition not met at a move forward is handed on as.
PHASE_EXIT = "phase_exit_unmet"
#: What a step may cite as the evidence that its treatment is right: a meaning quoted from a
#: document, a document or its extract (the researcher's answers are kept as documents), a run of
#: code, a finding, an item of evidence.
EVIDENCE_KINDS = (ColumnMeaning, Document, DocumentExtract, Run, Finding, Evidence)


class CleaningError(ValueError):
    """The request does not fit the state of the record."""


@dataclass
class Review:
    """What a review left: the step in its new state and the constraint it handed on (when it
    learns from other rows)."""

    step: Step
    constraint: Constraint | None = None


def _next(item: Stored, **changes: Any) -> Any:
    """A new version of ``item`` with ``changes``, based on it."""
    content = item.model_dump(exclude={"id"})
    content.update(changes)
    content["version"] = item.version + 1
    content["based_on"] = [*item.based_on, item.id, *changes.pop("_also", [])]
    content.pop("_also", None)
    return type(item)(**content)


def _payload(item: Stored) -> Any:
    """The numbers an object of evidence gives."""
    if isinstance(item, Run):
        return item.output or {}
    if isinstance(item, Finding):
        return {"counts": item.counts, "statistics": item.statistics}
    if isinstance(item, Evidence):
        return item.result
    return item.model_dump(mode="json")


def _numbers_of(text: str | None, evidence: list[Any]) -> list[str]:
    """The numbers of ``text`` that no evidence gives."""
    return unknown(text, *[_payload(e) for e in evidence])


def _flat_numbers(node: Any) -> list[float]:
    if isinstance(node, bool) or node is None:
        return []
    if isinstance(node, int | float):
        return [node]
    if isinstance(node, dict):
        return [v for value in node.values() for v in _flat_numbers(value)]
    if isinstance(node, list | tuple):
        return [v for value in node for v in _flat_numbers(value)]
    return []


def _written(value: float) -> str:
    return repr(value) if isinstance(value, float) else str(value)


def seen_looks(record: StudyRecord) -> int:
    """The looks at the outcome a person or the agent chose and saw: every look but the suite's
    own outcome checks, which code runs at every check whatever anyone wants to see, and the count
    of its values past what it can be, which shows no more of it than its profile does."""
    told = (*OUTCOME_CHECKS, "valid_range")
    return sum(1 for k in record.items(Look) if k.check not in told)  # type: ignore[attr-defined]


def declared_outcomes(record: StudyRecord, version_id: str) -> list[str]:
    """The columns declared an outcome of the data version, the first declared first."""
    names = [
        c.columns[0]  # type: ignore[attr-defined]
        for c in record.items(Constraint)
        if c.kind == "outcome" and version_id in c.based_on and c.columns  # type: ignore[attr-defined]
    ]
    return list(dict.fromkeys(names))


def describe(entry: dict[str, Any]) -> str:
    params = json.dumps(entry.get("params", {}), sort_keys=True, ensure_ascii=False)
    return f"{entry['kind']}({', '.join(entry['columns'])}; {params})"


def backed(meaning: ColumnMeaning) -> bool:
    """Whether a source or a person says what the column means."""
    by = meaning.confirmed_by
    return meaning.sourced or (by is not None and not by.startswith("agent"))


def _speaks(finding: Finding) -> bool:
    """Whether a finding can say that a treatment is right. That a value stands apart, or that the
    agent read a word as missing or reasoned out a range, does not say what it stands for: a source
    or a person does."""
    guessed = finding.statistics.get("range_source", {}).get("kind") in ("reasoning", "contract")
    if finding.kind not in CODE_KINDS and finding.statistics.get("basis") != READ and not guessed:
        return True
    return _told(finding)


def _told(finding: Finding) -> bool:
    """Whether a source or a person says the finding is an error; one who says that its values are
    real speaks against a treatment."""
    by_person = finding.reason and not finding.reason.startswith("agent")
    return finding.status == "error" and bool(finding.statistics.get("sourced") or by_person)


def _given_a_meaning(kind: str, params: Mapping[str, Any]) -> dict[str, str | None]:
    """The values a step says the meaning of, each with what it becomes: None where it is read as
    no value of the column."""
    if kind == "to_missing":
        return {str(cell_key(v)): None for v in params.get("values") or []}
    if kind == "flag_value":
        return {str(cell_key(params["value"])): None}
    if kind == "map_values":
        said = {str(cell_key(k)): cell_key(v) for k, v in (params.get("mapping") or {}).items()}
        return {k: v for k, v in said.items() if k != v}
    return {}


def _meaning_changed(
    before: pd.DataFrame, after: pd.DataFrame, columns: Iterable[str]
) -> dict[str, dict[str, str | None]]:
    """The same, read from what code did to the table: by column, the values it emptied, and those
    it replaced where it left others as they were. Another spelling of a value is no other
    meaning, nor is a whole column rewritten (a date's form, a unit)."""
    rows, out = before.index.intersection(after.index), {}
    for c in columns:
        old, new = (map_once(t.loc[rows, c], cell_key) for t in (before, after))
        pairs = pd.DataFrame({"old": old, "new": new})[old.notna()].drop_duplicates()
        said = {
            str(o): None if pd.isna(n) else str(n)
            for o, n in pairs.itertuples(index=False)
            if pd.isna(n)
            or not (spelled(o) == spelled(n) or number_of(str(o)) == number_of(str(n)) is not None)
        }
        if len(said) == len(pairs):
            said = {o: n for o, n in said.items() if n is None}
        if said:
            out[str(c)] = said
    return out


def said_positive(record: StudyRecord, version_id: str) -> Constraint | None:
    """The latest declaration of the level counted as the event, on this data version."""
    said = [c for c in record.items(Constraint)
            if c.kind == "positive_class" and version_id in c.based_on]  # type: ignore[attr-defined]  # fmt: skip
    return said[-1] if said else None  # type: ignore[return-value]


def assumed(record: StudyRecord, version_id: str) -> list[Limitation]:
    """What is read one way with no source and nobody to confirm it, as it stands now."""
    named = [
        c for c in record.items(Constraint)
        if c.kind == "outcome" and version_id in c.based_on  # type: ignore[attr-defined]
    ]  # fmt: skip
    sure = {c.columns[0] for c in named if not c.assumed}  # type: ignore[attr-defined]
    chosen = {c.columns[0]: c for c in named if c.columns[0] not in sure}  # type: ignore[attr-defined]
    event = said_positive(record, version_id)
    held = [*chosen.values(), *([] if event is None else [event])]
    out = [
        Limitation(
            kind=EVENT_UNSURE if said is event else OUTCOME_ASSUMED,
            columns=list(said.columns), based_on=[version_id, said.id],
            text=f"nobody confirmed what {said.columns[0]} counts: {said.value} is taken as "
            "the event"
            if said is event
            else f"nobody confirmed that {said.columns[0]} is the outcome of the study",
        )
        for said in held if said.assumed
    ]  # fmt: skip
    return out + [
        Limitation(
            kind=DATE_ORDER_ASSUMED, columns=[m.column], based_on=[version_id, m.id],
            text=f"nobody confirmed the order of the dates of {m.column}: the "
            f"{'day' if m.day_first else 'month'} is read first",
        )
        for m in latest_meanings(record, version_id).values() if m.order_assumed
    ]  # fmt: skip


class Cleaning:
    def __init__(
        self,
        record: StudyRecord,
        version: DatasetVersion | str,
        *,
        outcome: str | None = None,
        p: Params | None = None,
        steps: list[dict[str, Any]] | None = None,
    ) -> None:
        self.record = record
        self._steps = [Step.model_validate(s) for s in steps or []]
        if isinstance(version, str):
            found = [v for v in record.items(DatasetVersion) if v.id == version]
            if not found:
                raise CleaningError(f"no data version {version}")
            version = found[0]  # type: ignore[assignment]
        self.version: DatasetVersion = version  # type: ignore[assignment]
        self.p = p or Params()
        self.ingested = tier1(record, self.version)
        self.outcome = outcome if outcome is not None else self._declared_outcome()
        if self.outcome is not None and self.outcome not in self.frame.columns:
            raise CleaningError(f"no column {self.outcome}")
        self.seal: Seal | None = seal_of(record, self.version, self.frame)

    # ---- the tables ------------------------------------------------------------------------

    @property
    def frame(self) -> pd.DataFrame:
        return self.ingested.frame

    def _declared_outcome(self) -> str | None:
        declared = declared_outcomes(self.record, self.version.id)
        return declared[0] if declared else None

    @property
    def protected(self) -> list[str]:
        """Every column declared an outcome of this data version, ``outcome`` first: none is read
        but through the gate, and no step sees one."""
        names = [self.outcome, *declared_outcomes(self.record, self.version.id)]
        return [str(n) for n in dict.fromkeys(names) if n is not None and n in self.frame.columns]

    def no_column(self, name: str) -> str:
        return f"no column {name}; the columns are: {', '.join(map(str, self.frame.columns))}"

    def absent(self, columns: Sequence[str]) -> list[str]:
        """Those of ``columns`` that neither the data version has nor an approved step added. The
        steps are replayed only for a name the data version does not have."""
        left = [c for c in columns if c not in self.frame.columns]
        if not left:
            return []
        added = {str(c) for c in self.tier2(self.head()).columns}
        return [c for c in left if c not in added]

    def declared(self) -> bool:
        """Whether this data version's outcome is declared, or declared to be none."""
        return self.outcome is not None or any(
            c.kind == NO_OUTCOME and self.version.id in c.based_on  # type: ignore[attr-defined]
            for c in self.record.items(Constraint)
        )

    def declare_no_outcome(self) -> Constraint:
        """The data version has no outcome (yet): code may run on every column."""
        if self.outcome is not None:
            raise CleaningError(
                f"the outcome is already declared: {self.outcome}; to change it, confirm another "
                "column's role as the outcome"
            )
        for said in self.record.items(Constraint):
            if said.kind == NO_OUTCOME and self.version.id in said.based_on:  # type: ignore[attr-defined]
                return said  # type: ignore[return-value]
        return self._append(Constraint(kind=NO_OUTCOME, based_on=[self.version.id]))  # type: ignore[return-value]

    def declare_positive(self, level: str, assumed: bool = False) -> Constraint:
        """The level of the outcome counted as positive (the event of interest): written as a
        text, never checked against the outcome's cells, which would be a look at them.
        ``assumed``: the agent's own reading, a limitation until a source or somebody says it; it
        never takes the place of the level one of them said, which is what is returned."""
        if self.outcome is None:
            raise CleaningError(
                "declare the outcome first: the positive class is one of its levels"
            )
        if not level.strip():
            raise CleaningError("name the level counted as positive")
        # the level as the table writes it now: the outcome's steps already in it are named, so
        # ``positive`` takes it only through those that come after
        said = [self.version.id, *(e["step"] for e in self.recipe() if self._recodes(e))]
        now = self._positive_said()
        if assumed and now is not None and not now.assumed and now.columns == [self.outcome]:
            return now
        if now is not None and (now.value, now.based_on, now.assumed) == (
            level.strip(), said, assumed):  # fmt: skip
            return now
        return self._append(  # type: ignore[return-value]
            Constraint(kind="positive_class", columns=[self.outcome], value=level.strip(),
                       assumed=assumed, based_on=said,
                       version=1 if now is None else now.version + 1)
        )  # fmt: skip

    def _recodes(self, step: Mapping[str, Any]) -> bool:
        """Whether an approved step may change how the outcome writes its levels."""
        return step["columns"] == [self.outcome] and step["kind"] in (
            "map_values", "normalize_text", "cast")  # fmt: skip

    def _positive_said(self) -> Constraint | None:
        return said_positive(self.record, self.version.id)

    def positive(self, recipe: list[dict[str, Any]] | None = None) -> Any:
        """The level counted as positive as the table writes it after ``recipe`` (the approved
        steps now, by default): the latest one declared, taken through the outcome's own steps
        that came after it was declared."""
        said = self._positive_said()
        if said is None:
            return None
        steps = [e for e in (self.recipe() if recipe is None else recipe)
                 if self._recodes(e) and e["step"] not in said.based_on]  # fmt: skip
        if not steps:
            return said.value
        one = pd.DataFrame({self.outcome: pd.Series([str(said.value)], dtype="string")})
        return cell_key(apply_recipe(one, steps, [str(self.outcome)])[self.outcome].iloc[0])

    def positive_raw(self) -> Any:
        """The level counted as positive as the table was uploaded writes it: the one the steps
        approved before it was declared turn into it; None when several do or none does."""
        said = self._positive_said()
        if said is None:
            return None
        steps = [e for e in self.recipe() if self._recodes(e) and e["step"] in said.based_on]
        if not steps:
            return said.value
        raw = self.frame[self.outcome].dropna().drop_duplicates()
        after = apply_recipe(raw.to_frame(), steps, [str(self.outcome)])[self.outcome]
        same = [r for r, v in zip(raw, after, strict=True) if cell_key(v) == cell_key(said.value)]
        return cell_key(same[0]) if len(same) == 1 else None

    def declare_outcome(self, column: str, assumed: bool = False) -> tuple[Constraint, list[Look]]:
        """Declare ``column`` an outcome, as the check's declaration does: the outcome when none
        is declared, else one more protected column. Every run of code on this data version
        before it read a table that held the column: each becomes a look at it (every row read),
        and a limitation lowers the claim to exploration."""
        if column not in self.frame.columns:
            raise CleaningError(self.no_column(column))
        known = self.protected
        constraint = self._append(
            Constraint(
                kind="outcome", columns=[column], assumed=assumed, based_on=[self.version.id]
            )
        )
        if column in known:
            return constraint, []  # type: ignore[return-value]
        if self.outcome is None:
            self.outcome = column
        seal = UNSEALED if self.seal is None else self.seal.id
        everything = np.arange(len(self.frame))
        looks: list[Look] = []
        for run in list(self.record.items(Run)):
            if self.version.id not in run.based_on or run.status == "sandbox_unavailable":  # type: ignore[attr-defined]
                continue
            look = Look(
                check=LATE_LOOK,
                columns=[column],
                seal=seal,
                rows_read=len(everything),
                rows_digest=rows_digest(everything),
                comparisons=1,
                sequence=self.record.count(Look),
                based_on=[run.id],
            )
            self.record.append(look)
            looks.append(look)
        if looks:
            self.add_limitation(
                LATE_OUTCOME,
                f"{len(looks)} runs of code read {column} before it was declared the outcome: "
                "every claim on this data version is exploratory",
            )
        return constraint, looks  # type: ignore[return-value]

    def exploration(self, frame: pd.DataFrame) -> pd.DataFrame:
        """The rows of ``frame`` (a layer 2 of this version) in the exploration part, or all of
        them with no seal. The part is found from row positions alone: no outcome is read."""
        if self.seal is None:
            return frame
        s = self.seal
        confirm = seal_mask(self.frame, s)
        kept = self.frame.index[~confirm]
        return frame.loc[frame.index.isin(kept)]

    def tier2(self, version: CleanVersion) -> pd.DataFrame:
        hidden = [*version.outcome_columns(), *self.protected]
        return apply_recipe(self.frame, version.recipe, hidden)

    # ---- findings --------------------------------------------------------------------------

    def _append(self, item: Stored) -> Stored:
        if not any(i.id == item.id for i in self.record.items(type(item))):
            self.record.append(item)
        return item

    def findings(self) -> list[Finding]:
        """The latest version of every finding of this data version, rejected ones included."""
        own = [f for f in self.record.items(Finding) if self.version.id in f.based_on]
        return latest(own)

    def finding(self, finding_id: str) -> Finding:
        """The latest version of a finding of this data version or of one of its clean versions
        (what verify found running the suite again on layer 2)."""
        roots = {self.version.id, *(v.id for v in self.versions())}
        own = [f for f in self.record.items(Finding) if roots & set(f.based_on)]
        for f in latest(own):
            if finding_id in lineage(f, own):
                return f
        held = ", ".join(f.id for f in latest(own) if f.kind not in ("clear", "skipped"))
        raise CleaningError(f"no finding {finding_id}; the findings are: {held or 'none'}")

    def classify(self, finding_id: str, status: Status, reason: str, by: str) -> Finding:
        """A new version of the finding with ``status`` (error, signal or unknown) and why."""
        old = self.finding(finding_id)
        if old.source == "rejected":
            raise CleaningError("this finding was rejected")
        return self._append(_next(old, status=status, reason=f"{by}: {reason}"))  # type: ignore[return-value]

    def check_evidence(self, evidence_id: str) -> Evidence | Run | Finding:
        """An object that backs a finding of the agent or a rejection, on this data version: an
        ``Evidence``, a ``Run`` that ended ``ok``, or a finding of the library not rejected."""
        for item in self.record.items(Evidence):
            if item.id == evidence_id:
                if self.version.id not in item.based_on:
                    raise CleaningError(f"evidence {evidence_id} is of another data version")
                return item  # type: ignore[return-value]
        for item in self.record.items(Run):
            if item.id == evidence_id:
                if self.version.id not in item.based_on:
                    raise CleaningError(f"run {evidence_id} ran on another data version")
                if item.status != "ok":  # type: ignore[attr-defined]
                    raise CleaningError(f"run {evidence_id} did not end ok")
                return item  # type: ignore[return-value]
        own = [f for f in self.record.items(Finding) if f.id == evidence_id]
        if own:
            if self.version.id not in own[0].based_on:
                raise CleaningError(f"finding {evidence_id} is of another data version")
            found = self.finding(evidence_id)
            if found.source != "library":
                raise CleaningError(f"finding {evidence_id} is no finding of the library")
            return found
        raise CleaningError(f"no evidence {evidence_id} in the study record")

    def reads_outcome(self, any_id: str) -> bool:
        """Whether an object of the record read the outcome: a look, a finding or a run that read
        it, or an evidence based on a look."""
        looks = {item.id for item in self.record.items(Look)}
        if any_id in looks:
            return True
        for f in self.record.items(Finding):
            if f.id == any_id:
                return bool(f.reads_outcome)  # type: ignore[attr-defined]
        for run in self.record.items(Run):
            if run.id == any_id:
                return bool(run.reads_outcome or looks & set(run.based_on))  # type: ignore[attr-defined]
        for item in self.record.items(Evidence):
            if item.id == any_id:
                return bool(looks & set(item.based_on))
        return False

    def _evidences(self, ids: list[str]) -> list[Evidence | Run | Finding]:
        if not ids:
            raise CleaningError("this needs evidence: a run of code or a finding of the library")
        return [self.check_evidence(i) for i in ids]

    def attempts(self) -> dict[str, int]:
        """The runs of code and the looks at the outcome the record holds so far."""
        return {"runs": self.record.count(Run), "looks": self.record.count(Look)}

    def reject_finding(
        self,
        finding_id: str,
        evidence_id: str | list[str],
        reason: str,
        by: str,
        *,
        check_numbers: bool = False,
    ) -> Finding:
        """Reject a finding of the library, with evidence on this data version: a new version
        whose source is ``rejected``, at once. The finding before stays in the record and in
        ``findings``. ``check_numbers`` (the agent's text): a number of ``reason`` that neither the
        evidence nor the finding gives is warned about."""
        ids = [evidence_id] if isinstance(evidence_id, str) else list(evidence_id)
        evidence = self._evidences(ids)
        old = self.finding(finding_id)
        if old.source == "rejected":
            raise CleaningError("this finding is already rejected")
        if old.source != "library":
            raise CleaningError("only a finding of the library is rejected")
        strange = _numbers_of(reason, [old, *evidence]) if check_numbers else []
        revised = _next(
            old,
            source="rejected",
            reason=f"{by}: {reason}",
            attempts=self.attempts(),
            _also=[e.id for e in evidence],
        )
        made = self._append(revised)
        warn(self.record, made, strange)
        return made  # type: ignore[return-value]

    def set_aside(self, finding_id: str, reason: str, by: str) -> Finding:
        """A reading of the agent that a later one takes the place of: rejected, in its history."""
        return self._append(  # type: ignore[return-value]
            _next(self.finding(finding_id), source="rejected", reason=f"{by}: {reason}")
        )

    def restore_finding(self, finding_id: str, reason: str, by: str) -> Finding:
        """The researcher takes back a rejection: a new version as it was before the rejection,
        based on the rejected one, so both opinions stay in its history."""
        rejected = self.finding(finding_id)
        if rejected.source != "rejected":
            raise CleaningError("this finding is not rejected")
        before = [f for f in self.record.items(Finding) if f.id in rejected.based_on]
        prior: Finding = before[-1]  # type: ignore[assignment]
        restored = _next(
            rejected,
            source=prior.source,
            status=prior.status,
            reason=f"{by}: {reason}" if reason.strip() else prior.reason,
            attempts={},
        )
        return self._append(restored)  # type: ignore[return-value]

    def history(self, finding_id: str) -> list[Finding]:
        """Every version of a finding, the first first: the rejection and the restoration show."""
        current_one = self.finding(finding_id)
        by_id = {f.id: f for f in self.record.items(Finding)}
        chain: list[Finding] = []
        ids = [current_one.id]
        while ids:
            item = by_id.get(ids.pop())
            if item is None or item in chain:
                continue
            chain.append(item)  # type: ignore[arg-type]
            ids += [b for b in item.based_on if b in by_id]
        return sorted(chain, key=lambda f: f.version)

    def add_finding(
        self,
        *,
        name: str,
        kind: str,
        columns: list[str],
        evidence_id: str | list[str],
        counts: dict[str, Any] | None = None,
        statistics: dict[str, Any] | None = None,
        reads_outcome: bool = False,
        reason: str | None = None,
        covers: str | None = None,
        measured: dict[str, int] | None = None,
    ) -> Finding:
        """A finding of the agent, backed by evidence on this data version (an ``Evidence``, a
        run that ended ok or a finding of the library). A number it states (``counts``,
        ``statistics``, ``reason``) that the evidence does not give is warned about. ``covers``:
        the kind of error of the coverage card its check looked for (``ERROR_KINDS``).
        ``measured``: counts code made itself."""
        if covers is not None and covers not in ERROR_KINDS:
            raise CleaningError(f"no kind of error {covers}: one of {', '.join(ERROR_KINDS)}")
        ids = [evidence_id] if isinstance(evidence_id, str) else list(evidence_id)
        evidence = self._evidences(ids) if ids or measured is None else []
        absent = self.absent(columns)
        if absent:
            raise CleaningError(self.no_column(absent[0]))
        strange = _numbers_of(reason, evidence)
        stated = {**(counts or {}), **(statistics or {})}
        strange += [
            str(v)
            for v in _flat_numbers(stated)
            if unknown(_written(v), [_payload(e) for e in evidence])
        ]
        finding = Finding(
            check=f"agent:{name}",
            check_version=AGENT_CHECK_VERSION,
            kind=kind,
            params={COVERS: covers} if covers else {},
            columns=columns,
            counts={**(counts or {}), **(measured or {})},
            statistics=statistics or {},
            source="agent",
            reads_outcome=reads_outcome or any(self.reads_outcome(e.id) for e in evidence),
            reason=reason,
            attempts=self.attempts(),
            based_on=[self.version.id, *(e.id for e in evidence)],
        )
        made = self._append(finding)
        warn(self.record, made, strange)
        return made  # type: ignore[return-value]

    def add_limitation(
        self, kind: str, text: str, columns: list[str] | None = None, about: str | None = None
    ) -> Limitation:
        """A limit of what was checked on this data version, for the quality card; ``columns``:
        the columns it limits, the whole data version when empty; ``about``: the finding it
        decides, if any."""
        absent = [c for c in columns or [] if c not in self.frame.columns]
        if absent:
            raise CleaningError(self.no_column(absent[0]))
        based_on = [self.version.id, *([about] if about else [])]
        return self._append(  # type: ignore[return-value]
            Limitation(kind=kind, text=text, columns=list(columns or []), based_on=based_on)
        )

    def kept(self) -> set[str]:
        """The findings a decision keeps as they are (each names its finding)."""
        return {
            f
            for x in self.limitations()
            if x.kind == KEPT_AS_IS
            for f in x.based_on
            if f != self.version.id
        }

    def keep_as_is(self, finding_id: str, reason: str, by: str) -> Limitation:
        """The decision to leave what a finding names as it is, with why (a code that the
        analysis must read as a code, a rare value that is real): no step, and a limitation of
        its columns that the handoff carries, so the next stage knows what it holds."""
        finding = self.finding(finding_id)
        # a finding on whole rows (duplicates, outliers across columns) limits the table, not
        # the first column it happens to list
        named = [] if finding.kind in ROW_FINDINGS else finding.columns[:1]
        columns = [c for c in named if c in self.frame.columns]
        # who decided stays in the record: the text goes on a published label, with no user id
        return self.add_limitation(
            KEPT_AS_IS,
            f"{words(finding.kind)} in {', '.join(columns) or 'the table'}, kept as it is: "
            f"{reason.strip()}", columns, about=finding.id,
        )  # fmt: skip

    def limitations(self) -> list[Limitation]:
        """The limitations of this data version as they hold now: the split of units
        under the id first recorded, as a role settled after the seal changes what it limits."""
        own = [
            item  # type: ignore[misc]
            for item in self.record.items(Limitation)
            if self.version.id in item.based_on
            and item.kind != PHASE_EXIT  # an older record's: now read as they stand (``handoff``)
        ]
        # how the outcome is scored is one choice: a later one takes the place of the earlier
        scored = [x.id for x in own if x.kind == CLASS_METRIC]
        own = [*(x for x in own if x.id not in scored[:-1]), *assumed(self.record, self.version.id)]
        if any(x.kind == ORDER_UNSURE for x in own):  # as the seal and the meaning stand now
            seal, said = self.seal, date_orders_of(self.record, self.version.id)
            day = said.get(seal.columns[0]) if seal and seal.columns else None
            now = seal and order_limitation(self.frame, seal, day, self.version)
            own = [*(x for x in own if x.kind != ORDER_UNSURE), *([now] if now else [])]
        own = periods_now(own, self.record, self.version.id, self.seal)
        split, first = self._units_split(), [x.id for x in own if x.kind == UNITS_SPLIT]
        if split and first:
            split = split.model_copy(update={"id": first[-1]})
        found = [x for x in (split, self._share_off()) if x]
        return [*(x for x in own if x.kind != UNITS_SPLIT), *found]

    def _share_off(self) -> Limitation | None:
        if (seal := self.seal) is None:
            return None
        return FACTS.of(
            "seal_share",
            (self.version.id, seal.id),
            lambda: share_limitation(self.frame, seal, self.version),
        )

    def _units_split(self) -> Limitation | None:
        if (seal := self.seal) is None:
            return None
        roles = roles_of(self.record, self.version.id)
        columns = unit_columns(self.findings(), roles)
        split = FACTS.of(
            "units_split",
            (self.version.tier1_sha256, seal.id, tuple(columns)),
            lambda: units_split(self.frame, seal, columns),
        )
        return unit_limitation(seal, split, self.version, roles)

    def find_label_issues(self) -> LabelIssues:
        """Confident learning on the exploration rows (raises ``NotSealed`` before a seal); the
        finding, a signal, is recorded. No row is dropped."""
        view = view_of(self.ingested, self.protected, self.p.max_levels)
        gate = SealGate(self.frame, self.seal, self.record)
        found = label_issues(view, gate, self.version, self.p)
        self._append(found.finding)
        return found

    def columns_in_use(self, version: CleanVersion | None = None) -> set[str] | None:
        """The columns in use by the views of ``version`` (of any clean version by default)."""
        versions = [version] if version is not None else self.versions()
        ids = {v.id for v in versions}
        return columns_in_use(
            [v for v in self.record.items(PurposeView) if v.clean_version in ids],  # type: ignore[attr-defined]
            outcome=self.outcome,
            seal=self.seal,
            limitations=self.limitations(),
            data_columns=self.frame.columns,
            recipe=[step for v in versions for step in v.recipe],
        )

    def coverage(
        self,
        keep: bool = True,
        version: CleanVersion | None = None,
        unknown: list[Finding] | None = None,
    ) -> Coverage:
        """The coverage card of this data version, recorded unless ``keep`` is false (a read).
        ``see_also``: of ``unknown`` (every unknown finding by default), those that touch no
        column in use by ``version``."""
        findings = self.findings()
        ran = suite_checks() if any(f.source == "library" for f in findings) else set()
        card = coverage(
            findings,
            target=self.version.id,
            suite_version=SUITE_VERSION,
            ran=ran,
            outcome=self.outcome,
            see_also=set_aside(
                findings if unknown is None else unknown, self.columns_in_use(version)
            ),
        )
        return self._append(card) if keep else card  # type: ignore[return-value]

    # ---- steps -----------------------------------------------------------------------------
    # The Working Revision is the only store of steps. The core receives its steps (``steps``)
    # and computes: a proposal, a preview, a review, a rejection. It never stores a step; the
    # platform commits the steps it returns (``step_dicts``) as the next revision.

    def steps(self) -> list[Step]:
        """The steps of the Working Revision, in its order."""
        return list(self._steps)

    def step_dicts(self) -> list[dict[str, Any]]:
        """The steps as the Working Revision keeps them."""
        return [s.model_dump(mode="json", exclude={"version", "based_on"}) for s in self._steps]

    def step(self, step_id: str) -> Step:
        for s in self._steps:
            if s.id == step_id:
                return s
        held = ", ".join(f"{s.id} ({s.kind}, {s.state})" for s in self._steps)
        raise CleaningError(f"no step {step_id}; the steps are: {held or 'none'}")

    def _put(self, step: Step) -> Step:
        """``step`` in the place of the step of the same id, or after the others."""
        for i, s in enumerate(self._steps):
            if s.id == step.id:
                self._steps[i] = step
                return step
        self._steps.append(step)
        return step

    def recipe(self) -> list[dict[str, Any]]:
        """The approved steps, in the order of the Working Revision."""
        return [
            {
                "step": s.id,
                "kind": s.kind,
                "step_class": s.step_class,
                "columns": list(s.columns),
                "params": dict(s.params),
            }
            for s in self._steps
            if s.state == "approved"
        ]

    def head(self) -> CleanVersion:
        """The clean version of the approved steps now, recorded when it is new."""
        recipe = self.recipe()
        sha = recipe_sha256(recipe)
        known = list(self.record.items(CleanVersion))
        for v in known:
            same = v.recipe_sha256 == sha and v.tier1_sha256 == self.version.tier1_sha256  # type: ignore[attr-defined]
            if same and v.suite_version == SUITE_VERSION:  # type: ignore[attr-defined]
                return v  # type: ignore[return-value]
        clean = apply_recipe(self.frame, recipe, self.protected)
        version = CleanVersion(
            dataset_version=self.version.id,
            tier1_sha256=self.version.tier1_sha256,
            recipe=recipe,
            recipe_sha256=sha,
            suite_version=SUITE_VERSION,
            tier2_sha256=frame_sha256(clean),
            number=1 + sum(1 for v in known if v.dataset_version == self.version.id),  # type: ignore[attr-defined]
            outcome=self.outcome,
            outcomes=self.protected,
            rows=len(clean),
            columns=clean.shape[1],
            based_on=[self.version.id],
        )
        return self._append(version)  # type: ignore[return-value]

    def clean_version(self, version_id: str) -> CleanVersion:
        for v in self.record.items(CleanVersion):
            if v.id == version_id:
                return v  # type: ignore[return-value]
        raise CleaningError(f"no clean version {version_id}")

    def versions(self) -> list[CleanVersion]:
        return [
            v  # type: ignore[misc]
            for v in self.record.items(CleanVersion)
            if v.dataset_version == self.version.id  # type: ignore[attr-defined]
        ]

    def propose(
        self,
        kind: str,
        columns: list[str] | None = None,
        params: dict[str, Any] | None = None,
        *,
        reason: str,
        by: str,
        findings: list[str] | None = None,
        derived_from: list[str] | None = None,
        outcome_free_evidence: bool = False,
        changes_something: bool = False,
        evidence: list[str] | None = None,
    ) -> Step:
        """A proposed step, after the steps of the Working Revision. Refused at once
        (``StepRefused``, ``OutcomeUsed``) when it is not in the catalogue, names no column of the
        table, or is chosen by the outcome; with ``outcome_free_evidence`` (the agent's
        proposals), also when a finding that read the outcome is all it cites; with
        ``changes_something`` (the platform's proposals), also when it would leave the table as it
        is. A kind the catalogue knows learns is handed on to the fold at once."""
        protected = self.protected
        frame = apply_recipe(self.frame, self.recipe(), protected)
        names = [str(c) for c in frame.columns]
        columns = list(columns or [])
        if kind == "drop_duplicates" and not columns:
            columns = [c for c in names if c not in protected]
        step_class, params = spec(kind, columns, params, names, protected, derived_from)
        # a wrong unit or an impossible value of the outcome shows only in its own values: such a
        # step cites what read them, and always waits for the researcher
        own = kind in ("convert_units", "to_missing") and set(columns) <= set(protected)
        cited, seen = self._step_evidence(evidence or [], outcome_free=not own)
        if given := _given_a_meaning(kind, params):
            cited = self._naming(cited, dict.fromkeys(columns, given))
        answered, reason = self._answered(
            findings or [], cited, seen, reason, outcome_free_evidence and not own
        )
        reads = kind in ("convert_units", "clip") or (kind == "cast" and params["to"] != "text")
        if reads and not params.get("decimal") and (either := two_numbers(frame, columns)):
            raise StepRefused(
                "cast_loses_cells",
                f"a cell of {', '.join(either)} is one number with '.' for decimals and another "
                "with ',': cast the column with the `decimal` the document or the size of the "
                "values settles",
            )
        # without a bound every cell is replaced: one that is no number would be emptied
        whole = kind == "convert_units" and not {"above", "below"} & set(params)
        if whole and (lost := not_numbers(frame, columns)):
            raise StepRefused(
                "cast_loses_cells",
                f"{sum(lost.values())} cells of {', '.join(lost)} are no number and would be "
                "emptied: cast the column first (decimal '.' or ',' where thousands are "
                "grouped), or give the words among them their reason with to_missing",
            )
        learns = CATALOGUE[kind].learns
        if changes_something and not learns:
            self._changes_something(kind, columns, params, step_class, frame)
        step = Step(
            id=uuid4().hex[:12],
            kind=kind,
            step_class=step_class,
            columns=columns,
            params=params,
            derived_from=list(derived_from or []),
            findings=answered,
            reason=reason,
            proposed_by=by,
            evidence=cited,
            basis="evidence" if cited else "assumption",
            state="in_fold" if learns else "proposed",
            locality=_LEARNS if learns else {},
            **(_learning(step_class) if learns else {}),
            **self._blind(),
        )
        self._put(step)
        if learns:
            self._fold(step)
        return step

    def _changes_something(
        self,
        kind: str,
        columns: list[str],
        params: dict[str, Any],
        step_class: str,
        frame: pd.DataFrame,
    ) -> None:
        """Refuses a step that would leave the table as it is, as one written as code is: a code
        an earlier step took out, a spelling no cell holds. A flag that is false on every row is
        no change. A step that cannot be applied is left to its review, which says why."""
        entry = {"kind": kind, "step_class": step_class, "columns": columns, "params": params}
        try:
            after = apply_recipe(frame, [entry], self.protected)
        except StepRefused:
            return
        change = frame_change(frame, after, None)
        added = change["columns_added"] if kind not in ("to_missing", "flag_value") else []
        retyped = any(str(frame[c].dtype) != str(after[c].dtype) for c in columns if c in after)
        if change["cells_changed"] or change["rows_dropped"] or added or (
            retyped and kind == "cast"
        ):  # fmt: skip
            return
        before = [
            f"{s.kind} {json.dumps(s.params, ensure_ascii=False, default=str)} ({s.id})"
            for s in self._steps
            if s.state == "approved" and set(s.columns) & set(columns)
        ]
        done = f"; approved on it already: {'; '.join(before)}" if before else ""
        raise StepRefused(
            "step_changes_nothing",
            f"this {kind} changes no cell of {', '.join(columns[:4])} as the table is now{done}",
        )

    def effect(self, step_id: str) -> dict[str, Any]:
        """What a step changes on the exploration rows, counted without running the checks."""
        before, after = self._frames(self.step(step_id))
        change = frame_change(before, after, self.protected)
        kept = before.index.intersection(after.index, sort=False)
        moved = int((kept != after.index.intersection(before.index, sort=False)).sum())
        return {
            **{k: change[k] for k in ("cells_changed", "cells_to_missing", "rows_dropped")},
            "rows_moved": moved,
            **self._dates(self.step(step_id), before),
        }

    @staticmethod
    def _dates(step: Step, before: pd.DataFrame) -> dict[str, Any]:
        if step.kind != "parse_date":
            return {}
        read = {c: dates_read(before[c], step.params["formats"]) for c in step.columns}
        return {"dates": {c: seen for c, seen in read.items() if seen}}

    def code_rows(self, step_id: str, without: Iterable[str] = ()) -> dict[str, dict[str, Any]]:
        """Where the cells a step empties sit (``impact.code_rows``), without running the checks,
        nor reading the columns of ``without``."""
        before, after = self._frames(self.step(step_id))
        before = before.drop(columns=[c for c in without if c in before.columns])
        return code_rows(before, after, self.protected, self.p)

    def _blind(self) -> dict[str, Any]:
        looks = seen_looks(self.record)
        return {"looks": looks, "label": AFTER_SEEING if looks else None}

    def _fold(self, step: Step) -> Constraint:
        """The binding constraint a step that learns from the data hands on instead of entering
        layer 2: fit it inside each fold of the design stage."""
        constraint = Constraint(
            kind="learn_in_fold",
            columns=list(step.columns),
            value={"step": step.kind, "params": step.params, "binding": True},
            based_on=[step.id],
        )
        return self._append(constraint)  # type: ignore[return-value]

    def _step_evidence(
        self, refs: list[str], *, outcome_free: bool = True
    ) -> tuple[list[str], list[str]]:
        """The objects of the record a step cites as the evidence that its treatment is right,
        and those that are no evidence of it since they read the outcome (``outcome_free``):
        cleaning is never chosen by the outcome. A column's meaning, and what its values stand
        for, is evidence once a source or a person says it: the agent's own reading backs
        nothing."""
        known = {item.id for kind in EVIDENCE_KINDS for item in self.record.items(kind)}
        # the names the agent is shown them by: a document's sha256, a column with a meaning
        named = {d.sha256: d.id for d in self.record.items(Document)}  # type: ignore[attr-defined]
        named |= {f"column:{m.column}": m.id for m in self.record.items(ColumnMeaning)}  # type: ignore[attr-defined]
        refs = [named.get(r, r) for r in refs]
        missing = [r for r in refs if r not in known]
        if missing:
            raise CleaningError(
                f"{missing[0]} is no object of the record that can be evidence: cite a column "
                "meaning, a document or its extract, a run or a finding; the researcher's answer "
                "once data_describe_columns keeps it as what the column means"
            )
        guessed = {m.id for m in self.record.items(ColumnMeaning) if not backed(m)}  # type: ignore[arg-type]
        guessed |= {f.id for f in self.record.items(Finding) if not _speaks(f)}  # type: ignore[arg-type]
        refs = [r for r in dict.fromkeys(refs) if r not in guessed]
        seen = [r for r in refs if outcome_free and self.reads_outcome(r)]
        return [r for r in refs if r not in seen], seen

    def _naming(self, refs: list[str], meant: Mapping[str, Mapping[str, str | None]]) -> list[str]:
        """Those of ``refs`` that say what the values ``meant`` (by column) stand for; none where
        they leave one of them out. Only words that name the value say it: a document, what is
        written of that column, a finding on it that a source or a person called an error. The
        check of labels also says that two spellings are one. That code counted a value, or ran on
        it, says nothing of what it means."""
        if not meant or not refs:
            return refs
        text = self._words()
        held = {i.id: i for kind in EVIDENCE_KINDS for i in self.record.items(kind)}

        def says(ref: str, column: str, value: str, becomes: str | None) -> bool:
            item = held[ref]
            if isinstance(item, Finding):
                if column not in item.columns:
                    return False
                if _told(item):
                    return recheck(pd.DataFrame({column: [value]}), item) == 1
                variant = item.kind == "label_variant" and item.source != "agent"
                return variant and becomes is not None and one_label(value, becomes)
            about = [item.column] if isinstance(item, ColumnMeaning) else getattr(
                item, "columns", None)  # fmt: skip
            return names(value, text.get(ref)) and (not about or column in about)

        used: set[str] = set()
        for column, values in meant.items():
            for value, becomes in values.items():
                by = {r for r in refs if says(r, column, value, becomes)}
                if not by:
                    return []
                used |= by
        return [r for r in refs if r in used]

    def _words(self) -> dict[str, str]:
        """What a source or a person said, word for word, by the object that keeps it."""
        out = {d.id: d.text for d in self.record.items(Document)}  # type: ignore[attr-defined]
        out |= {e.id: e.quote for e in self.record.items(DocumentExtract)}  # type: ignore[attr-defined]
        for m in self.record.items(ColumnMeaning):
            person = m.confirmed_by and not m.confirmed_by.startswith("agent")  # type: ignore[attr-defined]
            out[m.id] = f"{m.quote or ''} {m.meaning if person else ''}"  # type: ignore[attr-defined]
        return out

    def _answered(
        self,
        findings: list[str],
        cited: list[str],
        seen: list[str],
        reason: str,
        outcome_free_evidence: bool,
    ) -> tuple[list[str], str]:
        """The findings a step answers, none of them rejected, and its reason. A finding that read
        the outcome is taken out as the evidence that read it is (``seen``), and the reason says
        so. With nothing else cited, a finding or a measure that read it is what chose the step,
        which is refused; a run of code that had the outcome loaded need not be, and the step then
        rests on its reason alone."""
        measured = [f for f in findings if outcome_free_evidence and self.reads_outcome(f)]
        answered = [self.finding(f) for f in findings if f not in measured]
        rejected = [f.id for f in answered if f.source == "rejected"]
        if rejected:
            raise CleaningError(f"finding {rejected[0]} was rejected: it backs no step")
        runs = {r.id for r in self.record.items(Run)}
        chosen_by = [r for r in [*measured, *seen] if r not in runs]
        if chosen_by and not cited and not answered:
            raise OutcomeUsed(
                "evidence_reads_outcome",
                f"the evidence {chosen_by[0]} read the outcome: cleaning is never chosen by its "
                f"relation with the outcome. {OUTCOME_FREE}",
            )
        if left := [*measured, *seen]:
            reason += f" [Not counted as evidence, since it read the outcome: {', '.join(left)}"
            reason += "]" if cited or answered else "; decided after the outcome was open]"
        return [f.id for f in answered], reason

    # ---- a step written as code ------------------------------------------------------------

    def _code_run(self, code: str, recipe: list[dict[str, Any]]) -> tuple[pd.DataFrame, dict]:
        """Layer 2 of ``recipe`` with ``code`` applied (the outcome taken out) and the locality
        signal, from one run of the sandbox: the halves are drawn from the exploration rows."""
        frame = apply_recipe(self.frame, recipe, self.protected)
        eligible = frame.index.get_indexer(self.exploration(frame).index)
        seed = self.seal.seed if self.seal is not None else 0
        return code_locality(frame, code, self.protected, seed=seed, eligible=eligible)

    def propose_code(
        self,
        code: str,
        *,
        reason: str,
        by: str,
        findings: list[str] | None = None,
        outcome_free_evidence: bool = True,
        evidence: list[str] | None = None,
    ) -> Step:
        """A step the agent wrote as code (``def step(df): ... return df``). It runs in the
        sandbox on layer 2 without the outcome; its class and columns come from what it
        measurably changed: ``rows`` when it drops rows, else at least ``value``."""
        if "def step(" not in code:
            raise StepRefused("no_step_function", "the code defines no step(df) -> df")
        cited, seen = self._step_evidence(evidence or [])
        answered, reason = self._answered(
            findings or [], cited, seen, reason, outcome_free_evidence
        )
        recipe = self.recipe()
        before = apply_recipe(self.frame, recipe, self.protected)
        before = before.drop(columns=[o for o in self.protected if o in before.columns])
        after, signal = self._code_run(code, recipe)
        change = frame_change(before, after, None)
        columns = sorted(
            {*change["cells_by_column"], *change["columns_added"], *change["columns_removed"]}
        )
        lost = change["rows_dropped"] > 0
        # a row is known by its key, not by its place: putting the rows in order moves no sealed row
        if not columns and not lost and before.index.equals(after.index):
            # said with why: a live agent read the bare fact as "the table cannot be sorted", asked
            # the researcher about it and handed on a sorted table as unsorted
            # (the reason of a step of the catalogue may hold cells of its column)
            done = [f"{s.id} ({s.reason if s.kind == CODE else s.kind})"
                    for s in self._steps if s.state == "approved"]  # fmt: skip
            raise StepRefused(
                "code_changes_nothing",
                "the code changes no cell, drops no row and moves none: the table already is as "
                "this code leaves it"
                + (f", after the approved steps {'; '.join(done)}. Nothing is left to do for it"
                   if done else ""),
            )  # fmt: skip
        cited = self._naming(cited, _meaning_changed(before, after, change["cells_by_column"]))
        learns = _learns(signal)
        step_class = "rows" if lost else "value"
        step = Step(
            id=uuid4().hex[:12],
            kind=CODE,
            step_class=step_class,
            columns=columns,
            params={"code": code, "code_sha256": code_sha256(code)},
            findings=answered,
            reason=reason,
            proposed_by=by,
            evidence=cited,
            basis="evidence" if cited else "assumption",
            state="in_fold" if learns else "proposed",
            locality={**signal, "label": LEARNS} if learns else signal,
            **(_learning(step_class) if learns else {}),
            **self._blind(),
        )
        self._put(step)
        if learns:
            self._fold(step)
        return step

    def recipe_before(self, step: Step) -> list[dict[str, Any]]:
        """The approved steps that come before ``step`` in the Working Revision."""
        recipe = self.recipe()
        ids = [s.id for s in self._steps]
        if step.id not in ids:
            return recipe
        earlier = set(ids[: ids.index(step.id)])
        return [e for e in recipe if e["step"] in earlier]

    def _code_signal(self, step: Step) -> dict[str, Any]:
        return self._code_run(step.params["code"], self.recipe_before(step))[1]

    def _frames(self, step: Step) -> tuple[pd.DataFrame, pd.DataFrame]:
        """The exploration rows of layer 2 before and after ``step``."""
        recipe = self.recipe_before(step)
        before = apply_recipe(self.frame, recipe, self.protected)
        entry = {"kind": step.kind, "step_class": step.step_class, "columns": step.columns}
        after = apply_recipe(
            self.frame, [*recipe, {**entry, "params": step.params}], self.protected
        )
        return self.exploration(before), self.exploration(after)

    def _signal(self, entry: dict[str, Any], before: pd.DataFrame) -> dict[str, Any]:
        """Whether the step learns from other rows: a kind the catalogue knows learns does, with
        no test; for the others, the row-locality test on ``before``."""
        if CATALOGUE[entry["kind"]].learns:
            return {"local": False, "reason": LEARNS_FROM_OTHER_ROWS, "known": "catalogue"}
        seed = self.seal.seed if self.seal is not None else 0
        return locality(entry, before, self.protected, seed=seed)

    def preview(self, step_id: str) -> dict[str, Any]:
        """The measured effect of the step on the exploration rows (all rows with no seal). The
        same step on the same rows, recipe, seal and settings is measured once
        (``PREVIEWS_KEPT``)."""
        step = self.step(step_id)
        key = json.dumps(
            [self.version.id, None if self.seal is None else self.seal.id, step.id, step.kind,
             step.params, step.columns, self.recipe_before(step), sorted(self.protected),
             repr(self.p), SUITE_VERSION],
            sort_keys=True, default=str,
        )  # fmt: skip
        with _previews_lock:
            if key in _previews:
                _previews.move_to_end(key)
                return copy.deepcopy(_previews[key])
        seen = self._preview(step)
        if step.kind == CODE:  # its run may fail in the sandbox now and pass later: not kept
            return seen
        with _previews_lock:
            _previews[key] = copy.deepcopy(seen)
            while len(_previews) > PREVIEWS_KEPT:
                _previews.popitem(last=False)
        return seen

    def examples(self, step_id: str) -> list[dict[str, str]]:
        """Two cells the step changes, as they are and as they will be (``impact.examples``)."""
        step = self.step(step_id)
        if step.kind == "map_values":  # the change says it itself, and reads no cell
            return [
                {"column": ", ".join(step.columns), "before": str(was),
                 "after": "(empty)" if now is None else str(now)}
                for was, now in list((step.params.get("mapping") or {}).items())[:2]
            ]  # fmt: skip
        return examples(*self._frames(step), self.protected)

    def _preview(self, step: Step) -> dict[str, Any]:
        before, after = self._frames(step)
        entry = {"kind": step.kind, "step_class": step.step_class, "columns": step.columns}
        try:
            if step.kind == CODE:
                signal = self._code_signal(step)
            else:
                signal = self._signal({**entry, "params": step.params}, before)
        except StepRefused as refused:
            signal = {"local": False, "reason": refused.reason}
        return {
            "step": step.id,
            "locality": signal,
            "part": "exploration"
            if self.seal is not None and self.seal.method != "none"
            else "all",
            **self._dates(step, before),
            **impact(
                before,
                after,
                version=self.version,
                readable=self.ingested.readable,
                outcome=self.protected,
                columns=step.columns,
                p=self.p,
            ),
        }

    def approve(
        self, step_id: str, reviewer: str, reason: str | None = None, *, by_agent: bool = False
    ) -> Review:
        """The review of a proposed step: approved, handed on to the fold when it learns from
        other rows, or rejected when it cannot be applied as asked. ``by_agent``: the agent
        approved it where the Workspace's mode lets it; the step's ``basis`` stays what its
        evidence made it."""
        step = self.step(step_id)
        if step.state != "proposed":
            raise CleaningError(f"this step is {step.state}, not proposed")
        if step.label == AFTER_SEEING and not (reason or "").strip():
            raise CleaningError(
                f"this step was {AFTER_SEEING}: approve it with `reason`, why it would be right "
                "whatever the outcome showed (the same holds for every step proposed since)"
            )
        before = self.exploration(
            apply_recipe(self.frame, self.recipe_before(step), self.protected)
        )
        entry = {
            "kind": step.kind,
            "step_class": step.step_class,
            "columns": step.columns,
            "params": step.params,
        }
        try:
            if step.kind == CODE:
                local = self._code_signal(step)
            else:
                spec(
                    step.kind,
                    step.columns,
                    step.params,
                    list(before.columns),
                    self.protected,
                    step.derived_from,
                )
                local = self._signal(entry, before)
        except StepRefused as refused:
            if refused.reason == UNAVAILABLE:  # no sandbox now: nothing was decided
                raise
            local = {"local": False, "reason": refused.reason, "message": str(refused)}
        if _learns(local):
            # layer 2 learns nothing from the data: the step stays out of the recipe and the
            # design stage must fit it inside each fold
            folded = self._put(
                _reviewed(
                    step, state="in_fold", reviewer=reviewer, review_reason=reason,
                    locality={**local, "label": LEARNS}, **_learning(step.step_class),
                )
            )  # fmt: skip
            return Review(folded, self._fold(folded))
        if local["local"] is False:
            # the step cannot be applied as asked (a cast that loses cells): refused
            rejected = self._put(
                _reviewed(
                    step, state="rejected", reviewer=reviewer, review_reason=local["reason"],
                    locality=local,
                )
            )  # fmt: skip
            return Review(rejected, None)
        approved = self._put(
            _reviewed(
                step, state="approved", reviewer=reviewer, review_reason=reason, locality=local,
                approved_by="agent" if by_agent else "researcher",
            )
        )  # fmt: skip
        return Review(approved, None)

    def failing(self, without: str | None = None) -> list[str]:
        """The approved steps that cannot be applied, in order (``without``: a step left out)."""
        frame, out = self.frame, []
        for entry in self.recipe():
            if entry["step"] == without:
                continue
            try:
                frame = apply_recipe(frame, [entry], self.protected)
            except (StepRefused, KeyError):
                out.append(entry["step"])
        return out

    def reject(self, step_id: str, reviewer: str, reason: str) -> Step:
        """A step refused, with why: one that waits, or an approved one withdrawn (a later look
        showed it wrong, or it can no longer be applied). An approved step that another one needs
        waits for that one to be withdrawn first."""
        step = self.step(step_id)
        if step.state not in ("proposed", "approved"):
            raise CleaningError(f"this step is {step.state}: nothing to reject")
        if step.state == "approved":
            needing = set(self.failing(without=step.id)) - set(self.failing())
            # one that picks its rows by a column this step changed would pick others without it
            steps = self.recipe()
            after = [e["step"] for e in steps].index(step.id) + 1
            needing |= set() if step.step_class == "rows" else {
                e["step"] for e in steps[after:]
                if {w["column"] for w in e["params"].get("where") or []} & set(step.columns)
            }  # fmt: skip
            if needing:
                raise CleaningError(f"reject first what needs this step: {', '.join(needing)}")
        why = reason.strip() or NO_REASON
        return self._put(_reviewed(step, state="rejected", reviewer=reviewer, review_reason=why))

    # ---- comparing two versions ------------------------------------------------------------

    def compare(self, a_id: str, b_id: str) -> dict[str, Any]:
        """Four answers about versions ``a`` and ``b``: which steps differ, their effect (rows,
        cells, findings, on the exploration rows), why (the findings and reasons), who approved."""
        a, b = self.clean_version(a_id), self.clean_version(b_id)
        in_a = {e["step"]: e for e in a.recipe}
        in_b = {e["step"]: e for e in b.recipe}
        only = {
            "a": [in_a[s] for s in in_a if s not in in_b],
            "b": [in_b[s] for s in in_b if s not in in_a],
        }
        frame_a, frame_b = self.exploration(self.tier2(a)), self.exploration(self.tier2(b))
        change = frame_change(frame_a, frame_b, self.protected)
        readable = self.ingested.readable
        found = finding_change(
            findings_of(frame_a, self.version, readable, self.protected, self.p),
            findings_of(frame_b, self.version, readable, self.protected, self.p),
        )
        why, who = [], []
        known = {s.id: s for s in self._steps}
        for side, entries in only.items():
            for entry in entries:
                step = known.get(entry["step"])
                if step is None:  # removed from the Working Revision since
                    continue
                answered = []
                for fid in step.findings:
                    f = next((x for x in self.record.items(Finding) if x.id == fid), None)
                    if f is not None:
                        answered.append(
                            {"id": fid, "check": f.check, "kind": f.kind, "columns": f.columns}
                        )  # type: ignore[attr-defined]
                why.append(
                    {"side": side, "step": step.id, "findings": answered, "reason": step.reason}
                )
                who.append(
                    {
                        "side": side,
                        "step": step.id,
                        "proposed_by": step.proposed_by,
                        "reviewer": step.reviewer,
                        "review_reason": step.review_reason,
                    }
                )
        answers = {
            "steps": {k: [describe(e) for e in v] for k, v in only.items()},
            "impact": {**change, "findings": found},
            "why": why,
            "who": who,
        }
        return {"a": a.id, "b": b.id, **answers, "text": _text(a, b, answers)}


def _reviewed(step: Step, **changes: Any) -> Step:
    """``step`` in its new state, with the same id: the Working Revision keeps one entry."""
    return Step(**{**step.model_dump(exclude={"version", "based_on"}), **changes})


def _learning(step_class: str) -> dict[str, Any]:
    """The label of a step handed on to the fold: it learns from the data, or from the outcome
    for a step on the outcome; from every row."""
    return {"learns": "outcome" if step_class == "outcome" else "data", "learned_from": "all"}


#: The signal of a kind the catalogue knows learns from the other rows.
_LEARNS = {"local": False, "reason": LEARNS_FROM_OTHER_ROWS, "known": "catalogue", "label": LEARNS}


def _learns(signal: dict[str, Any]) -> bool:
    return signal.get("local") is False and signal.get("reason") == LEARNS_FROM_OTHER_ROWS


def _sides(a: CleanVersion, b: CleanVersion) -> dict[str, str]:
    return {"a": f"v{a.number} ({a.branch})", "b": f"v{b.number} ({b.branch})"}


def _text(a: CleanVersion, b: CleanVersion, answers: dict[str, Any]) -> list[str]:
    names = _sides(a, b)
    steps = "; ".join(
        f"only in {names[k]}: {', '.join(v) or 'none'}" for k, v in answers["steps"].items()
    )
    impact = answers["impact"]
    gone = ", ".join(f"{f['check']}/{f['kind']}" for f in impact["findings"]["gone"]) or "none"
    new = ", ".join(f"{f['check']}/{f['kind']}" for f in impact["findings"]["new"]) or "none"
    reasons = (
        "; ".join(
            f"{w['step']}: Finding "
            + (", ".join(f"{x['check']}/{x['kind']}" for x in w["findings"]) or "none")
            + f", reason: {w['reason']}"
            for w in answers["why"]
        )
        or "no step differs"
    )
    people = (
        "; ".join(
            f"{w['step']}: approved by {w['reviewer']}"
            + (f" ({w['review_reason']})" if w["review_reason"] else "")
            for w in answers["who"]
        )
        or "no step differs"
    )
    return [
        f"Steps that differ: {steps}.",
        f"Effect: {impact['rows_changed']} rows, {impact['cells_changed']} cells differ; "
        f"{impact['rows_dropped'] + impact['rows_added']} rows are in one version only; "
        f"columns only in {names['a']}: {', '.join(impact['columns_removed']) or 'none'}, "
        f"only in {names['b']}: {', '.join(impact['columns_added']) or 'none'}; "
        f"findings in {names['a']} and not in {names['b']}: {gone}; the other way: {new}.",
        f"Why: {reasons}.",
        f"Who approved: {people}.",
    ]

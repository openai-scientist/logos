"""What each phase of a data Workspace ran and what it gathered, from the record as it stands.

``PARTS`` lists, phase by phase, what a reader is given; each part is read by one small function
from the study record and is left out when the record holds nothing of it. To give more, write a
function and put it in the list. A part says where it belongs in the Dataset Research Package
(``section``): understanding, the first look at the data (``ida``), cleaning, the gallery of
charts (``eda``), what was mined, the opportunities it opens, the report and the evidence. A
section is a place: whether a check or a finding is initial or exploratory analysis is said on
each (``analysis``), by what it reads (``logos_dataset.findings.analysis``).

Reading the record (``Held``) happens in the Workspace's queue; the analyses of the table do not
(``finish``): they are long, read frames already taken out of it, and are kept by the table's hash.

Values and the words the study itself wrote, never a sentence made for a screen. What relates a
column to the outcome is given only once the Workspace opened it through its gate."""

from __future__ import annotations

import json
from collections import Counter, OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field
from threading import Lock
from typing import Any

import numpy as np
from logos_data.objects import (
    CleanVersion,
    Column,
    Constraint,
    DatasetVersion,
    Document,
    Lineup,
    LineupChoice,
    Look,
    Multiverse,
    NumberWarning,
    Prediction,
    PurposeView,
    Run,
    Seal,
)
from logos_data.reads import date_orders_of
from logos_data.statements import before_outcome
from logos_dataset import analyses as core_analyses
from logos_dataset import handoff as core
from logos_dataset.compare import compare
from logos_dataset.context import context_of
from logos_dataset.dictionary import meanings
from logos_dataset.findings import analysis
from logos_dataset.impact import summary
from logos_dataset.layers import frame_sha256
from logos_dataset.seal import UNSEALED
from logos_dataset.steps import apply_recipe

from management.datasets.personal_columns import shown
from management.workspace import guard, record, report, timeline
from management.workspace.data import overview, service
from management.workspace.data.store import WorkspaceRecord

#: the layers of the picture story that say how sound the table is, before any relation
SOUNDNESS = ("structure", "quality")
#: findings that say a check had nothing to report
QUIET = ("clear", "skipped")


@dataclass
class Held:
    """The record of a Workspace with what only the platform keeps of it, read once: nothing of
    it looks at the record again."""

    record: WorkspaceRecord
    #: the charts the assistant recorded, oldest first: ``{id, spec, run | look, prediction}``
    charts: list[dict[str, Any]] = field(default_factory=list)
    #: the latest independent critique (``critic.latest``) and the blind analysis before it
    critique: dict[str, Any] | None = None
    blind: dict[str, Any] | None = None
    #: the latest publication: the ``data.handoff`` object's data
    published: dict[str, Any] | None = None
    #: the latest report the assistant wrote (``report``)
    report: dict[str, Any] | None = None
    #: every record of the Workspace in order (``record.record_item``)
    rows: list[dict[str, Any]] = field(default_factory=list)
    #: read by the assistant: without what the record says of the columns of personal data
    withhold: bool = False

    def __post_init__(self) -> None:
        #: the pieces that could not be made, each with its error: said, never dropped silently
        self.failed: list[dict[str, str]] = []
        part = self._part
        work = self.work = service.cleaning(self.record)
        self.outcome, self.protected = work.outcome, [str(c) for c in work.protected]
        self.frame, self.min_cell = work.frame, work.p.min_cell
        #: what the gate still holds back: no part may name it (``scrub``). Not guarded: without
        #: it nothing can be given
        self.gated = bool(work.protected) and not core.outcome_open(work)
        self.withheld = core.withheld_ids(work)
        self.objects = {f.id: f for f in work.findings() if f.id not in self.withheld}
        if self.gated:  # how many records it holds, and where each sits, would count them
            kept = [r for r in self.rows
                    if record.core_id(r.get("object_id") or "") not in self.withheld]  # fmt: skip
            self.rows = [{**r, "seq": n} for n, r in enumerate(kept, 1)]
        few = self.min_cell
        self.concealed = part(
            "personal columns", lambda: service.concealed(self.record),
            frozenset(map(str, work.frame.columns)),
        ) if self.withhold else frozenset()  # fmt: skip
        self.findings = part("findings", lambda: self.shown(
            [_few(f, few) for f in service.findings(self.record)]), [])  # fmt: skip
        self.document = part("handoff", lambda: core.handoff(
            work, gated=True, purpose=service.purpose_of(self.record)), {})  # fmt: skip
        if self.document:
            asked = self.document["candidate_questions"]
            self.document["candidate_questions"] = self.shown(asked)
        self.story = part("eda", lambda: service.eda(self.record), {})
        self.gallery = part("gallery", lambda: _gallery(self.story), [])
        self.patterns = part("patterns", lambda: self.shown(service.patterns(self.record)), [])
        self.steps = part("steps", lambda: service.steps(self.record), [])
        self.applied = [s for s in self.steps if s["state"] == "approved"]
        self.meanings = part("meanings", lambda: {m.column: m for m in meanings(work)}, {})
        self.runs = part("runs", lambda: self.mine(Run), [])
        #: when each column was measured, as it stands for the whole project
        self.timing = part("timing", lambda: [
            {"id": s.id, "column": c, "known_before": before_outcome(s.value),
             "measured": s.value, "status": s.status, "reason": s.words, "by": s.by}
            for c, s in core.answers(work).items()
        ], [])  # fmt: skip
        self.known = {t["column"]: t["known_before"] for t in self.timing
                      if t["known_before"] is not None}  # fmt: skip
        self.multiverse = part(
            "multiverse", lambda: next(iter(reversed(self.mine(Multiverse))), None), None
        )
        for u in (self.multiverse or {}).get("universes", []):
            if numbers := (u.get("numbers") or {}).get("columns"):
                u["numbers"]["columns"] = self.apart(numbers)
        self.versions = part("clean versions", lambda: _versions([
            {**v, "recipe": self.shown(v["recipe"])} for v in self.mine(CleanVersion)
        ]), [])  # fmt: skip
        #: the table after the approved steps, and what they changed (None with no step)
        self.cleaned = part("cleaned table",
                            lambda: apply_recipe(work.frame, self.applied, work.protected),
                            work.frame)  # fmt: skip
        #: the columns a step added; a marker made of one column is known when that column is
        self.added = {str(c) for c in self.cleaned.columns if c not in work.frame.columns}
        for c in self.added:
            source = c.split("__", 1)[0]
            if source in self.known:
                self.known[c] = self.known[source]
        self.compared = part("cleaning compared", lambda: (
            compare(work.frame, work.protected, [], self.applied, min_cell=self.min_cell)
            if self.applied else None), None)  # fmt: skip
        if self.compared:
            what, impact = self.compared["what"], self.compared["impact"]
            what["added"] = self.shown(what["added"])  # from no step: every step is added
            impact["columns"] = self.apart(impact["columns"])
        self.applied = self.shown(self.applied)
        self.opened = (bool(self.outcome) and self.outcome not in self.concealed
                       and core.outcome_open(work))  # fmt: skip
        self.read = self.cleaned.index.isin(work.exploration(self.cleaned).index)
        self.kept_aside = int((~self.read).sum())
        key = UNSEALED if work.seal is None else work.seal.id
        stated = part(
            "predictions",
            lambda: {p["id"]: p for p in self.mine(Prediction) if p["seal"] == key},
            {},
        )
        #: the looks that opened the outcome: those that rest on a prediction under this seal
        self.opening = part("opening looks", lambda: [
            x["id"] for x in self.mine(Look) if set(stated) & set(x["based_on"])], [])  # fmt: skip
        self.expected = part(
            "expected and seen", lambda: [e for c in self.charts for e in _expected(c, stated)], []
        )
        self.critics = part("critics", lambda: _critics(self.critique, self.blind), [])
        self.visits, not_listed = part(
            "timeline", lambda: timeline.visits(self.rows, "data", core.FIRST, self._gate()),
            ([], {}))  # fmt: skip
        self.effort = part("effort", lambda: timeline.effort(self.rows, not_listed), {})
        self.analyses = 0

    def _part(self, what: str, make: Callable[[], Any], fallback: Any) -> Any:
        return guard.call(f"data part {what}", make, fallback, self.failed)

    def _gate(self) -> dict[str, Any] | None:
        """What the timeline may say of the checks while the outcome is closed (``timeline``)."""
        if not self.gated:
            return None
        open_ = [f for f in self.objects.values() if f.source == "library"]
        found = [f for f in open_ if f.kind not in ("clear", "skipped")]
        return {
            "by_check": dict(Counter(f.check for f in found).most_common()),
            "clear": sum(f.kind == "clear" for f in open_),
            "skipped": sum(f.kind == "skipped" for f in open_),
        }

    def shown(self, items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return shown(items, self.concealed)

    def apart(self, by_column: dict[str, Any]) -> dict[str, Any]:
        return {c: v for c, v in by_column.items() if c not in self.concealed}

    def mine(self, kind: type) -> list[dict[str, Any]]:
        return [service.dump(x) for x in self.record.items(kind)]  # type: ignore[misc]


def _few(finding: dict[str, Any], least: int) -> dict[str, Any]:
    """The finding with no count of a group of fewer than ``least`` rows, nor the share that gives
    it back."""
    counts = finding.get("counts") or {}
    small = [k for k in ("n_in_sparse", "n_minor") if 0 < (counts.get(k) or 0) < least]
    if not small:
        return finding
    return {
        **finding,
        "counts": {**counts, **dict.fromkeys(small), "fewer_than": least},
        "statistics": {**(finding.get("statistics") or {}), "value": None},
    }


def _versions(made: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Each clean version beside the one before: the steps that came and went."""
    out: list[dict[str, Any]] = []
    for v in made:
        steps = {e["step"]: e for e in v["recipe"]}
        before = {e["step"]: e for e in out[-1]["steps"]} if out else {}
        out.append(
            {
                **{k: v[k] for k in ("id", "number", "branch", "rows", "columns", "tier2_sha256")},
                "steps": list(steps.values()),
                "steps_added": [s for s in steps if s not in before],
                "steps_removed": [s for s in before if s not in steps],
            }
        )
    return out


def _expected(chart: dict[str, Any], stated: dict[str, dict]) -> list[dict[str, Any]]:
    """What a prediction expected, against the columns its chart showed above the noise bar."""
    made = stated.get(chart.get("prediction") or "")
    if made is None:
        return []
    drawn = [layer.get("data") or {} for layer in (chart.get("spec") or {}).get("layer") or []]
    rows = [r for d in drawn for r in d.get("values") or [] if "above_noise" in r]
    above = list(dict.fromkeys(r["column"] for r in rows if r["above_noise"] == "yes"))
    expected = made["expected"]
    return [
        {
            "expected": expected,
            "note": made["note"],
            "held": [c for c in expected if c in above],
            "did_not": [c for c in expected if c not in above],
            "not_expected": [c for c in above if c not in expected],
            "basis": [made["id"], chart["id"]],
        }
    ]


def _critics(critique: dict[str, Any] | None, blind: dict[str, Any] | None) -> Any:
    """What a second assistant found on its own before it read the first one's work, and where
    the two differ, each with how it was settled."""
    if critique is None:
        return None
    from management.workspace.data.critic import points  # it imports this Workspace's tools

    made = critique["critique"]
    stands = {p.id: p.stands for p in points(made)}
    return {
        "state": critique["state"],
        "found_alone": (blind or {}).get("findings") or made.get("findings") or [],
        "differences": [
            {**d, "settled": stands.get(i)} for i, d in enumerate(made.get("disagreements") or [])
        ],
    }


def _gallery(story: dict[str, Any]) -> list[dict[str, Any]]:
    items = [i for i in story["items"] if i["layer"] not in SOUNDNESS]
    return [i for i in [*items, *story["more"]] if i["spec"] is not None]


# ---- what each phase gathered --------------------------------------------------------------------


def version(h: Held) -> Any:
    return service.dump(h.work.version)


def documents(h: Held) -> Any:
    return [service._document(d) for d in h.record.items(Document)]  # type: ignore[arg-type]


def seal(h: Held) -> Any:
    return next(iter(reversed(h.mine(Seal))), None)


def understanding(h: Held) -> Any:
    return h.document["understanding"]


def context(h: Held) -> Any:
    """The settled understanding in full: its evidence and the other readings set aside."""
    made = context_of(h.record)
    return service.dump(made)


def quotes(h: Held) -> Any:
    """What was taken from the documents, word for word."""
    return service.dictionary(h.record)["extracts"]


def dictionary(h: Held) -> Any:
    return service.dictionary(h.record)["columns"]


def timing(h: Held) -> Any:
    """When each column is known, in the latest answer on it."""
    return h.timing


def columns(h: Held) -> Any:
    """Each column in numbers; of an outcome, its name and no more."""
    frame, hidden, least = h.work.frame, set(h.work.protected), h.work.p.min_cell
    stored = {c["name"]: c for c in h.mine(Column)}
    out = []
    for name in (str(c) for c in frame.columns):
        if name in hidden:
            out.append({"name": name, "outcome": True})
            continue
        if name in h.concealed:
            out.append({"name": name, "personal": True})
            continue
        kept = stored.get(name) or {}
        shape = {k: kept.get(k) for k in ("storage_type", "role_suggested", "role_confirmed")}
        out.append({"name": name, **shape, **summary(frame[name], least, None)})
    return out


def soundness_charts(h: Held) -> Any:
    return [i for i in h.story["items"] if i["layer"] in SOUNDNESS]


def checks(h: Held) -> Any:
    """Every check of the library: how many findings it gave, and why it could not run where it
    did not."""
    ran: dict[str, Counter] = {}
    reasons: dict[str, list] = {}
    for f in h.findings:
        if f["source"] == "library":
            kind = f["kind"] if f["kind"] in QUIET else "found"
            ran.setdefault(f["check"], Counter())[kind] += 1
            if f["kind"] == "skipped":
                reasons.setdefault(f["check"], []).append(
                    {"columns": f["columns"], "why": f.get("reason"), **f["statistics"]}
                )
    return [
        {"check": k, "analysis": analysis(k), "found": n["found"], "clear": n["clear"],
         "skipped": reasons.get(k, [])}
        for k, n in sorted(ran.items(), key=lambda kv: (-kv[1]["found"], kv[0]))
    ]  # fmt: skip


def findings(h: Held) -> Any:
    """What the checks and the assistant found, as classified, with the reason and the numbers."""
    keep = ("id", "check", "kind", "columns", "status", "source", "reason", "part", "counts",
            "statistics", "documented")  # fmt: skip
    return [
        {**{k: f[k] for k in keep if k in f},
         "analysis": analysis(f["check"], f["columns"], f["reads_outcome"])}
        for f in h.findings if f["kind"] not in QUIET
    ]  # fmt: skip


def coverage(h: Held) -> Any:
    return service.coverage_card(h.work, keep=False)


def recipe(h: Held) -> Any:
    """Every step in its order: what it answers, why, what else was weighed, who decided."""
    return h.steps


def clean_versions(h: Held) -> Any:
    return h.versions


def views(h: Held) -> Any:
    """The tables cut for one purpose, each with its filters and why."""
    return h.mine(PurposeView)


def before_after(h: Held) -> Any:
    """The effect of the approved steps on the table as it came: rows, cells, distributions."""
    return h.compared


def other_recipes(h: Held) -> Any:
    """The main numbers under every reasonable way to clean: how much the choices matter."""
    return h.multiverse


def gallery(h: Held) -> Any:
    """The picture story after the soundness of the table, each chart with its explanation."""
    return h.gallery


def assistant_charts(h: Held) -> Any:
    """Those the assistant drew from its own runs, and those of the outcome, opened through its
    gate with what was expected beforehand."""
    expected = {p["id"]: p for p in h.mine(Prediction)}
    return [{**c, "expected": expected.get(c.get("prediction"))} for c in h.charts]


def looks(h: Held) -> Any:
    """Every read of the outcome: what it read, on how many rows, how many comparisons."""
    return h.mine(Look)


def expected_and_seen(h: Held) -> Any:
    return h.expected


def lineups(h: Held) -> Any:
    """The charts hidden among charts of shuffled data, and whether the real one was found."""
    chosen = {c["lineup"]: c for c in h.mine(LineupChoice)}
    return [{**x, "choice": chosen.get(x["id"])} for x in h.mine(Lineup)]


def patterns(h: Held) -> Any:
    """Each pattern with the other explanation it was tried against and what was left of it."""
    return h.patterns


def features(h: Held) -> Any:
    return service.features(h.record)


def opportunities(h: Held) -> Any:
    """The questions the data open, each with what it rests on and what speaks against it."""
    return h.document["candidate_questions"]


def open_questions(h: Held) -> Any:
    return h.document["open_questions"]


def verification(h: Held) -> Any:
    return h.document["verification"]


def critique(h: Held) -> Any:
    if h.critique is None:
        return None
    return {**h.critique["critique"], "state": h.critique["state"]}


def two_readings(h: Held) -> Any:
    return h.critics


def decisions(h: Held) -> Any:
    return h.document["decisions"]


def number_warnings(h: Held) -> Any:
    """The numbers a text wrote that nothing it rests on gives."""
    return h.mine(NumberWarning)


def effort(h: Held) -> Any:
    return h.effort


def readiness(h: Held) -> Any:
    return h.document["readiness"]


def constraints(h: Held) -> Any:
    return h.document["constraints"]


def limitations(h: Held) -> Any:
    return h.document["limitations"]


def publication(h: Held) -> Any:
    if h.published is None:
        return None
    keep = ("dataset", "version_number", "dataset_version_id", "quality_label")
    return {k: h.published.get(k) for k in keep}


Part = Callable[[Held], Any]
#: phase -> (section of the package, part); the key of a part is the name of its function
PARTS: dict[str, tuple[tuple[str, Part], ...]] = {
    "choose": (("evidence", version),),
    "intake": (("understanding", documents), ("understanding", quotes), ("evidence", seal)),
    "understand": (
        ("understanding", understanding),
        ("understanding", context),
        ("understanding", dictionary),
        ("understanding", timing),
    ),
    "survey": (("ida", columns), ("ida", soundness_charts), ("ida", checks)),
    "diagnose": (("ida", findings), ("ida", coverage)),
    "treat": (
        ("cleaning", recipe),
        ("cleaning", before_after),
        ("cleaning", other_recipes),
        ("cleaning", clean_versions),
        ("cleaning", views),
    ),
    "explore": (
        ("eda", gallery),
        ("eda", assistant_charts),
        ("eda", looks),
        ("eda", expected_and_seen),
        ("eda", lineups),
        ("mining", patterns),
        ("mining", features),
        ("opportunities", opportunities),
        ("opportunities", open_questions),
    ),
    "verify": (("evidence", verification), ("evidence", critique), ("evidence", two_readings)),
    "handoff": (
        ("evidence", readiness),
        ("evidence", constraints),
        ("evidence", limitations),
        ("evidence", decisions),
        ("evidence", number_warnings),
        ("evidence", publication),
        ("evidence", effort),
    ),
}


# ---- the analyses of the table -------------------------------------------------------------------


@dataclass(frozen=True)
class Tables:
    """The frames the analyses read, out of the record. ``y``: the outcome, only once opened."""

    table: Any
    read: Any
    y: Any
    outcome: str | None
    positive: str | None
    part: str
    known: dict[str, bool | None]
    ordered: bool
    closed: list[str]
    #: the other declared outcomes, once the gate is open: each read beside the columns on its own
    others: dict[str, Any] = field(default_factory=dict)


def tables(h: Held) -> Tables | None:
    """None when every column is withheld (nobody has read their names)."""
    hidden = [*h.protected, *h.concealed]
    if h.cleaned.columns.isin(hidden).all():
        return None
    roles = {c: m.role for c, m in h.meanings.items() if m.role}
    table = core_analyses.table_of(
        h.frame.drop(columns=hidden, errors="ignore"),
        h.cleaned.drop(columns=hidden, errors="ignore"),
        h.min_cell, roles, date_orders_of(h.record, h.work.version.id),
    )  # fmt: skip
    positive = h.document.get("positive_class")
    ordered = any(c.kind == "keep_row_order" for c in h.record.items(Constraint))
    others = {c: h.cleaned[c].reset_index(drop=True) for c in h.protected
              if h.opened and c not in (h.outcome, *h.concealed)
              and c in h.cleaned.columns}  # fmt: skip
    return Tables(
        table, h.read, h.cleaned[h.outcome].reset_index(drop=True) if h.opened else None,
        h.outcome, None if positive is None else str(positive),
        "exploration" if h.kept_aside else "all", h.known, ordered,
        [c for c in h.protected if not h.opened], others,
    )  # fmt: skip


#: the analyses of the latest tables read, by what they rest on: a table is read once
_KEPT: OrderedDict[str, list[dict[str, Any]]] = OrderedDict()
_KEPT_MOST = 16
_ONE_AT_A_TIME = Lock()


def key_of(x: Tables) -> str:
    frames = [x.table.before, x.table.after, *([] if x.y is None else [x.y.to_frame()]),
              *(y.to_frame() for y in x.others.values())]  # fmt: skip
    rest = [x.table.min_cell, sorted(x.table.roles.items()), x.table.day_first, x.outcome,
            x.positive, x.part, sorted(x.known.items()), x.ordered, x.closed]  # fmt: skip
    return json.dumps(
        [[frame_sha256(f) for f in frames], np.packbits(x.read).tobytes().hex(), rest]
    )


def analyses_of(x: Tables) -> list[dict[str, Any]]:
    """Every analysis of the table, and beside its outcome once that was opened; an outcome still
    closed is named with why. Those beside the outcome add no ``Look``: opening a report writes
    nothing to the record, and each pays for its own tests and says how many. They are no run, so
    none of their p values can correct a pattern."""
    key = key_of(x)
    with _ONE_AT_A_TIME:
        if key not in _KEPT:
            made = core_analyses.describe(x.table, x.read)
            if x.y is not None:
                made += core_analyses.beside(
                    x.table, x.y, x.positive, x.read, x.part, x.known, x.ordered
                )
            for y in x.others.values():
                made += core_analyses.beside(x.table, y, None, x.read, x.part, x.known, x.ordered)
            if x.y is not None and x.others:
                made.append(core_analyses.outcomes_together(
                    {x.outcome: x.y, **x.others}, x.read, x.table.min_cell))  # fmt: skip
            made += [
                {
                    "key": "outcome_relations", "outcome": c, "rows": [], "draw": {}, "n": 0,
                    "question": f"Which columns go with {c}?", "part": x.part, "table": "clean",
                    "hidden": None, "skipped": [], "notes": [],
                    "empty": "the outcome is still closed: ask the assistant to open it",
                }
                for c in x.closed
            ]  # fmt: skip
            _KEPT[key] = made
            while len(_KEPT) > _KEPT_MOST:
                _KEPT.popitem(last=False)
        _KEPT.move_to_end(key)
        return _KEPT[key]


def one_analysis(x: Tables, key: str, outcome: str | None = None) -> dict[str, Any] | None:
    """One analysis by its key; ``pair:a:b`` and ``outcome_pair:a:b`` read any two columns in
    detail, on demand. ``outcome``: of which declared outcome, when there are several (the main
    one when not given); an outcome still closed gives no relation, as everywhere."""
    for prefix in ("outcome_pair:", "pair:"):
        if key.startswith(prefix):
            names = _two(key[len(prefix) :], list(x.table.kinds))
            if names is None:
                return None
            if prefix == "pair:":
                return core_analyses.pair(x.table, *names)
            main = outcome in (None, x.outcome)
            y = x.y if main else x.others.get(outcome)
            if y is None:
                return None
            positive = x.positive if main else None
            return core_analyses.crossed(x.table, y, positive, x.read, x.part, x.known, *names)
    return next((a for a in analyses_of(x) if a["key"] == key
                 and (outcome is None or a.get("outcome") == outcome)), None)  # fmt: skip


def _two(text: str, columns: list[str]) -> tuple[str, str] | None:
    """The two columns of ``a:b``; a name may itself hold a colon."""
    return next(((a, text[len(a) + 1 :]) for a in columns
                 if text.startswith(f"{a}:") and text[len(a) + 1 :] in columns), None)  # fmt: skip


# ---- the whole -----------------------------------------------------------------------------------


#: what a dict names when it is about a finding or a check the gate holds back
_NAMED = ("kind", "check", "finding")
WITHHELD = "(withheld until the outcome is opened)"
#: what an open finding may hold of the outcome's relation to the rest: the outcome along the order
#: of the file (``outcome_profile``) is a relation to the row order
KEYS_BEHIND = ("along_the_file",)


def scrub(made: Any, held: Held) -> Any:
    """``made`` with nothing the gate holds back: no finding or check that reads the outcome beside
    another column, by its kind, its check or its id, wherever it sits (a list, a key, a text,
    a timeline). The last guard of the gate: each part already reads what is open."""
    if not held.gated:
        return made
    ids = held.withheld
    behind = {*core.BEHIND_THE_GATE, *core.CHECKS_BEHIND_THE_GATE}

    def hidden(x: Any) -> bool:
        if isinstance(x, dict):
            return x.get("id") in ids or any(
                x.get(k) in behind and x.get(k) not in core.OF_THE_OUTCOME_ALONE for k in _NAMED
            )
        return isinstance(x, str) and (x in ids or x in behind)

    def walk(x: Any) -> Any:
        if isinstance(x, dict):
            return {k: walk(v) for k, v in x.items() if k not in behind and k not in KEYS_BEHIND}
        if isinstance(x, list):
            return [walk(v) for v in x if not hidden(v)]
        if isinstance(x, str) and ids and "finding-" in x:
            for i in ids:
                if i in x:
                    x = x.replace(i, WITHHELD)
        return x

    return walk(made)


def gather(held: Held) -> dict[str, dict[str, Any]]:
    """Each phase: what ran in it and the parts it gathered, those the record holds."""
    done = timeline.by_phase(held.visits)
    out = {}
    for phase, parts in PARTS.items():
        found = [
            (section, part.__name__,
             guard.call(f"data part {part.__name__}", lambda p=part: p(held), None, held.failed))
            for section, part in parts
        ]  # fmt: skip
        out[phase] = {
            "ran": done.get(phase, []),
            "parts": [
                {"key": key, "section": section, "data": data}
                for section, key, data in found
                if data not in (None, [], {})
            ],
        }
    return out


def of_rows(rows: list[dict[str, Any]], critique: dict[str, Any] | None) -> dict[str, Any]:
    """What ``Held`` needs beside the core record, from the records of the Workspace."""
    made: dict[str, list] = {}
    for r in rows:
        if r["kind"] == "object.committed" and r["object_kind"]:
            data = r["payload"].get("data") or {}
            made.setdefault(r["object_kind"], []).append({"id": r["object_id"], **data})
    return {
        "rows": rows,
        "charts": made.get("data.chart", []),
        "critique": critique,
        "blind": made.get("critic.blind_analysis", [None])[-1],
        "published": made.get("data.handoff", [None])[-1],
        "report": made.get(report.kind_of("data"), [None])[-1],
    }


@dataclass
class Taken:
    """What was read of the record, in its queue."""

    held: Held
    phases: dict[str, Any]
    tables: Tables | None


def take(record: WorkspaceRecord, **kept: Any) -> Taken | None:
    """A read: nothing it computes is written. None before a data version is read."""
    if not any(True for _ in record.items(DatasetVersion)):
        return None

    def made() -> Taken:
        held = Held(record, **kept)
        # scrub is not guarded: it keeps the gate, and a result it could not scrub is not given
        phases = scrub(gather(held), held)
        return Taken(held, phases, guard.call("data tables", lambda: tables(held), None,
                                              held.failed))  # fmt: skip

    return record.read(made)


def finish(taken: Taken | None) -> dict[str, Any]:
    """``{phases, overview}``; empty before a version is read."""
    if taken is None:
        return {}
    x = taken.tables
    made = [] if x is None else guard.call(
        "data analyses", lambda: analyses_of(x), [], taken.held.failed)  # fmt: skip
    beside = None if x is None else x.outcome
    basis = taken.held.opening
    shown = [{**a, "basis": basis} if a.get("outcome") == beside and beside else a for a in made]
    taken.held.analyses = len(shown)
    made = overview.overview(taken.held, shown)
    return {"phases": taken.phases, "overview": scrub(made, taken.held)}

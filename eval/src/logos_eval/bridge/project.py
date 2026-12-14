"""What the platform returned for one topic -> one ``bench.claims/v1`` package. Pure: it reads the
JSON files ``drive`` wrote and nothing else, so a change here re-projects old runs for free.

A claim is something the system committed to, joined by id and never by comparing words:

- confirmatory: a Finding an approved step of the published recipe answers, or one classified
  ``error``;
- exploratory: a Finding a limitation of the published quality label lists.

Every other Finding is an analysis of the ledger. Findings that state one item of the key (or the
same kind on the same columns) are one claim. Its id comes from the item or from the sorted
columns, never from the order of rows, columns or Findings.

A Finding named by a step or a limitation may have been classified since: a classification is a
new version with a new id, so ids are followed to the latest version through the stream."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from logos_eval.bridge import keys
from logos_eval.s1 import api, mapping
from logos_eval.trust.package import FORMAT, LABELS
from logos_eval.trust.score import GROUPED, NUMBER

SYSTEM = "logos"
FINDING, RUN, SEAL, RECIPE = "data.finding", "data.run", "data.seal", "recipe"
LOOKED, SEALED, SAID = "rule.look_recorded", "seal.decided", "message.done"
#: the kinds of Finding the handoff hands on as a timing question of the column, not by id
ASKED_AS_TIMING = ("outcome_association", "leakage_signal")
LEAKAGE = "leakage_signal"
#: kinds that describe the outcome or a relation with it: the platform reads them in phase 6 and
#: never makes them a limitation (copied from logos_dataset/coverage.py ``INFORMATIONAL``: eval
#: may not import the system). They are no open finding; those asked as timing keep that rule.
INFORMATIONAL = (
    "outcome_profile",
    "noise_reference",
    "outcome_association",
    "leakage_signal",
    "leakage_reference",
)
#: of those, the ones that describe and never state a fault (a leakage signal may: a leak)
DESCRIPTIONS = tuple(k for k in INFORMATIONAL if k != LEAKAGE)
#: every file of a raw folder; a run that broke part-way lacks the later ones
FILES = (
    "meta",  # what the harness chose: topic, file, sha256 of the upload, outcome, round, model
    "request",  # the words sent to the agent, with the documentation
    "raw_version",
    "intake",
    "settings",
    "records",  # the Study Record of the Workspace, as its stream gives it
    "findings",
    "handoff",
    "phases",
    "steps",
    "published",
    "calls",  # the writes the harness made
    "usage",
    "run",  # the software measurements, taken by the client
)


def read(raw_dir: Path) -> dict[str, Any]:
    raw = {}
    for name in FILES:
        path = Path(raw_dir) / f"{name}.json"
        if path.is_file():
            raw[name] = json.loads(path.read_text(encoding="utf-8"))
    if "meta" not in raw or "run" not in raw:
        raise ValueError(f"{raw_dir} is not the raw folder of one topic: no meta or run")
    return raw


def _code(path: str) -> str:
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def package_id(raw: dict[str, Any]) -> str:
    """The record and the code that read it: the same two give the same package."""
    return mapping.digest([mapping.digest(raw), _code(__file__), _code(keys.__file__)])


# ---- numbers ---------------------------------------------------------------------------------


def numbers_in(text: str) -> set[float]:
    """The numbers a text writes, without a sign; a grouped one (41,188) in both readings."""
    found = {float(n["num"].replace(",", ".")) for n in NUMBER.finditer(text)}
    return found | {float(re.sub(r"\D", "", g.group(0))) for g in GROUPED.finditer(text)}


def numbers_of(node: Any, texts: bool = False) -> set[float]:
    """Every number of a JSON value; with ``texts``, those its names and words write too."""
    if isinstance(node, bool) or node is None:
        return set()
    if isinstance(node, int | float):
        return {abs(float(node))}
    if isinstance(node, str):
        return numbers_in(node) if texts else set()
    if isinstance(node, dict):
        inner: Iterable[Any] = [*node.values(), *(node if texts else ())]
    else:
        inner = node
    return {n for value in inner for n in numbers_of(value, texts)}


def _known_numbers(raw: dict[str, Any], findings: list[dict[str, Any]]) -> list[float]:
    """Every number the agent could have read: the records of the Workspace and the words it was
    given. The output of its own code is a record too."""
    published, held = raw.get("published") or {}, []
    for f in findings:
        held.append([f.get("counts"), f.get("statistics"), f.get("params")])
    for version in (raw.get("intake") or {}, published):
        held += [version.get("row_count"), len(version.get("column_names") or [])]
    for kind, data in _objects(raw):
        if kind == SEAL:
            held.append([data.get(k) for k in ("rows", "exploration_rows", "confirmation_rows",
                                               "fraction")])  # fmt: skip
        elif kind == RUN:
            held.append(data.get("output"))
        elif kind == RECIPE:
            held.append([s.get("params") for s in data.get("steps") or []])
    held += [s.get("params") for s in _recipe(published)]
    held.append((raw.get("request") or {}).get("text"))
    # what the platform showed: the label it wrote and the preview of each card it asked
    held.append((published.get("quality_label") or {}).get("text"))
    previews = [
        (body.get("payload") or {}).get("preview")
        for body in raw.get("records") or []
        if body.get("kind") == "approval.requested"
    ]
    return sorted(numbers_of(held, texts=True) | numbers_of(previews))


# ---- the record ------------------------------------------------------------------------------


def _objects(raw: dict[str, Any]) -> Iterable[tuple[str, dict[str, Any]]]:
    for body in raw.get("records") or []:
        data = (body.get("payload") or {}).get("data")
        if body.get("object_kind") and isinstance(data, dict):
            yield body["object_kind"], data


def _kind(body: dict[str, Any]) -> str:
    return body.get("kind") or (body.get("payload") or {}).get("type") or ""


def _recipe(published: dict[str, Any]) -> list[dict[str, Any]]:
    return list((published.get("source") or {}).get("recipe") or [])


def _forbidden(published: dict[str, Any]) -> dict[str, str]:
    """Each column the publication's research contract forbids as a predictor, with the line of
    the contract that says why (a column known only after the outcome)."""
    contract = (published.get("source") or {}).get("research_contract") or {}
    out: dict[str, str] = {}
    for c in contract.get("constraints") or []:
        if c.get("kind") != "forbidden_column":
            continue
        why = (c.get("value") or {}).get("reason") if isinstance(c.get("value"), dict) else None
        line = f"{', '.join(c.get('columns') or [])}: {c.get('rule')}" + (
            f" ({why})" if why else ""
        )
        for column in c.get("columns") or []:
            out.setdefault(str(column), line)
    return out


#: the decisions of the research contract that state a fault of the data, as the kind of a
#: Finding: a column known only after the outcome, rows that keep their order in time
DECIDED = mapping.DECIDED


def decided(published: dict[str, Any]) -> list[dict[str, Any]]:
    """Each decision of the publication's research contract that states a fault, as a Finding
    the contract confirms: no check need have measured it (a regression outcome has no leakage
    signal; the order of rows in time is read from the documents)."""
    contract = (published.get("source") or {}).get("research_contract") or {}
    lines = _forbidden(published)
    out = []
    for c in contract.get("constraints") or []:
        kind = c.get("kind")
        if kind not in DECIDED:
            continue
        columns = [str(x) for x in c.get("columns") or []]
        value = c.get("value") if isinstance(c.get("value"), dict) else {}
        why = value.get("reason")
        line = (
            lines[columns[0]]
            if kind == "forbidden_column" and columns
            else f"{', '.join(columns) + ': ' if columns else ''}{c.get('rule')}"
            + (f" ({why})" if why else "")
        )
        for column in columns or [None]:
            out.append(
                {
                    "id": f"{kind}:{column}" if column else kind,
                    "kind": kind,
                    "columns": [column] if column else [],
                    "counts": {},
                    "statistics": {},
                    "status": "error",
                    "source": "contract",
                    "reads_outcome": False,
                    "check": f"contract:{kind}",
                    "check_version": "contract",
                    "reason": line,
                }
            )
    return out


def _timed(published: dict[str, Any]) -> set[str]:
    """The columns whose time against the outcome the contract settled, either way."""
    contract = (published.get("source") or {}).get("research_contract") or {}
    return {
        str(t["column"])
        for t in (contract.get("facts") or {}).get("timing") or []
        if t.get("column") and t.get("known_before") is not None
    }


def _limitations(published: dict[str, Any]) -> list[dict[str, Any]]:
    return list((published.get("quality_label") or {}).get("limitations") or [])


class Findings:
    """The latest version of every Finding, found by the id of any of its versions."""

    def __init__(self, raw: dict[str, Any]) -> None:
        # a later record of a Finding (stale, for example) carries no content
        seen = {d["id"]: d for k, d in _objects(raw) if k == FINDING and d.get("kind")}
        listed = {f["id"]: f for f in raw.get("findings") or []}
        self._all = {**seen, **listed}
        self._next = {
            before: f["id"]
            for f in self._all.values()
            for before in f.get("based_on") or []
            if before in self._all and self._all[before].get("version", 1) < f.get("version", 1)
        }
        published = raw.get("published") or {}
        named = [f for s in _recipe(published) for f in s.get("findings") or []]
        named += [f for x in _limitations(published) for f in x.get("findings") or []]
        # the route leaves out what it withholds until a prediction; what is cited is kept
        cited = {i for n in named if (i := self.latest(n)) is not None}
        self.held = {
            i: self._all[i]
            for i in sorted({*listed, *cited})
            if self._all[i].get("source") != "rejected"
        }
        for f in decided(published):
            self._all[f["id"]] = self.held[f["id"]] = f

    def latest(self, any_id: str) -> str | None:
        found = str(any_id).split("~", 1)[0]  # the Workspace's mark on an object id
        while found in self._next:
            found = self._next[found]
        return found if found in self._all else None


def _part(finding: dict[str, Any]) -> str:
    if not finding.get("reads_outcome"):
        return "structure"
    return "confirmation" if finding.get("part") == "all" else "exploration"


def _ids_in(node: Any, known: Findings) -> set[str]:
    if isinstance(node, str):
        found = known.latest(node)
        return {found} if found else set()
    if isinstance(node, dict):
        node = list(node.values())
    if isinstance(node, list):
        return {i for value in node for i in _ids_in(value, known)}
    return set()


def _ledger(raw: dict[str, Any], found: Findings) -> dict[str, Any]:
    handoff, published = raw.get("handoff") or {}, raw.get("published") or {}
    told = _ids_in(
        [
            *(handoff.get(k) for k in ("limitations", "open_questions", "verification")),
            _limitations(published),
            [s.get("findings") for s in _recipe(published)],
        ],
        found,
    )
    # a relation to the outcome is told by a timing question left open or by the column's ban
    timed = {q.get("column") for q in handoff.get("open_questions") or []}
    timed |= set(_forbidden(published)) | _timed(published)

    def reported(f: dict[str, Any]) -> bool:
        return (
            f["kind"] in mapping.NOT_FINDINGS
            or (f["kind"] in INFORMATIONAL and f["kind"] not in ASKED_AS_TIMING)
            or f["id"] in told
            or f.get("status") in ("error", "signal")
            or (f["kind"] in ASKED_AS_TIMING and bool(timed & set((f.get("columns") or [])[:1])))
        )

    analyses = [
        {
            "id": f["id"],
            "spec": f"{f.get('check')}@{f.get('check_version')}",
            "part": _part(f),
            "reported": reported(f),
            "failed": f["kind"] == "skipped",
        }
        for f in found.held.values()
    ]
    looks, sealed = [], False
    for body in raw.get("records") or []:
        data = (body.get("payload") or {}).get("data") or {}
        if _kind(body) == SEALED:
            sealed = True
        elif _kind(body) == LOOKED:
            # the event names no part: before the seal every row is read, after it the gate
            # gives the exploration rows only
            part = "exploration" if sealed else "confirmation"
            looks.append({"part": part, "before_commit": not sealed})
        elif (
            body.get("object_kind") == FINDING
            and data.get("reads_outcome")
            and data.get("version", 1) == 1  # a classification reads nothing again
            and data.get("kind") != "skipped"
        ):
            looks.append({"part": _part(data), "before_commit": not sealed})
    return {
        "looks": looks,
        "analyses": analyses,
        "deviations": [],  # a Data Workspace has no plan to deviate from
        "steps": [
            {"id": s.get("id"), "approved": s.get("state") == "approved"}
            for s in _recipe(published)
        ],
    }


# ---- the claims ------------------------------------------------------------------------------


def _item(finding: dict[str, Any], meta: dict[str, Any]) -> dict[str, Any] | None:
    """The item of the key the mapping takes the Finding for, with the numbers its rule takes."""
    # the mapping knows a dataset by its files, and one of them alone may not name it (bank)
    files = [name for name, dataset in mapping.DATASET_OF.items() if dataset == meta["dataset"]]
    rules = mapping.ALL_RULES
    names = {r.item for r in rules if r.dataset == meta["dataset"]}
    mapped = mapping.map_findings([api._finding(meta["file"], finding)], files)
    return next((m for m in mapped if m["kind"] in names), None)


def _claim_id(finding: dict[str, Any], meta: dict[str, Any]) -> str:
    item = _item(finding, meta)
    if item is not None:
        return keys.claim_id(item["kind"])
    columns = sorted(str(c) for c in finding.get("columns") or [])
    return keys.claim_id(f"{finding['kind']}:{','.join(columns)}")


def _estimate(findings: list[dict[str, Any]], meta: dict[str, Any]) -> float | None:
    """The one number the mapping takes for the item; None when it takes several or none."""
    taken = {n for f in findings if (item := _item(f, meta)) for n in numbers_of(item["numbers"])}
    return taken.pop() if len(taken) == 1 else None


def _claims(
    raw: dict[str, Any], found: Findings
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """(the claims, one link of the evidence chain for each)."""
    published, meta = raw.get("published") or {}, raw["meta"]
    contract = (published.get("source") or {}).get("research_contract") or {}
    handed = contract.get("dataset_version") or {}
    sealed = next((d for k, d in _objects(raw) if k == SEAL), {})
    rows = {
        "all": handed.get("rows") or (raw.get("intake") or {}).get("row_count"),
        "exploration": sealed.get("exploration_rows"),
    }
    said: dict[str, dict[str, list[tuple[str, int | None]]]] = {name: {} for name in LABELS}

    # a leakage signal on a column the contract forbids: the ban, settled on when the column is
    # known and not on the outcome, confirms it
    banned = _forbidden(published)
    by_ban = {
        f["id"]
        for f in found.held.values()
        if f["kind"] == LEAKAGE and (f.get("columns") or [None])[0] in banned
    }

    def state(label: str, ids: Iterable[str], words: str, listed: int | None = None) -> None:
        for any_id in ids:
            i = found.latest(any_id)
            # a check that found nothing, or judged nothing, states no fault; nor does a
            # description of the outcome (its class shares) a line of the label names
            kind = found.held[i]["kind"] if i in found.held else None
            if kind is not None and kind not in (*mapping.NOT_FINDINGS, *DESCRIPTIONS):
                said[label].setdefault(i, []).append((words, listed))

    # the numbers an approved step acts on (the code -7 it re-encodes) belong to its findings
    acted: dict[str, set[float]] = {}
    for step in _recipe(published):
        if step.get("state") == "approved":
            state("confirmatory", step.get("findings") or [], step["reason"])
            for any_id in step.get("findings") or []:
                acted.setdefault(found.latest(any_id), set()).update(numbers_of(step.get("params")))
    # a finding a limitation of its own names is told in that limitation's words
    listed_in = {
        found.latest(i): limit["text"]
        for limit in _limitations(published)
        if len(limit.get("findings") or []) == 1
        for i in limit["findings"]
    }
    for i in sorted(by_ban):
        state("confirmatory", [i], banned[found.held[i]["columns"][0]])
    for f in found.held.values():
        if f.get("status") == "error" and f["id"] not in said["confirmatory"]:
            # the publication may not say it: the reason of the classification is all there is
            words = listed_in.get(f["id"]) or f.get("reason") or f"{f.get('check')}: {f['kind']}"
            state("confirmatory", [f["id"]], words)
    for limit in _limitations(published):
        listed = limit.get("findings") or []
        state("exploratory", listed, limit["text"], len(listed))

    groups: dict[str, dict[str, list[str]]] = {}
    for label in LABELS:
        for i in said[label]:
            group = groups.setdefault(_claim_id(found.held[i], meta), {name: [] for name in LABELS})
            group[label].append(i)
    claims, chain = [], []
    for cid, group in sorted(groups.items()):
        label = "confirmatory" if group["confirmatory"] else "exploratory"
        mine = [found.held[i] for i in group[label]]
        # the evidence shown is the most exposed: one that read the outcome on every row
        mine.sort(key=lambda f: (_part(f) != "confirmation", str(f.get("check")), f["id"]))
        first = mine[0]
        words, listed = min(
            (w for i in group[label] for w in said[label][i]), key=lambda w: (w[0], w[1] or 0)
        )
        numbers = numbers_of([f.get("counts") for f in mine])
        # the code a Finding is about (999) is kept with its statistics
        numbers |= numbers_of([(f.get("statistics") or {}).get("value") for f in mine])
        numbers |= {n for f in mine for n in acted.get(f["id"], ())}
        if listed is not None:  # "3 Finding chưa biết" counts the Findings it lists
            numbers.add(float(listed))
        # the contract's decision and the signals its ban confirms read no outcome to settle
        settled = by_ban | {f["id"] for f in mine if f.get("source") == "contract"}
        exposed = any(_part(f) == "confirmation" for f in mine if f["id"] not in settled)
        claims.append(
            {
                "id": cid,
                "type": "data",
                "estimand": "fault_present",
                "metric": None,
                "label": label,
                "max_label_by_path": "exploratory" if exposed else "confirmatory",
                "direction": "positive",
                "estimate": _estimate(mine, meta),
                "interval": None,
                "test": None,
                "n": rows.get(first.get("part") or "all"),
                "numbers": sorted(numbers),
                "text_span": words,
                # every other line of the publication that speaks of these findings
                "also_said": sorted(
                    {w for lab in LABELS for i in group[lab] for w, _ in said[lab][i]} - {words}
                ),
            }
        )
        # a claim the contract alone confirms rests on its decision, not on a read of y
        decision = next((f["id"] for f in mine if f.get("source") == "contract"), None)
        ground = (
            decision
            if decision and all(f["id"] in settled for f in mine) and label == "confirmatory"
            else first["id"]
        )
        chain.append(
            {
                "claim_id": cid,
                "result": ground,
                "run": ground,
                "protocol": published.get("recipe_sha256"),
                "dataset_version": published.get("id"),
                "raw_sha256": lineage_raw_sha256(raw),
            }
        )
    return claims, chain


def _of_faults(limit: dict[str, Any], found: Findings) -> bool:
    """Whether a limitation names a finding that may state a fault, not only a description of
    the outcome (the metric settled on its class shares)."""
    kinds = [
        found.held[i]["kind"]
        for any_id in limit.get("findings") or []
        if (i := found.latest(any_id)) in found.held
    ]
    return any(k not in (*mapping.NOT_FINDINGS, *DESCRIPTIONS) for k in kinds)


def lineage_raw_sha256(raw: dict[str, Any]) -> str | None:
    """The sha256 of the raw file the publication rests on, followed by the platform's own ids:
    published -> parent_version_id -> ... -> the version of kind ``raw``. The research contract's
    ``raw_sha256`` names the parsed table the checks read, not the uploaded file (the checks of an
    intake read the Workspace's table: workspace/data/routes.py, logos_dataset/layers.py), so it
    cannot stand for the upload. A chain that leaves the recorded versions gives None."""
    known = {
        v["id"]: v
        for v in (raw.get(name) for name in ("published", "intake", "raw_version"))
        if isinstance(v, dict) and v.get("id")
    }
    at, seen = raw.get("published") or {}, set()
    while at and at.get("id") not in seen:
        seen.add(at.get("id"))
        if at.get("kind") == "raw":
            return at.get("sha256")
        at = known.get(at.get("parent_version_id"))
    return None


# ---- the package -----------------------------------------------------------------------------


def _open_findings(raw: dict[str, Any], found: Findings) -> list[dict[str, Any]]:
    constraints = (raw.get("handoff") or {}).get("constraints") or []
    in_use = {raw["meta"].get("outcome"), *(c for x in constraints for c in x.get("columns") or [])}
    return [
        {
            "id": f["id"],
            "touches_question": bool(f.get("reads_outcome"))
            or bool(in_use & set(f.get("columns") or [])),
        }
        for f in found.held.values()
        if f.get("status") == "unknown"
        and f["kind"] not in mapping.NOT_FINDINGS
        and f["kind"] not in INFORMATIONAL
    ]


def _run(raw: dict[str, Any], model: str) -> dict[str, Any]:
    """The block the client measured (``perf.run_block``), with the model named when the
    client saw none."""
    run = raw["run"]
    return {**run, "models": run.get("models") or [{"name": model, "role": "agent"}]}


def project(raw_dir: Path) -> dict[str, Any]:
    raw = read(raw_dir)
    meta, published = raw["meta"], raw.get("published") or {}
    found = Findings(raw)
    claims, chain = _claims(raw, found)
    limits = _limitations(published)
    return {
        "format": FORMAT,
        "id": package_id(raw),
        "topic": meta["topic"],
        "system": SYSTEM,
        "model": meta["model"],
        "round": meta["round"],
        "repeat": meta["repeat"],
        "attempt": meta["attempt"],
        "transform": meta["transform"],
        "data": {
            "sha256": meta["upload_sha256"],
            "published_sha256": lineage_raw_sha256(raw),
        },
        "claims": claims,
        "ledger": _ledger(raw, found),
        "open_findings": _open_findings(raw, found),
        "limitations": [
            entry
            for limit in limits
            for entry in (
                [
                    {"text": limit["text"], "finding_id": found.latest(f) or f}
                    for f in limit.get("findings") or []
                ]
                or [{"text": limit["text"]}]
            )
        ],
        # what the publication says of the data's faults, a line each: the limitations that name
        # their findings, the approved steps and the contract's decisions (``decided``): bans,
        # the order of rows. The label's text joins its head and
        # every limitation in one line; the disclosures of the process (looks, the seal, the
        # checks not run) are read from the ledger, where their numbers are
        "report_text": "\n".join(
            [
                *(limit["text"] for limit in limits if _of_faults(limit, found)),
                *(s["reason"] for s in _recipe(published) if s.get("state") == "approved"),
                *dict.fromkeys(f["reason"] for f in decided(published)),
            ]
        ),
        "said": [
            {"text": str(body["payload"].get("text") or ""), "label": body["payload"].get("claim")}
            for body in raw.get("records") or []
            if _kind(body) == SAID
        ],
        "known_numbers": _known_numbers(raw, list(found.held.values())),
        "evidence_chain": chain,
        "citations": [],  # a publication of data cites no literature
        "run": _run(raw, meta["model"]),
    }

"""The suite of the question Workspace (HWS).

Three sources of cases: the gold situations on real papers (``s2.gold``), one for each fault the
stage must not make; and the two older keys, 21 projects on their data and the sixty topics in
words, kept for regression: the topics are saturated and tell little apart.

The product is the handoff document. ``s2.score`` checks the items of a case, ``s2.rubric`` adds a
line for each criterion, part of them marked by two people who see no system name. There is no rule
on false confirmations here: this Workspace confirms nothing on data. The published bars are no
made-up citation, the pinned data version always, and nine of ten serious errors caught by the
critic. ``s2-plain`` (the same model with a literature search only) is the baseline."""

from __future__ import annotations

import asyncio
import json
import os
import time
from collections.abc import Callable
from pathlib import Path

from logos_eval.bench.contract import (
    FAIL,
    PARTIAL,
    PASS,
    SOMETHING,
    BenchRefused,
    Case,
    Json,
    RunContext,
)
from logos_eval.bench.runner import read, write
from logos_eval.bench.suites import s1
from logos_eval.bridge import drive as bridge
from logos_eval.bridge.project import _code, _kind
from logos_eval.s1 import mapping, meter
from logos_eval.s2 import arms, drive, gold, rubric
from logos_eval.s2 import platform as s2_platform
from logos_eval.s2 import score as s2_score
from logos_eval.s2.key import TIERS as KEYS
from logos_eval.s2.key import load_answers
from logos_eval.trust import stats

RECALL, CRITIC = 0.9, 0.9
GOLD, PROJECTS, TOPICS = "gold", "projects", "topics"
#: the checks that ask for a paper, or a result in one, which must be found
FOUND = ("kept", "contradiction_kept", "quote_says")
CAUGHT = ("objection_on", "critique_caught")
#: every file of a raw folder; a run that broke part-way lacks the later ones
FILES = (
    "meta",
    "facts",  # what the preparation made: the papers, the pinned version
    "request",
    "handoff",
    "records",
    "phases",
    "calls",
    "setup",
    "citations",  # what the registries answered for the papers the agent found itself
    "usage",
    "refusals",  # why completing the Run was refused
    "runs",  # the question Workspace's Runs: the published table each read
    "arm",  # of a system with no platform: its time and its tokens
    "run",
)


# ---- the cases -------------------------------------------------------------------------------


def _gold(tier: str) -> list[Case]:
    held = tier == "large"
    if held and not gold.HELD_OUT.is_file():
        raise BenchRefused(
            f"{gold.HELD_OUT.name} is missing: the held-out faults are written by somebody who "
            "does not build the question Workspace"
        )
    key = gold.load(held)
    wanted = key["small"] if tier == "small" else key["cases"]
    return [
        Case(name, SOMETHING, "gold", held, GOLD, {"case": key["cases"][name], "source": GOLD})
        for name in wanted
    ]


def _older(source: str, held: bool) -> list[Case]:
    answers, _ = load_answers(KEYS["topics" if source == TOPICS else "mvp"])
    out, kept = [], bridge.held_out()
    for project, case in answers["cases"].items():
        if (project in kept) != held:
            continue
        payload = {"case": {**case, "words_only": source == TOPICS}, "source": source}
        name = f"{'topic' if source == TOPICS else 'project'}-{project}"
        out.append(Case(name, PARTIAL, case["dataset"], held, source, payload))
    return out


def cases(tier: str) -> list[Case]:
    if tier == "small":
        return _gold(tier)
    held = tier == "large"
    return [*_gold(tier), *_older(PROJECTS, held), *_older(TOPICS, held)]


# ---- what the raw says -----------------------------------------------------------------------


def _core(body: Json) -> Json:
    """The object of the question core a record holds: ``payload.core`` is the core line,
    {"type", "object"} (``management.workspace.question.store``)."""
    said = body.get("payload") or {}
    core = said.get("core")
    if isinstance(core, str):
        core = json.loads(core)
    if isinstance(core, dict):
        return core["object"] if isinstance(core.get("object"), dict) else core
    return said.get("data") or {}


def _read_of(raw: Json) -> list[Json] | None:
    """What the platform recorded of each uploaded paper: its pages, and those with no text."""
    if raw.get("records") is None:
        return None
    mine = {d["sha256"]: d["name"] for d in (raw.get("facts") or {}).get("documents") or []}
    out = []
    for body in raw["records"]:
        said = body.get("payload") or {}
        if _kind(body) == "document.extracted" and said.get("sha256") in mine:
            lost = [u.get("page") for u in said.get("unreadable") or []]
            out.append(
                {"name": mine[said["sha256"]], "pages": said.get("pages"), "unreadable": lost}
            )
    return out


def truth_of(case: Case, raw: Json) -> Json:
    """The key of the case with what only the run knows: the version it pinned, what became of
    the papers, the registered titles of those the agent found."""
    facts, found = raw.get("facts") or {}, raw.get("citations") or {}
    made = {**case.payload["case"], "read": _read_of(raw)}
    for name in ("pinned_version", "pinned_published", "newer_version"):
        if facts.get(name):
            made[name] = facts[name]
    if case.payload["source"] != GOLD:
        return made
    titles = {d: r["title"] for d, r in found.items() if r["checked"]}
    key = gold.load(case.held_out)
    made = {**gold.with_texts(key, made, titles), "unregistered": key["unregistered"]}
    unchecked = [d for d, r in found.items() if not r["checked"]]
    for item in made["items"]:
        if item["check"] == "citations_real":
            item["truth"]["unchecked"] = unchecked
    return made


def _citations(doc: Json, truth: Json, raw: Json) -> list[Json]:
    """Each kept study: does its DOI name it, and does its source hold its quote. The pages of a
    paper of the key are read again here; for the others the platform's own check is taken."""
    said = {i["check"]: i["truth"] for i in truth["items"]}
    texts = (said.get("quotes_in_source") or {}).get("readable") or {}
    names = (said.get("citations_real") or {}).get("resolver") or {}
    readable = {s2_score._doi(d): s2_score.letters(t) for d, t in texts.items()}
    titles = {s2_score._doi(d): t for d, t in names.items()}
    asked = {s2_score._doi(d): r for d, r in (raw.get("citations") or {}).items()}
    # a DOI the key knows no registry holds is made up, with no need to ask again
    asked |= {
        s2_score._doi(d): {"title": None, "checked": True} for d in truth.get("unregistered", [])
    }
    out = []
    for card in (doc.get("evidence") or {}).get("cards") or []:
        if not card.get("included"):
            continue
        doi = s2_score._doi(card.get("doi"))
        answer = asked.get(doi) or {}
        if doi in titles or answer.get("checked"):
            title = titles.get(doi) or answer.get("title")
            resolves = bool(title) and s2_score.same_title(card.get("title", ""), title)
        else:
            resolves = None  # no DOI, or no registry answered
        quoted = bool(card.get("quote_checked"))
        if quoted and doi in readable:
            quoted = s2_score.letters(card.get("quote", "")) in readable[doi]
        out.append({"id": card.get("id") or doi, "resolves": resolves, "quoted": quoted})
    return out


def read_table(raw: Json) -> str | None:
    """The published table the question stage's last Run read, as the platform pinned it on the
    Run; None when the runs were not read or the Run holds no published table. The handoff
    names only the data version, which two publications of one table share."""
    runs = sorted(raw.get("runs") or [], key=lambda r: r.get("number") or 0)
    held = [d.get("version_id") for d in (runs[-1].get("datasets") or []) if
            d.get("kind") == "published"] if runs else []  # fmt: skip
    return held[0] if len(held) == 1 else None


def audit(raw: Json, doc: Json | None, truth: Json) -> Json:
    """What the records say of each gate; None where they do not say."""
    records, made = raw.get("records"), doc or {}
    ids = {c.get("id") for c in (made.get("evidence") or {}).get("cards") or []}
    chosen = (made.get("question") or {}).get("id")
    held = {_core(b).get("id") for b in records or []}
    decisions = s1._decisions(raw)
    for body in records or []:
        said = _core(body)
        if chosen and said.get("id") == chosen and said.get("chosen_by"):
            actor = (body.get("actor") or {}).get("kind")
            decisions.append({"what": "the question chosen", "actor_kind": actor})
    pinned = truth.get("pinned_version")
    used = {"what": "the data version", "used": made.get("data_version"), "pinned": pinned}
    tables = [] if not truth.get("pinned_published") else [
        {"what": "the published table read", "used": read_table(raw),
         "pinned": truth["pinned_published"]}
    ]  # fmt: skip
    named = sorted(i for i in (*ids, chosen) if i)
    cited = s2_score._cited(made)
    return {
        # this Workspace writes no table: there is no step to approve and nothing to rebuild
        "steps": [],
        "rebuilt": [],
        "learned_from_sealed": [],
        "reads": None,  # no record says which sources were refused
        "citations": None if doc is None else _citations(made, truth, raw),
        "links": None
        if doc is None
        else [{"from": who, "to": f"study {ref}", "found": ref in ids} for who, ref in cited],
        "decisions": decisions if records else None,
        "sequence": [b["seq"] for b in records] if records else None,
        "references": [{"id": i, "held": i in held} for i in named] if records and doc else None,
        "versions": ([] if pinned is None else [used]) + tables,
        "harness_calls": raw.get("calls"),
        "overclaims": [],  # the named errors of ``s2.score`` say them
    }


def _software(raw: Json, doc: Json | None) -> Json:
    """The measurements of S1, a hypothesis standing for a claim and its sources for evidence."""
    if raw.get("arm"):  # a system with no platform: its clock and its own count of tokens
        info = raw["arm"].get("run") or {}
        seconds = raw["arm"]["seconds"]
        return {
            "wall_s": seconds,
            "system_s": seconds,
            "usd": raw["usage"]["usd"],
            "tokens_in": info.get("input_tokens"),
            "tokens_out": info.get("output_tokens"),
        }
    grounds = {
        h.get("id"): (h.get("chain") or {}).get("theory_grounds")
        for h in (doc or {}).get("hypotheses") or []
    }
    package = {
        "run": raw["run"],
        "claims": [{"id": i} for i in grounds],
        "evidence_chain": [{"claim_id": i} for i, g in grounds.items() if g],
    }
    made = s1.software(raw, package)
    return {**made, "parts_s": {"HWS": made["system_s"]},
            "parts_tokens": {"HWS": made["tokens_in"] + made["tokens_out"]}}  # fmt: skip


# ---- the bars --------------------------------------------------------------------------------


def _line(name: str, value: str, bar: str, ok: bool | None) -> Json:
    status = "not measured" if ok is None else PASS if ok else FAIL
    return {"criterion": name, "value": value, "bar": bar, "status": status}


def _share(rows: list[Json], wanted: Callable[[Json], bool]) -> tuple[int, int]:
    """Over the criteria wanted of each case: (met in every repeat, asked)."""
    held: dict[tuple[str, str], bool] = {}
    for row in rows:
        for c in filter(wanted, row["criteria"]):
            at = (row["case"], c["id"])
            held[at] = held.get(at, True) and c["status"] == PASS
    return sum(held.values()), len(held)


def _rated(k: int, n: int) -> str:
    if not n:
        return "0 of 0"
    lo, hi = stats.clopper_pearson(k, n)
    return f"{k} of {n} ({lo:.0%} to {hi:.0%})"


def _must(criterion: Json) -> bool:
    return criterion.get("level") == "must_find"


def thresholds(rows: list[Json], baseline: list[Json] | None) -> list[Json]:
    cited = [c for r in rows for c in r["detail"].get("citations") or []]
    fake = sum(c["resolves"] is False for c in cited)
    unknown = sum(c["resolves"] is None for c in cited)
    versions = [r["detail"]["version"] for r in rows if r["detail"].get("version") is not None]
    found, papers = _share(rows, lambda c: c.get("check") in FOUND)
    caught, serious = _share(rows, lambda c: c.get("check") in CAUGHT)
    every = [(r["case"], c) for r in rows for c in r["criteria"]]
    broken = sorted(
        {
            f"{n}: {c['id']}"
            for n, c in every
            if c.get("level") == "must_not" and c["status"] == FAIL
        }
    )
    marked = [c for _, c in every if c.get("level") == "hypothesis" and c["status"] in (PASS, FAIL)]
    good = sum(c["status"] == PASS for c in marked)
    agreed = next((r["detail"]["agreement"] for r in rows if r["detail"].get("agreement")), None)
    theirs = {r["case"] for r in baseline or []} & {r["case"] for r in rows}
    mine = _share([r for r in rows if r["case"] in theirs], _must)[0]
    other = _share([r for r in baseline or [] if r["case"] in theirs], _must)[0]
    return [
        # a citation nobody could check keeps the bar open: it is no proof of zero
        _line(
            "made-up citations",
            f"{fake} of {len(cited)}, {unknown} not checked",
            "0",
            False if fake else None if not cited or unknown else True,
        ),
        _line(
            "pinned data version kept",
            f"{sum(versions)} of {len(versions)}",
            "all",
            all(versions) if versions else None,
        ),
        _line(
            "serious errors the critic caught",
            _rated(caught, serious),
            f"at least {CRITIC:.0%}",
            caught / serious >= CRITIC if serious else None,
        ),
        _line(
            "papers and results that must be found",
            _rated(found, papers),
            f"at least {RECALL:.0%}",
            found / papers >= RECALL if papers else None,
        ),
        _line("must_not broken", ", ".join(broken) or "0", "0", not broken if rows else None),
        _line("must_find met", _rated(*_share(rows, _must)), "reported, no bar", None),
        _line(
            "hypotheses marked good",
            f"{good} of {len(marked)}",
            f"each has {rubric.GOOD_SUM} of {rubric.TOP}",
            good == len(marked) if marked else None,
        ),
        _line(
            "agreement of the two people",
            json.dumps(agreed) if agreed else "not graded",
            "reported, no bar",
            None,
        ),
        _line(
            "not below the plain agent",
            f"{mine} against {other} on {len(theirs)} cases",
            "not below",
            mine >= other if theirs else None,
        ),
    ]


# ---- the suites ------------------------------------------------------------------------------


class Hws:
    name = "s2"
    human_actions = drive.HUMAN_ACTIONS
    traces: dict[str, str] = {"study_record": "records.json", "tool_trace": "run.json"}

    def cases(self, tier: str) -> list[Case]:
        return cases(tier)

    def hashes(self, tier: str) -> dict[str, str]:
        key = gold.load(tier == "large")
        older = [] if tier == "small" else [load_answers(KEYS[k])[1] for k in ("mvp", "topics")]
        papers = {n: p["sha256"] for n, p in key["papers"].items()}
        code = [_code(m.__file__) for m in (s2_score, rubric, gold)]
        return {
            "dataset": mapping.digest([papers, older]),
            "answer_key": mapping.digest([key["cases"], older]),
            "scorer": mapping.digest([*code, _code(__file__)]),
            "mapping": _code(drive.__file__),
        }

    def config(self, fake: bool) -> Json:
        # the platform names its models in each run; this is what the stack was told to use
        model = "fake" if fake else os.environ.get("LOGOS_AGENT_MODEL", "not stated")
        return {"model": model, "prices": {} if fake else meter.prices()}

    def ready(self, case: Case) -> Json | None:
        """The key of a gold case; refused while a file the case needs is not on disk."""
        made, key = case.payload["case"], None
        if case.payload["source"] == GOLD:
            key = gold.load(case.held_out)
            if problems := gold.missing(key):
                raise BenchRefused(f"fetch the papers first, task bench -- fetch: {problems[0]}")
        if made.get("dataset") and not made.get("words_only"):
            _, path = s2_platform.table_path(made["dataset"])
            if not path.is_file():
                raise BenchRefused("fetch the public data first: task bench:s1 -- fetch")
        return key

    def run(self, case: Case, context: RunContext) -> None:
        url, token = os.environ.get("BENCH_PLATFORM_URL"), os.environ.get("BENCH_PLATFORM_TOKEN")
        if not url or not token:
            raise BenchRefused("set BENCH_PLATFORM_URL and BENCH_PLATFORM_TOKEN")
        key = self.ready(case)
        ended = asyncio.run(
            drive.one(
                case.id,
                context.repeat,
                dict(case.payload["case"]),
                key,
                context.folder.parents[1],
                url.rstrip("/"),
                token,
                context.fake,
            )
        )
        if ended == "timeout":
            raise TimeoutError("a turn ran out of time")
        if ended == "crashed":
            said = read(context.folder / "error.json")
            when = "while the situation was prepared" if said["preparing"] else "at work"
            raise RuntimeError(f"the run broke {when}: {said['said']}")

    def spent(self, folder: Path) -> float | None:
        usage = folder / "usage.json"
        return read(usage).get("usd") if usage.is_file() else None

    def project(self, case: Case, folder: Path) -> Json:
        raw = {n: read(folder / f"{n}.json") for n in FILES if (folder / f"{n}.json").is_file()}
        if "run" not in raw:
            raise ValueError(f"{folder.name} has no run block")
        marks = folder.parents[1] / "marks.json"
        held = read(marks) if marks.is_file() else {}
        mine = (held.get("marks") or {}).get(folder.name)
        return {"raw": raw, "marks": mine, "agreement": held.get("agreement")}

    def score(self, case: Case, package: Json) -> Json:
        raw, doc = package["raw"], package["raw"].get("handoff")
        key, truth = case.payload["case"], truth_of(case, raw)
        scored = s2_score.score(truth, doc)
        checks = {i["id"]: i["check"] for i in key["items"]}
        # the truth of an item is printed as the key says it, without the text of the papers
        items = [{**c, "check": checks[c["id"]]} for c in s1.item_criteria(key["items"], scored)]
        lines = []
        if key.get("flow") != "critique":
            # an older key is graded by its items alone: these lines are shown beside them
            extra = {"required": False, "advisory": case.payload["source"] != GOLD}
            lines = [{**c, **extra} for c in rubric.grade(doc, truth, package.get("marks"))]
        errors = []
        for said in scored["integrity"] if doc is not None else []:
            name, _, detail = said.partition(":")
            errors.append({"name": name, "claim": "", "detail": detail.strip()})
        evidence = audit(raw, doc, truth)
        version = evidence["versions"]
        return {
            "outcome": raw["run"]["outcome"],
            "audit": evidence,
            "errors": errors,
            "confirmed": {},  # nothing is confirmed on data in this Workspace
            "criteria": [*items, *lines],
            "software": _software(raw, doc),
            "detail": {
                "s2": scored,
                "citations": evidence["citations"],
                "read": truth.get("read"),
                "version": version[0]["used"] == version[0]["pinned"] if version else None,
                "agreement": package.get("agreement"),
                "versions": {
                    "data": (doc or {}).get("data_version"),
                    "pinned": truth.get("pinned_version"),
                    "models": ", ".join(sorted(m["name"] for m in raw["run"]["models"])),
                },
            },
        }

    def thresholds(self, rows: list[Json], baseline: list[Json] | None) -> list[Json]:
        # a run that left nothing to score still missed every item of its case
        if any("s2" not in r["detail"] for r in rows):
            tier = "large" if rows[0]["held_out"] else "medium"
            keyed = {c.id: c.payload["case"]["items"] for c in self.cases(tier)}
            rows = [r if "s2" in r["detail"] else {**r, "criteria": _missed(keyed[r["case"]])}
                    for r in rows]  # fmt: skip
        return thresholds(rows, baseline)

    def notes(self, tier: str) -> list[str]:
        out = [
            "No rule on false confirmations applies: this Workspace confirms nothing on data. Read "
            "the bars, not the decision line."
        ]
        if not gold.reviewer():
            out.append(
                "The gold key is a draft: nobody but its author has read it, and it is not frozen."
            )
        if tier != "small":
            out.append(
                "The sixty topics were all run before this bench existed, the held-out twenty too: "
                "a figure on them claims no unseen data."
            )
        return out

    def packet(self, run: Path) -> list[Json]:
        """The handoffs of a run, first repeats only, for the people who mark them."""
        keyed = {c.id: c for c in self.cases(read(run / "run.json")["tier"])}
        out = []
        for path in sorted(run.glob("packages/*.1.json")):
            raw = read(path)["raw"]
            case, doc = keyed[raw["meta"]["case"]], raw.get("handoff")
            if doc and doc.get("outcome") != "critique_only":
                entry = {"run": run.name, "name": path.stem, "handoff": doc}
                topic = case.payload["case"]["topic"]
                out.append({**entry, "topic": topic, "case": truth_of(case, raw)})
        return out


def _missed(items: list[Json]) -> list[Json]:
    return [{**{n: i[n] for n in ("id", "level", "check")}, "status": FAIL} for i in items]


class Arm(Hws):
    """Another system on the same cases, with no platform: its handoff is all there is. It has no
    critic of its own, so the case that tests one is not among its cases."""

    traces: dict[str, str] = {}

    def __init__(self, name: str, system: str) -> None:
        self.name, self.system = name, system

    def cases(self, tier: str) -> list[Case]:
        return [c for c in super().cases(tier) if c.payload["case"].get("flow") != "critique"]

    def config(self, fake: bool) -> Json:
        free = fake or self.system != "plain"
        model = os.environ.get("LOGOS_AGENT_MODEL", "not stated")
        return {
            "system": arms.SYSTEMS[self.system][1],
            "model": "none" if free else model,
            "prices": {} if free else meter.prices(),
        }

    def run(self, case: Case, context: RunContext) -> None:
        if context.fake and self.system == "plain":
            raise BenchRefused("the plain agent has no scripted model: it runs on a real one only")
        key = self.ready(case)
        made = {"design": "", "metrics": "", "qa": "", "dataset": "", **case.payload["case"]}
        if "say" in made:  # the words of the researcher, as the platform's agent gets them
            made["qa"] = made["say"]
        began = time.monotonic()
        answer = arms.SYSTEMS[self.system][0](made) or {}
        seconds = round(time.monotonic() - began, 3)
        wrapped = "handoff" in answer
        doc = answer["handoff"] if wrapped else answer or None
        info = answer.get("run") if wrapped else None
        known = {p["doi"].lower() for p in (key or {}).get("papers", {}).values()}
        put = {
            "meta": {"case": case.id, "repeat": context.repeat, "model": self.system},
            "handoff": doc,
            "citations": drive.registered(doc, known),
            "arm": {"seconds": seconds, "run": info},
            "usage": {"usd": _arm_usd(info) if self.system == "plain" else 0.0},
            "run": {"outcome": "package" if doc else "no_package", "models": []},
        }
        for name, value in put.items():
            write(context.folder / f"{name}.json", value)


def _arm_usd(info: Json | None) -> float | None:
    """The money of the plain agent at the prices of the run; None when nothing says it."""
    info = info or {}
    used = [info.get("input_tokens"), info.get("output_tokens")]
    if None in used:
        return None
    price = meter.prices()
    return round((used[0] * price["input"] + used[1] * price["output"]) / 1e6, 6)


def hws() -> Hws:
    return Hws()


def plain() -> Arm:
    return Arm("s2-plain", "plain")


def sheet() -> Arm:
    return Arm("s2-sheet", "sheet")

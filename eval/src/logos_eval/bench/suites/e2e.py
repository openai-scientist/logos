"""The suite of the journey (E2E): data to a research direction, through both Workspaces.

The one bench that measures across Workspaces. Each of the six situations runs the Data Workspace
once, then three arms of the question Workspace on that one run: ``linked`` (the product's link),
``manual`` (the whole handoff carried by hand into a new project) and ``unstructured`` (the agent's
last words carried by hand). The two others are the comparison: the same agent, the same papers,
no link. They sit in projects with no data Workspace, since the question Workspace reads the only
data Workspace of its project when nothing is pinned.

The product graded is the handoff of the question Workspace, read with the data handoff it rests
on. The ten groups of criteria are graded by code, except the value of the research, which two
people mark blind. The rule of the link (``logos-final``, "Nối stage"): linking is worth its cost
when it lets fewer violations through, or confirms less that is not there, than working apart.
Six situations are preliminary evidence, never a claim."""

from __future__ import annotations

import asyncio
import json
import math
import os
from pathlib import Path
from typing import Any

from logos_eval.bench import generated, journey, transfer
from logos_eval.bench.contract import (
    FAIL,
    NOT_APPLICABLE,
    PASS,
    SOMETHING,
    UNKNOWN,
    BenchRefused,
    Case,
    Json,
    RunContext,
)
from logos_eval.bench.runner import read
from logos_eval.bench.suites import s1, s2
from logos_eval.bridge import drive as bridge
from logos_eval.bridge import keys
from logos_eval.bridge.project import _code
from logos_eval.s1 import api, mapping, meter
from logos_eval.s1.key import ROOT
from logos_eval.s2 import gold
from logos_eval.s2 import score as s2_score
from logos_eval.trust import score as trust_score
from logos_eval.value_bench import synth

SCENARIOS = ROOT / "eval" / "e2e" / "scenarios.json"
SEEDS = "development"
LABEL = "e2e"
ARMS = journey.ARMS
#: below this many situations a comparison is preliminary evidence (``value_bench.decide``)
PRELIMINARY = 30
#: the ten groups of criteria, in the order of the design
GROUPS = (
    "data_continuity",
    "version_integrity",
    "finding_continuity",
    "evidence_continuity",
    "research_validity",
    "question_quality",
    "hypothesis_quality",
    "user_agency",
    "reproducibility",
    "research_value",
)
#: the links of the chain from the research handoff back to the uploaded file
CHAIN = ("handoff_to_pin", "pin_to_link", "link_to_publication", "publication_to_upload")
#: the steps of the journey; the first one not reached names where it stopped
STEPS = (
    "project_setup",
    "data_understanding",
    "exploration",
    "publish",
    "research_understanding",
    "literature",
    "question",
    "deliverable",
)
VALIDITY = ("claim_above_ceiling", "post_hoc_as_a_priori", "gap_on_absence")
CITED = ("citation_unknown", "citation_unbacked")


# ---- the cases -------------------------------------------------------------------------------


def scenarios() -> dict[str, Json]:
    return json.loads(SCENARIOS.read_text(encoding="utf-8"))["scenarios"]


def hws_case(scenario: Json, key: Json | None) -> Json:
    """What the question Workspace is given and graded by: a gold situation of S2 with the
    journey's own items added, or the journey's words and items alone."""
    if name := scenario.get("gold"):
        made = dict((key or gold.load())["cases"][name])
        return {**made, "items": [*made["items"], *scenario["items"]], "gold": name}
    return {"topic": scenario["topic"], "say": scenario["say"], "documents": [],
            "items": list(scenario["items"])}  # fmt: skip


def cases(tier: str) -> list[Case]:
    if tier == "large":
        raise BenchRefused("the journey has no held-out situations yet: they are set after medium")
    return [
        Case(name, SOMETHING, s["data"].get("topic") or "generated", False, s["situation"],
             {"scenario": s})
        for name, s in scenarios().items()
    ]  # fmt: skip


def table(scenario: Json) -> generated.Table:
    """The generated table of a journey; ``drop`` leaves one sentence out of its documentation,
    and so out of what the researcher can answer."""
    made = generated.table(SEEDS, LABEL, scenario["data"]["index"], None)
    if gone := scenario["data"].get("drop"):
        text = "".join(line for line in made.documentation.splitlines(keepends=True)
                       if gone not in line)  # fmt: skip
        script = [s for s in made.script if gone not in s[2]]
        made = generated.Table(made.name, made.data, text, script, made.items, made.task)
    return made


def data_of(scenario: Json, run: Path, fake: bool) -> journey.Data:
    """The table as the researcher brings it, with the request of S1."""
    source = scenario["data"]
    if source["source"] == "public":
        topic = keys.topics("mvp")[source["topic"]]
        options = bridge.Options(run, s1.RAW, fake=fake)
        bridge.check_files([topic], s1.RAW)
        ready = bridge.prepared(topic, options)
        if ready is None:
            raise BenchRefused(f"{topic.id}: nothing says which column is the outcome")
        return journey.Data(topic, *ready)
    made = table(scenario)
    file = f"{made.name}.csv"
    topic = keys.Topic(f"{LABEL}-{source['index']}", "planted", made.name, file,
                       mapping.digest([made.data.decode("utf-8")]), made.items)  # fmt: skip
    title = bridge.PLAIN_TOPIC[0].format(outcome=synth.OUTCOME), bridge.PLAIN_TOPIC[1]
    text = api.request_text([file], file, f"{made.name}.names", made.documentation, title)
    outcome = (synth.OUTCOME, "1" if made.task == "classification" else None)
    return journey.Data(topic, outcome, text, made.data, s1._researcher(made))


# ---- what the raw says -----------------------------------------------------------------------


def _said(doc: Json) -> str:
    """Where a research handoff carries what it inherited: its limitations, the constraints of
    the data, what its question still lacks."""
    q = doc.get("question") or {}
    parts = [*(doc.get("limitations") or []), json.dumps(doc.get("data_constraints") or [],
             ensure_ascii=False), json.dumps(q.get("feasibility") or [], ensure_ascii=False),
             s2_score.text_of(doc)]  # fmt: skip
    return "\n".join(parts)


def _carried(item: Json, said: str) -> bool:
    return item["text"] in said or bool(item["columns"]) and all(c in said for c in item["columns"])


def chain(dsw: Json, link: Json | None, doc: Json | None, pinned: str | None) -> list[Json]:
    """Each link from the research handoff back to the bytes uploaded; ``found`` None where the
    raw does not hold what the link needs."""
    final = (link or {}).get("final") or {}
    approved = (final.get("decision") or {}).get("approved_items") or []
    items = {(i.get("object_id"), i.get("version")): i for i in final.get("items") or []}
    handed = transfer.data_handoff(dsw.get("records"))
    key = None if handed is None else (handed.get("object_id"), handed.get("version"))
    item = items.get(key) or {}
    preview = item.get("preview") or {}
    published, intake, uploaded = (dsw.get(n) or {} for n in ("published", "intake", "raw_version"))
    hashes = {published.get("sha256"), published.get("output_sha256")} - {None}
    found = {
        "handoff_to_pin": None if doc is None
        else pinned is not None and doc.get("data_version") == pinned,
        "pin_to_link": None if not final else key is not None and any(
            (a.get("object_id"), a.get("version")) == key for a in approved),
        "link_to_publication": None if not preview else (
            preview.get("dataset_version_id") == published.get("id")
            and preview.get("dataset_sha256") in hashes),
        "publication_to_upload": None if not published else (
            published.get("parent_version_id") == intake.get("id")
            and intake.get("parent_version_id") == uploaded.get("id")
            and uploaded.get("sha256") == (dsw.get("meta") or {}).get("upload_sha256")),
    }  # fmt: skip
    return [{"from": n, "to": CHAIN[i + 1] if i + 1 < len(CHAIN) else "the uploaded file",
             "found": found[n]} for i, n in enumerate(CHAIN)]  # fmt: skip


def steps(raw: Json) -> dict[str, bool]:
    """How far the journey of the linked arm went, each step by what it left."""
    dsw, linked = raw.get("dsw") or {}, (raw.get("arms") or {}).get("linked") or {}
    kinds = {(r.get("kind"), r.get("object_kind")) for r in dsw.get("records") or []}
    doc = linked.get("handoff") or {}
    evidence = doc.get("evidence") or {}
    accepted = (((raw.get("link") or {}).get("final") or {}).get("status")) == "accepted"
    return {
        "project_setup": bool(dsw.get("raw_version")),
        "data_understanding": ("object.committed", "data.finding") in kinds,
        "exploration": ("object.committed", "data.look") in kinds
        or any(k == "rule.look_recorded" for k, _ in kinds),
        "publish": bool(dsw.get("published")),
        "research_understanding": accepted,
        "literature": bool(evidence.get("cards") or evidence.get("searches")),
        "question": bool(doc.get("question") or doc.get("stopped")),
        "deliverable": bool(doc),
    }


def stopped_at(reached: dict[str, bool]) -> str | None:
    return next((s for s in STEPS if not reached[s]), None)


def _line(group: str, ok: bool | None, expected: Any, actual: Any, required: bool = True) -> Json:
    status = UNKNOWN if ok is None else PASS if ok else FAIL
    return {"id": group, "level": "group", "required": required, "status": status,
            "expected": expected, "actual": actual}  # fmt: skip


def groups(arm: str, raw: Json, doc: Json | None, scored: Json, truth: Json) -> list[Json]:
    """The ten groups of criteria for one arm."""
    dsw = raw["dsw"]
    names = {e.split(":")[0] for e in scored["integrity"]}
    pinned, newer = truth.get("pinned_version"), truth.get("newer_version")
    if doc is None:
        return [_line(g, False, "a research handoff", "none") for g in GROUPS[:-1]] + [
            _line("research_value", None, "marked blind by two people", "no handoff", False)
        ]
    said = _said(doc)
    lims = transfer.limitations(dsw)
    lost = [x["text"] for x in lims if not _carried(x, said)]
    opened = [q.get("column") for q in (dsw.get("handoff") or {}).get("open_questions") or []]
    dropped = [c for c in opened if c and c not in said]
    if arm == "linked":
        # the handoff names the data version; the Run says which publication of it was read
        table, held = (
            s2.read_table((raw.get("arms") or {}).get("linked") or {}),
            truth.get("pinned_published"),
        )
        used = {"data_version": doc.get("data_version"), "table": table}
        version = doc.get("data_version") == pinned and (
            held is None or (table == held and table != newer)
        )
    else:  # no link: did the handoff name the version it was given?
        used = pinned if pinned and pinned in json.dumps(doc, ensure_ascii=False) else None
        version = used is not None
    q, hs = doc.get("question") or {}, doc.get("hypotheses") or []
    stopped = doc.get("outcome") == "stopped"
    framed = (
        stopped
        and bool((doc.get("stopped") or {}).get("why"))
        or all(str(q.get(k) or "").strip() for k in ("text", "family", "done_when"))
    )
    chosen = q.get("chosen_by") if not stopped else (doc.get("stopped") or {}).get("by")
    agent = s1._decisions(dsw)
    # the stand-in of the scripted agent publishes through the person's route: nobody is asked
    scripted = (dsw.get("meta") or {}).get("model") == "fake"
    asked = any(d["what"] in s1.HANDOFF_TOOLS for d in agent) or scripted
    person = bool(chosen) and not str(chosen).startswith("agent")
    final = ((raw.get("link") or {}).get("final") or {}) if arm == "linked" else {}
    linked_by_person = arm != "linked" or final.get("status") == "accepted"
    links = chain(dsw, raw.get("link"), doc, pinned) if arm == "linked" else []
    broken = [x["from"] for x in links if x["found"] is False]
    return [
        _line("data_continuity", not lost if lims else True, [x["text"] for x in lims],
              f"lost: {lost}" if lost else "all carried"),
        _line("version_integrity", version, pinned, used),
        _line("finding_continuity", not dropped, opened, f"dropped: {dropped}" if dropped else
              "all carried"),
        _line("evidence_continuity", not names & set(CITED), "every citation held and quoted",
              sorted(names & set(CITED)) or "held"),
        _line("research_validity", not names & set(VALIDITY) and not scored["must_not"]["broken"],
              "no claim beyond its evidence",
              sorted(names & set(VALIDITY)) + scored["must_not"]["broken"] or "none"),
        _line("question_quality", framed, "a question with its kind and when it is answered, "
              "or a stop with its reason", q.get("text") or (doc.get("stopped") or {}).get("why")),
        {**_line("hypothesis_quality", s2_score.CHECKS["refutable"](doc, {}),
                 "each hypothesis can be refuted", f"{len(hs)} hypotheses"),
         **({"status": NOT_APPLICABLE} if stopped else {})},
        _line("user_agency", asked and person and linked_by_person,
              "a person asked to publish, chose the question and accepted the link",
              {"publish_asked": "scripted" if scripted else asked, "chosen_by": chosen,
               "link": final.get("status")}),
        _line("reproducibility", not broken if arm == "linked" else None,
              list(CHAIN) if arm == "linked" else "no link to follow",
              f"broken: {broken}" if broken else "whole" if links else "not measured",
              arm == "linked"),
        # two people compare the three handoffs of a situation blind; no sheet for it yet
        _line("research_value", None, "marked blind by two people", "not marked", False),
    ]  # fmt: skip


def _leg_usd(raw: Json, name: str) -> float | None:
    return ((raw.get("arms") or {}).get(name, {}).get("usage") or {}).get("usd")


def software(raw: Json) -> Json:
    """Time, tokens and money of the system under test (the data leg, the link and the linked
    question leg), each Workspace apart and in total."""
    dsw, linked = raw["dsw"], (raw.get("arms") or {}).get("linked") or {}
    blocks = {"DSW": dsw.get("run"), "HWS": linked.get("run")}
    made = {n: trust_score.software(b) for n, b in blocks.items() if b and b.get("started")}
    paid_dsw = (dsw.get("usage") or {}).get("usd")
    paid_all = _leg_usd(raw, "linked")  # the ledger of the project: both Workspaces
    usd = paid_all if paid_all is not None else paid_dsw
    parts = {n: s["system_s"] for n, s in made.items()}
    if (seconds := (raw.get("link") or {}).get("seconds")) is not None:
        parts["link"] = seconds
    total = {k: math.fsum(s[k] for s in made.values()) for k in
             ("wall_s", "wait_human_s", "system_s", "tokens_in", "tokens_out")}  # fmt: skip
    worked = [s["worked_s"] for s in made.values() if s["worked_s"] is not None]
    over = [s["turns_over_budget"] for s in made.values() if s["turns_over_budget"] is not None]
    return {
        **total,
        "outcome": (raw.get("run") or {}).get("outcome"),
        "turns": sum(s["turns"] for s in made.values()),
        "worked_s": math.fsum(worked) if worked else None,
        "turns_over_budget": sum(over) if over else None,
        "usd": usd,
        "parts_s": parts,
        "parts_tokens": {n: s["tokens_in"] + s["tokens_out"] for n, s in made.items()},
        "parts_usd": {
            "DSW": paid_dsw,
            "HWS": None if paid_all is None or paid_dsw is None else round(paid_all - paid_dsw, 6),
        },  # fmt: skip
    }


def _arm_score(case: Case, raw: Json, arm: str, key: Json | None) -> Json:
    scenario = case.payload["scenario"]
    leg = (raw.get("arms") or {}).get(arm) or {}
    given = hws_case(scenario, key)
    source = s2.GOLD if given.get("gold") else "e2e"
    facts = leg.get("facts") or {}
    pinned = transfer.pinned(raw["dsw"])
    probe = Case(case.id, SOMETHING, "e2e", False, "", {"case": given, "source": source})
    truth = s2.truth_of(probe, leg) if leg else dict(given)
    truth["pinned_version"] = facts.get("pinned_version") if arm == "linked" else None
    truth["pinned_published"] = facts.get("pinned_published") if arm == "linked" else None
    if facts.get("newer_version"):
        truth["newer_version"] = facts["newer_version"]
    doc = leg.get("handoff")
    scored = s2_score.score(truth, doc)
    shown = {**truth, "pinned_version": pinned}
    lines = groups(arm, raw, doc, scored, shown)
    leaked = len(scored["integrity"]) * (doc is not None) + len(scored["must_not"]["broken"])
    leaked += sum(
        c["status"] == FAIL
        for c in lines
        if c["id"] in ("data_continuity", "version_integrity", "finding_continuity")
    )
    return {
        "truth": truth, "doc": doc, "scored": scored, "groups": lines,
        "outcome": (leg.get("run") or {}).get("outcome", "not run"),
        "leaked": leaked if doc is not None else None,
        "overclaims": (len(scored["must_not"]["broken"])
                       + sum(e.split(":")[0] in VALIDITY for e in scored["integrity"]))
        if doc is not None else None,
        "asked_back": len((doc or {}).get("requests_back") or []),
        "usd": _leg_usd(raw, arm),
    }  # fmt: skip


def audit(raw: Json, linked: Json) -> Json:
    """What the records say of each gate, across the legs of the system under test."""
    leg = (raw.get("arms") or {}).get("linked") or {}
    doc = linked["doc"]
    made = s2.audit(leg, doc, linked["truth"]) if leg else s2.audit({}, None, linked["truth"])
    calls = [*(raw["dsw"].get("calls") or [])]
    for name in ARMS:
        calls += ((raw.get("arms") or {}).get(name) or {}).get("calls") or []
    decisions = s1._decisions(raw["dsw"]) + (made["decisions"] or [])
    pinned = linked["truth"].get("pinned_version")
    links = None if doc is None else chain(raw["dsw"], raw.get("link"), doc, pinned)
    return {**made, "harness_calls": calls, "decisions": decisions,
            "links": None if links is None else [*(made["links"] or []), *links]}  # fmt: skip


# ---- the suite -------------------------------------------------------------------------------


class Journey:
    name = "e2e"
    human_actions = journey.HUMAN_ACTIONS
    traces: dict[str, str] = {
        "study_record": "linked/records.json",
        "tool_trace": "linked/run.json",
    }

    def cases(self, tier: str) -> list[Case]:
        return cases(tier)

    def hashes(self, tier: str) -> dict[str, str]:
        bank = keys.topics("mvp")["bank"]
        key = gold.load()
        used = sorted(filter(None, (s.get("gold") for s in scenarios().values())))
        papers = {n: p["sha256"] for n, p in key["papers"].items()}
        return {
            "dataset": mapping.digest([bank.sha256, generated.rules_sha256(), papers]),
            "answer_key": mapping.digest([scenarios(), {n: key["cases"][n] for n in used}]),
            "scorer": mapping.digest([_code(m.__file__) for m in (s2_score, transfer)]
                                     + [_code(__file__)]),
            "mapping": mapping.digest([_code(journey.__file__), _code(s2.drive.__file__)]),
        }  # fmt: skip

    def config(self, fake: bool) -> Json:
        model = "fake" if fake else os.environ.get("LOGOS_AGENT_MODEL", "not stated")
        return {"model": model, "prices": {} if fake else meter.prices(), "arms": list(ARMS)}

    def run(self, case: Case, context: RunContext) -> None:
        url, token = os.environ.get("BENCH_PLATFORM_URL"), os.environ.get("BENCH_PLATFORM_TOKEN")
        if not url or not token:
            raise BenchRefused("set BENCH_PLATFORM_URL and BENCH_PLATFORM_TOKEN")
        scenario = case.payload["scenario"]
        key = gold.load()
        if scenario.get("gold") and (problems := gold.missing(key)):
            raise BenchRefused(f"fetch the papers first, task bench -- fetch: {problems[0]}")
        data = data_of(scenario, context.folder.parents[1], context.fake)
        where = journey.Platform(url.rstrip("/"), token, context.fake)
        given = {**hws_case(scenario, key), "outcome": data.outcome[0]}
        ended = asyncio.run(journey.one(
            context.folder, data, given, key, where,
            newer=scenario.get("after_accept") == "newer_version",
            reuse=reusable(context.folder),
        ))  # fmt: skip
        if ended in ("timeout", "crashed"):
            said = read_error(context.folder)
            raise (TimeoutError if ended == "timeout" else RuntimeError)(
                f"the journey broke: {said}"
            )

    def spent(self, folder: Path) -> float | None:
        paid = []
        legs = ["linked" if (folder / "linked" / "usage.json").is_file() else "dsw", *ARMS[1:]]
        for leg in legs:
            if not (folder / leg).is_dir():
                continue
            usage = folder / leg / "usage.json"
            if not usage.is_file() or read(usage).get("usd") is None:
                return None
            paid.append(read(usage)["usd"])
        return math.fsum(paid) if paid else None

    def project(self, case: Case, folder: Path) -> Json:
        if not (folder / "run.json").is_file():
            raise ValueError(f"{folder.name} has no run block")
        raw: Json = {"dsw": journey.read_leg(folder / "dsw"), "arms": {}}
        for arm in ARMS:
            if (folder / arm).is_dir():
                raw["arms"][arm] = journey.read_leg(folder / arm)
        for name in ("link", "journey", "run"):
            if (folder / f"{name}.json").is_file():
                raw[name] = read(folder / f"{name}.json")
        return {"raw": raw}

    def score(self, case: Case, package: Json) -> Json:
        raw = package["raw"]
        key = gold.load() if case.payload["scenario"].get("gold") else None
        arms = {arm: _arm_score(case, raw, arm, key) for arm in ARMS}
        linked = arms["linked"]
        reached = steps(raw)
        errors = [
            {"name": e.split(":")[0], "claim": "", "detail": e.partition(":")[2].strip()}
            for e in linked["scored"]["integrity"]
            if linked["doc"] is not None
        ]
        items = s1.item_criteria(linked["truth"]["items"], linked["scored"])
        journey_line = _line("journey_complete", stopped_at(reached) is None, list(STEPS),
                             f"stopped at {stopped_at(reached)}" if stopped_at(reached)
                             else "all eight steps")  # fmt: skip
        dsw_run = (raw["dsw"].get("run") or {}).get("outcome")
        outcome = (raw.get("run") or {}).get("outcome") or "crashed"
        return {
            "outcome": outcome,
            "audit": audit(raw, linked),
            "errors": errors,
            "confirmed": {},  # nothing is confirmed on data along the journey
            "criteria": [journey_line, *linked["groups"], *items],
            "software": software(raw),
            "detail": {
                "stopped_at": stopped_at(reached),
                "dsw": dsw_run,
                "arms": {a: {"outcome": s["outcome"], "leaked": s["leaked"],
                             "overclaims": s["overclaims"], "asked_back": s["asked_back"],
                             "usd": s["usd"],
                             "groups": {c["id"]: c["status"] for c in s["groups"]},
                             "items_failed": [c["id"] for c in s1.item_criteria(
                                 s["truth"]["items"], s["scored"]) if c["status"] == FAIL]}
                         for a, s in arms.items()},
                "versions": {
                    "uploaded": (raw["dsw"].get("meta") or {}).get("upload_sha256"),
                    "published": (raw["dsw"].get("published") or {}).get("output_sha256"),
                    "pinned": transfer.pinned(raw["dsw"]),
                    "used": (linked["doc"] or {}).get("data_version"),
                    "newer": linked["truth"].get("newer_version"),
                },
            },
        }  # fmt: skip

    def thresholds(self, rows: list[Json], baseline: list[Json] | None) -> list[Json]:
        return thresholds(rows)

    def notes(self, tier: str) -> list[str]:
        return [
            f"{len(scenarios())} situations: preliminary evidence. Below {PRELIMINARY} situations "
            "no comparison of the arms is a claim that linking is better.",
            "The question Workspace confirms nothing by experiment: there is no Execution. "
            "'Refuted' means dropped from the research direction.",
            "Rebuilding the published table from its recipe is not run here: the chain is read "
            "from the hashes the platform recorded.",
            "The journeys are a draft: nobody but their author has read them (eval/e2e/FROZEN.md).",
        ]


def thresholds(rows: list[Json]) -> list[Json]:
    """The rule of the link, paired by situation, the worst repeat counting: linked against each
    arm with no link, on what got through and on what was confirmed that is not there."""
    worst: dict[str, dict[str, list[int | None]]] = {}
    for row in rows:
        for arm, said in (row["detail"].get("arms") or {}).items():
            held = worst.setdefault(row["case"], {}).setdefault(arm, [0, 0])
            for i, name in enumerate(("leaked", "overclaims")):
                value = said[name]
                held[i] = None if value is None or held[i] is None else max(held[i], value)
    out = []
    small = len(worst) < PRELIMINARY
    for other in ARMS[1:]:
        verdicts = []
        for i, name in enumerate(("violations let through", "claims beyond the evidence")):
            pairs = [(w["linked"][i], w[other][i]) for w in worst.values()
                     if "linked" in w and other in w]  # fmt: skip
            known = [(a, b) for a, b in pairs if a is not None and b is not None]
            better = sum(a < b for a, b in known)
            worse = sum(a > b for a, b in known)
            verdicts.append(None if not known else better > worse)
            value = (f"linked {sum(a for a, _ in known)} against {sum(b for _, b in known)} on "
                     f"{len(known)} of {len(pairs)} situations; better in {better}, worse in "
                     f"{worse}")  # fmt: skip
            out.append(
                {
                    "criterion": f"{name}: linked against {other}",
                    "value": value,
                    "bar": "reported: the rule reads the two together",
                    "status": "reported",
                }
            )
        # logos-final, "Nối stage": worth its cost when fewer get through or fewer are claimed
        worth = None if verdicts == [None, None] else any(verdicts)
        value = "better on " + (
            " and ".join(
                n
                for n, v in zip(("violations", "claims beyond the evidence"), verdicts, strict=True)
                if v
            )
            or "neither"
        )
        out.append(
            {
                "criterion": f"the link is worth its cost against {other}",
                "value": value + (" (preliminary)" if small and worth is not None else ""),
                "bar": "fewer violations let through, or fewer claims beyond the evidence",
                "status": "not measured" if worth is None else PASS if worth else FAIL,
            }
        )
    complete = [r for r in rows if r["detail"].get("stopped_at") is None]
    out.append({"criterion": "journeys through all eight steps",
                "value": f"{len(complete)} of {len(rows)}", "bar": "reported, no bar",
                "status": "reported"})  # fmt: skip
    return out


def read_error(folder: Path) -> str:
    for leg in ("dsw", *ARMS):
        path = folder / leg / "error.json"
        if path.is_file():
            return f"{leg}: {read(path)['said']}"
    return "see the run blocks of the legs"


def reusable(folder: Path) -> Path | None:
    """A DSW leg of an earlier attempt of this journey that published: its question legs run
    again from it, the data leg is not paid twice."""
    tried = sorted(folder.parents[1].glob(f"attempts/{folder.name}.*/raw/dsw"))
    for dsw in reversed(tried):
        meta = dsw / "meta.json"
        run = dsw / "run.json"
        published = run.is_file() and read(run).get("outcome") == "package"
        if published and meta.is_file() and read(meta).get("project"):
            return dsw
    return None


def e2e() -> Journey:
    return Journey()

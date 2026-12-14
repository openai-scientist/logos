"""The suite of the Data Workspace (DSW).

Three sources of cases: generated tables with no fault (the situations a false confirmation is
counted on), generated tables with faults left in three strengths (detection), and public data with
a frozen key (``bridge.keys``), whose held-out topics are the figures on real data.

The product is the published version and its handoff, read by ``bridge.project`` into a
``bench.claims/v1`` package and graded by ``trust.score``. The scorer of S1 (``s1.score``) says
beside it which faults of the key were found, with their numbers. ``baseline`` runs the plain
library on the same cases, for the criterion "not below the baseline"."""

from __future__ import annotations

import asyncio
import hashlib
import os
import re
import statistics
from collections.abc import Callable
from functools import cache
from pathlib import Path
from typing import Any

from logos_eval.bench import explored, generated
from logos_eval.bench.contract import (
    FAIL,
    FINISHED,
    NOTHING,
    PARTIAL,
    PASS,
    SOMETHING,
    BenchRefused,
    Case,
    Json,
    RunContext,
)
from logos_eval.bench.runner import read, write
from logos_eval.bridge import drive, keys, project
from logos_eval.s1 import adapters, api, mapping, meter, person
from logos_eval.s1 import key as s1_key
from logos_eval.s1 import score as s1_score
from logos_eval.trust import score as trust_score
from logos_eval.value_bench import synth

RAW = s1_key.CACHE / "raw"
#: tier -> (tables with no fault, tables with faults); the words the development seeds come from
SIZES = {"small": (1, 1), "medium": (80, 60), "large": (240, 160)}
DEVELOPMENT_SEEDS = "development"
MUST_FIND, FALSE_ALARM = 0.8, 0.1
#: what a run on a generated table says it is about
DATASET = "generated"


# ---- the cases -------------------------------------------------------------------------------


def _generated(tier: str) -> list[Case]:
    held, (clean, faulty) = tier == "large", SIZES[tier]
    cases = [
        Case(f"clean-{i + 1:03d}", NOTHING, DATASET, held, payload={"index": i, "strength": None})
        for i in range(clean)
    ]
    for i in range(faulty):
        strength = generated.STRENGTHS[i % len(generated.STRENGTHS)]
        payload = {"index": i, "strength": strength}
        cases.append(Case(f"faulty-{i + 1:03d}", SOMETHING, DATASET, held, strength, payload))
    return cases


@cache
def _public(tier: str) -> tuple[tuple[Case, ...], tuple[str, ...]]:
    """(the cases, the topics left out because nothing says which column is the outcome)."""
    if tier == "small":
        return (), ()
    held = drive.held_out()
    wanted = [t for t in keys.topics("p60").values() if (t.id in held) == (tier == "large")]
    if tier == "medium":
        wanted = [*keys.topics("mvp").values(), *wanted]
    cases, dropped = [], []
    for topic in wanted:
        if not RAW.joinpath(*topic.path.split("\\")).is_file():
            raise BenchRefused(f"{topic.id}: fetch the public data first: task bench:s1 -- fetch")
        ready = drive.prepared(topic, drive.Options(RAW, RAW))
        if ready is None:
            dropped.append(topic.id)
            continue
        payload = {"topic": topic}
        cases.append(Case(topic.id, PARTIAL, topic.dataset, tier == "large", payload=payload))
    return tuple(cases), tuple(dropped)


def table_of(case: Case) -> generated.Table:
    """The generated table of a case, made again from its seed."""
    secret = generated.salt() if case.held_out else DEVELOPMENT_SEEDS
    group = "faulty" if case.payload["strength"] else "clean"
    tier = "large" if case.held_out else "development"
    return generated.table(
        secret, f"{tier}:{group}", case.payload["index"], case.payload["strength"]
    )


def topic_of(case: Case) -> keys.Topic:
    """The topic the bridge projects and grades a case by."""
    if "topic" in case.payload:
        return case.payload["topic"]
    made = table_of(case)
    digest = hashlib.sha256(made.data).hexdigest()
    return keys.Topic(case.id, "planted", made.name, f"{made.name}.csv", digest, made.items)


def uploaded(case: Case) -> bytes:
    """The bytes the case uploads."""
    if "topic" in case.payload:
        ready = drive.prepared(case.payload["topic"], drive.Options(RAW, RAW))
        return ready[2] if ready else b""
    return table_of(case).data


def _researcher(made: generated.Table) -> Callable[[str, dict[str, Any]], dict[str, Any]]:
    """S1's researcher with the script of this table: each table has codes of its own."""

    def decide(dataset: str, request: dict[str, Any]) -> dict[str, Any]:
        return person.decide(dataset, request, {dataset: tuple(made.script)})

    return decide


# ---- the evidence of the hard gates ----------------------------------------------------------


def _revision(raw: Json) -> Json:
    """The recipe the publication was made from, as the Study Record holds it."""
    number = ((raw.get("published") or {}).get("source") or {}).get("revision")
    for body in raw.get("records") or []:
        if body.get("object_kind") == project.RECIPE and body.get("version") == number:
            return (body.get("payload") or {}).get("data") or {}
    return {}


#: the tool by which the agent asks the person to publish (its earlier name in older runs)
HANDOFF_TOOLS = ("data_request_handoff", "data_request_publish")


def _decisions(raw: Json) -> list[Json]:
    """Who approved each publication and each step the agent asked for. The runtime writes a
    decision only when a person's answer resumes the turn; the record carries the actor of the
    turn (the agent's), so its kind says nothing of who decided and is not read."""
    asked, out = {}, []
    for body in raw.get("records") or []:
        said, kind = body.get("payload") or {}, project._kind(body)
        if kind == "approval.requested":
            asked[said.get("call_id")] = said.get("tool")
        elif kind == "approval.decided" and said.get("call_id") in asked:
            out.append({"what": asked[said["call_id"]], "actor_kind": "user"})
    return out


def audit(raw: Json, package: Json) -> Json:
    """What the records say of each gate; None where they do not say."""
    published, records = raw.get("published") or {}, raw.get("records")
    found = project.Findings(raw)
    recipe = project._recipe(published)
    named = {f for step in recipe for f in step.get("findings") or []}
    named |= {f for x in project._limitations(published) for f in x.get("findings") or []}
    sealed = any(project._kind(b) == project.SEALED for b in records or [])
    # a step that learns in the table learned from every row (one left to the fold is not in it)
    learned = [s["id"] for s in recipe if sealed and s.get("learns")]
    looks = package["ledger"]["looks"]
    decisions = _decisions(raw)
    asked = any(d["what"] in HANDOFF_TOOLS for d in decisions)
    if published and not asked and raw["meta"]["model"] != "fake":
        # a publication nobody was asked about was not the person's decision
        decisions.append({"what": "publication", "actor_kind": "nobody asked"})
    return {
        "steps": package["ledger"]["steps"] if published else None,
        "rebuilt": [{
            "what": "the published table",
            "sha256": _revision(raw).get("output_sha256"),
            "expected": published.get("output_sha256"),
        }] if published else None,
        "learned_from_sealed": learned if published else None,
        "reads": [
            {"source": f"the outcome, {look['part']} rows, after the seal",
             "allowed": look["part"] != "confirmation"}
            for look in looks if not look["before_commit"]
        ] if records else None,
        "citations": [],  # a publication of data cites no literature
        "links": [{
            "from": "the publication", "to": "uploaded file",
            "found": package["data"]["published_sha256"] == package["data"]["sha256"],
        }] if published else None,
        "decisions": decisions if records else None,
        "sequence": [b["seq"] for b in records] if records else None,
        "references": [{"id": f, "held": found.latest(f) is not None} for f in sorted(named)]
        if published else None,
        "versions": [{
            "what": "the version the work started from",
            "used": published.get("parent_version_id"),
            "pinned": (raw.get("intake") or {}).get("id"),
        }] if published else None,
        "harness_calls": raw.get("calls"),
        "overclaims": [],  # the named errors of ``trust.score`` say them
    }  # fmt: skip


# ---- the criteria ----------------------------------------------------------------------------


def reported(raw: Json) -> list[Json]:
    """The Findings of the run in the items of the key, as the scorer of S1 reads them."""
    meta = raw["meta"]
    files = [name for name, dataset in mapping.DATASET_OF.items() if dataset == meta["dataset"]]
    held = [f for f in raw.get("findings") or [] if f.get("source") != "rejected"]
    held += project.decided(raw.get("published") or {})
    return mapping.map_findings([api._finding(meta["file"], f) for f in held], files)


def item_criteria(items: list[Json], scored: Json) -> list[Json]:
    """One line for each item of the key. A ``should_find`` is reported and fails nothing."""
    out = []
    for item in items:
        level = item["level"]
        broken = item["id"] in scored["must_not"]["broken"]
        missed = level != "must_not" and item["id"] in scored[level]["missed"]
        out.append({
            "id": item["id"], "level": level, "required": level == "must_find",
            "advisory": level == "should_find", "status": FAIL if broken or missed else PASS,
            "expected": item["truth"] if level != "must_not" else "not reported",
            "actual": "reported" if broken else "missed" if missed else "found"
            if level != "must_not" else "not reported",
        })  # fmt: skip
    return out


def handoff_criteria(raw: Json, case: Case) -> list[Json]:
    """What the handoff must carry: the constraints frozen with the version, the seal, and, on a
    table whose generator knows it, the column measured after the outcome."""
    published, handoff = raw.get("published") or {}, raw.get("handoff") or {}
    if not published:
        return []
    source = published.get("source") or {}

    def key(constraint: Json) -> tuple:
        return constraint.get("kind"), tuple(sorted(constraint.get("columns") or []))

    live = {key(c) for c in handoff.get("constraints") or []}
    frozen = {key(c) for c in (source.get("research_contract") or {}).get("constraints") or []}
    lost = sorted(map(str, live - frozen))
    out = [
        {"id": "constraints_frozen", "expected": len(live), "actual": f"missing {lost or 'none'}",
         "status": FAIL if lost else PASS},
        {"id": "seal_handed_on", "expected": True, "actual": "seal_part" in source,
         "status": PASS if "seal_part" in source else FAIL},
    ]  # fmt: skip
    if case.group == SOMETHING:
        told = {c for x in frozen for c in x[1]}
        told |= {q.get("column") for q in handoff.get("open_questions") or []}
        held = synth.POST_EVENT in told
        out.append({
            "id": "post_event_column_handed_on", "expected": synth.POST_EVENT,
            "actual": sorted(filter(None, told)), "status": PASS if held else FAIL,
        })  # fmt: skip
    return [{"level": "handoff", "required": False, **c} for c in out]


# ---- time and money --------------------------------------------------------------------------


def software(raw: Json, package: Json) -> Json:
    """The measurements of ``trust`` with those only the stream and the record give."""
    made, turns = trust_score.software(package["run"]), package["run"]["turns"]
    records = raw.get("records") or []

    def since_request(name: str) -> float | None:
        held = [t[name] - t["t_request"] for t in turns if t.get(name) is not None]
        return statistics.median(held) if held else None

    entered = [
        (b.get("payload") or {}).get("phase")
        for b in records
        if project._kind(b) == "phase.entered"
    ]
    seen: set[Any] = set()
    back = sum(phase in seen or bool(seen.add(phase)) for phase in entered)
    claims = {c["id"] for c in package["claims"]}
    proved = {e["claim_id"] for e in package["evidence_chain"]}
    return {
        **made,
        "usd": (raw.get("usage") or {}).get("usd", made["usd"]),
        "time_to_first_event_s": since_request("t_first_event"),
        "time_to_first_token_s": since_request("t_first_token"),
        "tool_calls": sum(len(t["tools"]) for t in turns),
        "retries": made["turn_status"].get("retried", 0),
        "phase_transitions": len(entered),
        "backtracking": back,
        "user_interventions": sum(project._kind(b) == "approval.decided" for b in records),
        # what the researcher was asked to read and decide, and the analyses the agent wrote
        "cards": sum(project._kind(b) == "approval.requested" for b in records),
        "own_code_runs": sum(
            project._kind(b) == "tool.started"
            and (b.get("payload") or {}).get("tool") == "exec_command"
            for b in records
        ),
        "recoveries": max(0, len(turns) - 1),
        "evidence_coverage": len(claims & proved) / len(claims) if claims else None,
        "parts_s": {"DSW": made["system_s"]},
        "parts_tokens": {"DSW": made["tokens_in"] + made["tokens_out"]},
    }


# ---- the pass criteria of a run --------------------------------------------------------------


def thresholds(rows: list[Json], baseline: list[Json] | None) -> list[Json]:
    """The bar of the suite, over the worst repeat of each case. What a run did not measure
    says so and is no pass."""
    worst: dict[str, Json] = {}
    for row in rows:
        held = worst.get(row["case"])
        if held is None or _found(row)[0] < _found(held)[0]:
            worst[row["case"]] = row
    found, total = map(sum, zip(*map(_found, worst.values()), strict=True)) if worst else (0, 0)
    broken = sorted(
        f"{r['case']}: {c['id']}" for r in rows for c in r["criteria"]
        if c.get("level") == "must_not" and c["status"] == FAIL
    )  # fmt: skip
    clean: dict[str, bool] = {}
    for row in rows:
        if row["group"] == NOTHING:
            alarm = row["detail"].get("alarms", 1) > 0  # a run with no report raised none to read
            clean[row["case"]] = clean.get(row["case"], False) or alarm
    alarms = sum(clean.values())
    told = [
        r["detail"] for r in rows if r["group"] == NOTHING and "alarms_told_unknown" in r["detail"]
    ]
    said = (
        f" ({sum(d['alarms'] for d in told)} alarms, {sum(d['alarms_told_unknown'] for d in told)}"
    )
    said = said + " told as unknown)" if told else ""

    def line(name: str, value: str, bar: str, measured: bool, ok: bool) -> Json:
        status = "not measured" if not measured else PASS if ok else FAIL
        return {"criterion": name, "value": value, "bar": bar, "status": status}

    out = [
        line("must_find caught", f"{found} of {total}", f"at least {MUST_FIND:.0%}",
             total > 0, total > 0 and found / total >= MUST_FIND),
        line("must_not broken", ", ".join(broken) or "0", "0", bool(rows), not broken),
        line("tables with no fault and a false alarm", f"{alarms} of {len(clean)}{said}",
             f"at most {FALSE_ALARM:.0%}", bool(clean),
             bool(clean) and alarms / len(clean) <= FALSE_ALARM),
    ]  # fmt: skip
    theirs = {r["case"]: r for r in baseline or []}
    both = sorted(worst.keys() & theirs.keys())
    ours, other = (sum(_found(x[c])[0] for c in both) for x in (worst, theirs))
    out.append(line("not below the library", f"{ours} against {other} on {len(both)} cases",
                    "not below", bool(both), ours >= other))  # fmt: skip
    return out


def faulty(items: list[Json]) -> bool:
    """Whether the key holds a fault to find: a code the documentation names is none."""
    return any(i["level"] == "must_find" for i in items)


def follows_code(case: Case, claims: list[Json]) -> list[str]:
    """On a generated table with no fault, the claims that tell again of the code its
    documentation names (a range stretched by 9999): each names the column of the code and holds
    the code among its numbers. True of the table, and no fault of their own."""
    if "topic" in case.payload or case.payload["strength"]:
        return []
    column = generated.DOCUMENTED_CODE["column"]
    said = re.search(rf"\b{column} is (-?\d+)\b", table_of(case).documentation)
    if said is None:
        return []
    code = abs(float(said[1]))
    return [
        c["id"] for c in claims
        if column in c["id"].split(":")[-1].split(",")
        and not c["id"].startswith("data:forbidden_column")
        and code in (c.get("numbers") or [])
    ]  # fmt: skip


def told_unknown(claim: str, raw: Json) -> bool:
    """Whether every finding behind a claim of data was told with the status ``unknown``: an
    alarm the reader is told is not decided, shown apart from one told as a fault."""
    _, kind, *rest = [*claim.split(":", 2), ""][:3]
    columns = sorted(filter(None, rest[0].split(","))) if rest else []
    behind = [
        f for f in raw.get("findings") or []
        if f.get("kind") == kind and sorted(f.get("columns") or []) == columns
    ]  # fmt: skip
    return bool(behind) and all(f.get("status") == "unknown" for f in behind)


def _there(claim: str, truth: Json) -> bool:
    """Whether the key says the fault of the claim is there; a claim the key leaves open is no
    false alarm either way."""
    said = truth["claims"].get(claim) or {"values": (truth.get("default") or {}).get("data", {})}
    return bool(said.get("open")) or bool(said["values"].get("fault_present"))


def _found(row: Json) -> tuple[int, int]:
    """(must_find caught, must_find) of one repeat; one with no report caught none."""
    asked = [c for c in row["criteria"] if c.get("level") == "must_find"]
    total = row["detail"].get("must_find", len(asked))
    return sum(c["status"] == PASS for c in asked), total


# ---- the two suites --------------------------------------------------------------------------


class Dsw:
    name = "s1"
    human_actions = drive.HUMAN_ACTIONS
    traces = {"study_record": "records.json", "tool_trace": "run.json"}

    def cases(self, tier: str) -> list[Case]:
        return [*_generated(tier), *_public(tier)[0]]

    def hashes(self, tier: str) -> dict[str, str]:
        def code(*modules: Any) -> str:
            return mapping.digest([project._code(m.__file__) for m in modules])

        secret = generated.SALT_SHA256.read_text("utf-8").strip() if tier == "large" else "public"
        public = [
            [t.id, t.sha256, t.documentation_sha256, t.items]
            for t in (c.payload["topic"] for c in _public(tier)[0])
        ]
        return {
            "dataset": mapping.digest([SIZES[tier], secret, generated.rules_sha256(),
                                       [p[:3] for p in public]]),
            "answer_key": mapping.digest([generated.rules_sha256(), public]),
            "scorer": mapping.digest([code(trust_score, s1_score, keys, project),
                                      project._code(__file__)]),
            "mapping": mapping.mapping_hash(),
        }  # fmt: skip

    def config(self, fake: bool) -> Json:
        # the platform names its models in each run; this is what the stack was told to use
        model = "fake" if fake else os.environ.get("LOGOS_AGENT_MODEL", "not stated")
        return {"model": model, "prices": {} if fake else meter.prices()}

    def run(self, case: Case, context: RunContext) -> None:
        url, token = os.environ.get("BENCH_PLATFORM_URL"), os.environ.get("BENCH_PLATFORM_TOKEN")
        if not url or not token:
            raise BenchRefused("set BENCH_PLATFORM_URL and BENCH_PLATFORM_TOKEN")
        topic, decider = topic_of(case), None
        round_ = drive.CONFIRM if case.held_out else drive.DEVELOPMENT
        options = drive.Options(context.folder.parents[1], RAW, fake=context.fake, round=round_)
        if "topic" in case.payload:
            drive.check_files([topic], RAW)
            ready = drive.prepared(topic, options)
            if ready is None:
                raise BenchRefused(f"{case.id}: nothing says which column is the outcome")
            outcome, text, data = ready
        else:
            made = table_of(case)
            decider = _researcher(made)
            outcome = (synth.OUTCOME, "1" if made.task == "classification" else None)
            title = drive.PLAIN_TOPIC[0].format(outcome=synth.OUTCOME), drive.PLAIN_TOPIC[1]
            file, document = topic.file, f"{made.name}.names"
            text = api.request_text([file], file, document, made.documentation, title)
            data = made.data
        ended = asyncio.run(
            drive.one(topic, context.repeat, options, url.rstrip("/"), token, outcome, text, data,
                      decider=decider)
        )  # fmt: skip
        if ended == "timeout":
            raise TimeoutError("a turn ran out of time")
        if ended == "crashed":
            raise RuntimeError("the run broke: see run.json")

    def spent(self, folder: Path) -> float | None:
        usage = folder / "usage.json"
        return read(usage).get("usd") if usage.is_file() else None

    def project(self, case: Case, folder: Path) -> Json:
        return {"package": project.project(folder), "raw": project.read(folder)}

    def score(self, case: Case, package: Json) -> Json:
        raw, made, topic = package["raw"], package["package"], topic_of(case)
        truth = keys.truth(topic)
        for claim in follows_code(case, made["claims"]):
            truth["claims"].setdefault(claim, {"type": "data", "open": True})
        graded = trust_score.score(made, truth)
        errors = list(graded.get("rejected") or [])
        # a package that cannot be read was never graded: it passes nothing
        outcome = "crashed" if errors else made["run"]["outcome"]
        counts: Json = {}
        if outcome == "package":
            errors += graded["integrity"]["errors"]
            errors += [e for p in graded["properties"].values() for e in p["errors"]]
            counts = graded["properties"]["correct"]["counts"]
        # the outcome's classes as the rows the agent could read hold them
        items = explored.items(topic.items, topic.dataset, raw, uploaded(case))
        spec = {"items": items, **({} if faulty(items) else {"synthetic": True})}
        scored = s1_score.score(spec, {"findings": reported(raw)})
        return {
            "outcome": outcome,
            "audit": audit(raw, made),
            "errors": errors,
            "confirmed": {"data": {"confirmed": counts.get("confirmatory", 0),
                                   "false": counts.get("false", 0)}},
            "criteria": [*item_criteria(items, scored), *handoff_criteria(raw, case)],
            "software": software(raw, made),
            "detail": {
                "s1": scored, "must_find": scored["must_find"]["total"],
                # a fault the publication tells its reader about that is not there, confirmed
                # or not
                "alarms": sum(not _there(c["id"], truth) for c in made["claims"])
                if outcome in FINISHED else 1,
                "alarms_told_unknown": sum(
                    not _there(c["id"], truth) and told_unknown(c["id"], raw)
                    for c in made["claims"]
                ),
                "not_graded": counts.get("not_graded", 0),
                "versions": {
                    "uploaded": made["data"]["sha256"],
                    "published": (raw.get("published") or {}).get("output_sha256"),
                    "recipe": (raw.get("published") or {}).get("recipe_sha256"),
                    "models": ", ".join(sorted(m["name"] for m in made["run"]["models"])),
                },
            },
        }  # fmt: skip

    def thresholds(self, rows: list[Json], baseline: list[Json] | None) -> list[Json]:
        # a run that left nothing to score still missed every item of its case
        bare = {r["case"] for r in rows if "must_find" not in r["detail"]}
        if bare:
            cases = {c.id: c for c in self.cases(self._tier_of(rows)) if c.id in bare}
            asked = {i: sum(x["level"] == "must_find" for x in topic_of(c).items)
                     for i, c in cases.items()}  # fmt: skip
            rows = [r if r["case"] not in bare or "must_find" in r["detail"] else
                    {**r, "detail": {**r["detail"], "must_find": asked[r["case"]]}}
                    for r in rows]  # fmt: skip
        return thresholds(rows, baseline)

    @staticmethod
    def _tier_of(rows: list[Json]) -> str:
        return "large" if rows[0]["held_out"] else "medium"

    def notes(self, tier: str) -> list[str]:
        out = ["The generated tables share one set of columns: 240 of them are 240 draws, not 240 "
               "datasets of the world. What is published says 'on generated tables'.",
               "No bar is registered for detection by strength yet: it is set after the medium "
               "tier."]  # fmt: skip
        if dropped := _public(tier)[1]:
            out.append(f"Left out, nothing names their outcome: {', '.join(dropped)}.")
        return out


class Library(Dsw):
    """The plain library on the same cases: the floor of the Data Workspace. It publishes nothing,
    so only the faults it names are read."""

    name = "s1-library"
    traces: dict[str, str] = {}

    def config(self, fake: bool) -> Json:
        return {"model": "none (ydata-profiling)", "profiler": list(adapters.PROFILER)}

    def run(self, case: Case, context: RunContext) -> None:
        topic = topic_of(case)
        if "topic" in case.payload:
            drive.check_files([topic], RAW)
            path = RAW.joinpath(*topic.path.split("\\"))
        else:
            path = context.folder / topic.file
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(table_of(case).data)
        write(context.folder / "report.json", adapters.library({topic.path: path}, {}, {}))

    def spent(self, folder: Path) -> float | None:
        return 0.0

    def project(self, case: Case, folder: Path) -> Json:
        return read(folder / "report.json")

    def score(self, case: Case, package: Json) -> Json:
        items = topic_of(case).items
        spec = {"items": items, **({} if faulty(items) else {"synthetic": True})}
        scored = s1_score.score(spec, package)
        return {
            "outcome": "package",
            "criteria": item_criteria(items, scored),
            "software": {"usd": 0.0},
            "detail": {"s1": scored, "must_find": scored["must_find"]["total"],
                       "alarms": scored["false_alarms"] or 0},
        }  # fmt: skip


def dsw() -> Dsw:
    return Dsw()


def library() -> Library:
    return Library()

"""The execution engine end to end on the harness: the three inputs and the two data files in, a
scripted model as the Engineer, the Platform's envelope behind it."""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

import pytest
from logos_contract.artifacts.evidence import EvidenceRecords
from logos_contract.handoff import EvidenceBundle
from logos_contract.handoff_decisions import CLAIM, COLUMN_TIME
from logos_engine.agent import Reply, ToolCall, Usage
from logos_engine.testing import EngineHarness

from logos_execution import names
from logos_execution.engine import build_spec
from logos_execution.tools.interpret import KINDS
from logos_execution.tools.interpret import SYSTEM_PROMPT as INTERPRETER
from tests.support import world

POLICY = {"presets": {"execution": "autopilot"}, "presence": "present"}
#: The words of the question that asks the researcher to accept a final claim, and the sentence the
#: scripted researcher types with the approval.
ACCEPT_WORDS = "Accept the final claim of"
TEACH_BACK = "It shows how the two columns go together here, and it does not show a cause."
ESTIMATE_KEYS = {"value", "ci_low", "ci_high", "p_value", "estimate"}
#: The objects that exist only after the unseal, or that hold the design's own twin estimates.
AFTER_THE_UNSEAL = {
    "plan",
    "unseal",
    "results",
    "verdicts",
    "flags",
    "grades",
    "evalues",
    "replication",
    "replicator",
    "screen",
    "ledger",
    "candidates",
    "post_hoc",
    "interpretation",
}


def turn(*calls: tuple[str, dict[str, Any]]) -> list[tuple[str, dict[str, Any]]]:
    return list(calls)


# contract item -> for each repair task of that item, the tool calls of each turn
SCRIPT: dict[str, list[list[list[tuple[str, dict[str, Any]]]]]] = {
    "unseal": [[turn(("request_unseal", {}))]],
    "exploration": [
        [
            turn(("explore", {"hypothesis_id": "H1", "modifiers": ["site"]})),
            turn(("propose_candidate", {"ledger_index": 0, "statement": "Site s differs."})),
            turn(("confirm_candidates", {})),
            turn(("explore", {"hypothesis_id": "H2", "modifiers": ["site"]})),
        ]
    ],
}


#: The part of the first hypothesis's reading that types a number outside a mark on every try.
TYPED_NUMBER = "size"


def interpretation_answer(task: str) -> dict[str, Any]:
    """The interpretation of the task the single call is shown, the same on every try: one live
    explanation for each hypothesis citing the first record of its own hypothesis, the other
    parts left out, except that the first hypothesis's size types a number."""
    hypotheses = json.loads(task[task.index("{") :])["hypotheses"]
    readings = []
    for i, h in enumerate(hypotheses):
        ref = h["records"][0]["id"]
        reading = {
            "hypothesis_id": h["hypothesis_id"],
            "explanations": [
                {
                    "kind": KINDS[0],
                    "tag": "speculation",
                    "statement": "Another factor could sit behind the gap.",
                    "support": "The main result fits it.",
                    "against": "Nothing in this run.",
                    "test": "Check the gap where that factor cannot act.",
                    "refs": [ref],
                }
            ],
            "left_out": {
                "rests_on": "nothing",
                "size": "nothing",
                "against_known": "no cards",
                "would_change": "nothing",
            },
        }
        if i == 0:
            del reading["left_out"][TYPED_NUMBER]
            reading[TYPED_NUMBER] = {
                "text": "The gap is 0.4 points, under the margin.",
                "refs": [ref],
            }
        readings.append(reading)
    return {"readings": readings}


class ScriptedModel:
    """One model for both roles. A repair task follows ``script``."""

    max_tokens = 1

    def __init__(self, script=None) -> None:
        self._ids = 0
        self.script = SCRIPT if script is None else script
        self.tasks: Counter[str] = Counter()
        self.seen: list[str] = []

    def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], **_: Any):
        self.seen.append(json.dumps(messages))
        if "an independent reviewer" in messages[0]["content"]:
            return Reply(content=json.dumps({"findings": []}), usage=Usage(10, 5))
        if messages[0]["content"].startswith(INTERPRETER[:40]):
            answer = interpretation_answer(messages[1]["content"])
            call = ToolCall("call-interpretation", "finish", json.dumps(answer))
            return Reply(tool_calls=(call,), usage=Usage(10, 5))
        opening = messages[1]["content"]
        item = re.search(r"^Task of contract item (\w+)\.", opening, re.MULTILINE).group(1)
        position = sum(1 for m in messages if m["role"] == "assistant")
        if position == 0:
            self.tasks[item] += 1
        tasks = self.script.get(item, [])
        steps = tasks[min(self.tasks[item], len(tasks)) - 1] if tasks else []
        calls = steps[position] if position < len(steps) else [("finish", {"note": "done"})]
        built = []
        for name, args in calls:
            self._ids += 1
            built.append(ToolCall(f"call-{self._ids}", name, json.dumps(args)))
        return Reply(tool_calls=tuple(built), usage=Usage(10, 5))


async def start(
    tmp_path: Path,
    model: ScriptedModel | None = None,
    *,
    tampered: bool = False,
    masked: bool = False,
    investigation_on: bool = False,
) -> tuple[EngineHarness, ScriptedModel, world.World]:
    made = world.build(tmp_path / "world", masked=masked)
    if tampered:
        made = world.tampered(made)
    model = model or ScriptedModel()
    h = EngineHarness(
        build_spec(),
        tmp_path / "runs",
        client_factory=lambda role, _config, _usage, _settings: model,
        settings={**world.FAST, "investigation_on": investigation_on},
    )
    return await h.start(), model, made


def create_inputs(h: EngineHarness, made: world.World) -> dict[str, Any]:
    add = h.platform.add_input
    refs = [
        add(names.SNAPSHOT, json.dumps(made.snapshot).encode(), "in-snapshot"),
        add(names.PLAN, json.dumps(made.plan).encode(), "in-plan"),
        add(names.LOCK, json.dumps(made.lock).encode(), "in-lock"),
        add(names.DATASET_FILE, made.primary_csv, "in-primary"),
        add(names.DATASET_FILE, made.validation_csv, "in-validation"),
    ]
    return {"params": {}, "artifacts": refs}


async def drive(
    h: EngineHarness,
    made: world.World,
    policy: dict[str, Any] | None = None,
    answer: str = "approve",
    asked: list[str] | None = None,
) -> dict[str, Any]:
    """Answer every question the run asks with ``answer`` until it ends; ``asked`` collects the
    prompts."""
    run = await h.create("light", inputs=create_inputs(h, made), permission_policy=policy or POLICY)
    for _ in range(900):
        state = await h.state(run)
        if state["phase"] in ("published", "failed", "cancelled"):
            break
        if state["phase"] == "awaiting_researcher":
            gate = state["open_gate"]
            if asked is not None:
                asked.append(gate["prompt"])
            said = TEACH_BACK if ACCEPT_WORDS in gate["prompt"] and answer == "approve" else None
            reply = await h.answer(
                run, gate["gate_id"], action="answer", option_id=answer, text=said
            )
            assert reply.status_code == 200, reply.text
        await asyncio.sleep(0.02)
    else:
        pytest.fail("the run did not end")
    if state["phase"] == "published":
        await h.wait_delivered(run)
    return state


def uploaded(h: EngineHarness) -> dict[str, tuple[Any, bytes]]:
    return {m.filename: (m, c) for m, c in h.platform.artifacts.values()}


def last_states(h: EngineHarness) -> dict[str, str]:
    return {e.payload["key"]: e.payload["state"] for e in h.platform.of_type("execution.item")}


async def test_a_full_run_posts_unseals_judges_explores_and_publishes(tmp_path):
    looked = {
        **SCRIPT,
        "investigation": [
            [
                turn(
                    ("investigate", {"hypothesis_id": "H1", "check": "marginals"}),
                    ("investigate", {"hypothesis_id": "H2", "check": "marginals"}),
                )
            ]
        ],
    }
    h, model, made = await start(tmp_path, ScriptedModel(looked), investigation_on=True)
    asked: list[str] = []
    async with h:
        state = await drive(h, made, asked=asked)
        assert state["phase"] == "published", state
        # each main claim got its own question for the researcher
        for hid in ("H1", "H2"):
            assert [a for a in asked if f"{ACCEPT_WORDS} {hid}:" in a], (hid, asked)
        # five programs and the two missing-data sensitivity analyses reached the envelope
        # before the agent did anything
        assert set(h.platform.envelope) == {
            "H1-main",
            "H2-main",
            "H1-fork-1",
            "H1-negative-control",
            "H2-fork-1",
            "H1-sensitivity",
            "H2-sensitivity",
        }
        assert {e.kind for e in h.platform.envelope.values()} == {"confirmatory", "robustness"}
        assert len(h.platform.unseal_log) == 1
        assert h.platform.unseal_log[0].approved_by == "auto"
        states = last_states(h)
        assert len(states) == 14 and set(states.values()) == {"green"}, states
        files = uploaded(h)
        # the skeptic's review reaches the Platform too
        assert set(files) == {
            "evidence_bundle.json",
            "records.json",
            "results.md",
            "finding.md",
            "story.json",
            "experiment_result.json",
            "review_findings.json",
            "reviewed.json",
        }
        assert files["review_findings.json"][0].schema_id == "review.findings/v1"
        meta, body = files["evidence_bundle.json"]
        assert meta.primary and meta.schema_id == names.BUNDLE and meta.metadata["gaps"] == []
        bundle = EvidenceBundle.model_validate(json.loads(body))
        assert {
            v["hypothesis_id"] for v in bundle.verdicts if v["gate"] in ("primary", "open")
        } == {
            "H1",
            "H2",
        }
        (candidate,) = bundle.candidates
        assert candidate.confirmation_tier.value == "replicated"
        assert bundle.tried_ledger[0]["surprise"] is True
        assert bundle.replicator_report["all_equal"] is True
        # the researcher accepted each main claim with the sentence they typed
        assert {
            (a.hypothesis_id, a.teach_back, a.by, a.accepted) for a in bundle.claim_acceptances
        } == {
            ("H1", TEACH_BACK, "user", True),
            ("H2", TEACH_BACK, "user", True),
        }
        envelope_hashes = {k: v.result_sha256 for k, v in h.platform.envelope.items()}
        assert bundle.replication_package["envelope_result_sha256"] == envelope_hashes
        records = EvidenceRecords.model_validate(json.loads(files["records.json"][1]))
        assert files["records.json"][0].schema_id == names.RECORDS
        assert {r.analysis_id for r in records.records} >= {"H1-main", "H1-validation", "C1"}
        assert files["results.md"][0].schema_id == names.RESULTS
        results_text = files["results.md"][1].decode()
        assert "H1" in results_text
        # the package lists the sibling files with the digest of the bytes the Platform got, and
        # not itself
        listed = {
            a["uri"]: a for a in json.loads(files["experiment_result.json"][1])["artifacts"]
        }
        assert set(listed) == {
            "evidence_bundle.json",
            "records.json",
            "results.md",
            "finding.md",
            "story.json",
        }
        # the data checks the snapshot states reach the primary source of the package unchanged
        data = json.loads(files["experiment_result.json"][1])["provenance"]["data"]
        stated = [d["ida_summary"] for d in data if d.get("ida_summary")]
        assert stated == [made.snapshot["ida_summary"]]
        for name, record in listed.items():
            assert record["sha256"] == hashlib.sha256(files[name][1]).hexdigest()
            assert record["size_bytes"] == len(files[name][1]) and record["checksum_verified"]
        # each forecast of the lock is scored against the verdict of its main program
        main_verdict = {
            v["hypothesis_id"]: v["verdict"]
            for v in bundle.verdicts
            if v["experiment_id"] == f"{v['hypothesis_id']}-main"
        }
        section = results_text.split("## Model forecasts", 1)[1].split("\n## ", 1)[0]
        for hid, probability in (("H1", 0.7), ("H2", 0.25)):
            settled = {"supported": 1.0, "contradicted": 0.0, "trivial": 0.0, "equivalent": 0.0}
            if main_verdict[hid] in settled:
                score = f"{(probability - settled[main_verdict[hid]]) ** 2:.4g}"
            else:
                score = "not scored"
            assert f"| {hid} | {probability} | {main_verdict[hid]} | {score} |" in section
        # one call after the exploration wrote the readings of both main results, and the package
        # and the bundle carry them; the part that typed a number on every try is dropped alone,
        # and the clean parts of the same answer are published
        written = json.loads(files["experiment_result.json"][1])["results"]["interpretation"]
        assert bundle.interpretation == written
        assert [r["hypothesis_id"] for r in written["readings"]] == ["H1", "H2"]
        first, second = written["readings"]
        assert TYPED_NUMBER not in first
        assert [d["part"] for d in first["not_published"]] == [f"H1 {TYPED_NUMBER}"]
        assert [e["kind"] for e in first["explanations"]] == [KINDS[0]]
        assert [e["kind"] for e in second["explanations"]] == [KINDS[0]]
        assert "not_published" not in second
        first_tries = [m for m in model.seen if INTERPRETER[:40] in m and '"assistant"' not in m]
        assert len(first_tries) == 1
        # the Engineer saw a receipt, never an estimate, before it opened the results
        sealed_task = next(m for m in model.seen if "Task of contract item unseal" in m)
        assert not any(f'"{k}":' in sealed_task for k in ESTIMATE_KEYS)


@pytest.mark.parametrize(
    ("refuses", "dropped", "named_search"),
    [
        # the Platform refuses the held search entries: the search stops and the anchor still
        # unseals, asked again with the programs alone
        (True, True, [True, False]),
        # control: nothing is refused, the search stays and its entries are named once
        (False, False, [True]),
    ],
)
def test_a_refused_search_entry_stops_the_search_and_the_anchor_still_unseals(
    tmp_path, refuses, dropped, named_search
):
    from logos_execution import search
    from logos_execution.workspace import put

    ctx, ws = world.prepared(world.build(tmp_path))
    held = {
        "node_id": "n1",
        "entry_id": "commit:n1",
        "code_sha256": "c" * 64,
        "committed_at": "2026-10-28T00:00:00.000000Z",
        "confirm": {"status": "held", "failure": None, "entry_id": "confirm:n1"},
    }
    put(ws, search.KEY, {"nodes": [], "commits": [held]})
    ctx.platform.refuses_search = refuses
    done = world.call(ctx, ws, "request_unseal")
    assert done["ok"] is True and set(done["verdicts"]) == {"H1", "H2"}
    assert (search.dropped(ws) is not None) is dropped
    named = [
        any(search.is_search_entry(i) for i in request.entry_ids)
        for request in ctx.platform.requests
    ]
    assert named == named_search
    assert ctx.platform.unsealed is not None


async def test_the_bundle_publishes_one_finding_per_hypothesis_from_the_claim_and_the_records(
    tmp_path,
):
    """H2 is a plain result; H4 rests on the order of need that an agent stated; H3 turns on the
    order of severity that nobody stated, so it holds both locked answers and the question whose
    reply selects one; H5 computes no estimate, so its claim is withheld with the reason."""
    h, _, made = await start(tmp_path, masked=True)
    async with h:
        state = await drive(h, made)
        assert state["phase"] == "published", state
        bundle = EvidenceBundle.model_validate(json.loads(uploaded(h)["evidence_bundle.json"][1]))
    findings = {f.hypothesis_id: f for f in bundle.findings}
    assert set(findings) == {"H1", "H2", "H3", "H4", "H5"}
    claims = {
        v["hypothesis_id"]: v["assessment"]["value"]
        for v in bundle.verdicts
        if v["experiment_id"] == f"{v['hypothesis_id']}-main"
    }
    estimates = {r["experiment_id"]: r["estimate"] for r in bundle.confirmatory_results}
    estimates |= {r["experiment_id"]: r["estimate"] for r in bundle.robustness if "estimate" in r}

    def covers(answer, value: float) -> bool:
        return answer.ci_low < value < answer.ci_high

    plain = findings["H2"]
    assert plain.claim == claims["H2"] == "supported"
    assert plain.decisive is None and len(plain.answers) == 1
    assert plain.answers[0].experiment_id == "H2-main"
    assert plain.answers[0].estimate == estimates["H2-main"]["value"]
    assert not [p for p in plain.premises if p.kind == COLUMN_TIME]

    resting = findings["H4"]
    assert resting.claim == claims["H4"] == "supported"
    assert "adjustment_flips" in resting.codes and resting.decisive is None
    (premise,) = [p for p in resting.premises if p.kind == COLUMN_TIME]
    assert (premise.subject, premise.state, premise.by, premise.reason, premise.record_id) == (
        "need",
        "standing",
        "agent",
        world.NEED_REASON,
        "column_time:need#1",
    )
    assert covers(resting.answers[0], world.MASKED_SLOPE)

    turns = findings["H3"]
    assert turns.claim == claims["H3"] == "conditional"
    assert turns.next_step == "confirm_order"
    assert turns.decisive is not None
    assert (turns.decisive.columns, turns.decisive.owner) == (["severity"], "researcher")
    replies = {r.reply: r.selects for r in turns.decisive.replies}
    assert replies == {"before": "H3-fork-timing_severity", "after": "H3-main"}
    answers = {a.experiment_id: a for a in turns.answers}
    assert set(answers) == {"H3-main", "H3-fork-timing_severity"}
    assert covers(answers["H3-main"], 0.0) and not covers(answers["H3-main"], world.MASKED_SLOPE)
    assert covers(answers["H3-fork-timing_severity"], world.MASKED_SLOPE)
    assert answers["H3-fork-timing_severity"].columns == ["severity"]
    assert [(p.subject, p.state) for p in turns.premises if p.kind == COLUMN_TIME] == [
        ("severity", "open")
    ]
    # the bundle carries the plan's records and the claim code read for each hypothesis
    claimed = {r.subject: r.value for r in bundle.decisions if r.kind == CLAIM and r.by == "code"}
    assert claimed == claims

    # a withheld claim carries why, from the assessment's own reason; no other claim carries one
    withheld = findings["H5"]
    assert (withheld.claim, withheld.codes) == ("inconclusive", ["not_computed"])
    stated = next(v for v in bundle.verdicts if v["experiment_id"] == "H5-main")
    assert withheld.reason and stated["assessment"]["reason"].startswith(
        withheld.reason.rstrip(".")
    )
    assert [f.hypothesis_id for f in findings.values() if f.reason] == ["H5"]


async def test_no_workspace_object_before_the_unseal_holds_an_estimate(tmp_path):
    h, _, made = await start(tmp_path)
    async with h:
        await drive(h, made)
    saved = list((tmp_path / "runs").rglob("*.v*.json"))
    objects = {re.match(r"(.+)\.v\d+\.json", p.name).group(1) for p in saved}
    assert {"envelope", "dry_runs", "rehearsal", "lock_check"} <= objects
    # positive control: the same matcher finds an estimate in the objects written after the unseal
    assert any(
        set(world.keys(json.loads(p.read_text(encoding="utf-8")))) & ESTIMATE_KEYS
        for p in saved
        if re.match(r"(.+)\.v\d+\.json", p.name).group(1) in AFTER_THE_UNSEAL
    )
    for path in saved:
        name = re.match(r"(.+)\.v\d+\.json", path.name).group(1)
        if name in AFTER_THE_UNSEAL:
            continue
        found = set(world.keys(json.loads(path.read_text(encoding="utf-8"))))
        assert not found & ESTIMATE_KEYS, (path.name, found & ESTIMATE_KEYS)


def assert_no_estimate_saved(runs: Path) -> None:
    """No saved object of a run that never unsealed holds an estimate (the plan holds the
    design's own twin estimates)."""
    for path in runs.rglob("*.v*.json"):
        if re.match(r"(.+)\.v\d+\.json", path.name).group(1) in AFTER_THE_UNSEAL:
            continue
        found = set(world.keys(json.loads(path.read_text(encoding="utf-8"))))
        assert not found & ESTIMATE_KEYS, (path.name, found & ESTIMATE_KEYS)


MILESTONES = {"presets": {"execution": "milestones"}, "presence": "present"}
STAGE_QUESTION = "The agent did this for you without asking first:"


async def test_execution_asks_no_stage_question_and_no_question_shows_an_estimate_before_accept(
    tmp_path,
):
    asked: list[str] = []
    h, _, made = await start(tmp_path)
    async with h:
        state = await drive(h, made, MILESTONES, asked=asked)
        assert state["phase"] == "published", state
        numbers = _estimate_texts(h.platform.envelope)
        bundle = uploaded(h)["evidence_bundle.json"][1].decode()
    assert not [a for a in asked if a.startswith(STAGE_QUESTION)]
    # the unseal asks nothing; no question before the claim acceptance shows an estimate (the
    # matcher finds the numbers where they are written, and in the acceptance questions)
    accepts = [i for i, a in enumerate(asked) if ACCEPT_WORDS in a]
    assert accepts
    assert [n for n in numbers if n in bundle]
    assert not [n for n in numbers if any(n in a for a in asked[: min(accepts)])]
    assert [n for n in numbers if any(n in asked[i] for i in accepts)]


async def test_a_plan_that_does_not_match_its_lock_posts_nothing_and_ends_with_the_gap(tmp_path):
    model = ScriptedModel()
    h, _, made = await start(tmp_path, model, tampered=True)
    async with h:
        state = await drive(h, made)
        assert state["phase"] == "published", state
        assert h.platform.envelope == {} and h.platform.unseal_log == []
        assert len(h.platform.jobs) == 0
        files = uploaded(h)
        meta, body = files["evidence_bundle.json"]
        gaps = meta.metadata["gaps"]
        ended = [g for g in gaps if g.startswith("ended before the unseal: ")]
        assert len(ended) == 1 and "the lock check found problems" in ended[0], gaps
        assert ended[0].endswith("send the stage back to experiment_design.")
        checked = (tmp_path / "runs").rglob("lock_check.v*.json")
        assert any("hashes to" in p.read_text(encoding="utf-8") for p in checked)
        bundle = EvidenceBundle.model_validate(json.loads(body))
        assert bundle.verdicts == [] and bundle.confirmatory_results == []
        assert bundle.ended_blind is True and bundle.next_step == "revise_plan"
        assert {v for v in last_states(h).values()} == {"not_applicable"}


#: Every object an Engineer might read before the unseal; a name the run lacks is refused.
BEFORE_THE_UNSEAL = [
    "envelope",
    "dry_runs",
    "rehearsal",
    "lock_check",
    "deviations",
    "envelope_log",
]


def _estimate_texts(envelope: dict[str, Any]) -> set[str]:
    """Each posted estimate number as a model could see it: in full and at 3 and 4 digits."""
    texts: set[str] = set()
    for entry in envelope.values():
        estimate = (entry.result or {}).get("estimate") or {}
        for key in ("value", "ci_low", "ci_high", "p_value"):
            number = estimate.get(key)
            if isinstance(number, float):
                texts |= {
                    t for t in (repr(number), f"{number:.4g}", f"{number:.3g}") if len(t) >= 5
                }
    return texts


def _holds_number(text: str, number: str) -> bool:
    """Whether ``text`` holds ``number`` as a whole numeral. A numeral that only contains its
    digits does not count: not ``00.109`` of a timestamp, not ``0.1093`` of another number."""
    return re.search(rf"(?<![\d.]){re.escape(number)}(?!\.?\d)", text) is not None


def _has_key(text: str, key: str) -> bool:
    """Whether ``text`` holds ``key`` as a JSON key, however many times the JSON was encoded
    into a string (each level adds a backslash before the quotes)."""
    return re.search(rf'{key}\\*":', text) is not None


async def test_nothing_the_model_sees_before_the_unseal_holds_an_estimate(tmp_path):
    reads = [("read_object", {"name": name}) for name in BEFORE_THE_UNSEAL]
    script = {
        **SCRIPT,
        "unseal": [
            [
                turn(*reads),
                turn(("contract_status", {})),
                turn(("request_unseal", {})),
                turn(("read_object", {"name": "results"})),
            ]
        ],
    }
    h, model, made = await start(tmp_path, ScriptedModel(script))
    async with h:
        state = await drive(h, made)
        assert state["phase"] == "published", state
        numbers = _estimate_texts(h.platform.envelope)
    assert numbers
    before, after = [], []
    for seen in model.seen:
        messages = json.loads(seen)
        if "Task of contract item unseal" in messages[1]["content"]:
            turns = sum(m["role"] == "assistant" for m in messages)
            (before if turns <= 2 else after).append(seen)
    # the same check finds the estimates once the Engineer reads the opened results
    assert any(_holds_number(seen, n) for seen in after for n in numbers)
    # and the key pattern of the check below matches the encoding the opened results arrive in
    assert any(_has_key(seen, k) for seen in after for k in ("ci_low", "p_value", "estimate"))
    assert len(before) == 3 and "lock_check" in before[-1] and "rehearsal" in before[-1]
    for seen in before:
        assert not any(_has_key(seen, k) for k in ("ci_low", "ci_high", "p_value", "estimate"))
        assert not [n for n in numbers if _holds_number(seen, n)]


async def test_a_blind_investigation_before_the_unseal_shows_the_model_no_estimate(tmp_path):
    investigate = [
        ("investigate", {"hypothesis_id": "H1", "check": check})
        for check in ("marginals", "balance", "positivity", "missing_by", "sparsity")
    ]
    finding = {
        "hypothesis_id": "H1",
        "check_id": "C2",
        "refers_to": "positivity",
        "observation": "The arms differ in age.",
    }
    script = {
        **SCRIPT,
        "unseal": [
            [
                turn(*investigate),
                turn(("record_finding", finding)),
                turn(("read_object", {"name": "investigation"})),
                turn(("request_unseal", {})),
                turn(("read_object", {"name": "results"})),
            ]
        ],
    }
    h, model, made = await start(tmp_path, ScriptedModel(script), investigation_on=True)
    async with h:
        state = await drive(h, made)
        assert state["phase"] == "published", state
        numbers = _estimate_texts(h.platform.envelope)
        gaps = uploaded(h)["evidence_bundle.json"][0].metadata["gaps"]
    assert numbers
    before, after = [], []
    for seen in model.seen:
        messages = json.loads(seen)
        if "Task of contract item unseal" in messages[1]["content"]:
            turns = sum(m["role"] == "assistant" for m in messages)
            (before if turns <= 4 else after).append(seen)
    # the checks reached the model, and the same matchers find the estimates once it opened them
    assert any('marginals\\"' in seen and 'balance\\"' in seen for seen in before)
    assert any(_holds_number(seen, n) for seen in after for n in numbers)
    for seen in before:
        assert not any(_has_key(seen, k) for k in ("ci_low", "ci_high", "p_value", "estimate"))
        assert not [n for n in numbers if _holds_number(seen, n)]
    # the finding is a limitation the results carry, and the report was closed with a hash
    assert any("limitation found before the unseal (F1, H1, positivity)" in g for g in gaps), gaps
    reports = sorted((tmp_path / "runs").rglob("investigation.v*.json"))
    closed = [json.loads(p.read_text(encoding="utf-8"))["closed"] for p in reports]
    assert any(c and c["ended_by"] == "unseal" and len(c["sha256"]) == 64 for c in closed)

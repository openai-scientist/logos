"""The execution engine end to end on the harness: the three inputs and the two data files in, a
scripted model as the Engineer, the Platform's envelope behind it."""

from __future__ import annotations

import asyncio
import json
import re
import threading
from collections import Counter
from pathlib import Path
from typing import Any

import pytest
from logos_contract.artifacts.evidence import EvidenceRecords
from logos_contract.handoff import EvidenceBundle
from logos_engine import RunInterrupted
from logos_engine.agent import Reply, ToolCall, Usage
from logos_engine.testing import EngineHarness
from logos_engine.testing.harness import keys

from logos_execution import judging, names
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
GIVE_UP = [[turn(("cannot_repair", {"reason": "only the researcher can repair this"}))]]


def interpretation_answer(task: str) -> dict[str, Any]:
    """A valid interpretation of the task the single call is shown: every kind of explanation for
    each hypothesis, citing the first record of its own hypothesis."""
    hypotheses = json.loads(task[task.index("{") :])["hypotheses"]
    return {
        "readings": [
            {
                "hypothesis_id": h["hypothesis_id"],
                "explanations": [
                    {
                        "kind": kind,
                        "statement": "Another factor could sit behind the gap.",
                        "test": "Check the gap where that factor cannot act.",
                        "refs": [h["records"][0]["id"]],
                    }
                    for kind in KINDS
                ],
            }
            for h in hypotheses
        ],
        "premortem": [],
    }


class ScriptedModel:
    """One model for both roles. A repair task follows ``script``; ``before`` runs when a task of
    an item starts."""

    max_tokens = 1

    def __init__(self, script=None, before=None) -> None:
        self._ids = 0
        self.script = SCRIPT if script is None else script
        self.before = before or {}
        self.tasks: Counter[str] = Counter()
        self.seen: list[str] = []
        #: The answer of the independent review, or a function of the text it is shown.
        self.review: Any = {"findings": []}
        self.reviewed: list[str] = []

    def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], **_: Any):
        self.seen.append(json.dumps(messages))
        if "an independent reviewer" in messages[0]["content"]:
            shown = messages[1]["content"]
            self.reviewed.append(shown)
            answer = self.review(shown) if callable(self.review) else self.review
            return Reply(content=json.dumps(answer), usage=Usage(10, 5))
        if messages[0]["content"].startswith(INTERPRETER[:40]):
            answer = interpretation_answer(messages[1]["content"])
            call = ToolCall("call-interpretation", "finish", json.dumps(answer))
            return Reply(tool_calls=(call,), usage=Usage(10, 5))
        item = re.match(r"Repair contract item (\w+)\.", messages[1]["content"]).group(1)
        position = sum(1 for m in messages if m["role"] == "assistant")
        if position == 0:
            self.tasks[item] += 1
            if item in self.before:
                self.before[item]()
        tasks = self.script.get(item, [])
        steps = tasks[min(self.tasks[item], len(tasks)) - 1] if tasks else []
        calls = steps[position] if position < len(steps) else [("finish", {"note": "done"})]
        built = []
        for name, args in calls:
            self._ids += 1
            built.append(ToolCall(f"call-{self._ids}", name, json.dumps(args)))
        return Reply(tool_calls=tuple(built), usage=Usage(10, 5))


async def start(
    tmp_path: Path, model: ScriptedModel | None = None, *, tampered: bool = False
) -> tuple[EngineHarness, ScriptedModel, world.World]:
    made = world.build(tmp_path / "world")
    if tampered:
        made = world.tampered(made)
    model = model or ScriptedModel()
    h = EngineHarness(
        build_spec(),
        tmp_path / "runs",
        client_factory=lambda role, _config, _usage, _settings: model,
        settings=world.FAST,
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
    h, model, made = await start(tmp_path)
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
        assert h.platform.unseal_log[0].approved_by == "user"
        states = last_states(h)
        assert len(states) == 13 and set(states.values()) == {"green"}, states
        files = uploaded(h)
        # the skeptic's review reaches the Platform too
        assert set(files) == {
            "evidence_bundle.json",
            "records.json",
            "results.md",
            "student_report.md",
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
        assert files["student_report.md"][0].schema_id == names.RESULTS
        student_text = files["student_report.md"][1].decode()
        assert student_text.index("## Summary of findings") < student_text.index(
            "## Decision timeline"
        )
        assert "| H1 |" in student_text and "| H2 |" in student_text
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
        # one call after the exploration wrote the explanations of both main results, and the
        # package carries them
        written = json.loads(files["experiment_result.json"][1])["results"]["interpretation"]
        assert written["findings"] == []
        assert [r["hypothesis_id"] for r in written["readings"]] == ["H1", "H2"]
        assert sum(INTERPRETER[:40] in m for m in model.seen) == 1
        # the Engineer saw a receipt, never an estimate, before it opened the results
        sealed_task = next(m for m in model.seen if "Repair contract item unseal" in m)
        assert not any(f'"{k}":' in sealed_task for k in ESTIMATE_KEYS)


def _quote_the_first_statement(shown: str) -> dict[str, Any]:
    statement = next(
        line.removeprefix("[verdicts.0.statement] ")
        for line in shown.splitlines()
        if line.startswith("[verdicts.0.statement] ")
    )
    return {
        "findings": [
            {
                "category": "overclaim",
                "severity": "blocking",
                "anchor": "[verdicts.0.statement]",
                "evidence": statement,
                "failure_scenario": "a reader takes the statement as stronger than its verdict",
                "fix": "use the words of the verdict",
            }
        ]
    }


async def test_the_skeptic_reviews_the_bundle_after_the_unseal_and_a_blocking_finding_is_a_risk(
    tmp_path,
):
    model = ScriptedModel()
    model.review = _quote_the_first_statement
    h, _, made = await start(tmp_path, model)
    async with h:
        state = await drive(h, made)
        assert state["phase"] == "published", state
        gaps = uploaded(h)["evidence_bundle.json"][0].metadata["gaps"]
    [path] = list(h.runs_root.rglob("review.json"))
    review = json.loads(path.read_text(encoding="utf-8"))
    [finding] = review["findings"]
    assert finding["anchor"] == "bundle.verdicts.0.statement"
    assert finding["verification"] == "confirmed"
    assert [r["anchor"] for r in review["known_risks"]] == ["bundle.verdicts.0.statement"]
    assert any(g.startswith("known risk at bundle.verdicts.0.statement: ") for g in gaps), gaps
    # the review read the unsealed bundle, and the locked results were not repaired
    assert model.reviewed
    # the object sits between the marks of untrusted text
    assert all(r.startswith("OBJECT bundle" + chr(10) + "<<outside:") for r in model.reviewed)
    assert all(chr(10) + "[verdicts.0." in r for r in model.reviewed)


async def test_a_run_that_ends_before_the_unseal_calls_no_reviewer(tmp_path):
    model = ScriptedModel({"lock": GIVE_UP})
    h, _, made = await start(tmp_path, model, tampered=True)
    async with h:
        state = await drive(h, made)
        assert state["phase"] == "published", state
    assert model.reviewed == []
    assert not any("an independent reviewer" in m for m in model.seen)


async def test_a_full_run_saves_its_start_its_attempts_and_its_environment(tmp_path):
    h, _, made = await start(tmp_path)
    async with h:
        state = await drive(h, made)
    assert state["phase"] == "published", state
    versions = {
        int(re.search(r"\.v(\d+)\.json$", p.name).group(1)): p
        for p in (tmp_path / "runs").rglob("run_record.v*.json")
    }
    record = json.loads(versions[max(versions)].read_text(encoding="utf-8"))
    assert record["started_at"]
    assert len(record["runs"]) == len(record["attempts"]) == 7
    assert {a["exit_reason"] for a in record["attempts"]} == {"succeeded"}
    assert all(a["started_at"] <= a["ended_at"] for a in record["attempts"])
    assert len(record["environments"][0]["lockfile_sha256"]) == 64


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


@pytest.mark.slow
async def test_the_unseal_asks_the_present_researcher_at_every_preset(tmp_path):
    for preset in ("co_work", "milestones", "autopilot"):
        asked: list[str] = []
        h, _, made = await start(tmp_path / preset)
        async with h:
            state = await drive(
                h, made, {"presets": {"execution": preset}, "presence": "present"}, asked=asked
            )
            assert state["phase"] == "published", state
            assert [a for a in asked if "Open the results" in a], (preset, asked)
            assert len(h.platform.unseal_log) == 1
            assert h.platform.unseal_log[0].approved_by == "user"


MILESTONES = {"presets": {"execution": "milestones"}, "presence": "present"}
STAGE_QUESTION = "The agent did this for you without asking first:"


async def test_execution_asks_no_stage_question_and_the_unseal_is_the_review(tmp_path):
    asked: list[str] = []
    h, _, made = await start(tmp_path)
    async with h:
        state = await drive(h, made, MILESTONES, asked=asked)
        assert state["phase"] == "published", state
        numbers = _estimate_texts(h.platform.envelope)
        bundle = uploaded(h)["evidence_bundle.json"][1].decode()
    assert any("Open the results" in a for a in asked)
    assert not [a for a in asked if a.startswith(STAGE_QUESTION)]
    # no question up to the unseal shows an estimate; the matcher finds the numbers where they
    # are written, and in the acceptance questions, which come after the unseal and show them
    unseal = next(i for i, a in enumerate(asked) if "Open the results" in a)
    accepts = [i for i, a in enumerate(asked) if ACCEPT_WORDS in a]
    assert accepts and min(accepts) > unseal
    assert [n for n in numbers if n in bundle]
    assert not [n for n in numbers if any(n in a for a in asked[: unseal + 1])]
    assert [n for n in numbers if any(n in asked[i] for i in accepts)]


async def test_a_refused_unseal_opens_nothing_and_the_run_ends_with_the_gap(tmp_path):
    asked: list[str] = []
    h, _, made = await start(tmp_path)
    async with h:
        state = await drive(h, made, answer="reject", asked=asked)
        assert state["phase"] == "published", state
        assert [a for a in asked if "Open the results" in a]
        assert h.platform.unseal_log == []
        meta, _ = uploaded(h)["evidence_bundle.json"]
        gaps = meta.metadata["gaps"]
        assert any(g.startswith("unseal: ") for g in gaps), gaps
        assert "ready_to_unseal" not in gaps
        actions = [e.payload for e in h.platform.of_type("execution.action")]
        assert any(a["action"] == "execution.unseal" and a["outcome"] == "refused" for a in actions)
    # nothing opened, so no saved object holds an estimate
    assert_no_estimate_saved(tmp_path / "runs")


async def test_an_away_researcher_leaves_the_unseal_queued_and_the_run_ends_with_the_gap(tmp_path):
    asked: list[str] = []
    h, _, made = await start(tmp_path)
    away = {"presets": {"execution": "autopilot"}, "presence": "away"}
    async with h:
        state = await drive(h, made, away, asked=asked)
        assert state["phase"] == "published", state
        assert asked == []
        assert h.platform.unseal_log == []
        meta, _ = uploaded(h)["evidence_bundle.json"]
        assert "ready_to_unseal" in meta.metadata["gaps"]
        actions = [e.payload for e in h.platform.of_type("execution.action")]
        assert any(a["action"] == "execution.unseal" and a["outcome"] == "queued" for a in actions)
        items = [e.payload for e in h.platform.of_type("execution.inbox_item")]
        assert any(i["action"] == "execution.unseal" and i["kind"] == "question" for i in items)
    assert_no_estimate_saved(tmp_path / "runs")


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


async def test_a_refused_unseal_reaches_the_agent_as_an_observation(tmp_path):
    holder: dict[str, EngineHarness] = {}

    def delete_an_entry() -> None:
        del holder["h"].platform.envelope["H2-main"]

    script = {"unseal": [[turn(("request_unseal", {}))]]}
    model = ScriptedModel(script, before={"unseal": delete_an_entry})
    # after the refusal the scripted Engineer has nothing left to try
    script["unseal"][0].append(turn(("cannot_repair", {"reason": "the envelope lost an entry"})))
    h, _, made = await start(tmp_path, model)
    holder["h"] = h
    async with h:
        state = await drive(h, made)
        assert state["phase"] == "published", state
        assert h.platform.unseal_log == []
        refusal = (
            "the Platform refused the unseal (ENTRIES_MISSING): No confirmatory result for: H2-main"
        )
        assert any(refusal in m for m in model.seen)
        meta, _ = uploaded(h)["evidence_bundle.json"]
        assert any(g.startswith("unseal: ") for g in meta.metadata["gaps"])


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


def test_the_estimate_matcher_takes_whole_numerals_only():
    estimate = "0.109"
    planted = '{\\"value\\": 0.109}'
    others = [
        "started 2026-11-13T03:06:00.109Z",
        "ratio 0.1093 and 10.109 and 0.109.5",
        "estimate_0.1090 span 0.1091",
    ]
    for text in others:
        assert not _holds_number(text, estimate), text
    # the same matcher finds the estimate where it is, in each form a message can carry it
    for text in (planted, "value 0.109.", "(0.109)", '"0.109"', "-0.109", "r=0.109, n=40"):
        assert _holds_number(text, estimate), text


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
        if "Repair contract item unseal" in messages[1]["content"]:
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


class Cut:
    """Stops the process at a call: the call signals that it was reached and waits, so the test
    can restart the engine while it is in the middle of the work."""

    def __init__(self) -> None:
        self.reached = threading.Event()
        self.release = threading.Event()
        self.calls = 0

    def wrap(self, original: Any) -> Any:
        def cut_once(*args: Any, **kwargs: Any) -> Any:
            self.calls += 1
            if self.calls > 1:
                return original(*args, **kwargs)
            self.reached.set()
            self.release.wait(10)
            raise RunInterrupted("the engine stopped while it derived the results")

        return cut_once


async def drive_through_a_restart(
    h: EngineHarness, made: world.World, cut: Cut, asked: list[str]
) -> tuple[dict[str, Any], int]:
    """Like ``drive``; when the run reaches ``cut`` restart the engine process and resume the
    run. Returns the final state and the number of resumes."""
    run = await h.create("light", inputs=create_inputs(h, made), permission_policy=POLICY)
    resumes = 0
    for _ in range(900):
        if cut.reached.is_set() and not resumes:
            await h.restart()
            cut.release.set()  # the old process's call ends without a write
            await h.wait_phase(run, "paused")
            assert (await h.resume(run, keys())).status_code == 200
            resumes += 1
        state = await h.state(run)
        if state["phase"] in ("published", "failed", "cancelled"):
            break
        if state["phase"] == "awaiting_researcher":
            gate = state["open_gate"]
            asked.append(gate["prompt"])
            reply = await h.answer(run, gate["gate_id"], action="answer", option_id="approve")
            assert reply.status_code == 200, reply.text
        await asyncio.sleep(0.02)
    else:
        pytest.fail("the run did not end")
    await h.wait_delivered(run)
    return state, resumes


@pytest.mark.parametrize(
    "where", ["validate_externally", "judge_results", "rerun", "screen_exposures"]
)
async def test_a_run_stopped_inside_the_unseal_finishes_the_derivation_on_resume(
    tmp_path, monkeypatch, where
):
    """The engine stops after the Platform released the results and before the judging, the
    replicator or the screen finished. The resume completes what is missing: the replicator ran,
    the unseal was posted and asked once, and nothing is judged twice."""
    cut = Cut()
    monkeypatch.setattr(judging, where, cut.wrap(getattr(judging, where)))
    h, _, made = await start(tmp_path)
    asked: list[str] = []
    try:
        async with h:
            state, resumes = await drive_through_a_restart(h, made, cut, asked)
            assert resumes == 1 and state["phase"] == "published", (resumes, state)
            assert len(h.platform.unseal_log) == 1
            assert len([a for a in asked if "Open the results" in a]) == 1
            meta, body = uploaded(h)["evidence_bundle.json"]
            bundle = EvidenceBundle.model_validate(json.loads(body))
            report = bundle.replicator_report
            assert report["all_equal"] is True, report
            assert report["entries"] and all(e["now"] == e["then"] for e in report["entries"])
            assert not any(g.startswith("replicator: ") for g in meta.metadata["gaps"])
            assert last_states(h)["replicator"] == "green"
            assert {v["hypothesis_id"] for v in bundle.verdicts} >= {"H1", "H2"}
    finally:
        cut.release.set()


async def test_a_stage_past_its_enforced_time_limit_ends_with_a_gap_and_does_not_fail(
    tmp_path, monkeypatch
):
    """With ``enforce_budgets`` on and no active time left, no repair task starts: the items the
    prelude left red stay as gaps and the run still publishes. The control above is the same run
    without the limit: every item green."""
    from logos_engine.harness import Budgets
    from logos_engine.harness.loop import LIMIT_GAP, TIME_LIMIT

    from logos_execution import engine

    monkeypatch.setattr(engine, "BUDGETS", Budgets(stage_s=0))
    made = world.build(tmp_path / "world")
    model = ScriptedModel()
    h = EngineHarness(
        build_spec(),
        tmp_path / "runs",
        client_factory=lambda role, _config, _usage, _settings: model,
        settings={**world.FAST, "enforce_budgets": True},
    )
    async with await h.start():
        state = await drive(h, made)
        assert state["phase"] == "published", state
        gaps = uploaded(h)["evidence_bundle.json"][0].metadata["gaps"]
        states = last_states(h)
    assert states["confirmatory"] == "green" and states["unseal"] == "red"  # the prelude ran
    assert (
        sum(1 for g in gaps if TIME_LIMIT.format(seconds=0) in g and g.endswith(LIMIT_GAP)) >= 1
    ), gaps
    assert not model.tasks  # no repair task ever started


async def test_every_tool_call_of_the_engineer_reports_its_milliseconds(tmp_path):
    """The loop emits ``execution.agent.tool`` for each tool call, with its name and the time it
    took, so ``timing.summarize`` can read the time of a tool."""
    h, _, made = await start(tmp_path)
    async with h:
        state = await drive(h, made)
        assert state["phase"] == "published", state
        tools = h.platform.of_type("execution.agent.tool")
    named = {e.payload["tool"] for e in tools}
    assert {"request_unseal", "explore", "propose_candidate"} <= named  # positive control
    assert all(isinstance(e.payload["ms"], int) and e.payload["ms"] >= 0 for e in tools)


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
    h, model, made = await start(tmp_path, ScriptedModel(script))
    async with h:
        state = await drive(h, made)
        assert state["phase"] == "published", state
        numbers = _estimate_texts(h.platform.envelope)
        gaps = uploaded(h)["evidence_bundle.json"][0].metadata["gaps"]
    assert numbers
    before, after = [], []
    for seen in model.seen:
        messages = json.loads(seen)
        if "Repair contract item unseal" in messages[1]["content"]:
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

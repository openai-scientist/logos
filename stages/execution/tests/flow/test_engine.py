"""The execution engine end to end: the three inputs and the two data files in, a scripted model as
the Engineer in one session, the Platform's envelope behind it. The checks are on what the run
published and on what the model was shown, as data."""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
from pathlib import Path
from typing import Any

import pytest
from logos_contract.artifacts import StageStory
from logos_contract.artifacts.evidence import EvidenceRecords
from logos_contract.envelope import EnvelopeEntry, EnvelopeReceipt, result_sha256
from logos_contract.handoff import EvidenceBundle
from logos_contract.handoff_decisions import CLAIM, COLUMN_TIME
from logos_contract.jobs import (
    BundleDiagnostics,
    BundleEstimate,
    BundleResult,
    JobRequest,
    JobResult,
)
from logos_engine.agent import Reply, ToolCall, Usage
from logos_engine.testing import EngineHarness
from logos_engine.testing.fake_platform import TIME_FORMAT

from logos_execution import names, rewrite, search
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
    "figure_sets",
    "findings",
}
#: Every object an Engineer might read before the unseal.
BEFORE_THE_UNSEAL = [
    "envelope",
    "dry_runs",
    "rehearsal",
    "lock_check",
    "deviations",
    "envelope_log",
    "research_ledger",
]
FINDING = {
    "hypothesis_id": "H1",
    "sentence": "The estimate is {{ref:H1.estimate}} with {{ref:H1.interval}} and a p value of "
    "{{ref:H1.p_value}}.",
    "limits": "The result rests on rows held back for the test and on one program.",
    "strength": "supported",
    "evidence": ["results"],
}
#: The part of the first hypothesis's reading that types a number outside a mark on every try.
TYPED_NUMBER = "size"


def turn(*calls: tuple[str, dict[str, Any]]) -> list[tuple[str, dict[str, Any]]]:
    return list(calls)


def full_script(accepted: tuple[str, ...] = ("H1", "H2")) -> list[list[tuple[str, dict[str, Any]]]]:
    """What the Engineer does in a confirm round: look before the unseal, ask for it, read the
    opened results, interpret, put each claim to the researcher, record a finding, finish."""
    return [
        turn(*[("read_object", {"name": name}) for name in BEFORE_THE_UNSEAL]),
        turn(("request_unseal", {})),
        turn(("read_object", {"name": "results"})),
        turn(("interpret", {})),
        turn(*[("accept_claim", {"hypothesis_id": hid}) for hid in accepted]),
        turn(("record_finding", FINDING)),
        turn(("finish", {"reason": "done"})),
    ]


def interpretation_answer(task: str, retry: str = "") -> dict[str, Any]:
    """Each first reading types an ungrounded number; a retry fixes it or returns no readings."""
    request = json.loads(task[task.index("{") :])
    repairing = bool(request.get("previous_findings"))
    if repairing and retry == "failed":
        return {"readings": []}
    hypotheses = request["hypotheses"]
    readings = []
    for h in hypotheses:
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
                "answer": "not asked",
                "against_known": "no cards",
                "would_change": "nothing",
            },
        }
        if h["hypothesis_id"] == "H1":
            del reading["left_out"][TYPED_NUMBER]
            text = "The gap is 0.4 points, under the margin."
            if repairing:
                mark = next(f["mark"] for f in h["facts"] if f["mark"].endswith(".value}}"))
                text = f"The estimate is {mark}."
            reading[TYPED_NUMBER] = {
                "text": text,
                "refs": [ref],
            }
        readings.append(reading)
    return {"readings": readings}


class ScriptedModel:
    """One model for every role: the session of the Engineer follows ``script``, one entry for each
    of its turns, and finishes when the script ends; the interpreter answers its one call."""

    max_tokens = 1

    def __init__(
        self, script: list[list[tuple[str, dict[str, Any]]]] | None = None, *, retry: str = ""
    ) -> None:
        self._ids = 0
        self.script = script if script is not None else full_script()
        self.retry = retry
        self.seen: list[str] = []

    def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], **_: Any):
        if messages[0]["content"].startswith(INTERPRETER[:40]):
            answer = interpretation_answer(messages[1]["content"], self.retry)
            call = ToolCall("call-interpretation", "finish", json.dumps(answer))
            return Reply(tool_calls=(call,), usage=Usage(10, 5))
        self.seen.append(json.dumps(messages))
        position = sum(1 for m in messages if m["role"] == "assistant")
        calls = self.script[position] if position < len(self.script) else turn(("finish", {}))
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
) -> tuple[EngineHarness, ScriptedModel, world.World]:
    made = world.build(tmp_path / "world", masked=masked)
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
    params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Answer every question the run asks with ``answer`` until it ends; ``asked`` collects the
    prompts."""
    inputs = create_inputs(h, made)
    inputs["params"] = params or inputs["params"]
    run = await h.create("light", inputs=inputs, permission_policy=policy or POLICY)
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


def _saved(runs: Path, name: str) -> list[Any]:
    return [
        json.loads(p.read_text(encoding="utf-8")) for p in sorted(runs.rglob(f"{name}.v*.json"))
    ]


@pytest.mark.parametrize("retry", ["", "before", "failed", "after"])
async def test_a_full_run_posts_unseals_through_the_researcher_judges_and_publishes(
    tmp_path, retry
):
    script = full_script()
    if retry:
        script.insert(5 if retry == "after" else 4, turn(("interpret", {})))
    model = ScriptedModel(script, retry=retry)
    h, model, made = await start(tmp_path, model)
    asked: list[str] = []
    async with h:
        state = await drive(h, made, asked=asked)
        assert state["phase"] == "published", state
        numbers = _estimate_texts(h.platform.envelope)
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
        # the unseal rests on an answer of the researcher, and it was asked once
        assert len(h.platform.unseal_log) == 1
        assert h.platform.unseal_log[0].approved_by == "user"
        files = uploaded(h)
        assert set(files) == {
            "evidence_bundle.json",
            "records.json",
            "results.md",
            "finding.md",
            "story.json",
            names.TRACE_FILE,
            "experiment_result.json",
        }
        meta, body = files["evidence_bundle.json"]
        assert meta.primary and meta.schema_id == names.BUNDLE and meta.metadata["gaps"] == []
        bundle = EvidenceBundle.model_validate(json.loads(body))
        assert {
            v["hypothesis_id"] for v in bundle.verdicts if v["gate"] in ("primary", "open")
        } == {"H1", "H2"}
        assert bundle.replicator_report["all_equal"] is True
        # the researcher accepted each main claim with the sentence they typed
        assert {
            (a.hypothesis_id, a.teach_back, a.by, a.accepted) for a in bundle.claim_acceptances
        } == {("H1", TEACH_BACK, "user", True), ("H2", TEACH_BACK, "user", True)}
        envelope_hashes = {k: v.result_sha256 for k, v in h.platform.envelope.items()}
        assert bundle.replication_package["envelope_result_sha256"] == envelope_hashes
        records = EvidenceRecords.model_validate(json.loads(files["records.json"][1]))
        assert files["records.json"][0].schema_id == names.RECORDS
        assert {r.analysis_id for r in records.records} >= {"H1-main", "H1-validation"}
        assert files["results.md"][0].schema_id == names.RESULTS
        # the package lists the sibling files with the digest of the bytes the Platform got, and
        # not itself
        package = json.loads(files["experiment_result.json"][1])
        listed = {a["uri"]: a for a in package["artifacts"]}
        assert set(listed) == {
            "evidence_bundle.json",
            "records.json",
            "results.md",
            "finding.md",
            "story.json",
            names.TRACE_FILE,
        }
        for name, record in listed.items():
            assert record["sha256"] == hashlib.sha256(files[name][1]).hexdigest()
            assert record["size_bytes"] == len(files[name][1]) and record["checksum_verified"]
        # The ungrounded part stays out unless it is repaired before claim acceptance.
        written = package["results"]["interpretation"]
        assert bundle.interpretation is not None
        first, second = written["readings"]
        if retry == "before":
            (fact,) = written["facts"]
            assert fact["key"] == "v.H1.value"
            assert first[TYPED_NUMBER]["refs"] == ["H1-main"]
            assert first[TYPED_NUMBER]["text"] == bundle.interpretation["readings"][0][
                TYPED_NUMBER
            ]["text"].replace("{{v.H1.value}}", f"{fact['value']:.3g}")
            assert {k: v for k, v in first.items() if k != TYPED_NUMBER} == {
                k: v for k, v in bundle.interpretation["readings"][0].items() if k != TYPED_NUMBER
            }
            assert second == bundle.interpretation["readings"][1]
            assert written["facts"] == bundle.interpretation["facts"]
            assert not first.get("not_published")
        else:
            assert bundle.interpretation == written
            assert TYPED_NUMBER not in first
            assert [d["part"] for d in first["not_published"]] == [f"H1 {TYPED_NUMBER}"]
        assert [e["kind"] for e in second["explanations"]] == [KINDS[0]]
    # the finding the Engineer recorded holds the numbers code filled in, never a mark
    (recorded,) = _saved(tmp_path / "runs", "findings")[-1:]
    assert [f["hypothesis_id"] for f in recorded] == ["H1"]
    assert "{{" not in recorded[0]["sentence"] and re.search(r"\d", recorded[0]["sentence"])
    # S2: the model saw a receipt, never an estimate, until the researcher opened the results
    # (the same check finds the estimates after: its positive control)
    # (``seen`` holds the turns of the session; the turn after the unseal reads the results)
    turns = [m for m in model.seen if "You are the Engineer" in m[:120]]
    before = [m for m in turns if m.count('"role": "assistant"') <= 2]
    after = [m for m in turns if m.count('"role": "assistant"') >= 3]
    assert numbers
    assert any(_holds_number(m, n) for m in after for n in numbers)
    assert any(_has_key(m, k) for m in after for k in ("ci_low", "p_value", "estimate"))
    assert len(before) == 3 and "lock_check" in before[-1] and "rehearsal" in before[-1]
    for seen in before:
        assert not any(_has_key(seen, k) for k in ("ci_low", "ci_high", "p_value", "estimate"))
        assert not [n for n in numbers if _holds_number(seen, n)]
    # and no question before the first claim shows an estimate; the claim questions do
    first_accept = min(i for i, a in enumerate(asked) if ACCEPT_WORDS in a)
    # the one question before the claims is the unseal, which only the researcher answered
    assert first_accept == 1, asked
    assert not [n for n in numbers if any(n in a for a in asked[:first_accept])]
    assert [n for n in numbers if any(n in a for a in asked[first_accept:])]


async def test_results_stay_sealed_and_the_gap_is_stated_when_the_researcher_does_not_open_them(
    tmp_path,
):
    script = [
        turn(("request_unseal", {})),
        turn(("finish", {"reason": "open", "note": "The researcher did not open the results."})),
    ]
    h, _, made = await start(tmp_path, ScriptedModel(script))
    async with h:
        state = await drive(h, made, answer="not_now")
        assert state["phase"] == "published", state
        # the positive control is the run above: the same call, approved, unseals once
        assert h.platform.unseal_log == []
        meta, body = uploaded(h)["evidence_bundle.json"]
        bundle = EvidenceBundle.model_validate(json.loads(body))
        assert bundle.verdicts == [] and bundle.confirmatory_results == []
        assert any("left work open" in g for g in meta.metadata["gaps"]), meta.metadata["gaps"]


@pytest.mark.parametrize("answer", ["approve", "not_now"])
async def test_the_story_holds_confirmation_rows_only_after_the_unseal(tmp_path, answer):
    script = (
        full_script()
        if answer == "approve"
        else [
            turn(("request_unseal", {})),
            turn(("finish", {"reason": "open", "note": "The researcher did not open them."})),
        ]
    )
    h, _, made = await start(tmp_path, ScriptedModel(script))
    async with h:
        state = await drive(h, made, **({} if answer == "approve" else {"answer": answer}))
        assert state["phase"] == "published", state
        story = StageStory.model_validate_json(uploaded(h)["story.json"][1])
        items = [*story.tables, *story.figures]
        shown = {i.id for i in items if i.rows_label == "confirmation"}
        if answer == "approve":
            assert {"estimates", "verdicts", "second_computation"} <= shown
        else:
            assert not shown and not story.code


class _DiesAfterTheUnseal(ScriptedModel):
    """Once the results are open the model's call fails, or it spends the budget."""

    def __init__(self, how: str) -> None:
        super().__init__([turn(("request_unseal", {}))])
        self.how = how

    def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], **kw: Any):
        if not any(m["role"] == "assistant" for m in messages):
            return super().complete(messages, tools, **kw)
        if self.how == "error":
            raise ValueError("the model call failed")
        call = ToolCall("call-big", "read_object", json.dumps({"name": "results"}))
        return Reply(tool_calls=(call,), usage=Usage(10**9, 5))


@pytest.mark.parametrize("how", ["error", "tokens"])
async def test_a_session_that_dies_after_the_unseal_still_delivers_the_computed_results(
    tmp_path, how
):
    h, _, made = await start(tmp_path, _DiesAfterTheUnseal(how))
    async with h:
        state = await drive(h, made)
        assert state["phase"] == "published", state
        assert len(h.platform.unseal_log) == 1  # positive control: the results were opened
        meta, body = uploaded(h)["evidence_bundle.json"]
        bundle = EvidenceBundle.model_validate(json.loads(body))
        assert {v["hypothesis_id"] for v in bundle.verdicts} >= {"H1", "H2"}
        assert bundle.confirmatory_results
        assert bundle.claim_acceptances == []  # nobody was asked, so nothing is in their name
        assert meta.metadata["gaps"], "the package says the work was cut"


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


@pytest.mark.parametrize(
    ("bad_check", "offered"),
    [
        # the registry fit did not converge: its estimate is no finding to offer for confirmation
        ("not_converged", False),
        # controls: a flagged check that leaves the estimate usable, and a clean fit, stay offered
        ("breusch_pagan", True),
        (None, True),
    ],
)
def test_a_node_whose_registry_fit_did_not_converge_is_not_offered_for_confirmation(
    tmp_path, monkeypatch, bad_check, offered
):
    from logos_execution import explore, tree
    from logos_execution.tools.choose import kept_nodes
    from logos_execution.workspace import put

    real = explore.program_result

    def flagged(*args, **kwargs):
        result = real(*args, **kwargs)
        diagnostics = [{"check": bad_check, "bad": True}] if bad_check else []
        return {**result, "diagnostics": diagnostics}

    monkeypatch.setattr(explore, "program_result", flagged)
    ctx, ws = world.prepared(world.build(tmp_path))
    put(ws, "row_mode", "explore")
    explore.start_tree(ctx, ws)
    for hid in ("H1", "H2"):
        world.call(ctx, ws, "analyze", hypothesis_id=hid)
    registry = {n["node_id"] for n in tree.state(ws)["nodes"] if n["approach"] == "registry"}
    baselines = [n for n in tree.resolved(ws) if n["node_id"] in registry]
    assert baselines, "the analyses made no registry node"
    listed = {n["node_id"] for n in kept_nodes(ws)}
    for node in baselines:
        assert (node["node_id"] in listed) is offered, node
        assert (node["status"] == "good") is offered, node
        if not offered:
            assert node["reason_code"] == f"unusable_estimate:{bad_check}"


def test_the_locked_fork_runs_its_stratum_on_confirmation_rows(tmp_path):
    from logos_tables.split import CONFIRMATION

    from logos_execution import programs
    from logos_execution.workspace import plan_of

    made = world.build(tmp_path, h1_fork_site="s")
    ctx, ws = world.prepared(made)
    plan = plan_of(ws)
    main = programs.slot_of(plan, "H1-main")
    fork = programs.slot_of(plan, "H1-fork-1")
    inside = (made.labels == CONFIRMATION) & (made.frame["site"] == "s")
    main_result = programs.compute(ctx, ws, main)
    result = programs.compute(ctx, ws, fork)
    assert 0 < inside.sum() < main_result["estimate"]["n_used"]
    assert result["estimate"]["n_used"] == inside.sum()
    assert result["second_path"]["status"] == "equal", result["second_path"]


def test_an_explore_round_runs_a_named_comparison_of_the_plan_beside_the_main_result(tmp_path):
    """A fork the plan holds runs on the same exploration rows as the main program, joins the tree
    as a sensitivity node under the main node with an estimate, and counts in the adjusted p; a
    name the plan does not hold and a repeat are refused."""
    from logos_execution import explore, tree
    from logos_execution.workspace import plan_of, put

    ctx, ws = world.prepared(world.build(tmp_path))
    put(ws, "row_mode", "explore")
    explore.start_tree(ctx, ws)
    forks = plan_of(ws).robustness["H1"]["forks"]
    named = forks[0]["name"]
    main = world.call(ctx, ws, "analyze", hypothesis_id="H1")
    assert "error" not in main, main  # a baseline that ran is no failed call
    assert "error" in world.call(ctx, ws, "analyze", hypothesis_id="H1", fork="no-such-fork")
    ran = world.call(ctx, ws, "analyze", hypothesis_id="H1", fork=named)
    assert "error" not in ran, ran
    assert "error" in world.call(ctx, ws, "analyze", hypothesis_id="H1", fork=named)
    nodes = {n["node_id"]: n for n in tree.resolved(ws)}
    fork_node = nodes[ran["node_id"]]
    assert (fork_node["stage"], fork_node["kind"]) == ("robust", "robustness")
    assert fork_node["parent_id"] == main["node_id"]
    assert fork_node["status"] == "good" and fork_node["estimate"]["n_used"] > 0
    assert fork_node["reason_code"] == f"sensitivity_of:{main['node_id']}"
    # the plan gives the fork the main program's population, so both fit the same rows
    assert forks[0]["program"]["population"] == plan_of(ws).hypotheses[0]["program"]["population"]
    assert nodes[main["node_id"]]["estimate"]["n_used"] == fork_node["estimate"]["n_used"]
    assert tree.research_tree(ws)["multiplicity"]["tests"] == 2  # the comparison is a test too
    assert fork_node["node_id"] not in {n["node_id"] for n in tree.tree_summary(ws)["kept"]}


def test_describe_reads_exploration_rows_only_and_leaves_out_small_cells(tmp_path):
    """Groups and a level's estimate come from the exploration part alone; a group or level under
    the minimum cell is left out and its size is in no number that leaves; an estimate read inside
    a level is stated as a limit of the tree (it has no p-value, so the adjusted p does not count
    it)."""
    from logos_tables.split import EXPLORATION

    from logos_execution import explore, tree
    from logos_execution.tools.describe import LEVEL_LIMIT
    from logos_execution.workspace import put

    built = world.build(tmp_path)
    inside = built.frame.loc[built.labels == EXPLORATION, "site"].value_counts()
    whole = built.frame["site"].value_counts()
    assert (inside < whole).all(), "control: the table has rows beyond the exploration part"
    smallest, largest = inside.idxmin(), inside.idxmax()
    # a minimum cell between the smallest and the next group makes the smallest a real small group
    floor = int(inside.sort_values().iloc[0]) + 1
    assert floor <= int(inside.sort_values().iloc[1]), "control: the groups differ in size"
    ctx, ws = world.prepared(built, settings={"min_cell": floor})
    put(ws, "row_mode", "explore")
    explore.start_tree(ctx, ws)
    by_site = world.call(ctx, ws, "describe", hypothesis_id="H1", by="site")
    assert "error" not in by_site, by_site
    groups = {g["label"]: g["n"] for g in by_site["table_one"]["groups"]}
    assert groups == {k: int(v) for k, v in inside.items() if k != smallest}  # exploration rows
    assert by_site["table_one"]["suppressed"] == 1
    assert by_site["rows_in_groups_shown"] == sum(groups.values())
    assert "rows" not in by_site  # no total beside the screened groups gives the left-out size
    level = world.call(
        ctx, ws, "describe", hypothesis_id="H1", view="level", by="site", level=largest
    )
    assert "error" not in level, level
    assert 0 < level["estimate"]["n_used"] <= int(inside[largest]), "exploration rows only"
    assert LEVEL_LIMIT in tree.state(ws)["limits"]
    small = world.call(
        ctx, ws, "describe", hypothesis_id="H1", view="level", by="site", level=smallest
    )
    assert "error" in small and "estimate" not in small


def test_a_table_with_no_exploration_rows_gives_the_tree_none(
    tmp_path,
):
    """With no exploration part (and no choice to explore all rows) the rows left are the test's,
    so the tree ends empty with a stated limit and a look reads nothing; with exploration rows it
    reads them."""
    from logos_execution import explore, tree
    from logos_execution.workspace import put

    for folder, split, reads in (
        ("none", {"reserve": 0, "exploration": 0}, False),
        ("some", {}, True),
    ):
        ctx, ws = world.prepared(world.build(tmp_path / folder, **split))
        put(ws, "row_mode", "explore")
        explore.start_tree(ctx, ws)
        found = tree.state(ws)
        assert bool(found["rows"]) is reads and (found["ended"] is None) is reads, found
        assert bool(found["limits"]) is not reads
        assert ("error" not in world.call(ctx, ws, "describe", hypothesis_id="H1")) is reads


@pytest.mark.parametrize("typed", [None, "1, 2, 3"])
def test_an_explore_round_sends_the_findings_the_researcher_chose_back_to_the_design_stage(
    tmp_path, typed
):
    """The Platform reads ``chosen_findings`` and the send-back at the top of records.json: the
    researcher's choice reaches them as data, every finding they typed included, and a round
    with no choice sends nothing back."""
    from logos_execution import explore, tree
    from logos_execution.tools.choose import KEY, TYPE, kept_nodes
    from logos_execution.workspace import put

    ctx, ws = world.prepared(world.build(tmp_path, masked=True))
    put(ws, "row_mode", "explore")
    explore.start_tree(ctx, ws)
    for hid in ("H1", "H2", "H3"):
        world.call(ctx, ws, "analyze", hypothesis_id=hid)
    assert "chosen_findings" not in explore.build_records(ws)  # control: nothing chosen yet
    offered = [n["node_id"] for n in kept_nodes(ws)]
    assert len(offered) >= 3 and tree.explore_round(ws), offered
    ctx.reply = ("researcher", "proposal" if typed is None else TYPE)
    ctx.said = typed or ""
    done = world.call(
        ctx, ws, "choose_findings", findings=offered[:1], reasons="It answers the plan's question."
    )
    assert done["chosen"], done
    records = explore.build_records(ws)
    expected = offered[:1] if typed is None else offered[:3]
    assert [f["node_id"] for f in records["chosen_findings"]] == expected
    assert records["next_step"]["target_stage_key"] == "experiment_design"
    assert ws.get(KEY)["chosen"]


def test_words_typed_at_the_finding_choice_reach_the_agent_and_choose_nothing(tmp_path):
    from logos_execution import explore, tree
    from logos_execution.tools.choose import KEY, TYPE, kept_nodes
    from logos_execution.workspace import put

    ctx, ws = world.prepared(world.build(tmp_path, masked=True))
    put(ws, "row_mode", "explore")
    explore.start_tree(ctx, ws)
    world.call(ctx, ws, "analyze", hypothesis_id="H1")
    offered = [n["node_id"] for n in kept_nodes(ws)]
    assert offered and tree.explore_round(ws)
    ctx.reply, ctx.said = ("researcher", TYPE), "Look at the zero rows first."
    heard = world.call(ctx, ws, "choose_findings", findings=offered[:1], reasons="a reason")
    assert heard["ok"] and heard["researcher_words"] == ctx.said and heard["chosen"] == []
    assert ws.get(KEY) is None  # nothing is recorded as a choice, so the Engineer asks again
    assert "chosen_findings" not in explore.build_records(ws)
    assert len(ctx.asked) == 1


_LIVE_RISKS = (
    "The proposal offers the n04 result even though it is a single own-code adjustment, so the "
    "claimed review-flag-adjusted finding could reflect that one specification rather than a "
    "result reproduced across independent or systematically varied nodes.",
    "The proposal offers the n05 result even though it is a single own-code adjustment; its large "
    "estimate could be specification-dependent, especially given the much smaller unadjusted "
    "estimate in n01.",
)
_LIVE_REASONS = (
    "The estimate changes dramatically with adjustment: the planned estimate is positive, but "
    "dropping age and plant nearly removes it ({{ref:n01.estimate}}); adding the review flag and "
    "tenure yields a much larger slope ({{ref:n02.estimate}}), and review flag alone also gives a "
    "large slope ({{ref:n05.estimate}})."
)


@pytest.mark.parametrize("reader", ["finds_a_risk", "budget_spent", "two_long_risks"])
def test_the_finding_choice_opens_with_the_readers_risk_and_a_failed_reader_never_blocks_it(
    tmp_path, monkeypatch, reader
):
    """A risk the reader confirmed is in the question the researcher answers, ahead of the
    options; a reader that dies (the run budget included) leaves a stated note and the question
    still opens."""
    from logos_contract.base import Severity
    from logos_engine.ask_text import split_background
    from logos_engine.budget import BudgetExhausted
    from logos_engine.harness import HarnessFinding, Verification

    from logos_execution import explore, quantity, tree
    from logos_execution.tools import choose
    from logos_execution.workspace import put

    risk = HarnessFinding(
        category="thin_support",
        severity=Severity.major,
        anchor="exploration.nodes",
        evidence="one node",
        failure_scenario="the sign rests on one adjustment",
        fix="",
    )
    risks = [risk]
    if reader == "two_long_risks":
        risks = [
            risk.model_copy(update={"failure_scenario": text, "category": "thin_support"})
            for text in _LIVE_RISKS
        ]

    class Reader:
        async def review(self, ctx, obj):
            if reader == "budget_spent":
                raise BudgetExhausted("spent")
            return risks

        async def verify(self, ctx, finding):
            return Verification.confirmed

    monkeypatch.setattr(choose, "object_guard", lambda *a, **k: Reader())
    ctx, ws = world.prepared(world.build(tmp_path))
    put(ws, "row_mode", "explore")
    explore.start_tree(ctx, ws)
    for hid in ("H1", "H2"):
        world.call(ctx, ws, "analyze", hypothesis_id=hid)
    offered = [n["node_id"] for n in choose.kept_nodes(ws)]
    ctx.reply = ("researcher", "proposal")
    long = reader == "two_long_risks"
    done = world.call(
        ctx,
        ws,
        "choose_findings",
        findings=offered[: 2 if long else 1],
        reasons=_LIVE_REASONS if long else "a reason",
    )
    assert done["chosen"], done
    assert len(ctx.asked) == 1
    question = ctx.asked[0]["question"]
    assert (risks[0].failure_scenario in question) is (reader != "budget_spent")
    if long:
        # the card is what the gate shows: it keeps the proposal and each node's quantity, and
        # every risk stays whole beside it
        shown, background = split_background(question)
        assert len(shown) <= 800, shown
        assert "Proposal: confirm" in shown
        offered_nodes = [n for n in tree.resolved(ws) if n["node_id"] in offered[:2]]
        assert len(offered_nodes) == 2 and all(
            quantity.brief(n["quantity"]) in shown for n in offered_nodes
        )
        assert all(text in background for text in _LIVE_RISKS)
        # a reference mark reaches the researcher as the value the tree computed (S1), and the
        # risks the card names travel whole beside it
        first = next(n for n in tree.resolved(ws) if n["node_id"] == "n01")
        assert "{{ref:" not in question
        assert f"{first['estimate']['value']:.3g}" in background
        carried = ctx.asked[0]["data"]["finding_choice"]
        assert [r["text"] for r in carried["risks"]] == list(_LIVE_RISKS)
        assert "{{ref:" not in carried["reasons"]
    stored = ws.get("review")
    assert bool(stored.get("failed")) is (reader == "budget_spent")
    assert bool(stored["known_risks"]) is (reader != "budget_spent")


@pytest.mark.parametrize(
    ("tried", "chosen", "status"),
    [(True, False, "partial"), (False, False, "blocked"), (True, True, None)],
)
def test_an_explore_round_that_confirms_nothing_ends_with_an_exploratory_result_package(
    tmp_path, tried, chosen, status
):
    """No finding chosen: the round hands over the result package the Platform asks for, every
    analysis exploratory, no lock and no verdict. A finding chosen: the package comes from the
    round that tests it, so none is made here."""
    import dataclasses

    from logos_contract.handoff_decisions import Decision, TimeReading
    from logos_engine.harness import Workspace, bound_workspace

    from logos_execution import assembly, tree
    from logos_execution.engine import ROUND_PRELUDE
    from logos_execution.tools.choose import kept_nodes

    grounded_order = Decision(
        id="column_time:severity#1",
        kind="column_time",
        subject="severity",
        value="before",
        status="standing",
        by="agent",
        stage="dataset",
        at="2026-12-01",
        reason="Severity was measured before the exposure.",
        evidence_refs=["passage:codebook"],
        time_reading=TimeReading(ref="passage:codebook", tier="before", agrees=True),
    ).model_dump(mode="json")
    built = world.build(tmp_path)
    plan = {**built.plan, "row_mode": "explore"}
    plan["decisions"] = [*(plan.get("decisions") or []), grounded_order]
    built = dataclasses.replace(built, plan=plan)
    ctx = world.StubCtx(built, [i for i in built.inputs() if i.ref.schema_id != names.LOCK], None)
    ws = Workspace(ctx)
    with bound_workspace(ws):
        for step in ROUND_PRELUDE:
            step(ctx, ws)
    assert tree.explore_round(ws) and ws.get("lock") is None
    if tried:
        for hid in ("H1", "H2"):
            world.call(ctx, ws, "analyze", hypothesis_id=hid)
    offered = [n["node_id"] for n in kept_nodes(ws)]
    assert bool(offered) is tried
    ctx.reply = ("researcher", "proposal" if chosen else "none")
    world.call(
        ctx, ws, "choose_findings", findings=offered[:1] if chosen else [], reasons="a reason"
    )
    assembly.assemble(ctx, ws, assembly.SessionEnd("done"))
    assert (names.RECORDS_FILE in ctx.files) and (names.BUNDLE_FILE in ctx.files)
    bundle = json.loads(ctx.files[names.BUNDLE_FILE])
    assert grounded_order in bundle["decisions"]
    assert (assembly.result_package.PACKAGE_FILE in ctx.files) is (status is not None)
    if status is None:
        return
    package = json.loads(ctx.files[assembly.result_package.PACKAGE_FILE])
    classes = {a["analysis_class"] for a in package["protocol"]["specification"]["analyses"]}
    classes |= {a["analysis_class"] for a in package["results"]["added_analyses"]}
    assert classes == {"exploratory"}
    assert package["protocol"]["lock"] is None
    assert not package["results"]["verdicts"]
    assert package["protocol"]["specification"]["classification"]["strategy"] == "exploratory"
    assert package["status"] == status
    assert bool(package["results"]["added_analyses"]) is tried
    assert any(n["estimate"] is not None for n in package["research_tree"]["nodes"]) is tried


async def test_the_bundle_publishes_one_finding_per_hypothesis_from_the_claim_and_the_records(
    tmp_path,
):
    """H2 is a plain result; H4 rests on the order of need that an agent stated, and moving it
    reads otherwise, so its claim is exploratory under adjustment_flips; H3 turns on the
    order of severity that nobody stated, so it holds both locked answers and the question whose
    reply selects one; H5 computes no estimate, so its claim is withheld with the reason."""
    script = full_script(("H1", "H2", "H3", "H4", "H5"))
    h, _, made = await start(tmp_path, ScriptedModel(script), masked=True)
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
    assert resting.claim == claims["H4"] == "exploratory"
    assert resting.codes[0] == "adjustment_flips" and resting.decisive is None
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


async def test_a_plan_that_does_not_match_its_lock_posts_nothing_and_ends_with_the_gap(tmp_path):
    script = [turn(("finish", {"reason": "done"}))]
    h, _, made = await start(tmp_path, ScriptedModel(script), tampered=True)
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


# -- the second computation of an approach written in free code ----------------------------------

#: The estimate each analysis code gives, on the exploration rows and on the confirmation rows.
CODE_VALUES = {"CODE_A": 0.41, "CODE_B": 0.41, "CODE_C": 0.55, "CODE_D": 0.41}
SECOND = rewrite.SYSTEM_PROMPT[:40]


class TwoAgents(ScriptedModel):
    """The Engineer's script as ever; the second agent follows ``second``, and its tools and
    messages are kept."""

    def __init__(self, script, second):
        super().__init__(script)
        self.second = second
        self.second_tools: list[set[str]] = []
        self.second_seen: list[str] = []

    def complete(self, messages, tools, **more):
        if not messages[0]["content"].startswith(SECOND):
            return super().complete(messages, tools, **more)
        self.second_tools.append({t["function"]["name"] for t in tools})
        self.second_seen.append(json.dumps(messages))
        position = sum(1 for m in messages if m["role"] == "assistant")
        calls = self.second[position] if position < len(self.second) else turn(("finish", {}))
        built = [
            ToolCall(f"second-{position}-{i}", n, json.dumps(a)) for i, (n, a) in enumerate(calls)
        ]
        return Reply(tool_calls=tuple(built), usage=Usage(10, 5))


def runner(h: EngineHarness):
    """The runner and the Platform's hold of a confirm result: an exploration run gives the
    estimate of the code, a confirm run puts its result into the envelope under the commit that
    names its code and gives the job a receipt."""

    def answer(job: JobRequest) -> JobResult:
        ask = job.bundle
        # an exploration run gives 0.07 for every code, so what it shows is not the sealed number
        value = 0.07 if ask.purpose == "explore" else CODE_VALUES[ask.code.split()[0]]
        estimate = BundleEstimate(
            value=value,
            ci_low=value - 0.1,
            ci_high=value + 0.1,
            ci90_low=value - 0.08,
            ci90_high=value + 0.08,
            n_used=300,
        )
        if ask.purpose == "search":
            found = BundleResult(
                n_rows=600,
                diagnostics=BundleDiagnostics(
                    outcome_cv_loss=1.0, converged=True, fold_failures=0, folds=5
                ),
            )
            return JobResult(status="done", runner_version="t", bundle=found)
        if ask.purpose == "explore":
            found = BundleResult(n_rows=600, estimate=estimate, support="stated_by_code")
            return JobResult(status="done", runner_version="t", bundle=found)
        digest = hashlib.sha256(ask.code.encode()).hexdigest()
        commit = next(
            e
            for e in h.platform.envelope.values()
            if e.kind == "commit"
            and e.result["code_sha256"] == digest
            and f"confirm:{e.entry_id}" not in h.platform.envelope
        )
        sealed = JobResult(
            status="done",
            runner_version="t",
            bundle=BundleResult(n_rows=300, estimate=estimate, support="stated_by_code"),
        ).model_dump(mode="json", by_alias=True)
        entry_id = f"confirm:{commit.entry_id}"
        received = h.platform.clock().strftime(TIME_FORMAT)
        h.platform.envelope[entry_id] = EnvelopeEntry(
            lock_id=commit.lock_id,
            spec_hash=commit.spec_hash,
            entry_id=entry_id,
            kind="confirmatory",
            job_id="confirm",
            finished_at=received,
            result=sealed,
            result_sha256=result_sha256(sealed),
        )
        h.platform.receipts[entry_id] = received
        receipt = EnvelopeReceipt(entry_id=entry_id, received_at=received)
        return JobResult(status="done", runner_version="t", receipt=receipt)

    return answer


def _first_agent(code: str) -> list:
    return [
        turn(("analyze", {"hypothesis_id": "H1", "code": code, "note": "a plain fit"})),
        turn(("run_locked", {"target": "H1-N1"})),
        turn(("request_unseal", {})),
        turn(("finish", {"reason": "done"})),
    ]


def _second_agent(code: str | None) -> list:
    tried = turn(("try_code", {"code": code or "CODE_D"}))
    if code is None:
        return [tried, turn(("finish", {"reason": "cannot", "note": "the code never ran"}))]
    return [
        tried,
        turn(("commit_code", {"code": code})),
        turn(("finish", {"reason": "committed", "note": "the direct reading"})),
    ]


@pytest.mark.parametrize(
    ("second_code", "computation", "cause", "mode"),
    [
        # two codes that give the same number agree
        ("CODE_B", "agreed", None, ""),
        # a second code that gives another number: the two computations differ
        ("CODE_C", "computations_differ", None, ""),
        # the second agent committed nothing: the result stays computed once, with the cause
        # (the control of the first row: the same run without a second result)
        (None, "computed_once", "second_agent_failed", ""),
        # the Platform refuses the second commit: computed once, with the Platform's code
        ("CODE_B", "computed_once", "second_agent_failed: the Platform refused", "cap"),
        # the second code is the first one: it is not independent, so it is computed once
        ("CODE_A", "computed_once", "same code as the first computation", "same"),
    ],
)
async def test_a_free_code_result_is_compared_with_an_independent_rewrite_after_the_unseal(
    tmp_path, second_code, computation, cause, mode
):
    script = _second_agent(second_code)
    if mode == "cap":
        script[-1] = turn(("finish", {"reason": "cannot", "note": "the commit was refused"}))
    model = TwoAgents(_first_agent("CODE_A"), script)
    h, model, made = await start(tmp_path, model)
    h.platform.job_handler = runner(h)
    if mode == "cap":
        post = h.platform._envelope

        def capped(request):
            if json.loads(request.content)["entry_id"].endswith("-S5"):
                return h.platform._refuse("COMMIT_CAP", "The lock holds the most commits.")
            return post(request)

        h.platform._envelope = capped
    async with h:
        state = await drive(h, made, params={"dataset": {"dataset_version_id": "dsv-1"}})
        assert state["phase"] == "published", state
        (kept,) = _saved(tmp_path / "runs", "search")[-1:]
        assert kept["commits"], kept
        (commit,) = kept["commits"]
        found, record = search.second_computation_of(commit)
        assert found == computation, commit
        if cause is None:
            assert record["method"] == "independent_agent_same_model"
            assert {f["status"] for f in record["fields"]} == (
                {"match"} if computation == "agreed" else {"match", "mismatch"}
            )
        else:
            assert record["status"] == "unproven" and record["reason"].startswith(cause)
            assert mode != "cap" or "COMMIT_CAP" in record["reason"]
        if second_code is not None and mode != "cap":
            # both sealed results were named at the unseal, the second agent's with the first's
            released = {e.entry_id for e in h.platform.unseal_log[0].entries}
            assert {"confirm:commit:H1-N1", "confirm:commit:H1-N1-S5"} <= released
        # S2: the second agent was offered its own two tools and no other, and nothing it was
        # shown holds the first code, its hash or a sealed number
        assert model.second_tools and all(
            t == {"try_code", "commit_code", "finish"} for t in model.second_tools
        )
        first = hashlib.sha256(b"CODE_A").hexdigest()
        sealed = {
            repr(e.result["bundle"]["estimate"]["value"])
            for e in h.platform.envelope.values()
            if e.entry_id.startswith("confirm:")
        }
        shown = "\n".join(model.second_seen)
        if mode != "same":  # the second agent wrote the first code's text itself
            assert "CODE_A" not in shown and first not in shown
        assert not [n for n in sealed if _holds_number(shown, n)], sealed
        # the controls of those checks: the Engineer's own messages do hold what it wrote, and
        # the second agent was shown the exploration estimate its tool returned
        assert "CODE_A" in "\n".join(model.seen)
        assert _holds_number(shown, "0.07")

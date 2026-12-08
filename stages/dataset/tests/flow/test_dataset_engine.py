"""The dataset engine end to end on the harness: two small survey files with known flaws, a scripted
model and a scripted researcher."""

from __future__ import annotations

import copy
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

import pytest
from logos_contract import EXTRA_SOURCES_PARAM, PLATFORM_DATASET
from logos_contract.artifacts import DataCard
from logos_contract.artifacts.discovery import (
    Candidate,
    CandidateFile,
    Candidates,
    Concept,
    SearchBrief,
)
from logos_contract.handoff import DatasetSnapshot
from logos_engine.agent import Reply, ToolCall, Usage
from logos_engine.decisions import in_force
from logos_engine.provider import ProviderUnavailable
from logos_engine.testing import EngineHarness, RepairScript

from logos_dataset.confirmations import TIME_ACCEPT
from logos_dataset.engine import build_spec
from logos_dataset.screen import finding_id
from tests.fakes import case_params
from tests.fixtures import pair
from tests.support import runner_jobs

POLICY = {"presets": {"dataset": "autopilot"}, "presence": "present"}
SETTINGS = {"split_effect_size": 0.5}  # the small files still leave a confirmation part
VALIDATION_ARTIFACT = "in-validation"

MAP = {
    "question": "How does the work setting relate to job satisfaction among employed developers?",
    "requirements": [
        {
            "label": "employed",
            "kind": "population",
            "columns": ["Employment"],
            "levels": ["Employed"],
            "coverage": "exact",
        },
        {
            "label": "work setting",
            "kind": "exposure",
            "columns": ["RemoteWork"],
            "coverage": "exact",
        },
        {"label": "satisfaction", "kind": "outcome", "columns": ["JobSat"], "coverage": "exact"},
        {"label": "experience", "kind": "covariate", "columns": ["WorkExp"], "coverage": "exact"},
    ],
}
MODEL = "model"
WORKEXP_REASON = "Years of work accumulate before the present work setting is chosen."
#: The researcher's typed exception on the timing card: every other time shown is accepted.
CARD_EXCEPTION = "WorkExp: unknown"


def row(column: str, **fields: Any) -> dict[str, Any]:
    return {"column": column, **fields}


def write_rows(*rows: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    return ("set_dictionary_row", {"rows": list(rows)})


def check(kind: str, columns: list[str], **params: Any) -> dict[str, Any]:
    return {"kind": kind, "columns": columns, "params": params, "source_mark": MODEL}


def write_checks(*checks: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    return ("propose_check", {"checks": list(checks)})


# contract item -> for each repair task of that item, the tool calls of each turn
SCRIPT: dict[str, list[list[list[tuple[str, dict[str, Any]]]]]] = {
    # code describes the columns and the researcher confirms the key on the card, so the dictionary
    # item is green before any task: the agent corrects the rows and proposes the join in the
    # first task that runs
    "gap_readings": [
        [
            [
                ("propose_join", {"left": "primary", "right": "validation", "key": "ResponseId"}),
                write_rows(
                    row("RemoteWork", time_axis="before"),
                    row("WorkExp", time_axis="before", reason=WORKEXP_REASON),
                    row("Employment", time_axis="before"),
                    row("JobSat", time_axis="after"),
                    row("YearsCode", time_axis="before"),
                    row("Bonus", time_axis="unknown"),
                    row("Education", time_axis="before"),
                    row("Pay", time_axis="unknown", min=1000, max=1_000_000, rule_source=MODEL),
                ),
                (
                    "explain_finding",
                    {
                        "finding": finding_id(
                            "gated_missing", ["RemoteWork", "Employment"], "gated_share"
                        ),
                        "explanation": "RemoteWork is empty when Employment is Not employed, "
                        "probably because it asks only people with a job.",
                    },
                ),
            ]
        ]
    ],
    "question_map": [
        [
            [("map_question", MAP)],
            [("ask_population", {})],
            [("define_outcome", {"column": "JobSat"})],
        ]
    ],
    "data_checks": [
        [
            [
                write_checks(
                    check("not_greater", ["WorkExp", "YearsCode"]),
                    check("range", ["JobSat"], min=1, max=10),
                    check("range", ["WorkExp"], min=0, max=60),
                    check("levels", ["RemoteWork"], allowed=pair.SETTINGS),
                    check("levels", ["Employment"], allowed=["Employed", "Not employed"]),
                )
            ]
        ]
    ],
    "harmonisation": [
        [
            [
                (
                    "harmonise_pair",
                    {"primary_column": "RemoteWork", "validation_column": "WorkSetting"},
                ),
                ("harmonise_pair", {"primary_column": "JobSat", "validation_column": "JobSat"}),
                ("harmonise_pair", {"primary_column": "WorkExp", "validation_column": "WorkExp"}),
                (
                    "harmonise_pair",
                    {
                        "primary_column": "Employment",
                        "note": "the 2026 file does not ask about employment",
                    },
                ),
            ]
        ]
    ],
    # the agent puts the two questions that only the researcher can answer: when each column was
    # recorded, and where the data came from
    "confirmations": [[[("confirm_timing", {})], [("confirm_provenance", {})]]],
    "fitness": [
        [
            [
                (
                    "set_source_attributes",
                    {
                        "measurement": "self_report",
                        "design": "cross_section",
                        "sampling": "self_selected",
                        "larger_set": "all developers who answer the survey",
                        "represents": "no",
                        "source": MODEL,
                    },
                )
            ],
            [("accept_fitness", {})],
        ]
    ],
}


class ScriptedModel:
    """One model for both roles. A repair task follows ``SCRIPT``; a structured call (the tools it
    is given include ``submit``) is answered from the prompt it is shown; the independent review
    answers ``review`` (no findings unless a test sets some)."""

    max_tokens = 1

    def __init__(self, script: dict[str, Any] = SCRIPT) -> None:
        self.script = script
        self._ids = 0
        self.repair = RepairScript(script)
        self.structured: Counter[str] = Counter()
        self.repair_tasks = 0  # the agent turns of the repair tasks
        self.seen: list[str] = []
        self.review: dict[str, Any] | None = {"findings": []}  # None: an answer nobody can read
        self.rounds: list[
            dict[str, Any]
        ] = []  # the answer of review round n, when a test sets them
        self.reviewed: list[str] = []
        self.fixes: list[str] = []  # the tasks the review's repair agent was given
        self.fix_steps: list[list[tuple[str, dict[str, Any]]]] = []  # its tool calls by turn

    def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], **_: Any):
        self.seen.append(json.dumps(messages))
        if "an independent reviewer" in messages[0]["content"]:
            self.reviewed.append(messages[1]["content"])
            if self.rounds:
                answer = self.rounds[min(len(self.reviewed), len(self.rounds)) - 1]
            else:
                answer = self.review
            content = "not json" if answer is None else json.dumps(answer)
            if tools and answer is not None:  # a review that may read answers by calling finish
                return Reply(tool_calls=[ToolCall("r", "finish", content)], usage=Usage(10, 5))
            return Reply(content=content, usage=Usage(10, 5))
        if messages[1]["content"].startswith("An independent review found"):
            if not any(m["role"] == "assistant" for m in messages):
                self.fixes.append(messages[1]["content"])
            turn = sum(1 for m in messages if m["role"] == "assistant")
            steps = (
                self.fix_steps[turn] if turn < len(self.fix_steps) else [("finish", {"note": "x"})]
            )
            return self._reply(*steps)
        names = {t.get("function", t)["name"] for t in tools}
        if "submit" in names:
            return self._reply(("submit", self._answer(messages)))
        return self._reply(*self._repair(messages))

    def _reply(self, *calls: tuple[str, dict[str, Any]]) -> Reply:
        built = []
        for name, args in calls:
            self._ids += 1
            built.append(ToolCall(f"call-{self._ids}", name, json.dumps(args)))
        return Reply(tool_calls=tuple(built), usage=Usage(10, 5))

    def _repair(self, messages: list[dict[str, Any]]) -> list[tuple[str, dict[str, Any]]]:
        self.repair_tasks += 1
        return self.repair.turn(messages)

    def _answer(self, messages: list[dict[str, Any]]) -> dict[str, Any]:
        system, user = messages[0]["content"], messages[1]["content"]
        if "dataset-level fields" in system:
            self.structured["dataset"] += 1
            return {"unit_of_observation": "one survey respondent"}
        if "what a data finding means for their research question" in system:
            self.structured["consequences"] += 1
            framed = user.split("Findings: ", 1)[1].strip()
            shown = json.loads(framed.split("\n", 1)[1].rsplit("\n", 1)[0])
            return {
                "consequences": [
                    {"finding": f["finding"], "text": "This matters for your question."}
                    for f in shown
                ]
            }
        if "link a researcher's question to the columns" in system:
            self.structured["map"] += 1
            return {"requirements": self.script.get("map_draft", MAP["requirements"])}
        assert "complete the data card of a research dataset" in system
        self.structured["describe"] += 1
        framed = user.split("Variables:\n", 1)[1].strip()
        shown = json.loads(framed.split("\n", 1)[1].rsplit("\n", 1)[0])  # between the marks
        return {
            "variables": [
                {
                    "name": v["name"],
                    "description": f"What {v['name']} holds",
                    "concept": "a concept",
                    **({"unit": f"unit of {v['name']}"} if v["type"] == "numeric" else {}),
                }
                for v in shown
            ]
        }


# -- the runs -------------------------------------------------------------------------------------


async def start(
    tmp_path: Path, script: dict[str, Any] = SCRIPT
) -> tuple[EngineHarness, ScriptedModel]:
    model = ScriptedModel(script)
    h = EngineHarness(
        build_spec(),
        tmp_path / "runs",
        client_factory=lambda role, _config, _usage, _settings: model,
        settings=SETTINGS,
    )
    return await h.start(), model


def create_inputs(h: EngineHarness) -> dict[str, Any]:
    primary = h.platform.add_input(PLATFORM_DATASET, pair.primary_csv(), "in-primary")
    validation = h.platform.add_input(PLATFORM_DATASET, pair.validation_csv(), VALIDATION_ARTIFACT)
    params = {
        **case_params(
            MAP["question"],
            kind="explain",
            intent="Understand what drives developer satisfaction",
        ),
        "dataset": {
            "original_filename": "survey_2025.csv",
            "name": "Developer survey 2025",
            "dataset_version_id": "dv-1",
        },
        EXTRA_SOURCES_PARAM: [
            {
                "artifact_id": VALIDATION_ARTIFACT,
                "role": "validation",
                "filename": "survey_2026.csv",
                "licence": "ODbL-1.0",
            }
        ],
    }
    return {"params": params, "artifacts": [primary, validation]}


async def drive(
    h: EngineHarness, inputs: dict[str, Any] | None = None
) -> tuple[dict[str, Any], int]:
    """Answer every question the run asks with approve, or with the recommended option when code
    made the options, until the run ends; its last state and the number of questions. On the card
    of when each column was recorded the researcher accepts every time but WorkExp's, which they
    say they cannot tell (``CARD_EXCEPTION``)."""
    run = await h.create("light", inputs=inputs or create_inputs(h), permission_policy=POLICY)
    asked = 0
    for _ in range(600):
        state = await h.state(run)
        if state["phase"] in ("published", "failed", "cancelled"):
            break
        if state["phase"] == "awaiting_researcher":
            gate = state["open_gate"]
            ids = [o["option_id"] for o in gate["options"]]
            chosen = "approve" if "approve" in ids else gate["default_option_id"]
            typed = {"option_id": "other", "text": CARD_EXCEPTION} if TIME_ACCEPT in ids else {}
            answered = await h.answer(
                run, gate["gate_id"], action="answer", **({"option_id": chosen} | typed)
            )
            assert answered.status_code == 200, answered.text
            asked += 1
        await _tick()
    else:
        pytest.fail("the run did not end")
    if state["phase"] == "published":
        await h.wait_delivered(run)
    return state, asked


async def run_to_end(h: EngineHarness, inputs: dict[str, Any] | None = None) -> int:
    """``drive`` for a run that must publish; the number of questions."""
    state, asked = await drive(h, inputs)
    assert state["phase"] == "published", state
    return asked


async def _tick() -> None:
    import asyncio

    await asyncio.sleep(0.02)


def uploaded(h: EngineHarness) -> dict[str, tuple[Any, bytes]]:
    return {m.filename: (m, c) for m, c in h.platform.artifacts.values()}


def last_states(h: EngineHarness) -> dict[str, str]:
    return {e.payload["key"]: e.payload["state"] for e in h.platform.of_type("dataset.item")}


_standard_run: tuple[EngineHarness, ScriptedModel, int] | None = None


async def flow(tmp_path: Path, fresh: bool = False) -> tuple[EngineHarness, ScriptedModel, int]:
    """The standard run, finished. It runs once per process and each caller reads its own copy of
    what the platform and the model received; with ``fresh`` it is a run of its own."""
    global _standard_run
    if fresh or _standard_run is None:
        h, model = await start(tmp_path)
        async with h:
            asked = await run_to_end(h)
        if fresh:
            return h, model, asked
        _standard_run = (h, model, asked)
    h, model, asked = _standard_run
    own = copy.copy(h)
    own.platform = copy.deepcopy(h.platform)
    return own, copy.deepcopy(model), asked


@pytest.mark.parametrize("review_enabled", [True, False])
async def test_an_incomplete_audit_leaves_a_gap_and_publishes_the_snapshot(
    tmp_path, review_enabled
):
    class UnavailableAuditor(ScriptedModel):
        def complete(self, messages, tools, **kwargs):
            if "an independent reviewer" in messages[0]["content"]:
                if any(message["role"] == "tool" for message in messages):
                    raise ProviderUnavailable("temporary outage")
                return Reply(
                    tool_calls=[ToolCall("r", "read_record", '{"name":"profile"}')],
                    usage=Usage(10, 5),
                )
            return super().complete(messages, tools, **kwargs)

    model = UnavailableAuditor()
    harness = EngineHarness(
        build_spec(),
        tmp_path / "runs",
        client_factory=lambda role, _config, _usage, _settings: model,
        settings=SETTINGS | {"review_enabled": review_enabled},
    )
    async with harness:
        await run_to_end(harness)
    files = uploaded(harness)
    _, body = files["dataset_snapshot.json"]
    snapshot = DatasetSnapshot.model_validate_json(body)
    assert snapshot.split is not None
    assert snapshot.dataset_review.review_complete is False
    if review_enabled:
        assert snapshot.dataset_review.gaps["the Data Auditor"]
        assert harness.platform.of_type("dataset.review")[-1].payload["review_complete"] is False
    else:
        assert snapshot.dataset_review.gaps["Dataset"]
    assert files["data_card.json"][0].metadata["review_complete"] is False


async def test_the_run_turns_every_item_green_and_publishes_a_snapshot(tmp_path):
    h, model, asked = await flow(tmp_path)
    files = uploaded(h)
    assert set(files) == {
        "data_card.json",
        "data_card.md",
        "data_card_flow.svg",
        "dataset_snapshot.json",
        "story.json",
        # the stage's review, published for the Platform and the PI
        "review_findings.json",
        "reviewed.json",
    }
    meta, body = files["data_card.json"]
    assert meta.primary and meta.schema_id == "dataset.data_card/v1"
    assert meta.metadata["gaps"] == []
    assert h.platform.of_type("dataset.review")[-1].payload["review_complete"] is True
    states = last_states(h)
    assert states.pop("gap_search") == "not_applicable"  # every requirement has a column
    assert states.pop("method_notes") == "not_applicable"  # no documentation was read
    assert states.pop("label_groups") == "not_applicable"  # no column lists many labels
    assert states.pop("order_encodings") == "not_applicable"  # no column has ordered labels
    assert states.pop("question_variants") == "not_applicable"  # most rows answer
    assert states.pop("research_leads") == "not_applicable"  # a closed case hands over none
    assert states.pop("confirmations") == "green"  # no question left unasked
    assert len(states) == 12 and set(states.values()) == {"green"}, states
    card = DataCard.model_validate(json.loads(body))
    assert card.split is not None and card.n_rows == pair.PRIMARY_ROWS
    snapshot = DatasetSnapshot.model_validate(json.loads(files["dataset_snapshot.json"][1]))
    assert files["dataset_snapshot.json"][0].schema_id == "dataset.snapshot/v1"
    checks = {c["check_id"]: c for c in snapshot.ida_summary["checks"]}
    # a check that ran and hit nothing is none_found, apart from one that hit something (positive
    # control) and one that did not apply, which carries its reason
    assert checks["missing_pattern"]["result"] == "none_found"
    hit = checks["missing_model"]
    assert (hit["result"], hit["n_findings"]) == ("found", 1)
    assert (checks["little_mcar"]["result"], checks["little_mcar"]["reason"]) == (
        "not_applicable",
        "no_missing_pattern; not_read",
    )
    card_lines = files["data_card.md"][1].decode("utf-8").splitlines()
    assert any(line.startswith("- Verdict: usable, with limits") for line in card_lines)
    section = card_lines[card_lines.index("## Limits of the table") + 2 :]
    reasons = [x.removeprefix("- ") for x in section[: section.index("")]]
    assert snapshot.table_limits == reasons and len(reasons) == 6
    # the scripted researcher approves the outcome gate, which confirms the outcome and the exposure
    # together, so no "the assistant read this; you have not confirmed it" limit is left
    assert reasons == [
        # the limits of this question come first
        # WorkExp is YearsCode minus one in most rows of the fixture: a true near-copy
        "these columns move almost together: YearsCode and WorkExp; one may be derived from the "
        "other or recorded after it, so it may be leakage; check how each is made before you use "
        "both",
        # the outcome of the fixture is a whole-number scale that no file or codebook describes
        "JobSat holds whole numbers, read as an ordered scale: the file alone cannot show that "
        "they are ordered and not codes of a nominal scale, so confirm the measure before you use "
        "it",
        # code asks who the question is about and the researcher answers, so that is no limit
        # then what every question on this source carries
        "self-reported answers",
        "one cross-section",
        "self-selected sample",
        # the scripted researcher confirms the provenance question code asks in the first pass,
        # which confirms the stated source: no "not confirmed" limit
        # WorkExp holds 0 in the fixture and nobody read those 0s: a record, asked of no one
        "WorkExp: the 0s of this column were not assessed: no reading of whether they are real "
        "values or stand for a measure nobody took is recorded",
    ]
    assert snapshot.source_roles == {"primary": "primary", "validation": "validation"}
    assert snapshot.split["kind"] == "three_way" and len(snapshot.split["mask_digest"]) == 64
    validation = next(s for s in snapshot.sources if s["role"] == "validation")
    pairs = validation["harmonisation"]["pairs"]
    paired = {p["primary_column"]: p["validation_column"] for p in pairs}
    assert paired["RemoteWork"] == "WorkSetting"
    assert [a["column"] for a in validation["harmonisation"]["absent"]] == ["Employment"]
    assert "harmonisation" not in next(s for s in snapshot.sources if s["role"] == "primary")
    assert (model.structured["describe"], model.structured["dataset"]) == (1, 1)
    # the key meaning, the outcome, who the question is about and the card of when each column
    # was recorded, and where the data came from (code asks it in the first pass); the refused
    # join asked nothing
    assert asked == 5


async def test_the_snapshot_carries_each_decision_and_fills_its_fields_from_them(tmp_path):
    h, _, _ = await flow(tmp_path)
    snapshot = DatasetSnapshot.model_validate(json.loads(uploaded(h)["dataset_snapshot.json"][1]))
    records = snapshot.decisions
    assert records and {r.stage for r in records} == {"dataset"}

    def chain(kind: str, subject: str) -> list[Any]:
        return [r for r in records if (r.kind, r.subject) == (kind, subject)]

    # the researcher answered what the key means: their record is in force, the earlier reading
    # is kept beside it, overruled when they gave another meaning
    *earlier, answered = chain("column_meaning", "ResponseId")
    assert (answered.by, answered.status) == ("researcher", "confirmed")
    assert earlier and all(
        r.status == ("overruled" if r.value != answered.value else r.status) for r in earlier
    )
    assert all(r.overruled_by == answered.id for r in earlier if r.status == "overruled")
    meaning = next(r for r in snapshot.dictionary if r["column"] == "ResponseId")
    assert meaning["meaning"] == answered.value and meaning["origin"]["meaning"] == "researcher"
    # a tier the agent argues with no passage behind it, which the researcher could not date on
    # the card, stays a proposal in force, with its reason kept
    stated = in_force(records, "column_time", "WorkExp")
    assert (stated.value, stated.by, stated.status, stated.reason) == (
        "before",
        "agent",
        "proposed",
        WORKEXP_REASON,
    )
    # control: a tier the researcher accepted on the card is theirs, the agent's guess kept
    accepted = in_force(records, "column_time", "JobSat")
    assert (accepted.value, accepted.by, accepted.status) == ("after", "researcher", "confirmed")
    guessed = {(r.value, r.by, r.status) for r in chain("column_time", "JobSat")}
    assert ("after", "agent", "proposed") in guessed
    # the timeline is the record in force of each tier
    assert snapshot.timeline is not None
    for column, claim in snapshot.timeline.columns.items():
        held = in_force(records, "column_time", column)
        assert claim.value == (held.value if held and held.value != "unknown" else None), column
    # the researcher said who the question is about: the agent's population row is overruled,
    # kept, and the map's row is the researcher's record
    mapped, replaced = chain("question_column", "population:employed")
    assert (mapped.status, mapped.overruled_by) == ("overruled", replaced.id)
    assert (replaced.by, replaced.status, replaced.value) == ("researcher", "confirmed", None)
    (said,) = chain("question_column", "population:who the question is about")
    (row,) = [r for r in snapshot.question_map if r["kind"] == "population"]
    assert {"column": row["column"], "coverage": row["coverage"]} == said.value
    assert (row["coverage_by"], said.status) == ("researcher", "confirmed")


def finding(severity: str, anchor: str, evidence: str) -> dict[str, str]:
    return {
        "category": "provenance",
        "severity": severity,
        "anchor": anchor,
        "evidence": evidence,
        "failure_scenario": "the meaning has no source in the files",
        "fix": "state where the meaning comes from",
    }


async def test_no_free_text_value_reaches_a_prompt_an_upload_or_the_run_folder(tmp_path):
    h, model, _ = await flow(tmp_path)
    stored = [
        p.read_bytes() for p in (h.runs_root).rglob("*") if p.is_file() and p.suffix != ".parquet"
    ]
    uploads = [c for _, c in h.platform.artifacts.values()]
    everything = b" ".join(uploads + stored + [m.encode() for m in model.seen])
    assert model.seen and b"about topic" not in everything


# -- public data ----------------------------------------------------------------------------------


IMPORT_REASON = "Developer survey C1 on Zenodo: it measures work setting and satisfaction"
#: A run without data: it searches, imports the first candidate, then goes on as with an upload.
PUBLIC_SCRIPT = {
    **SCRIPT,
    "sources": [
        [
            [("search_public_data", {"reason": "no_dataset"})],
            [("import_public_dataset", {"candidate_id": "C1", "reason": IMPORT_REASON})],
        ]
    ],
}


def candidate(cid: str, *, access: str = "open", license: str = "CC-BY-4.0") -> Candidate:
    is_open = access == "open"
    return Candidate(
        candidate_id=cid,
        source="zenodo",
        repository="Zenodo",
        record_id=f"r-{cid}",
        doi=f"10.5281/zenodo.{cid}",
        title=f"Developer survey {cid}",
        source_url=f"https://zenodo.org/records/{cid}",
        access=access,
        access_note=None if is_open else "needs a signed agreement",
        license=license,
        file=CandidateFile(
            url=f"https://zenodo.org/files/{cid}.csv", filename="s.csv", format="csv"
        )
        if is_open
        else None,
        fit="strong",
        why="it measures the work setting and job satisfaction",
    )


class Search:
    """``discover`` without the network: it answers every search with ``found`` and keeps what it
    was asked."""

    def __init__(self, *found: Candidate) -> None:
        self.found = list(found)
        self.asked: list[dict[str, Any]] = []

    def __call__(self, _ctx: Any, problem: dict[str, Any], **options: Any) -> Candidates:
        self.asked.append({"problem": problem, **options})
        brief = SearchBrief(
            concepts=[Concept(name="work setting", synonyms=["remote work"])],
            queries=["developer survey remote work"],
        )
        return Candidates(purpose=options["purpose"], brief=brief, candidates=self.found)


def no_data(h: EngineHarness) -> dict[str, Any]:
    """A run that came without a dataset; C1's file is what the Platform downloads for it."""
    h.platform.importable["https://zenodo.org/files/C1.csv"] = pair.primary_csv()
    question = MAP["question"]
    params = case_params(question, kind="explain", intent="Understand developer satisfaction")
    return {"params": params, "artifacts": []}


async def public_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, search: Search, script: dict[str, Any]
) -> tuple[EngineHarness, dict[str, Any], int]:
    monkeypatch.setattr("logos_dataset.tools.public.discover", search)
    h, _ = await start(tmp_path, script)
    async with h:
        state, asked = await drive(h, no_data(h))
    return h, state, asked


@pytest.mark.parametrize(
    ("licence", "confirmed"),
    [
        ("CC-BY-4.0", False),
        # Terms the Platform does not recognise: the researcher's approval confirms them.
        ("Licence of the Institute of Things", True),
    ],
)
async def test_a_public_import_is_a_question_to_the_present_researcher_whatever_the_licence(
    tmp_path, monkeypatch, licence, confirmed
):
    search = Search(candidate("C1", license=licence))
    h, state, asked = await public_run(tmp_path, monkeypatch, search, PUBLIC_SCRIPT)
    assert state["phase"] == "published", state
    (imported,) = [
        e.payload
        for e in h.platform.of_type("dataset.action")
        if e.payload["action"] == "dataset.import_public_data"
    ]
    assert (imported["level"], imported["outcome"]) == ("must_ask", "done")
    assert asked >= 1  # the researcher approved it
    assert [body["licence_confirmed"] for body in h.platform.imports] == [confirmed]
    assert [event.payload for event in h.platform.of_type("dataset.public_search")] == [
        {"search_id": "S1", "outcome": "started"},
        {"search_id": "S1", "outcome": "completed", "candidate_count": 1},
    ]
    assert [event.payload for event in h.platform.of_type("dataset.public_import")] == [
        {"candidate_id": "C1", "search_id": "S1", "outcome": "completed"},
    ]


# -- a dataset on the researcher's machine --------------------------------------------------------


def local_inputs(h: EngineHarness, folder: Path) -> dict[str, Any]:
    """The pair, with the primary file kept "on the researcher's machine": a runner reads it."""
    folder.mkdir(parents=True, exist_ok=True)
    held = folder / "survey_2025.csv"
    held.write_bytes(pair.primary_csv())
    h.platform.job_handler = runner_jobs(held)
    inputs = create_inputs(h)
    inputs["artifacts"] = [
        a for a in inputs["artifacts"] if a["artifact_id"] == VALIDATION_ARTIFACT
    ]
    inputs["params"]["dataset"] |= {
        "storage": "local",
        "sha256": hashlib.sha256(held.read_bytes()).hexdigest(),
    }
    return inputs


async def test_a_local_dataset_runs_to_the_same_snapshot_with_only_jobs(tmp_path):
    held, _, _ = await flow(tmp_path / "platform")
    h, _ = await start(tmp_path / "local")
    async with h:
        await run_to_end(h, local_inputs(h, tmp_path / "machine"))
    assert {j.kind for j in h.platform.jobs} == {"profile", "table"}
    assert all(j.dataset_version_id == "dv-1" for j in h.platform.jobs)
    one, two = (json.loads(uploaded(x)["dataset_snapshot.json"][1]) for x in (held, h))
    (source,) = [s for s in two["sources"] if s["id"] == "primary"]
    assert source["location"] == "local"
    for snapshot in (one, two):
        snapshot["sources"] = [
            {k: v for k, v in s.items() if k != "location"} for s in snapshot["sources"]
        ]
    assert two == one
    stored = [p.name for p in h.runs_root.rglob("*.parquet")]
    assert stored == ["tables.validation.parquet"]  # the primary table never reached the engine

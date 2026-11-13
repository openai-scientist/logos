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
    DataSuggestions,
    SearchBrief,
)
from logos_contract.handoff import DatasetSnapshot
from logos_engine.agent import Reply, ToolCall, Usage
from logos_engine.testing import EngineHarness, RepairScript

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
    # code describes the columns before this task, so its first task already turns the item green:
    # the agent corrects the rows, asks the researcher and proposes the join in one turn
    "dictionary": [
        [
            [
                ("confirm_key_meaning", {"column": "ResponseId"}),
                ("propose_join", {"left": "primary", "right": "validation", "key": "ResponseId"}),
                write_rows(
                    row("RemoteWork", time_axis="before"),
                    row("WorkExp", time_axis="before"),
                    row("Employment", time_axis="before"),
                    row("JobSat", time_axis="after"),
                    row("YearsCode", time_axis="before"),
                    row("Bonus", time_axis="unknown"),
                    row("Education", time_axis="before"),
                    row("Pay", time_axis="unknown", min=1000, max=1_000_000, rule_source=MODEL),
                ),
            ],
        ],
    ],
    "gap_readings": [
        [
            [
                (
                    "explain_finding",
                    {
                        "finding": finding_id(
                            "gated_missing", ["RemoteWork", "Employment"], "gated_share"
                        ),
                        "explanation": "RemoteWork is empty when Employment is Not employed, "
                        "probably because it asks only people with a job.",
                    },
                )
            ]
        ]
    ],
    "question_map": [[[("map_question", MAP)], [("define_outcome", {"column": "JobSat"})]]],
    # three searches spend the budget of the investigation; code keeps the leads
    "investigation": [
        [
            [
                ("investigate", {"target": "YearsCode"}),
                ("investigate", {"target": "Pay"}),
                ("investigate", {"target": "JobSat"}),
            ]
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
    made the options, until the run ends; its last state and the number of questions."""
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
            answered = await h.answer(run, gate["gate_id"], action="answer", option_id=chosen)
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
    states = last_states(h)
    assert states.pop("gap_search") == "not_applicable"  # every requirement has a column
    assert states.pop("method_notes") == "not_applicable"  # no documentation was read
    assert states.pop("label_groups") == "not_applicable"  # no column lists many labels
    assert states.pop("order_encodings") == "not_applicable"  # no column has ordered labels
    assert states.pop("investigation") == "green"
    assert states.pop("question_variants") == "not_applicable"  # most rows answer
    assert len(states) == 12 and set(states.values()) == {"green"}, states
    card = DataCard.model_validate(json.loads(body))
    assert card.split is not None and card.n_rows == pair.PRIMARY_ROWS
    snapshot = DatasetSnapshot.model_validate(json.loads(files["dataset_snapshot.json"][1]))
    assert files["dataset_snapshot.json"][0].schema_id == "dataset.snapshot/v1"
    card_lines = files["data_card.md"][1].decode("utf-8").splitlines()
    assert any(line.startswith("- Verdict: usable, with limits") for line in card_lines)
    section = card_lines[card_lines.index("## Limits of the table") + 2 :]
    reasons = [x.removeprefix("- ") for x in section[: section.index("")]]
    assert snapshot.table_limits == reasons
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
        # the scripted model maps the question and no researcher confirms the columns it names
        "the model reads that RemoteWork measures the exposure, and JobSat measures the outcome; "
        "the researcher has not confirmed it",
        # code asks who the question is about and the researcher answers, so that is no limit
        # then what every question on this source carries
        "self-reported answers",
        "one cross-section",
        "self-selected sample",
        # the scripted run states the source and no researcher confirms it
        "how the source was collected and sampled is stated but not confirmed by the researcher, "
        "so a statement that would lift a limit does not",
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
    # the key meaning, the outcome and who the question is about; the refused join asked nothing
    assert asked == 3


async def test_a_validation_file_sent_without_a_licence_does_not_stop_the_work_on_the_primary(
    tmp_path,
):
    h, _ = await start(tmp_path)
    async with h:
        inputs = create_inputs(h)
        for extra in inputs["params"][EXTRA_SOURCES_PARAM]:
            del extra["licence"]  # the Platform sends none
        asked = await run_to_end(h, inputs)
    files = uploaded(h)
    states = last_states(h)
    assert states.pop("gap_search") == "not_applicable"
    assert states.pop("method_notes") == "not_applicable"  # no documentation was read
    assert states.pop("label_groups") == "not_applicable"  # no column lists many labels
    assert states.pop("order_encodings") == "not_applicable"  # no column has ordered labels
    assert states.pop("investigation") == "green"
    assert states.pop("question_variants") == "not_applicable"  # most rows answer
    assert len(states) == 12 and set(states.values()) == {"green"}, states
    assert asked == 3  # the same three questions as a run whose files carry a licence
    card = DataCard.model_validate(json.loads(files["data_card.json"][1]))
    assert [g for g in card.gaps if "licence" in g] == [
        "source validation: the licence of this validation source is not recorded"
    ]
    snapshot = DatasetSnapshot.model_validate(json.loads(files["dataset_snapshot.json"][1]))
    assert snapshot.split["kind"] == "three_way"
    assert "- Verdict: usable, with limits" in files["data_card.md"][1].decode("utf-8")
    validation = next(s for s in snapshot.sources if s["role"] == "validation")
    assert validation["licence"] is None and validation["harmonisation"]["pairs"]


async def test_the_data_auditor_reviews_the_snapshot_and_a_quoted_finding_is_confirmed(tmp_path):
    h, model = await start(tmp_path)
    model.review = {
        "findings": [
            {
                "category": "provenance",
                "severity": "major",
                "anchor": "[dictionary]",
                "evidence": "What RemoteWork holds",
                "failure_scenario": "the meaning has no source in the files",
                "fix": "cite the codebook",
            }
        ]
    }
    async with h:
        await run_to_end(h)
    [path] = list(h.runs_root.rglob("review.json"))
    review = json.loads(path.read_text(encoding="utf-8"))
    [finding] = review["findings"]
    assert finding["anchor"] == "snapshot.dictionary" and finding["verification"] == "confirmed"
    assert review["known_risks"] == []
    [shown] = model.reviewed
    assert shown.startswith("OBJECT snapshot\n<<outside:")  # the object is between the marks
    assert "\n[split." in shown
    assert "What RemoteWork holds" in shown
    assert shown.index("[split.") < shown.index("[dictionary.") < shown.index("[profile.")


def finding(severity: str, anchor: str, evidence: str) -> dict[str, str]:
    return {
        "category": "provenance",
        "severity": severity,
        "anchor": anchor,
        "evidence": evidence,
        "failure_scenario": "the meaning has no source in the files",
        "fix": "state where the meaning comes from",
    }


async def test_a_confirmed_blocking_finding_is_repaired_and_round_two_sees_only_the_changed_field(
    tmp_path,
):
    h, model = await start(tmp_path)
    meaning = "Where the respondent works: remote, hybrid or in person"
    model.rounds = [
        {"findings": [finding("blocking", "[dictionary]", "What RemoteWork holds")]},
        {
            "findings": [
                finding("major", "[dictionary]", meaning),
                finding("major", "[source_roles.primary]", "primary"),
            ]
        },
    ]
    model.fix_steps = [[write_rows(row("RemoteWork", meaning=meaning))]]
    async with h:
        await run_to_end(h)
    [task] = model.fixes
    assert "dictionary" in task and "What RemoteWork holds" in task
    first, second = model.reviewed
    assert "What RemoteWork holds" in first and "What RemoteWork holds" not in second
    assert meaning in second
    [path] = list(h.runs_root.rglob("review.json"))
    review = json.loads(path.read_text(encoding="utf-8"))
    assert review["rounds"] == 2 and review["known_risks"] == []
    assert [(f["anchor"], f["severity"]) for f in review["findings"]] == [
        ("snapshot.dictionary", "blocking"),
        ("snapshot.dictionary", "major"),  # the finding on the unchanged source_roles is dropped
    ]
    files = uploaded(h)
    snapshot = DatasetSnapshot.model_validate(json.loads(files["dataset_snapshot.json"][1]))
    assert any(entry["meaning"] == meaning for entry in snapshot.dictionary)
    assert files["data_card.json"][0].metadata["gaps"] == []
    assert set(last_states(h).values()) <= {"green", "not_applicable"}


async def test_a_reviewer_with_no_answer_is_a_gap_of_the_published_hand_off(tmp_path):
    h, model = await start(tmp_path)
    model.review = None
    async with h:
        await run_to_end(h)
    gaps = uploaded(h)["data_card.json"][0].metadata["gaps"]
    assert [g for g in gaps if g.startswith("review by the Data Auditor not done: ")] != []
    assert len(gaps) == 1


async def test_findings_plan_requirements_and_the_recipe_are_in_the_snapshot(tmp_path):
    h, _, _ = await flow(tmp_path)
    snapshot = DatasetSnapshot.model_validate(json.loads(uploaded(h)["dataset_snapshot.json"][1]))
    ids = {f.id for f in snapshot.findings}
    assert {
        "text:Education",
        "check:range:Pay",
        "check:not_greater:WorkExp+YearsCode",
        "extreme:Bonus",
    } <= ids
    assert any(
        f.check_id == "missing_model" and f.columns[0] == "RemoteWork" for f in snapshot.findings
    )
    (extreme,) = [f for f in snapshot.findings if f.id == "extreme:Bonus"]
    assert extreme.check_id == "extreme_values"
    assert "Bonus" in extreme.text and "Bonus" in extreme.columns
    recipe = snapshot.cleaning_recipe
    # a suspect code keeps its value and a range only a model states stays a finding
    assert recipe["steps"] == []
    assert recipe["hash"] == recipe["replayed_hash"]
    assert recipe["plan_requirements"] == []
    assert "check:range:Pay" in {f.id for f in snapshot.findings}
    by_column = {r["column"]: r for r in snapshot.dictionary}
    assert by_column["ResponseId"]["key_confirmed"] is True
    assert "source_marks" not in by_column["ResponseId"]
    stored = max(
        h.runs_root.rglob("dictionary.v*.json"), key=lambda p: int(p.stem.rsplit(".v", 1)[1])
    )
    marks = {r["column"]: r["source_marks"] for r in json.loads(stored.read_text(encoding="utf-8"))}
    assert marks["ResponseId"]["meaning"] == "researcher"
    assert snapshot.question_map[0]["question"] == MAP["question"]
    assert [r["column"] for r in snapshot.question_map if r.get("defined_outcome")] == ["JobSat"]


async def test_the_refused_join_is_logged_and_the_validation_source_is_harmonised(tmp_path):
    h, _, _ = await flow(tmp_path)
    actions = [e.payload for e in h.platform.of_type("dataset.action")]
    join = next(a for a in actions if a["action"] == "dataset.join_public_data")
    assert join["outcome"] == "refused" and "validation source" in join["reason"]
    assert h.platform.types().count("run.gate_opened") == 3  # the join opened no gate


async def test_two_runs_give_the_same_mask_digest_and_replay_hash(tmp_path):
    first, _, _ = await flow(tmp_path / "a")
    second, _, _ = await flow(tmp_path / "b", fresh=True)
    one, two = (
        DatasetSnapshot.model_validate(json.loads(uploaded(h)["dataset_snapshot.json"][1]))
        for h in (first, second)
    )
    assert one.split["mask_digest"] == two.split["mask_digest"]
    assert one.cleaning_recipe["hash"] == two.cleaning_recipe["hash"]


async def test_no_free_text_value_reaches_a_prompt_an_upload_or_the_run_folder(tmp_path):
    h, model, _ = await flow(tmp_path)
    stored = [
        p.read_bytes() for p in (h.runs_root).rglob("*") if p.is_file() and p.suffix != ".parquet"
    ]
    uploads = [c for _, c in h.platform.artifacts.values()]
    everything = b" ".join(uploads + stored + [m.encode() for m in model.seen])
    assert model.seen and b"remark" not in everything and b"zq" not in everything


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


async def test_a_run_without_data_imports_an_open_public_dataset_and_hands_it_off(
    tmp_path, monkeypatch
):
    search = Search(candidate("C1"), candidate("C2", access="manual"))
    h, state, _ = await public_run(tmp_path, monkeypatch, search, PUBLIC_SCRIPT)
    assert state["phase"] == "published", state
    (asked,) = search.asked
    assert (asked["purpose"], asked["widen"]) == ("primary", True)
    assert [i["file_url"] for i in h.platform.imports] == ["https://zenodo.org/files/C1.csv"]
    files = uploaded(h)
    assert {"candidates.json", "candidates.md", "data_card.json"} <= set(files)
    shown = Candidates.model_validate(json.loads(files["candidates.json"][1]))
    assert [c.candidate_id for c in shown.candidates] == ["C1", "C2"]
    card = DataCard.model_validate(json.loads(files["data_card.json"][1]))
    assert card.title == "Developer survey C1" and card.n_rows == pair.PRIMARY_ROWS
    assert card.source.license == "CC-BY-4.0"
    assert card.source.citation == "Developer survey C1. Zenodo. https://doi.org/10.5281/zenodo.C1"
    snapshot = DatasetSnapshot.model_validate(json.loads(files["dataset_snapshot.json"][1]))
    (source,) = snapshot.sources
    assert (source["origin"], source["tentative"]) == ("public", True)
    assert last_states(h)["sources"] == "green"


@pytest.mark.parametrize("licence", ["CC-BY-4.0", "CC-BY-NC-4.0"])
async def test_a_public_import_is_a_question_to_the_present_researcher_whatever_the_licence(
    tmp_path, monkeypatch, licence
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
    assert len(h.platform.imports) == 1


async def test_a_run_that_finds_nothing_it_may_import_fails_and_points_to_the_candidates(
    tmp_path, monkeypatch
):
    search = Search(candidate("C1", access="manual"))
    h, state, _ = await public_run(tmp_path, monkeypatch, search, PUBLIC_SCRIPT)
    assert state["phase"] == "failed"
    assert "NO_DATASET_CHOSEN" in str(state) and "candidates.md" in str(state)
    assert h.platform.imports == []
    assert {"candidates.json", "candidates.md"} <= set(uploaded(h))
    refused = [
        e.payload
        for e in h.platform.of_type("dataset.action")
        if e.payload["action"] == "dataset.import_public_data"
    ]
    assert refused and "never downloaded" in refused[-1]["reason"]


async def test_a_requirement_no_column_covers_gets_a_search_and_a_suggestion_file(
    tmp_path, monkeypatch
):
    gap = {"label": "team size", "kind": "covariate", "columns": [], "coverage": "gap"}
    question_map = {**MAP, "requirements": [*MAP["requirements"], gap]}
    search_gap = ("search_public_data", {"reason": "coverage_gap", "gaps": ["team size"]})
    script = {
        **SCRIPT,
        "question_map": [
            [[("map_question", question_map)], [("define_outcome", {"column": "JobSat"})]]
        ],
        "map_draft": question_map["requirements"],
        "gap_search": [[[search_gap]]],
    }
    search = Search(candidate("C7"))
    monkeypatch.setattr("logos_dataset.tools.public.discover", search)
    h, _ = await start(tmp_path, script)
    async with h:
        await run_to_end(h)
    (asked,) = search.asked
    assert (asked["purpose"], asked["concepts"], asked["widen"]) == (
        "missing_construct",
        ["team size"],
        False,
    )
    files = uploaded(h)
    suggestions = DataSuggestions.model_validate(json.loads(files["data_suggestions.json"][1]))
    assert [c.candidate_id for c in suggestions.suggestions[0].candidates] == ["C7"]
    assert "team size" in files["data_suggestions.md"][1].decode()
    assert "candidates.json" not in files and h.platform.imports == []
    assert last_states(h)["gap_search"] == "green"


async def test_a_question_no_column_can_answer_is_reviewed_and_the_run_still_publishes(
    tmp_path, monkeypatch
):
    """No exposure means no pair, so the snapshot leaves out its empty pair_fitness."""
    gap = {"label": "work setting", "kind": "exposure", "columns": [], "coverage": "gap"}
    requirements = [gap if r["kind"] == "exposure" else r for r in MAP["requirements"]]
    search_gap = ("search_public_data", {"reason": "coverage_gap", "gaps": ["work setting"]})
    script = {
        **SCRIPT,
        "question_map": [
            [
                [("map_question", {**MAP, "requirements": requirements})],
                [("define_outcome", {"column": "JobSat"})],
            ]
        ],
        "map_draft": requirements,
        "gap_search": [[[search_gap]]],
    }
    monkeypatch.setattr("logos_dataset.tools.public.discover", Search(candidate("C7")))
    h, model = await start(tmp_path, script)
    async with h:
        state, _ = await drive(h)
    assert state["phase"] == "published", state
    assert model.reviewed, "the auditor reads the snapshot of a question with no pair"
    snapshot = json.loads(uploaded(h)["dataset_snapshot.json"][1])
    assert "pair_fitness" not in snapshot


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


async def test_the_first_question_comes_before_any_agent_task(tmp_path):
    h, model = await start(tmp_path)
    async with h:
        run = await h.create("light", inputs=create_inputs(h), permission_policy=POLICY)
        for _ in range(600):
            state = await h.state(run)
            assert state["phase"] not in ("published", "failed", "cancelled"), state
            if state["phase"] == "awaiting_researcher":
                break
            await _tick()
        else:
            pytest.fail("no question came")
        # code asks who the question is about from the labels of the columns, before the columns
        # are described and before any map: no agent has worked yet
        assert state["open_gate"]["header"] == "Audience"
        assert model.structured["map"] == 0
        assert model.repair_tasks == 0

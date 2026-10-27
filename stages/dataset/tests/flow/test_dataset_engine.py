"""The dataset engine end to end on the harness: two small survey files with known flaws, a scripted
model and a scripted researcher."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

import pytest
from logos_contract import EXTRA_SOURCES_PARAM, PLATFORM_DATASET
from logos_contract.artifacts import DataCard
from logos_contract.handoff import DatasetSnapshot, Fitness
from logos_engine.agent import Reply, ToolCall, Usage
from logos_engine.testing import EngineHarness

from logos_dataset.engine import build_spec
from tests.fakes import case_params
from tests.fixtures import pair

POLICY = {"presets": {"dataset": "autopilot"}, "presence": "present"}
SETTINGS = {"split_effect_size": 0.5}  # the small files still leave a confirmation part
VALIDATION_ARTIFACT = "in-validation"

MAP = {
    "question": "How does the work setting relate to job satisfaction among employed developers?",
    "requirements": [
        {"label": "employed", "kind": "population", "columns": ["Employment"], "coverage": "exact"},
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


def row(column: str, **fields: Any) -> tuple[str, dict[str, Any]]:
    return ("set_dictionary_row", {"column": column, **fields})


def check(kind: str, columns: list[str], **params: Any) -> tuple[str, dict[str, Any]]:
    return (
        "propose_check",
        {"kind": kind, "columns": columns, "params": params, "source_mark": MODEL},
    )


# contract item -> for each repair task of that item, the tool calls of each turn
SCRIPT: dict[str, list[list[list[tuple[str, dict[str, Any]]]]]] = {
    "dictionary": [
        [
            [("describe_columns", {})],
            [("confirm_key_meaning", {"column": "ResponseId"})],
            [("propose_join", {"left": "primary", "right": "validation", "key": "ResponseId"})],
        ],
        [
            [
                row("RemoteWork", time_axis="before"),
                row("WorkExp", time_axis="before"),
                row("Pay", min=1000, max=1_000_000, rule_source=MODEL),
            ]
        ],
    ],
    "question_map": [[[("map_question", MAP)], [("define_outcome", {"column": "JobSat"})]]],
    "cleaning_recipe": [
        [
            [
                (
                    "write_recipe_step",
                    {"kind": "select_rows", "column": "Pay", "cites": "check:range:Pay"},
                )
            ],
            [
                (
                    "write_recipe_step",
                    {"kind": "normalise_text", "column": "Education", "cites": "text:Education"},
                )
            ],
        ]
    ],
    "data_checks": [
        [
            [
                check("not_greater", ["WorkExp", "YearsCode"]),
                check("range", ["JobSat"], min=1, max=10),
                check("range", ["WorkExp"], min=0, max=60),
                check("levels", ["RemoteWork"], allowed=pair.SETTINGS),
                check("levels", ["Employment"], allowed=["Employed", "Not employed"]),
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
    is given include ``submit``) is answered from the prompt it is shown."""

    max_tokens = 1

    def __init__(self) -> None:
        self._ids = 0
        self.tasks: Counter[str] = Counter()
        self.structured: Counter[str] = Counter()
        self.seen: list[str] = []

    def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], **_: Any):
        self.seen.append(json.dumps(messages))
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
        task = messages[1]["content"]
        item = re.match(r"Repair contract item (\w+)\.", task).group(1)
        turn = sum(1 for m in messages if m["role"] == "assistant")
        if turn == 0:
            self.tasks[item] += 1
        last = messages[-1]
        if last["role"] == "tool" and any(w in last["content"] for w in ('"queued"', '"refused"')):
            return [("cannot_repair", {"reason": "the researcher has to decide this"})]
        tasks = SCRIPT.get(item, [])
        steps = tasks[min(self.tasks[item], len(tasks)) - 1] if tasks else []
        return list(steps[turn]) if turn < len(steps) else [("finish", {"note": "done"})]

    def _answer(self, messages: list[dict[str, Any]]) -> dict[str, Any]:
        system, user = messages[0]["content"], messages[1]["content"]
        if "dataset-level fields" in system:
            self.structured["dataset"] += 1
            return {"unit_of_observation": "one survey respondent"}
        assert "complete the data card of a research dataset" in system
        self.structured["describe"] += 1
        shown = json.loads(user.split("Variables:\n", 1)[1])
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


async def start(tmp_path: Path) -> tuple[EngineHarness, ScriptedModel]:
    model = ScriptedModel()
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
            "How does the work setting relate to job satisfaction among developers?",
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


async def run_to_end(h: EngineHarness) -> int:
    """Answer every question the run asks with approve; the number of questions."""
    run = await h.create("light", inputs=create_inputs(h), permission_policy=POLICY)
    asked = 0
    for _ in range(600):
        state = await h.state(run)
        if state["phase"] == "published":
            break
        if state["phase"] == "awaiting_researcher":
            answered = await h.answer(
                run, state["open_gate"]["gate_id"], action="answer", option_id="approve"
            )
            assert answered.status_code == 200, answered.text
            asked += 1
        else:
            assert state["phase"] not in ("failed", "cancelled"), state
        await _tick()
    else:
        pytest.fail("the run did not end")
    await h.wait_delivered(run)
    return asked


async def _tick() -> None:
    import asyncio

    await asyncio.sleep(0.02)


def uploaded(h: EngineHarness) -> dict[str, tuple[Any, bytes]]:
    return {m.filename: (m, c) for m, c in h.platform.artifacts.values()}


def last_states(h: EngineHarness) -> dict[str, str]:
    return {e.payload["key"]: e.payload["state"] for e in h.platform.of_type("dataset.item")}


async def flow(tmp_path: Path) -> tuple[EngineHarness, ScriptedModel, int]:
    h, model = await start(tmp_path)
    async with h:
        asked = await run_to_end(h)
    return h, model, asked


async def test_the_run_turns_every_item_green_and_publishes_a_snapshot(tmp_path):
    h, model, asked = await flow(tmp_path)
    files = uploaded(h)
    assert set(files) == {"data_card.json", "data_card.md", "dataset_snapshot.json"}
    meta, body = files["data_card.json"]
    assert meta.primary and meta.schema_id == "dataset.data_card/v1"
    assert meta.metadata["gaps"] == []
    states = last_states(h)
    assert len(states) == 11 and set(states.values()) == {"green"}, states
    card = DataCard.model_validate(json.loads(body))
    assert card.split is not None and card.n_rows == pair.PRIMARY_ROWS
    snapshot = DatasetSnapshot.model_validate(json.loads(files["dataset_snapshot.json"][1]))
    assert files["dataset_snapshot.json"][0].schema_id == "dataset.snapshot/v1"
    assert snapshot.fitness is Fitness.fit_with_limits
    assert snapshot.fitness_reasons == [
        "self-reported answers",
        "one cross-section",
        "self-selected sample",
    ]
    assert snapshot.source_roles == {"primary": "primary", "validation": "validation"}
    assert snapshot.split["kind"] == "two_way" and len(snapshot.split["mask_digest"]) == 64
    assert (model.structured["describe"], model.structured["dataset"]) == (1, 1)
    assert asked == 2  # the key meaning and the outcome; the refused join asked nothing


async def test_anomalies_plan_requirements_and_the_recipe_are_in_the_snapshot(tmp_path):
    h, _, _ = await flow(tmp_path)
    snapshot = DatasetSnapshot.model_validate(json.loads(uploaded(h)["dataset_snapshot.json"][1]))
    ids = {a["id"] for a in snapshot.profile["anomalies"]}
    assert {
        "missing:RemoteWork:by:Employment",
        "text:Education",
        "check:range:Pay",
        "check:not_greater:WorkExp+YearsCode",
    } <= ids
    recipe = snapshot.cleaning_recipe
    assert [(s["kind"], s["column"], s["cites"]) for s in recipe["steps"]] == [
        ("normalise_text", "Education", "text:Education")
    ]
    assert recipe["hash"] == recipe["replayed_hash"]
    assert [(p["column"], p["anomaly_id"]) for p in recipe["plan_requirements"]] == [
        ("Pay", "check:range:Pay")
    ]
    by_column = {r["column"]: r for r in snapshot.dictionary}
    assert by_column["ResponseId"]["key_confirmed"] is True
    assert by_column["ResponseId"]["source_marks"]["meaning"] == "researcher"
    assert snapshot.question_map[0]["question"] == MAP["question"]
    assert [r["column"] for r in snapshot.question_map if r.get("defined_outcome")] == ["JobSat"]


async def test_the_refused_join_is_logged_and_the_validation_source_is_harmonised(tmp_path):
    h, _, _ = await flow(tmp_path)
    actions = [e.payload for e in h.platform.of_type("dataset.action")]
    join = next(a for a in actions if a["action"] == "dataset.join_public_data")
    assert join["outcome"] == "refused" and "validation source" in join["reason"]
    assert h.platform.types().count("run.gate_opened") == 2
    snapshot = DatasetSnapshot.model_validate(json.loads(uploaded(h)["dataset_snapshot.json"][1]))
    assert snapshot.table_model["joins"] == []


async def test_two_runs_give_the_same_mask_digest_and_replay_hash(tmp_path):
    first, _, _ = await flow(tmp_path / "a")
    second, _, _ = await flow(tmp_path / "b")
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


async def test_a_run_without_a_dataset_fails_with_a_clear_message(tmp_path):
    h, _ = await start(tmp_path)
    async with h:
        run = await h.create(
            "light",
            inputs={"params": {**case_params("Does remote work raise pay?")}, "artifacts": []},
            permission_policy=POLICY,
        )
        state = await h.wait_phase(run, "failed")
    assert "not yet supported by this engine version" in str(state)

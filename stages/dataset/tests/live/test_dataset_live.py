"""The dataset engine with a real model on the Stack Overflow developer surveys: the 2025 file is
the primary source and the 2026 file a validation source. Opt in with ``LOGOS_STAGE_*`` (suffixes
BASE_URL, MODEL and API_KEY; PROVIDER is optional) and with ``LOGOS_SO2025_CSV`` and
``LOGOS_SO2026_CSV``, the paths of the two files. ``LOGOS_REVIEW_*``, when set, is sent as the
review model. Keys go into the run request only. ``LOGOS_LIVE_OUT``, when set, is a folder that
receives the published files and the run's records (aggregates only, no data row)."""

from __future__ import annotations

import asyncio
import json
import os
from io import BytesIO
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from logos_contract import EXTRA_SOURCES_PARAM, PLATFORM_DATASET, ModelRole
from logos_contract.handoff import DatasetSnapshot, Fitness
from logos_engine import UsageMeter, model_client
from logos_engine.testing import EngineHarness
from logos_tables.checks import DataCheck, run_check
from logos_tables.harmonise import normalise_text
from logos_tables.masks import as_missing
from logos_tables.quality import disclosure_violations
from logos_tables.recipe import RecipeStep, apply_recipe, frame_hash
from logos_tables.split import mask_digest, split_labels

from logos_dataset.data.fitness import fitness
from logos_dataset.data.recipe import recipe_refusal
from logos_dataset.data.sources import SourceInfo
from logos_dataset.data.split import decide_split
from logos_dataset.data.table_model import evaluate_join
from logos_dataset.derived import PART_LABELS, decision_of, repeated_of
from logos_dataset.engine import build_spec
from logos_dataset.reading import read_dataset
from logos_dataset.settings import DatasetSettings
from tests.fakes import case_params

_VARIABLES = [f"LOGOS_STAGE_{s}" for s in ("BASE_URL", "MODEL", "API_KEY")] + [
    "LOGOS_SO2025_CSV",
    "LOGOS_SO2026_CSV",
]

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(
        any(name not in os.environ for name in _VARIABLES),
        reason="the LOGOS_STAGE_* model variables or the two survey files are not set",
    ),
]

PROBLEM = (
    "How do work setting and yearly pay relate to job satisfaction among employed professional "
    "developers?"
)
# Asks only for what the policy keeps for the researcher; every other action runs.
POLICY = {"presets": {"dataset": "autopilot"}, "presence": "present"}
TIMEOUT = 3600
VALIDATION_ARTIFACT = "in-validation"
PAIRS = {
    "RemoteWork": "WorkSetting",
    "EdLevel": "Education",
    "MainBranch": "CodeMain",
    "AISent": "AISentiment",
}
PAY = "ConvertedCompYearly"


def _model(role: str) -> dict:
    return {
        "provider": os.environ.get(f"LOGOS_{role}_PROVIDER", "openai_compatible"),
        "base_url": os.environ[f"LOGOS_{role}_BASE_URL"],
        "model": os.environ[f"LOGOS_{role}_MODEL"],
        "api_key": os.environ[f"LOGOS_{role}_API_KEY"],
    }


def _models() -> dict[str, dict]:
    models = {"stage": _model("STAGE")}
    if "LOGOS_REVIEW_MODEL" in os.environ:
        models["review"] = _model("REVIEW")
    return models


def _real_client(role: ModelRole, config, usage: UsageMeter, settings=None):
    return model_client(role, config, usage)


async def _run_to_the_end(h: EngineHarness, run_id: str) -> int:
    """Approve every question the engine asks until the run is published; the number asked."""
    asked = 0
    async with asyncio.timeout(TIMEOUT):
        while True:
            state = await h.state(run_id)
            if state["phase"] == "published":
                break
            if state["phase"] in ("failed", "cancelled"):
                pytest.fail(f"the run ended {state['phase']}: {state.get('failure')}")
            gate = state.get("open_gate")
            if gate:
                answered = await h.answer(
                    run_id, gate["gate_id"], action="answer", option_id="approve"
                )
                assert answered.status_code == 200, answered.text
                asked += 1
            await asyncio.sleep(2)
    await h.wait_delivered(run_id)
    return asked


def _record(h: EngineHarness, run_id: str, name: str) -> Any:
    found = list((h.runs_root / run_id / "steps").glob(f"*/{name}"))
    assert len(found) == 1, f"{name}: {found}"
    return json.loads(found[0].read_text(encoding="utf-8"))


def _verdict_on_card(h: EngineHarness, run_id: str) -> str:
    """The verdict the published data card states."""
    found = list((h.runs_root / run_id / "steps").glob("*/data_card.md"))
    assert len(found) == 1, f"data_card.md: {found}"
    line = next(
        x for x in found[0].read_text(encoding="utf-8").splitlines() if x.startswith("- Verdict:")
    )
    return line.split()[2]


def _last_version(h: EngineHarness, run_id: str, name: str) -> Any:
    found = list((h.runs_root / run_id / "steps").glob(f"*/{name}.v*.json"))
    found.sort(key=lambda p: int(p.stem.rsplit(".v", 1)[1]))
    return json.loads(found[-1].read_text(encoding="utf-8")) if found else None


def _frame(path: str) -> pd.DataFrame:
    """The table as the engine reads it: stored as Parquet, empty cells and NA tokens missing."""
    raw = read_dataset(Path(path), Path(path).name, 10**10).frame
    return as_missing(pd.read_parquet(BytesIO(raw.to_parquet())))


def _dump(path: Path, body: Any) -> None:
    path.write_text(json.dumps(body, indent=2, ensure_ascii=False), encoding="utf-8")


def _save(
    out: Path, h: EngineHarness, run_id: str, files: dict[str, Any], summary: dict[str, Any]
) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for name, body in files.items():
        _dump(out / name, body)
    for name in ("contract.json", "decisions.json", "inbox.json"):
        _dump(out / name, _record(h, run_id, name))
    _dump(out / "harmonisation.json", _last_version(h, run_id, "harmonisation"))
    _dump(out / "summary.json", summary)


async def test_the_dataset_stage_meets_its_hard_checks_on_the_survey_files(tmp_path):
    primary_path, validation_path = os.environ["LOGOS_SO2025_CSV"], os.environ["LOGOS_SO2026_CSV"]
    settings = DatasetSettings()
    async with EngineHarness(build_spec(), tmp_path / "runs", client_factory=_real_client) as h:
        primary = h.platform.add_input(PLATFORM_DATASET, Path(primary_path).read_bytes(), "in-p")
        validation = h.platform.add_input(
            PLATFORM_DATASET, Path(validation_path).read_bytes(), VALIDATION_ARTIFACT
        )
        params = {
            **case_params(
                PROBLEM, kind="explain", intent="Understand what relates to developer satisfaction"
            ),
            "dataset": {
                "original_filename": "so2025.csv",
                "name": "Stack Overflow Developer Survey 2025",
                "dataset_version_id": "dv-so2025",
            },
            EXTRA_SOURCES_PARAM: [
                {
                    "artifact_id": VALIDATION_ARTIFACT,
                    "role": "validation",
                    "filename": "so2026.csv",
                    "licence": "ODbL-1.0",
                }
            ],
        }
        run_id = await h.create(
            "light",
            models=_models(),
            inputs={"params": params, "artifacts": [primary, validation]},
            permission_policy=POLICY,
        )
        asked = await _run_to_the_end(h, run_id)

        files = {
            m.filename: json.loads(c)
            for m, c in h.platform.artifacts.values()
            if m.filename.endswith(".json")
        }
        snapshot = DatasetSnapshot.model_validate(files["dataset_snapshot.json"])
        card = files["data_card.json"]
        contract = _record(h, run_id, "contract.json")
        decisions = _record(h, run_id, "decisions.json")
        harmonisation = _last_version(h, run_id, "harmonisation") or {}
        plan = snapshot.cleaning_recipe.get("plan_requirements", [])
        joins_tried = [d for d in decisions if d["action"] == "dataset.join_public_data"]
        frame_2025, frame_2026 = _frame(primary_path), _frame(validation_path)
        anomalies = [f.model_dump(mode="json") for f in snapshot.findings]
        verdict_shown = _verdict_on_card(h, run_id)
        order = next(
            (
                a
                for a in anomalies
                if a["check_id"] == "order_candidate" and a["columns"] == ["WorkExp", "YearsCode"]
            ),
            None,
        )
        asked_order = next(
            (
                c
                for c in snapshot.data_checks
                if c["kind"] == "not_greater" and set(c["columns"]) == {"WorkExp", "YearsCode"}
            ),
            None,
        )
        bound = next(
            (
                c
                for c in snapshot.data_checks
                if c["kind"] == "range"
                and c["columns"] == [PAY]
                and c["params"].get("min") is not None
                and c["params"].get("max") is not None
            ),
            None,
        )
        recount = {
            c["id"]: run_check(
                frame_2025, DataCheck.model_validate({k: c[k] for k in DataCheck.model_fields})
            )
            for c in (bound,)
            if c
        }
        summary = {
            "questions_asked": asked,
            "contract": {i["key"]: i["state"] for i in contract},
            "plan_requirements": plan,
            "join_attempts": [
                {"outcome": d["outcome"], "reason": d["reason"]} for d in joins_tried
            ],
            "joins_in_table_model": (_last_version(h, run_id, "table_model") or {}).get("joins"),
            "pairs": {
                p["primary_column"]: [p["validation_column"], p["overlap"]]
                for p in harmonisation.get("pairs", [])
            },
            "absent": [a["column"] for a in harmonisation.get("absent", [])],
            "order_candidate": order,
            "agent_not_greater_check": asked_order
            and {"columns": asked_order["columns"], "run": asked_order["run"]},
            "order_candidates_total": sum(a["check_id"] == "order_candidate" for a in anomalies),
            "pay_range_check": bound and {"params": bound["params"], "run": bound["run"]},
            "pay_bounds_give_724_and_46": bool(bound)
            and (bound["run"]["below"], bound["run"]["above"]) == (724, 46),
            "waiver_entries": [
                c for c in snapshot.data_checks if c["kind"] in ("no_bound", "no_unit")
            ],
            "recipe_steps": snapshot.cleaning_recipe.get("steps"),
            "fitness": verdict_shown,
            "fitness_reasons": snapshot.table_limits,
            "split": {k: snapshot.split.get(k) for k in ("kind", "parts", "n_rows", "n_complete")},
            "decisions": sorted({(d["action"], d["outcome"]) for d in decisions}),
        }
        if out := os.environ.get("LOGOS_LIVE_OUT"):
            _save(Path(out), h, run_id, files, summary)

        # Every contract item is met.
        assert contract and all(i["state"] in ("green", "not_applicable") for i in contract), [
            (i["key"], i["state"], i["reason"]) for i in contract if i["state"] != "green"
        ]

        # The checks the agent wrote ran on the real rows and found what code recounts.
        assert order, "no order candidate on WorkExp and YearsCode"
        assert order["counts"]["failing"] == 3564, order
        assert bound, f"no two-sided range check on {PAY}"
        run = recount[bound["id"]]
        assert (bound["run"]["below"], bound["run"]["above"]) == (run.below, run.above), bound
        missing = next(
            (
                a
                for a in anomalies
                if a["check_id"] == "missing_model" and a["columns"][0] == "RemoteWork"
            ),
            None,
        )
        assert missing, "no finding that other columns tell the missing rows of RemoteWork"

        # Outcome-blind: a cut of pay is refused with the roles of the published dictionary and
        # becomes a plan requirement; no published step cuts a question variable.
        roles = {r["column"]: r.get("role") or "other" for r in snapshot.dictionary}
        ids = {a["id"] for a in anomalies}
        cut = RecipeStep(
            kind="set_invalid_missing", column=PAY, cites=missing["id"], check_id=bound["id"]
        )
        reason = recipe_refusal(cut, ids, roles)
        assert reason is not None, f"the role of {PAY} is {roles.get(PAY)}"
        drop = RecipeStep(kind="select_rows", column=PAY, cites=missing["id"])
        assert recipe_refusal(drop, ids, roles) is not None
        for step in snapshot.cleaning_recipe["steps"]:
            assert step["kind"] != "set_invalid_missing" or roles[step["column"]] not in (
                "outcome",
                "exposure",
            ), step

        # Keys: the two real frames are never joined.
        infos = {s["id"]: s for s in snapshot.sources}
        other = next(i for i in infos if i != "primary")
        verdict = evaluate_join(
            frame_2025,
            frame_2026,
            SourceInfo.model_validate(infos["primary"]),
            SourceInfo.model_validate(infos[other]),
            "ResponseId",
        )
        assert not verdict.allowed, verdict
        assert _last_version(h, run_id, "table_model")["joins"] == []

        # Harmonisation: every question column has a pair or an absence, each pair overlaps
        # enough, and the typographic quotes are normalised and recorded.
        assert normalise_text("It’s “here”") == 'It\'s "here"'
        assert harmonisation["normalisation"]
        question_columns = {r["column"] for r in snapshot.question_map if r.get("column")}
        pairs = {p["primary_column"]: p for p in harmonisation["pairs"]}
        answered = set(pairs) | {a["column"] for a in harmonisation["absent"]}
        assert question_columns <= answered, question_columns - answered
        for column in PAIRS.keys() & pairs.keys():
            assert pairs[column]["overlap"] >= settings.harmonise_min_overlap, pairs[column]

        # Disclosure: no small count in any published JSON.
        for name, body in files.items():
            assert disclosure_violations(body, settings.min_cell) == [], name

        # Split: decided by code from the published counts.
        split = snapshot.split
        fresh = decide_split(
            split["n_rows"],
            split["n_complete"],
            False,
            settings.exploration_fraction,
            settings.reserve_fraction,
            settings.split_min_rows,
            settings.split_effect_size,
            settings.split_alpha,
            settings.split_power,
            keep_exploration=settings.split_keeps_exploration,
        )
        assert split["kind"] == fresh.kind and split["sizes"] == fresh.sizes
        labels = split_labels(
            split["n_rows"], infos["primary"]["sha256"], decision_of(split).fractions
        )
        assert split["parts"] == {n: int((labels == c).sum()) for n, c in PART_LABELS.items()}
        assert split["mask_digest"] == mask_digest(labels)
        assert card["split"] is not None

        # Fitness: the verdict follows from the published map, attributes and requirements.
        assert Fitness(verdict_shown) is Fitness.fit_with_limits
        assert {"self-reported answers", "one cross-section", "self-selected sample"} <= set(
            snapshot.table_limits
        )
        again = fitness(
            snapshot.question_map,
            infos["primary"]["attributes"],
            plan,
            decision_of(split),
            repeated_of(
                _last_version(h, run_id, "repeated_units"),
                _last_version(h, run_id, "dictionary") or [],
            ),
        )
        assert again[0] is Fitness(verdict_shown) and set(again[1]) <= set(snapshot.table_limits)

        # Replay: the recipe on the real frame gives the recorded hash both times.
        steps = [RecipeStep.model_validate(s) for s in snapshot.cleaning_recipe["steps"]]
        checks = {
            c["id"]: DataCheck.model_validate({k: c[k] for k in DataCheck.model_fields})
            for c in snapshot.data_checks
            if "run" in c
        }
        first = frame_hash(apply_recipe(frame_2025, steps, checks))
        second = frame_hash(apply_recipe(frame_2025, steps, checks))
        assert first == second == snapshot.cleaning_recipe["hash"]
        assert snapshot.cleaning_recipe["replayed_hash"] == first

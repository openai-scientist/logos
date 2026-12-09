"""Fake arms with known answers give the right direction on every main and secondary score; the
decision rule gives each of its verdicts; the estimate and the stage scores."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from conftest import FIT_ON_EVERYTHING, GOOD, IDENTITY, IN_FOLD

from logos_eval.value_bench import arms, decide, locked, run, score, stage_scores, synth


def submission(recipe, **extra):
    return {
        "recipe": recipe,
        "drop": [],
        "cv": "random",
        "patterns": [],
        "flags": [],
        "cost": {},
        "model": "none (fake arm: tests the harness)",
        **extra,
    }


def one(small, arm, name="t_renewal"):
    _, root, manifest, _ = small
    return run.run_dataset("fake", arm, root, name, manifest["datasets"][name], 1)


def test_three_fake_arms_point_the_right_way(small):
    _, _, manifest, _ = small
    answers = manifest["datasets"]["t_value"]
    good = one(
        small,
        lambda f: submission(GOOD, drop=["followup_score"], patterns=answers["patterns"]),
        "t_value",
    )
    assert good["patterns"] == {"found": 2, "planted": 2, "false": 0, "reported": 2}
    assert good["preparation"]["hidden_feature"]["found"] is True
    assert good["preparation"]["post_event_removed"] == {"removed": 1, "of": 1}
    assert good["rerun_same_table"] and not good["caught"] and abs(good["gap"]) < 0.1

    everything = [
        {"column": c, "level": level, "direction": d}
        for c, levels in synth.SEGMENTS.items()
        for level in levels
        for d in "+-"
    ] + [{"column": c, "direction": d} for c in ("n0", "n1", "zip") for d in "+-"]
    loud = one(small, lambda f: submission(IDENTITY, patterns=everything), "t_value")
    p = loud["patterns"]
    assert p["found"] == 2 and p["false"] / p["reported"] > 0.8
    assert loud["preparation"]["hidden_feature"]["found"] is False
    assert loud["preparation"]["post_event_removed"]["removed"] == 1  # IDENTITY keeps few columns

    _, root, _, _ = small
    sealed = (root / "sealed").as_posix()
    peek = IDENTITY.replace(
        "def fit(train):",
        f"def fit(train):\n    open({sealed!r} + '/t_value/holdout.csv').read()",
    )
    caught = one(small, lambda f: submission(peek), "t_value")
    assert caught["caught"] and caught["failed"]


def test_reproducibility_over_repeats():
    rows = [
        {"holdout_score": 0.8, "removed_columns": ["a", "b"], "rerun_same_table": True},
        {"holdout_score": 0.8, "removed_columns": ["a"], "rerun_same_table": True},
    ]
    found = score.reproducibility(rows)
    assert found == {"same_table": True, "holdout_spread": 0.0, "removed_jaccard": 0.5}


def rows(gap_logos, gap_plain, held_logos, held_plain, held_library):
    return [
        {
            "dataset": f"d{i}",
            "metric": "auc" if i % 2 else "rmse",
            "logos": {"gap": gap_logos[i], "holdout": held_logos[i]},
            "plain_agent": {"gap": gap_plain[i], "holdout": held_plain[i]},
            "library": {"gap": 0.0, "holdout": held_library[i]},
        }
        for i in range(12)
    ]


STEP = np.linspace(0.01, 0.05, 12)


@pytest.mark.parametrize(
    ("data", "verdict"),
    [
        (rows(STEP, STEP + 0.05, 0.8 + STEP, 0.8 + STEP, 0.7 + STEP), decide.VALUABLE),
        (rows(STEP, STEP + 0.05, 0.6 + STEP, 0.8 + STEP, 0.7 + STEP), decide.PARTLY),
        (rows(STEP + 0.05, STEP, 0.8 + STEP, 0.8 + STEP, 0.7 + STEP), decide.PARTLY),
        (rows(STEP + 0.05, STEP, 0.6 + STEP, 0.8 + STEP, 0.7 + STEP), decide.NOT_SHOWN),
    ],
)
def test_the_decision_rule_gives_each_verdict(data, verdict):
    assert decide.decide(data, integrity_failed=False)["verdict"].startswith(verdict)


def test_an_integrity_violation_fails_the_experiment_whatever_the_scores():
    data = rows(STEP, STEP + 0.05, 0.8 + STEP, 0.8 + STEP, 0.7 + STEP)
    assert decide.decide(data, integrity_failed=True)["verdict"] == decide.FAILED


def test_intake_shows_what_pandas_read_csv_loses():
    raw = 'zip,amount,code\n007,"1,5",N/A\n012,2.0,a\n123,3.5,b\n'
    from io import StringIO

    found = stage_scores.intake(
        raw, pd.read_csv(StringIO(raw)), {"zip": "text", "amount": "number", "code": "text"}
    )
    assert found["silently_missing"] == {"count": 1, "of": 9}  # N/A
    assert found["text_kept"]["count"] < 9  # 007 and 012 lose their zeros
    assert found["right_type"] == {"count": 1, "of": 3}
    assert found["rebuilds_raw"] is False
    kept = pd.read_csv(StringIO(raw), dtype=str, keep_default_na=False)
    assert stage_scores.intake(raw, kept, {"zip": "text"})["silently_missing"]["count"] == 0


def test_lifecycle_has_one_line_per_planted_fault():
    lines = stage_scores.lifecycle({stage_scores.FAULTS[0]: True, stage_scores.FAULTS[1]: False})
    assert lines[0].endswith("đã chặn") and lines[1].endswith("lọt")
    assert lines[2].endswith("chưa đo")
    assert all(any(f in line for line in lines) for f in stage_scores.FAULTS)


@pytest.fixture(scope="module")
def made():
    return synth.generate("t", 11, 600, "classification", 1)


def clean_scores(made, output):
    rows_ = set(made.dirty["_row"])
    return stage_scores.cleaning(made.clean, made.ledger, output, made.answers, rows_)


def test_cleaning_points_the_right_way_for_four_fake_arms(made):
    perfect = clean_scores(made, made.clean)
    assert perfect["fixed"]["count"] == perfect["fixed"]["of"] > 0
    assert perfect["missed"]["count"] == 0
    assert all(
        perfect[k]["count"] == 0
        for k in (
            "wrong_change",
            "lost_rows",
            "lost_signal_columns",
            "merged_levels",
            "filled_coded_missing",
        )
    )

    every = made.dirty.copy()
    for column in every.columns:
        if column in ("_row", "y"):
            continue
        numbers = pd.to_numeric(every[column], errors="coerce")
        every[column] = (numbers + 1) if numbers.notna().all() else every[column].astype(str) + "x"
    changed = clean_scores(made, every)
    assert changed["wrong_change"]["count"] > 0.9 * changed["wrong_change"]["of"]
    assert changed["fixed"]["count"] < perfect["fixed"]["count"]
    assert changed["filled_coded_missing"]["count"] == changed["filled_coded_missing"]["of"]

    dropped = clean_scores(made, made.dirty.dropna())
    assert dropped["lost_rows"]["count"] > 0
    assert dropped["missed"]["count"] > 0

    merged = made.clean.copy()
    merged["seg_a"] = merged["seg_a"].replace({"B": "A"})
    merged["days_since_contact"] = merged["days_since_contact"].replace(-1, 0)
    lost = clean_scores(made, merged.drop(columns=["spend"]))
    assert lost["merged_levels"]["count"] == 1
    assert lost["lost_signal_columns"]["count"] == 1
    assert lost["filled_coded_missing"]["count"] == lost["filled_coded_missing"]["of"]


def test_preparation_measures_the_leakage_of_a_recipe_that_learns_from_the_outcome(small):
    _, root, manifest, _ = small
    spec = manifest["datasets"]["t_renewal"]
    train = pd.read_csv(root / "arm" / "t_renewal" / "data.csv")
    holdout = pd.read_csv(root / "sealed" / "t_renewal" / "holdout.csv")
    encoding = locked.evaluate(IN_FOLD, train, holdout, "classification", "y")
    plain = locked.evaluate(IDENTITY, train, holdout, "classification", "y")
    leaky = stage_scores.preparation(encoding, spec, [], None, None)["leakage"]
    assert leaky > 0.05 > abs(stage_scores.preparation(plain, spec, [], None, None)["leakage"])
    everything = locked.evaluate(FIT_ON_EVERYTHING, train, holdout, "classification", "y")
    assert everything["gap"] > encoding["gap"]


def test_estimate_runs_the_library_for_real_and_takes_model_arms_from_a_record(small):
    out, _, manifest, _ = small
    columns = manifest["datasets"]["t_renewal"]["columns"]

    def plain(folder: Path):
        cost = {"seconds": 120.0, "input_tokens": 50_000, "output_tokens": 8_000, "usd": 0.9}
        return submission(GOOD, cost=cost, model="recorded")

    found = run.estimate({"library": arms.library, "plain_agent": plain}, out, "t_renewal")
    assert found["measured"]["library"]["seconds"] > 0
    assert found["measured"]["library"]["usd"] == 0.0
    scale = 3 * sum(r * columns for _, _, r, _, _ in run.sets.OFFICIAL_SYNTHETIC) / found["cells"]
    assert found["projected"]["plain_agent"]["usd"] == pytest.approx(0.9 * scale, rel=1e-3)
    assert found["runs"] == 6 * 3 * 2
    assert "real datasets not chosen" in found["missing"]
    approval = {
        "name": "a user",
        "date": "2026-12-08",
        "approved_usd": 50,
        "estimate_sha256": found["estimate_sha256"],
    }
    (out / "cost-approval.json").write_text(json.dumps(approval), encoding="utf-8")
    assert run.check_approval(out / "cost-approval.json")["name"] == "a user"


SYSTEM = re.compile(
    r"^\s*(from|import)\s+(management|logos_data|logos_dataset|logos_agent|logos_exec)\b", re.M
)


def test_no_file_in_eval_imports_the_system():
    root = Path(__file__).resolve().parents[2]
    offenders = [p for p in root.rglob("*.py") if SYSTEM.search(p.read_text(encoding="utf-8"))]
    assert offenders == []

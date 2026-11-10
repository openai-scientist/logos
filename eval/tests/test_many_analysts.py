"""The many-analysts bench converts the teams' effect sizes as the study did, scores hand-built
runs against the team range and spread, reads a saved run folder, and checks the table it builds."""

from __future__ import annotations

import csv
import json
import math
import statistics
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from logos_eval import many_analysts as ma


def estimate(odds: float, *, metric: str = "log_odds_ratio", spread: float = 0.1) -> dict[str, Any]:
    return {
        "metric": metric,
        "value": math.log(odds),
        "ci_low": math.log(odds) - spread,
        "ci_high": math.log(odds) + spread,
        "p_value": 0.01,
    }


def line(run: int, main: float, *forks: float, failure: Any = None, **kwargs: Any) -> dict:
    return {
        "run": run,
        "failure": failure,
        "main": {"verdict": "supported", "estimate": estimate(main, **kwargs)},
        "forks": [{"verdict": "supported", "estimate": estimate(f, **kwargs)} for f in forks],
        "minutes": 1.0,
    }


def test_conversion_matches_the_study_for_every_team() -> None:
    with ma.TEAMS_FILE.open(encoding="utf-8", newline="") as handle:
        published = {
            int(row["team"]): (
                float(row["published_or"]),
                float(row["published_or_low"]),
                float(row["published_or_high"]),
            )
            for row in csv.DictReader(handle)
        }
    teams = ma.load_teams()
    assert len(teams) == 29
    for team in teams:
        assert (team.odds_ratio, team.low, team.high) == pytest.approx(
            published[team.team], rel=1e-3
        )
    # D and R rows are converted, not copied
    assert {t.units for t in teams} >= {"OR", "IRR", "D", "R"}


def test_team_summary_matches_the_published_range_and_median() -> None:
    summary = ma.team_summary(ma.load_teams())
    assert summary["min"] == pytest.approx(0.89, abs=0.005)
    assert summary["max"] == pytest.approx(2.93, abs=0.005)
    assert summary["median"] == pytest.approx(1.31, abs=0.005)


def test_odds_ratio_known_values_and_unknown_unit() -> None:
    assert ma.odds_ratio("D", 0.0) == 1.0
    assert ma.odds_ratio("D", 1.0) == pytest.approx(math.exp(math.pi / math.sqrt(3)))
    assert ma.odds_ratio("R", 0.5) == pytest.approx(ma.odds_ratio("D", 2 * 0.5 / math.sqrt(0.75)))
    with pytest.raises(ValueError, match="unknown effect size unit"):
        ma.odds_ratio("beta", 0.1)


def test_score_inside_and_outside_the_team_range() -> None:
    teams = ma.load_teams()
    inside = ma.score([line(1, 1.3), line(2, 1.2)], teams)
    assert inside["inside_range"] == {"count": 2, "total": 2, "passed": True}
    outside = ma.score([line(1, 1.3), line(2, 3.5)], teams)
    assert outside["inside_range"] == {"count": 1, "total": 2, "passed": False}
    assert outside["runs"][1]["inside_range"] is False
    # 3.5 with a tight interval overlaps only the wide intervals of teams 21 and 27
    assert outside["runs"][1]["teams_with_interval_overlap"] == 2
    assert outside["runs"][0]["teams_with_interval_overlap"] > 10


def test_score_spread_is_the_sd_of_log_odds_ratio_over_specifications() -> None:
    teams = ma.load_teams()
    wide = line(1, 1.0, 2.0, 4.0)
    narrow = line(2, 1.3, 1.31, 1.32)
    expected_wide = statistics.stdev(math.log(x) for x in (1.0, 2.0, 4.0))
    result = ma.score([wide], teams)
    assert result["spread"]["logos_sd_log"] == pytest.approx(expected_wide)
    assert result["spread"]["passed"] is (expected_wide <= result["teams"]["sd_log"])
    narrow_result = ma.score([narrow], teams)
    assert narrow_result["spread"]["passed"] is True
    # a positive control: the wide case has the larger spread
    assert expected_wide > narrow_result["spread"]["logos_sd_log"]


def test_score_spread_needs_three_specifications() -> None:
    result = ma.score([line(1, 1.3, 1.4)], ma.load_teams())
    assert result["spread"]["passed"] is None
    assert result["runs"][0]["specs"] == 2


def test_score_lists_failed_and_not_comparable_runs() -> None:
    lines = [
        line(1, 1.3),
        line(2, 1.3, failure="TIMEOUT"),
        {"run": 3, "failure": None, "main": None, "forks": [], "minutes": 1.0},
        line(4, 0.2, metric="linear_coefficient"),
    ]
    result = ma.score(lines, ma.load_teams())
    assert result["runs_valid"] == 2
    assert [item["run"] for item in result["runs_left_out"]] == [2, 3]
    assert result["not_comparable"] == [{"run": 4, "metric": "linear_coefficient"}]
    assert result["inside_range"]["total"] == 1
    assert "not comparable: run 4 metric linear_coefficient" in ma.format_score(result)


def test_score_without_runs_passes_nothing() -> None:
    result = ma.score([], ma.load_teams())
    assert result["inside_range"]["passed"] is None
    assert result["spread"]["passed"] is None


def test_run_line_reads_main_and_forks_of_the_primary_hypothesis(tmp_path: Path) -> None:
    objects = tmp_path / "objects"
    objects.mkdir()
    (tmp_path / "events.jsonl").write_text("{}\n", encoding="utf-8")
    bundle = {
        "verdicts": [
            {
                "experiment_id": "H1-main",
                "hypothesis_id": "H1",
                "verdict": "supported",
                "gate": "primary",
            },
            {
                "experiment_id": "H2-main",
                "hypothesis_id": "H2",
                "verdict": "not_shown",
                "gate": "secondary",
            },
        ],
        "confirmatory_results": [
            {"experiment_id": "H1-main", "estimate": estimate(1.3)},
            {"experiment_id": "H2-main", "estimate": estimate(5.0)},
        ],
        "robustness": [
            {
                "kind": "fork",
                "hypothesis_id": "H1",
                "experiment_id": "H1-fork1",
                "verdict": "supported",
                "estimate": estimate(1.2),
            },
            {
                "kind": "fork",
                "hypothesis_id": "H2",
                "experiment_id": "H2-fork1",
                "verdict": "supported",
                "estimate": estimate(9.0),
            },
            {
                "kind": "negative_control",
                "hypothesis_id": "H1",
                "experiment_id": "H1-nc",
                "estimate": estimate(1.0),
            },
        ],
    }
    (objects / "execution.bundle.json").write_text(json.dumps(bundle), encoding="utf-8")
    saved = ma.run_line(7, ma.e2e.Record(), tmp_path, 2.0)
    assert saved["main"]["experiment_id"] == "H1-main"
    assert saved["main"]["estimate"]["value"] == pytest.approx(math.log(1.3))
    assert [f["experiment_id"] for f in saved["forks"]] == ["H1-fork1"]
    assert ma.run_line(8, ma.e2e.Record(), tmp_path / "nothing", 1.0)["main"] is None


def test_build_table_adds_skin_tone_and_rejects_a_wrong_file(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frame = pd.DataFrame({"rater1": [0.0, 1.0, None], "rater2": [0.5, 1.0, 0.25], "redCards": 0})
    data = frame.to_csv(index=False).encode()
    with pytest.raises(ma.KitError, match="hash mismatch"):
        ma.build_table(data)
    monkeypatch.setattr(ma, "CSV_SHA256", ma._sha256(data))
    monkeypatch.setattr(ma, "ROWS", 3)
    table = ma.build_table(data)
    assert table[ma.SKIN_TONE].iloc[:2].tolist() == [0.25, 1.0]
    assert math.isnan(table[ma.SKIN_TONE].iloc[2])  # a missing rater gives no tone
    monkeypatch.setattr(ma, "ROWS", 4)
    with pytest.raises(ma.KitError, match="rows"):
        ma.build_table(data)

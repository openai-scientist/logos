"""The stability report counts what varied between saved chains and holds no result number."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from logos_contract.handoff import (
    HANDOFF_SCHEMAS,
    AnalysisPlan,
    DatasetSnapshot,
    EvidenceBundle,
    HypothesisSet,
)

from logos_eval import stability
from logos_eval.e2e_checks import schema_filename

#: The saved plant chains are not in the repository and `plans/` is absent in a worktree: name the
#: `planted` folder in this variable, or the test skips.
PLANTED = Path(
    os.environ.get(
        "LOGOS_PLANTED_RUNS",
        Path(__file__).resolve().parents[2] / "plans" / "evidence" / "e2e" / "planted",
    )
)

ESTIMATE = 0.7351928
P_VALUE = 0.0421337


def write_chain(
    root: Path,
    name: str,
    *,
    sha: str = "aaa",
    covariates: tuple[str, ...] = ("age", "gender"),
    verdict: str = "supported",
    tokens: int = 1000,
    skip: type | None = None,
) -> Path:
    folder = root / name
    (folder / "objects").mkdir(parents=True)
    objects = {
        DatasetSnapshot: {"sources": [{"sha256": sha}]},
        HypothesisSet: {"hypotheses": []},
        AnalysisPlan: {
            "hypotheses": [
                {
                    "id": "H1",
                    "program": {
                        "experiment_id": "H1-main",
                        "exposure": ["sleep"],
                        "outcome": ["mark"],
                        "covariates": list(covariates),
                    },
                }
            ]
        },
        EvidenceBundle: {
            "verdicts": [
                {
                    "experiment_id": "H1-main",
                    "hypothesis_id": "H1",
                    "verdict": verdict,
                    "gate": "primary",
                    "p": P_VALUE,
                },
                {
                    "experiment_id": "H1-fork-1",
                    "hypothesis_id": "H1",
                    "verdict": "inconclusive",
                    "gate": "none",
                },
            ],
            "confirmatory_results": [{"estimate": {"value": ESTIMATE}}],
        },
    }
    for cls, body in objects.items():
        if cls is skip:
            continue
        path = folder / "objects" / schema_filename(HANDOFF_SCHEMAS[cls])
        path.write_text(json.dumps(body), encoding="utf-8")
    events = [
        {
            "type": "run.cost",
            "stage_key": "dataset",
            "stage_run_id": "s1",
            "payload": {"usage": {"stage": {"input_tokens": tokens, "output_tokens": 0}}},
        }
    ]
    (folder / "events.jsonl").write_text("\n".join(json.dumps(e) for e in events), encoding="utf-8")
    (folder / "run.json").write_text(json.dumps({"stages": []}), encoding="utf-8")
    return folder


def only_table(report: dict) -> dict:
    assert len(report["tables"]) == 1
    return next(iter(report["tables"].values()))


def test_identical_chains_agree_fully(tmp_path):
    folders = [write_chain(tmp_path, f"r{i}") for i in range(3)]
    table = only_table(stability.build_report(folders))
    pair = table["per_pair"]["sleep -> mark"]
    assert table["number_of_runs"] == 3
    for key in ("adjustment_set", "verdict", "gate"):
        assert pair[key]["distinct"] == 1
        assert pair[key]["agree_with_most_common"] == "3 of 3"
    assert pair["adjustment_set"]["jaccard_min"] == 1.0
    assert table["pairs_tested"]["distinct"] == 1
    assert table["tokens"]["dataset"] == {
        "runs": 3,
        "of_runs": 3,
        "min": 1000,
        "median": 1000,
        "max": 1000,
    }


def test_a_pair_reports_its_main_analysis_and_not_a_robustness_fork(tmp_path):
    table = only_table(stability.build_report([write_chain(tmp_path, "r")]))
    pair = table["per_pair"]["sleep -> mark"]
    assert pair["verdict"]["counts"] == {"supported": 1}
    assert pair["gate"]["counts"] == {"primary": 1}


def test_different_adjustment_sets_give_their_overlap(tmp_path):
    folders = [
        write_chain(tmp_path, "a", covariates=("age", "gender")),
        write_chain(tmp_path, "b", covariates=("age", "gender", "prior")),
        write_chain(tmp_path, "c", covariates=("age", "gender"), verdict="trivial", tokens=3000),
    ]
    table = only_table(stability.build_report(folders))
    pair = table["per_pair"]["sleep -> mark"]
    sets = pair["adjustment_set"]
    assert sets["distinct"] == 2
    assert sets["agree_with_most_common"] == "2 of 3"
    assert sets["jaccard_min"] == pytest.approx(2 / 3, abs=0.01)
    assert sets["jaccard_mean"] == pytest.approx((2 / 3 + 1 + 2 / 3) / 3, abs=0.01)
    assert pair["verdict"]["counts"] == {"supported": 2, "trivial": 1}
    assert table["tokens"]["dataset"]["max"] == 3000
    assert table["tokens"]["dataset"]["median"] == 1000


def test_a_missing_object_makes_a_run_incomplete_and_it_is_not_counted(tmp_path):
    good = write_chain(tmp_path, "good")
    bad = write_chain(tmp_path, "bad", skip=EvidenceBundle, covariates=("zzz",))
    report = stability.build_report([good, bad])
    table = only_table(report)
    assert table["number_of_runs"] == 1
    assert table["per_pair"]["sleep -> mark"]["adjustment_set"]["counts"] == {"age, gender": 1}
    assert report["incomplete"] == [{"run": str(bad), "missing": ["evidence bundle"]}]
    assert "missing evidence bundle" in stability.render_markdown(report)


def test_chains_are_grouped_by_the_digest_of_the_table(tmp_path):
    folders = [
        write_chain(tmp_path, "a", sha="one"),
        write_chain(tmp_path, "b", sha="one"),
        write_chain(tmp_path, "c", sha="two"),
    ]
    report = stability.build_report(folders)
    assert {k: v["number_of_runs"] for k, v in report["tables"].items()} == {"one": 2, "two": 1}


def test_the_report_holds_no_estimate_or_p_value(tmp_path):
    folders = [write_chain(tmp_path, f"r{i}") for i in range(2)]
    # positive control: the saved objects do hold the numbers, so the search can find them
    saved = json.dumps(stability.read_chain(folders[0]).objects)
    assert str(ESTIMATE) in saved and str(P_VALUE) in saved
    report = stability.build_report(folders, note="two repeats")
    text = json.dumps(report) + stability.render_markdown(report)
    assert str(ESTIMATE) not in text and str(P_VALUE) not in text
    assert "two repeats" in text


def test_the_command_writes_both_files(tmp_path, capsys):
    folders = [str(write_chain(tmp_path, f"r{i}")) for i in range(2)]
    out, md = tmp_path / "report.json", tmp_path / "report.md"
    code = stability.main(["--out", str(out), "--markdown", str(md), "--note", "hello", *folders])
    assert code == 0
    assert json.loads(out.read_text(encoding="utf-8"))["note"] == "hello"
    assert "Note: hello" in md.read_text(encoding="utf-8")
    assert stability.main(["--out", str(out), "--markdown", str(md), str(tmp_path / "none")]) == 2


@pytest.mark.skipif(
    not (PLANTED / "plant-run").is_dir(),
    reason="the saved plant chains (plans/evidence/e2e/planted, not in the repository; "
    "set LOGOS_PLANTED_RUNS to that folder) are needed",
)
def test_the_three_saved_plant_chains_are_counted_as_one_table():
    # These chains had code changes between them, and plant-run-2 and plant-run-3 used named
    # questions: they show the shape of the report, not the stability of one code version.
    folders = [PLANTED / n for n in ("plant-run", "plant-run-2", "plant-run-3")]
    report = stability.build_report(folders)
    table = only_table(report)
    assert table["number_of_runs"] == 3
    assert report["incomplete"] == []
    assert table["pairs_tested"]["runs"] == 3
    assert table["per_pair"]
    text = json.dumps(report)
    assert "p_value" not in text and "ci_low" not in text

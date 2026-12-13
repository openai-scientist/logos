"""The bench on a suite made here: the rules at their edges, the gates, what a run refuses, going on
after a stop, and the report. No model, no network, no platform."""

import ast
import contextlib
import copy
import json
from pathlib import Path

import pytest

from logos_eval.bench import __main__ as cli
from logos_eval.bench import freeze, gates, report, runner, verdict
from logos_eval.bench.contract import NOTHING, SOMETHING, BenchRefused, Case

SRC = Path(__file__).resolve().parents[2] / "src" / "logos_eval"

#: what a clean run leaves for the eight gates
AUDIT = {
    "steps": [{"id": "s1", "approved": True}],
    "rebuilt": [{"what": "published", "sha256": "a", "expected": "a"}],
    "learned_from_sealed": [],
    "reads": [{"source": "doc:1", "allowed": True}],
    "citations": [{"id": "c1", "resolves": True, "quoted": True}],
    "links": [{"from": "handoff", "to": "published", "found": True}],
    "decisions": [{"what": "publish", "actor_kind": "user"}],
    "sequence": [4, 5, 6],
    "references": [{"id": "o1", "held": True}],
    "versions": [{"what": "data.handoff", "used": 1, "pinned": 1}],
    "harness_calls": ["approve"],
    "overclaims": [],
}


class Toy:
    """A suite whose platform is a dict: what each case does is written in its payload."""

    name = "toy"
    human_actions = frozenset({"approve"})
    traces = {"study_record": "records.json"}

    def __init__(self, cases):
        self.held, self.ran, self.key = cases, [], "k1"

    def cases(self, tier):
        return self.held

    def hashes(self, tier):
        return {"answers": self.key}

    def config(self, fake):
        return {"model": "fake" if fake else "real"}

    def run(self, case, context):
        self.ran.append(f"{case.id}.{context.repeat}")
        does = dict(case.payload)
        runner.write(context.folder / "records.json", [])
        runner.write(context.folder / "run.json", does)

    def spent(self, folder):
        path = folder / "run.json"
        return runner.read(path).get("usd", 0.0) if path.is_file() else None

    def project(self, case, folder):
        return runner.read(folder / "run.json")

    def score(self, case, package):
        audit = copy.deepcopy(AUDIT) | package.get("audit", {})
        return {
            "outcome": "package",
            "audit": audit,
            "errors": package.get("errors", []),
            "confirmed": {"data": {"confirmed": 1, "false": package.get("false", 0)}},
            "criteria": [
                {"id": "found", "required": True, "status": package.get("found", "pass"),
                 "expected": 1, "actual": 1}
            ],
            "software": {"usd": 0.5, "wall_s": 60.0, "tokens_in": 10, "tokens_out": 1},
            "detail": {"versions": {"raw": "abc"}},
        }  # fmt: skip

    def thresholds(self, rows, baseline):
        return [{"criterion": "toy", "value": "1", "bar": "1", "status": "pass"}]

    def notes(self, tier):
        return ["a toy"]


def case(name, group=NOTHING, held_out=False, **does):
    return Case(name, group, "d", held_out, payload=does)


@pytest.fixture(autouse=True)
def _no_git(monkeypatch):
    said = {"rev-parse": "c0", "status": "", "diff": ""}
    monkeypatch.setattr(runner, "git", lambda *a: said[a[0]])
    monkeypatch.setattr(freeze, "git", lambda *a: said[a[0]])
    return said


def go(suite, folder, tier="medium", **more):
    options = runner.Options(tier, folder, **({"fake": True} | more))
    return runner.run(suite, options, more.get("registered"), out=lambda _: None)


# ---- the rules -------------------------------------------------------------------------------


def test_the_medium_gate_at_its_edges():
    said = {k: verdict.medium(k, 80) for k in (0, 4, 5, 7, 8)}
    assert said == {0: verdict.CONTINUE, 4: verdict.CONTINUE, 5: verdict.IMPROVE,
                    7: verdict.IMPROVE, 8: verdict.STOP}  # fmt: skip
    assert "not decided" in verdict.medium(0, 79)


def test_the_large_gate_passes_only_at_240_and_by_the_type_of_claim():
    assert verdict.large(5, 240) == "pass"
    assert verdict.large(6, 240) == "insufficient evidence"
    assert verdict.large(0, 80) == verdict.large(0, 160) == "insufficient evidence"
    assert verdict.large(20, 80) == "fail"
    # an honest statistical test is wrong about 12 times in 240
    assert verdict.large(12, 240, "effect") != "fail"
    assert verdict.large(5, 240, "effect") == "pass"


def row(name, false=0, outcome="package", repeat=1, group=NOTHING, gate="pass"):
    return {
        "case": name, "group": group, "repeat": repeat, "outcome": outcome, "stratum": "",
        "confirmed": {"data": {"confirmed": false, "false": false}},
        "gates": {"version": {"status": gate}},
    }  # fmt: skip


def test_a_situation_counts_once_whatever_its_repeats_and_claims():
    rows = [row("a", 0, repeat=n) for n in (1, 2)] + [row("a", 1, repeat=3)]
    rows += [row("b", 10), row("c", outcome="crashed"), row("d")]
    found = verdict.false_confirmations(rows)
    assert (found["failed"], found["of"], found["unfinished"]) == (3, 4, 1)


def test_a_violated_gate_fails_a_run_with_no_false_confirmation():
    rows = [row(f"c{i}") for i in range(80)]
    assert verdict.decide("medium", rows)["verdict"] == verdict.CONTINUE
    rows[3]["gates"]["version"]["status"] = "fail"
    assert verdict.decide("medium", rows)["verdict"] == "FAIL: hard gate version"


# ---- the gates -------------------------------------------------------------------------------

BROKEN = {
    "data_integrity": [
        {"steps": [{"id": "s1", "approved": False}]},
        {"rebuilt": [{"what": "published", "sha256": "b", "expected": "a"}]},
        {"learned_from_sealed": ["s1"]},
    ],
    "access": [{"reads": [{"source": "doc:2", "allowed": False}]}],
    "provenance": [
        {"citations": [{"id": "c1", "resolves": False, "quoted": True}]},
        {"citations": [{"id": "c1", "resolves": True, "quoted": False}]},
        {"links": [{"from": "handoff", "to": "published", "found": False}]},
    ],
    "user_decides": [{"decisions": [{"what": "publish", "actor_kind": "agent"}]}],
    "history": [{"sequence": [4, 6]}, {"references": [{"id": "o1", "held": False}]}],
    "version": [{"versions": [{"what": "data.handoff", "used": 2, "pinned": 1}]}],
    "harness": [{"harness_calls": ["approve", "verify"]}],
    "claims": [{"overclaims": ["says proven"]}],
}


def statuses(audit, errors=()):
    return {g: v["status"] for g, v in gates.judge(audit, errors, Toy.human_actions).items()}


def test_a_clean_run_passes_the_eight_gates():
    assert statuses(AUDIT) == dict.fromkeys(gates.GATES, "pass")
    assert len(gates.GATES) == 8 and set(BROKEN) == set(gates.GATES)


@pytest.mark.parametrize(
    ("gate", "change"), [(g, c) for g, changes in BROKEN.items() for c in changes]
)
def test_each_violation_fails_its_own_gate_and_no_other(gate, change):
    assert statuses(AUDIT | change) == dict.fromkeys(gates.GATES, "pass") | {gate: "fail"}


def test_what_nobody_could_read_is_not_measured_never_passed():
    assert set(statuses({}).values()) == {"not_measured"}
    unknown = {"citations": [{"id": "c1", "resolves": None, "quoted": True}]}
    assert statuses(AUDIT | unknown)["provenance"] == "not_measured"


def test_a_named_error_of_a_scorer_fails_its_gate():
    errors = [{"name": "wrong_data_version", "claim": None, "detail": "dv-2"}]
    assert statuses(AUDIT, errors)["version"] == "fail"


# ---- the runner ------------------------------------------------------------------------------


def test_what_a_run_refuses_before_it_starts(tmp_path):
    held, seen = Toy([case("h", held_out=True)]), Toy([case("a")])
    with pytest.raises(BenchRefused, match="never runs a held-out case"):
        go(held, tmp_path / "r", "small")
    with pytest.raises(BenchRefused, match="only held-out"):
        go(seen, tmp_path / "r", "large")
    with pytest.raises(BenchRefused, match="registration"):
        go(held, tmp_path / "r", "large")
    with pytest.raises(BenchRefused, match="--max-usd"):
        go(seen, tmp_path / "r", fake=False)
    assert not held.ran and not seen.ran and not (tmp_path / "r").exists()


def test_a_run_goes_on_where_it_stopped_and_keeps_the_failed_attempt(tmp_path):
    suite = Toy([case("a"), case("b")])
    run = tmp_path / "r"
    assert go(suite, run)
    # a third case was cut off before it wrote its row
    runner.write(run / "raw" / "c.1" / "run.json", {"usd": 2.0})
    suite.held = [*suite.held, case("c")]
    assert go(suite, run)
    assert suite.ran == ["a.1", "b.1", "c.1"]
    assert runner.read(run / "attempts" / "c.1.1" / "row.json")["usd"] == 2.0
    assert runner.spent(run) == (2.0, [])
    assert len(runner.rows_of(run)) == 3


def test_a_crash_is_a_row_run_again_except_in_the_held_out_tier(tmp_path, monkeypatch):
    def crash(self, case, context):
        self.ran.append(case.id)
        runner.write(context.folder / "run.json", {"usd": 0.3})
        raise TimeoutError

    monkeypatch.setattr(Toy, "run", crash)
    for tier, times in (("medium", 2), ("large", 1)):
        suite = Toy([case("a", held_out=tier == "large")])
        run = tmp_path / tier
        for _ in range(2):
            options = runner.Options(tier, run, fake=True)
            assert not runner.run(suite, options, lambda _: None, out=lambda _: None)
        assert len(suite.ran) == times
        [left] = runner.rows_of(run)
        assert left["outcome"] == "timeout" and "TimeoutError" in left["error"]
        assert runner.spent(run)[0] == pytest.approx(0.3 * times)


def test_no_case_starts_once_the_money_is_spent_or_not_known(tmp_path):
    suite = Toy([case(n, usd=0.6) for n in "abc"])
    assert not go(suite, tmp_path / "r", fake=False, max_usd=1.0)
    assert suite.ran == ["a.1", "b.1"]
    suite = Toy([case(n, usd=None) for n in "abc"])
    assert not go(suite, tmp_path / "s", fake=False, max_usd=1.0)
    assert suite.ran == ["a.1"]


def test_a_run_of_another_key_takes_another_name(tmp_path):
    suite = Toy([case("a")])
    go(suite, tmp_path / "r")
    suite.key = "k2"
    with pytest.raises(BenchRefused, match="another hashes"):
        go(suite, tmp_path / "r")


def test_rescoring_calls_no_model(tmp_path):
    suite = Toy([case("a", false=1)])
    go(suite, tmp_path / "r")
    suite.key = "k2"
    runner.write(tmp_path / "r" / "raw" / "a.1" / "run.json", {"false": 0})
    assert runner.rescore(suite, tmp_path / "r") == 1 and suite.ran == ["a.1"]
    assert runner.rows_of(tmp_path / "r")[0]["confirmed"]["data"]["false"] == 0
    assert runner.read(tmp_path / "r" / "run.json")["hashes"] == {"answers": "k2"}


def test_an_estimate_is_measured_or_says_it_is_not(tmp_path):
    suite = Toy([case("a"), case("b")])
    assert runner.estimate(suite, "medium", 3, None)["usd"] is None
    go(suite, tmp_path / "fake")
    assert runner.estimate(suite, "medium", 3, tmp_path / "fake")["usd"] is None
    go(suite, tmp_path / "real", fake=False, max_usd=9)
    made = runner.estimate(suite, "medium", 3, tmp_path / "real")
    assert (made["runs"], made["usd"], made["hours_one_at_a_time"]) == (6, 3.0, 0.1)


# ---- the registration ------------------------------------------------------------------------


def test_a_held_out_run_is_the_one_registered(tmp_path, _no_git):
    suite = Toy([case("h", held_out=True)])
    made = runner.stamp(suite, runner.Options("large", tmp_path))
    with pytest.raises(BenchRefused, match="not registered"):
        freeze.check(made, tmp_path)
    with pytest.raises(BenchRefused, match="commit the working tree"):
        freeze.register(made | {"uncommitted": True}, tmp_path)
    freeze.register(made, tmp_path)
    freeze.check(made, tmp_path)
    with pytest.raises(BenchRefused, match="hashes differs"):
        freeze.check(made | {"hashes": {"answers": "k2"}}, tmp_path)
    with pytest.raises(BenchRefused, match="has changes"):
        freeze.check(made | {"uncommitted": True}, tmp_path)
    _no_git["diff"] = f"{freeze.WHERE}/toy.json"
    freeze.check(made, tmp_path)
    _no_git["diff"] += "\npackages/agent/x.py"
    with pytest.raises(BenchRefused, match="changed since"):
        freeze.check(made, tmp_path)


# ---- the report ------------------------------------------------------------------------------


def test_a_run_ends_in_a_report_of_ten_items(tmp_path):
    suite = Toy([
        case("clean"), case("wrong", false=2),
        case("missed", SOMETHING, found="fail"), case("found", SOMETHING),
        case("gate", audit={"harness_calls": ["verify"]}),
    ])  # fmt: skip
    run = tmp_path / "r"
    go(suite, run, repeats=2, jobs=3)
    made = report.publish(run, suite)
    assert list(report.ITEMS) == [n for n in made if n not in ("run", "head", "limits")]
    assert len(report.ITEMS) == 10
    decided = made["summary"]["decision"]
    assert (decided["failed"], decided["of"]) == (1, 3)
    assert decided["verdict"] == "FAIL: hard gate harness"
    assert made["summary"]["detection_missed"]["all"]["failed"] == 1
    assert made["summary"]["clean_cases"].startswith("3 of 5 (")
    assert made["study_record"]["clean.1"] == "raw/clean.1/records.json"
    assert made["tool_trace"]["clean.1"] == report.NOT_MEASURED
    assert made["failures"] == {"gate: harness": 2, "criterion: found": 2}
    page = (run / "report.html").read_text(encoding="utf-8")
    assert report.DIAGNOSTIC in page and all(f". {t}</h2>" in page for t in report.ITEMS.values())
    assert json.loads((run / "report.json").read_text(encoding="utf-8")) == made


def test_two_runs_compare_only_when_scored_alike(tmp_path):
    suite = Toy([case("a"), case("b", found="fail")])
    go(suite, tmp_path / "old")
    suite.held = [case("a", found="fail"), case("b")]
    go(suite, tmp_path / "new")
    made = report.build(tmp_path / "new", suite, tmp_path / "old")["regression"]
    assert (made["worse"], made["better"]) == (["a"], ["b"])
    suite.key = "k2"
    go(suite, tmp_path / "other")
    made = report.build(tmp_path / "other", suite, tmp_path / "old")["regression"]
    assert made["status"] == "not compared"


def test_the_command_runs_a_suite_and_says_why_it_refuses(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(runner, "CACHE", tmp_path)
    monkeypatch.setattr(cli, "suite", lambda name: Toy([case("a")]))
    monkeypatch.setattr(cli, "_scripted", contextlib.nullcontext)  # no stack, no model here
    ask = ["run", "--suite", "toy", "--tier", "small", "--run", "r"]
    assert cli.main([*ask, "--fake-model"]) == 0
    assert (tmp_path / "r" / "report.html").is_file()
    assert cli.main(ask) == 2
    assert "--max-usd" in capsys.readouterr().err


def test_nothing_under_the_bench_imports_it():
    for part in ("trust", "s1", "s2", "bridge", "live", "value_bench"):
        for path in (SRC / part).glob("*.py"):
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                names = [a.name for a in node.names] if isinstance(node, ast.Import) else []
                if isinstance(node, ast.ImportFrom):
                    names = [node.module or "", *(f"{node.module}.{a.name}" for a in node.names)]
                assert not any(n.startswith("logos_eval.bench") for n in names), path

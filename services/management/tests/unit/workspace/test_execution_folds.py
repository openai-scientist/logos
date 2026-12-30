"""``folds(config)`` in the assistant's analysis: the run's own out-of-fold predictions of the
development rows, from the platform's harness run again on the same splits and seeds."""

from __future__ import annotations

import base64
import json
import shutil
import subprocess
import sys
from types import SimpleNamespace
from uuid import uuid4

import pytest

np = pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")
pytest.importorskip("sklearn")

from logos_design import fill  # noqa: E402
from logos_design.check import sandbox_files  # noqa: E402
from logos_design.model import (  # noqa: E402
    ColumnFact,
    DataFacts,
    Decisions,
    Deviation,
    HandedRule,
    QuestionFacts,
    Sealed,
)
from logos_design.runfn import source  # noqa: E402
from logos_execution import rerun_package  # noqa: E402
from logos_execution.plan import run_plan  # noqa: E402

from management.workspace import sandbox  # noqa: E402
from management.workspace.execution import analyse, service  # noqa: E402
from management.workspace.execution.analyse import PRELUDE, marks  # noqa: E402
from tests.helpers import python_here  # noqa: E402

DEV, SEALED = 160, 40


def _protocol():
    data = DataFacts(
        handoff_schema_version="1.2", workspace_id="ws", data_version_id="dv",
        clean_version_id="cv", clean_sha256="a" * 64, rows=DEV + SEALED, outcome="y",
        outcome_kind="binary", positive_class="yes",
        columns=[ColumnFact(name="y", role="outcome"), *(ColumnFact(name=f"x{i}") for i in (1, 2))],
        constraints=[HandedRule(kind="sealed_part", columns=[])], readiness="confirmation",
        sealed=Sealed(method="random", rows=SEALED), looks=[], published=True,
    )  # fmt: skip
    question = QuestionFacts(
        object_id="q", version=1, status="approved", question_type="predict",
        text="Can x1 and x2 predict y better than the baseline?", looked="before",
    )  # fmt: skip
    decisions = Decisions(
        level="confirmation", outcome="y", primary_metric="average_precision", sesoi=0.01,
        known_before="Only the column list.", sesoi_basis="practical",
        sesoi_source="The team acts on a gain of one point.",
    )  # fmt: skip
    quick = [
        Deviation(field="validation.tuning", standard_value="small_random_search", value="none",
                  reason="A test of the analysis sandbox, not of the tuning: no search."),
        Deviation(field="validation.repeats", standard_value=5, value=2,
                  reason="A test of the analysis sandbox: two repeats keep it quick."),
        Deviation(field="validation.folds", standard_value=5, value=3,
                  reason="A test of the analysis sandbox: three folds keep it quick."),
    ]  # fmt: skip
    return fill(question, data, decisions, deviations=quick).protocol


def test_folds_gives_every_development_row_its_out_of_fold_prediction(tmp_path, monkeypatch):
    monkeypatch.setattr(subprocess, "run", python_here.run)  # the harness the code starts
    protocol = _protocol()
    rng = np.random.default_rng(3)
    x1, x2 = rng.normal(size=DEV), rng.normal(size=DEV)
    y = np.where(rng.random(DEV) < 1 / (1 + np.exp(-2 * x1)), "yes", "no")
    pd.DataFrame({"x1": x1, "x2": x2, "y": y}).to_parquet(tmp_path / "table.parquet")
    plan = run_plan(protocol, "development")
    (tmp_path / "plan.json").write_text(json.dumps(plan))
    (tmp_path / "runfn.py").write_text(source(protocol))
    (tmp_path / "harness.py").write_bytes(sandbox_files()["harness.py"])
    (tmp_path / "prelude.py").write_text(PRELUDE)
    config, other = (c["id"] for c in plan["configs"][:2])
    (tmp_path / "analysis.py").write_text(
        f"d, e = folds({config!r}), folds({other!r})\n"
        "print(json.dumps({'rows': len(d), 'unique': int(d.index.nunique()),\n"
        "    'repeats': int(d['repeat'].nunique()), 'cols': list(d.columns),\n"
        "    'paired': bool(d.index.equals(e.index) and d[['repeat', 'fold', 'y']].equals(\n"
        "        e[['repeat', 'fold', 'y']])), 'differ': bool((d.p != e.p).any()),\n"
        "    'y_matches': bool((d.y == y.loc[d.index]).all())}))\n"
    )
    done = python_here.run_script(["prelude.py"], tmp_path)
    assert done.returncode == 0, done.stderr[-2000:]
    seen = json.loads(done.stdout.strip().splitlines()[-1])
    assert seen["cols"] == ["repeat", "fold", "y", "p"] and seen["y_matches"]
    assert seen["paired"] and seen["differ"]  # two configurations compare by position
    # each development row is scored once in each repeat of the folds, never trained on there
    assert seen["unique"] == DEV and seen["rows"] == DEV * seen["repeats"] == DEV * 2


def _sandbox(tmp_path, code: str, fresh: bool = False) -> tuple[str, list]:
    """The prelude run on two rows with the run's predictions of one configuration beside it:
    what the code printed, and what the prelude marked read."""
    protocol = _protocol()
    pd.DataFrame({"x1": [0.1, 0.2], "x2": [1.0, 2.0], "y": ["yes", "no"]}).to_parquet(
        tmp_path / "table.parquet"
    )
    plan = run_plan(protocol, "development")
    config = plan["configs"][0]["id"]
    (tmp_path / "plan.json").write_text(json.dumps(plan))
    (tmp_path / "runfn.py").write_text(source(protocol))
    (tmp_path / "prelude.py").write_text(PRELUDE)
    pd.DataFrame({"row": [1, 0], "repeat": [0, 0], "fold": [0, 1], "value": [0.3, 0.8]}).to_parquet(
        tmp_path / f"pred_{config}.parquet"
    )
    (tmp_path / "analysis.py").write_text(code.replace("CONFIG", repr(config)))
    done = (
        subprocess.run([sys.executable, "prelude.py"], cwd=tmp_path, capture_output=True,
                       text=True, check=False)  # noqa: S603 - a process of its own to break
        if fresh else python_here.run_script(["prelude.py"], tmp_path)
    )  # fmt: skip
    assert done.returncode == 0, done.stderr[-2000:]
    stderr, read = marks(done.stderr)
    assert "logos:" not in stderr
    _sandbox.watched = analyse.watch([read])
    return done.stdout, [m for m in read if "folds" in m]


def test_reading_the_runs_under_another_name_is_marked_as_it_happens(tmp_path):
    """Integrity rule 2: the read is seen at run time, not in the words of the code."""
    out, read = _sandbox(
        tmp_path,
        "import sys\nsys.stderr.write('half a line')\nf = folds\nd = f(CONFIG)\nprint(len(d))\n",
    )
    assert out.strip() == "2" and len(read) == 1 and set(read[0]) == {"folds"}
    assert _sandbox.watched["prelude"] == {"finished": True, "intact": True}
    out, read = _sandbox(tmp_path, "d = globals()['fol' + 'ds'](CONFIG)\n")
    assert len(read) == 1
    # the run's predictions are not on the disk for the code to open beside the helper
    out, read = _sandbox(
        tmp_path,
        "import os\nprint(sorted(n for n in os.listdir('.') "
        "if n.startswith('pred_') or n == 'harness.py'))\n",
    )
    assert out.strip() == "[]" and read == []


@pytest.mark.parametrize(
    ("fresh", "code", "prelude"),
    [
        # the process ends before the prelude can mark the end
        (True, "import os\nos._exit(0)\n", {"finished": False, "intact": None}),
        # the marking function is replaced, then the runs are read unmarked
        (
            False,
            "folds.__globals__['_results_read'] = lambda what: None\nfolds(CONFIG)\n",
            {"finished": True, "intact": False},
        ),
        # the locked model is put back as it was, to fit it unmarked
        (
            False,
            "runfn.build = folds.__globals__['_build']\n",
            {"finished": True, "intact": False},
        ),
    ],
)
def test_a_code_that_breaks_the_prelude_leaves_a_finding(tmp_path, fresh, code, prelude):
    """In a process of its own where the code ends it, as in the sandbox."""
    _, read = _sandbox(tmp_path, code, fresh=fresh)
    watched = _sandbox.watched
    assert read == [] and watched["prelude"] == prelude
    assert len(watched["findings"]) == 1 and "may be incomplete" in watched["findings"][0]


async def run_analyse(
    tmp_path, monkeypatch, code: str, client=None, *, frozen: tuple | None = None
) -> tuple[list, str]:
    """``analyse`` on two rows, its database stood in for: what it recorded, and the
    configuration of the run's predictions sent beside the code. ``client``: the sandbox the
    code runs in (a folder of this process when None). ``frozen``: the rows, the run's
    predictions and its frozen record (the ``frozen`` fixture), for the platform's own check."""
    protocol = _protocol()
    config = run_plan(protocol, "development")["configs"][0]["id"]
    pd.DataFrame({"x1": [0.1, 0.2], "x2": [1.0, 2.0], "y": ["yes", "no"]}).to_parquet(
        tmp_path / "t.parquet"
    )
    pd.DataFrame({"row": [1, 0], "repeat": [0, 0], "fold": [0, 1], "value": [0.3, 0.8]}).to_parquet(
        tmp_path / "p.parquet"
    )
    predicted = {f"pred_{config}.parquet": (tmp_path / "p.parquet").read_bytes()}
    table = (tmp_path / "t.parquet").read_bytes()
    done = {}
    if frozen is not None:
        table, predicted, run = frozen
        done = {("d", "development"): run}
    kept: list[tuple[str, dict]] = []

    class Session:
        def __init__(self, files):
            self.root = tmp_path / f"run{len(list(tmp_path.glob('run*')))}"
            self.root.mkdir()
            for name, entry in files.items():
                (self.root / str(name)).write_bytes(entry.content)

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_):
            return None

        async def exec(self, _command, timeout):
            done = python_here.run_script(["prelude.py"], self.root)
            return SimpleNamespace(exit_code=done.returncode, stdout=done.stdout.encode(),
                                   stderr=done.stderr.encode())  # fmt: skip

        async def read(self, path):
            return open(self.root / path, "rb")

    class Client:
        async def create(self, manifest, options):
            return Session(manifest.entries)

        async def delete(self, _session):
            return None

    class Db:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_):
            return None

        async def get(self, *_):
            return None

    def given(value):
        async def give(*_, **__):
            return value

        return give

    async def append(_db, _workspace, *, kind, payload, **_):
        kept.append((kind, payload))
        return SimpleNamespace(seq=len(kept))

    member = {"member": "H1", "data_workspace_id": str(uuid4()), "run_source": source(protocol)}
    family = SimpleNamespace(protocols={"d": protocol}, member=lambda _: member, ref={},
                             confirms=[])  # fmt: skip
    state = SimpleNamespace(family=family, reading=None, seen=None, seal=None, done=done,
                            analyses=[])  # fmt: skip
    for module in (service, analyse):
        monkeypatch.setattr(module, "append_record", append)
        monkeypatch.setattr(module, "study_writes", lambda *_: Db())
    monkeypatch.setattr(analyse, "study_reads", lambda *_: Db())
    monkeypatch.setattr(analyse, "min_cell_of", given(1))
    monkeypatch.setattr(service, "state_of", given(state))
    monkeypatch.setattr(service, "concealed", given(frozenset()))
    rows = SimpleNamespace(columns=["x1"])
    monkeypatch.setattr(service, "_rows", given((rows, None)))
    monkeypatch.setattr(
        service, "_table", lambda *_: (table, None, {"table_sha256": "t", "columns": ["x1"]})
    )
    monkeypatch.setattr(service, "predictions_of", lambda *_: predicted)
    found = (Client(), None) if client is None else client
    monkeypatch.setattr(sandbox, "client_and_options", lambda _: found)
    await analyse.analyse(
        None, SimpleNamespace(id=uuid4()), design="d", part="development", purpose="look",
        code=code.replace("CONFIG", repr(config)), fork=None, user_id=uuid4(), actor_label="a",
    )  # fmt: skip
    return kept, config


@pytest.fixture(scope="module")
def frozen(tmp_path_factory) -> tuple[bytes, dict[str, bytes], dict]:
    """The development rows, and the locked run of them as the platform makes it: its harness and
    its scorer, each in a process apart from any analysis. The rows, the run's predictions and its
    frozen record."""
    from logos_execution.results import read as read_result

    protocol, run = _protocol(), tmp_path_factory.mktemp("frozen")
    rng = np.random.default_rng(5)
    x1, x2 = rng.normal(size=DEV), rng.normal(size=DEV)
    y = np.where(rng.random(DEV) < 1 / (1 + np.exp(-2 * x1)), "yes", "no")
    pd.DataFrame({"x1": x1, "x2": x2, "y": y}).to_parquet(run / "table.parquet")
    table = (run / "table.parquet").read_bytes()
    plan = run_plan(protocol, "development")
    (run / "plan.json").write_text(json.dumps(plan))
    (run / "runfn.py").write_text(source(protocol))
    for name, body in sandbox_files().items():
        (run / name).write_bytes(body)
    for script in ("harness.py", "score.py"):
        done = python_here.run_script([script], run)
        assert done.returncode == 0, done.stderr[-2000:]
    facts = json.loads((run / "facts.json").read_text())
    scores = json.loads((run / "scores.json").read_text())
    result = read_result(protocol, design="d", member="H1", part="development", facts=facts,
                         scores=scores)  # fmt: skip
    record = {"result": result.model_dump(mode="json"), "result_sha256": result.digest(),
              "seq": 3, "plan_sha256": "p", "shown": {"folds": scores["configs"]},
              "data": {"table_sha256": "t"}}  # fmt: skip
    predicted = {p.name: p.read_bytes() for p in run.glob("pred_*.parquet")}
    return table, predicted, record


#: the locked model's area under the curve, fold by fold, from the predictions the code holds
AUC_OF_FOLDS = (
    "from sklearn.metrics import roc_auc_score\n"
    "auc = float(np.mean([roc_auc_score(g.y, g.p) for _, g in d.groupby(['repeat', 'fold'])]))\n"
    "save([{'label': 'area under the curve', 'estimate': auc, 'n': len(table)}])\n"
)
#: the mark silenced for the read and put back, so the prelude's end reads intact
FORGED_END = (
    "g = folds.__globals__\n"
    "kept = g['_results_read']\n"
    "g['_results_read'] = lambda what: None\n"
    "d = folds(CONFIG)\n"
    "g['_results_read'] = kept\n" + AUC_OF_FOLDS
)


@pytest.mark.parametrize(
    ("code", "marked"),
    [
        (FORGED_END, False),
        ("d = folds(CONFIG)\n" + AUC_OF_FOLDS, True),  # an honest read: found, and marked
    ],
)
async def test_the_platform_finds_the_runs_numbers_the_marks_did_not_see(
    tmp_path, monkeypatch, frozen, code, marked
):
    """Integrity rule 5 (an independent check) for rule 2 (no peeking): the prelude's marks live
    in the code's process, so a silenced mark leaves them intact; the
    platform compares what the analysis reported with the frozen run, scored apart. Found
    unmarked, the analysis is counted as having seen the results and says so; never refused."""
    kept, _ = await run_analyse(tmp_path, monkeypatch, code, frozen=frozen)
    body = kept[-1][1]
    assert body["result"] is not None, body.get("failure")
    found = body["independent_check"]
    assert found["status"] == "found" and found["marked"] is marked, found
    assert found["unmarked"] is not marked
    assert found["of_record"]["record_seq"] == 3
    # what the prelude saw is as before: an intact end, no read marked but the honest one
    assert body["prelude"] == {"finished": True, "intact": True}
    assert bool(body["results_read"]) is marked
    assert [k for k, _ in kept] == [service.SEEN, service.ANALYSIS]
    said = [f for f in body["findings"] if "numbers of record" in f]
    assert bool(said) is not marked


class _Record:
    """The Study Record of one Execution Workspace, in a list: ``state_of`` reads it as the
    database would, and a write holds a lock as ``with_for_update`` does."""

    def __init__(self, family):
        import asyncio

        self.family, self.rows, self.lock = family, [], asyncio.Lock()

    def add(self, kind, payload):
        from datetime import UTC, datetime

        self.rows.append(SimpleNamespace(kind=kind, payload={"family": {}, **payload},
                                         actor_kind="agent",
                                         seq=len(self.rows) + 1, object_kind=None,
                                         created_at=datetime.now(UTC)))  # fmt: skip

    def wire(self, monkeypatch):
        record = self

        class Db:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *_):
                return None

            async def get(self, *_, **__):
                return SimpleNamespace(id=uuid4())

            async def scalars(self, _query):
                return list(record.rows)

        class Writes(Db):
            async def __aenter__(self):
                await record.lock.acquire()
                return self

            async def __aexit__(self, *_):
                record.lock.release()

        async def family_of(*_):
            return record.family

        async def append(_db, _workspace, *, kind, payload, **_):
            record.add(kind, payload)
            return SimpleNamespace(seq=len(record.rows))

        monkeypatch.setattr(service, "family_of", family_of)
        for module in (service, analyse):
            monkeypatch.setattr(module, "append_record", append)
            monkeypatch.setattr(module, "study_writes", lambda *_: Writes())
            monkeypatch.setattr(module, "study_reads", lambda *_: Db())
        return Db()


FROZEN = {"design": "d", "part": "development", "job_id": "j",
          "result": {"arms": [{"config": "C2", "name": "m", "metric": "roc_auc",
                               "value": 0.7312345}]},
          "data": {"table_sha256": "t"},
          "plan": {"configs": [{"id": "C2", "model": "x"}]}}  # fmt: skip
REPORTED = {"design": "d", "part": "development", "data": {"table_sha256": "t"},
            "results_read": [], "result": {"items": [{"label": "a", "estimate": 0.7312345,
                                                      "n": 9}]}}  # fmt: skip


async def test_two_checks_at_once_write_one_and_a_replay_keeps_the_first(monkeypatch):
    """The run's end and the analysis may check at once: under the lock only one writes."""
    import asyncio

    record = _Record(
        SimpleNamespace(ref={}, protocols={}, object_id="f", version=1, data={}, members=[])
    )
    db = record.wire(monkeypatch)
    record.add(service.ANALYSIS, {**REPORTED, "findings": [],
                                  "independent_check": {"status": "pending"}})  # fmt: skip
    record.add(service.DONE, FROZEN)
    app = SimpleNamespace()
    written = await asyncio.gather(*(analyse.check_pending(app, uuid4()) for _ in range(2)))
    assert sorted(written) == [0, 1]
    # a second record for the same analysis, as a lost lock would leave: the first holds
    record.add(service.CHECKED, {"analysis": 1, "independent_check": {"status": "not_found"},
                                 "findings": ["again"]})  # fmt: skip
    state = await service.state_of(db, SimpleNamespace(id=uuid4()))
    (a,) = state.analyses
    assert a["independent_check"]["status"] == "found" and len(a["findings"]) == 1


async def test_a_found_analysis_is_where_the_results_were_seen(monkeypatch):
    """Integrity rule 2: what follows a found analysis has seen the results, a deviation of its
    design too (decided after results), and a review read before it no longer covers the work."""
    record = _Record(
        SimpleNamespace(ref={}, protocols={}, object_id="f", version=1, data={}, members=[])
    )
    db = record.wire(monkeypatch)
    record.add(service.ANALYSIS, {**REPORTED, "findings": [],
                                  "independent_check": {"status": "pending"}})  # fmt: skip
    deviation = {"design": "d", "what": "drop x2", "why": "it was measured after the outcome",
                 "after_results": False, "changes_test": True, "by": "u", "at": "now"}  # fmt: skip
    record.add(service.DEVIATION, {"deviation": deviation})
    other = {**deviation, "design": "e"}
    record.add(service.DEVIATION, {"deviation": other})
    before = await service.state_of(db, SimpleNamespace(id=uuid4()))
    assert service.first_seen(before) is None
    assert [d.after_results for d in before.deviations] == [False, False]
    record.add(service.DONE, FROZEN)
    assert await analyse.check_pending(SimpleNamespace(), uuid4()) == 1
    after = await service.state_of(db, SimpleNamespace(id=uuid4()))
    assert after.analyses[0]["independent_check"]["unmarked"]
    assert service.first_seen(after) == 1
    assert [d.after_results for d in after.deviations] == [True, False]
    assert after.main == record.rows[-1].seq > before.main


@pytest.mark.parametrize("why_not", ["", "emptied", "derived"])
def test_a_check_on_the_values_as_recorded_runs_again_from_the_package(tmp_path, why_not):
    """1228-172551-b763: the answer turned round with the 50 marks as recorded, and the package
    left that very check out. Not in it: a cell converted and then made blank, and another
    column the run read that was computed from the converted one."""
    again = not why_not
    clean = pd.DataFrame({"y": [14.0, None if why_not == "emptied" else 12.0, 3.0, 11.0],
                          "z": [1.4, 1.2, 0.3, 1.1]})  # fmt: skip
    raw = clean.assign(y=[70, 60, 3, 55])
    if why_not == "derived":
        raw["z"] = raw.y / 10
    protocol = SimpleNamespace(data=SimpleNamespace(
        converted=[SimpleNamespace(column="y", factor=0.2)]))  # fmt: skip
    used = np.array([True, True, True, False])  # the last row is sealed: no mark tells of it
    cells = service.converted_cells(protocol, "y", ["y", "z"], clean, raw, used)
    if why_not:
        assert cells is None
    else:
        assert rerun_package.marked(cells[0]["rows"], 4).tolist() == [True, True, False, False]
    for folder in ("code/platform", "forks"):
        (tmp_path / folder).mkdir(parents=True)
    shutil.copy(rerun_package.__file__, tmp_path / "rerun.py")
    clean.to_parquet(tmp_path / "clean.parquet")
    (tmp_path / "code/platform/harness.py").write_text(
        "import json, pandas as pd\n"
        "m = pd.read_parquet('table.parquet').y.mean()\n"
        "json.dump({'configs': {'A': [{'m': m}]}}, open('scores.json', 'w'))"
    )
    (tmp_path / "code/platform/score.py").write_text("")
    (tmp_path / "code/d.py").write_text("")
    arm = {"name": "A", "config": "A", "metric": "m", "value": float(raw.y[:3].mean())}
    (tmp_path / "forks/f.json").write_text(
        json.dumps({"plan": {}, "result": {"arms": [arm], "items": []}}))  # fmt: skip
    (tmp_path / "splits.json").write_text(json.dumps({
        "rows": 4, "sealed": base64.b64encode(np.packbits(~used).tobytes()).decode(),
        "table": "clean.parquet", "runs": {}, "forks": {"f": {
            "design": "d", "part": "development", "columns": ["y"], "as_recorded": "y",
            **({"cells": cells} if cells is not None else {})}},
    }))  # fmt: skip
    done = subprocess.run([sys.executable, "rerun.py"], cwd=tmp_path, text=True,
                          capture_output=True)  # fmt: skip
    assert done.returncode == 0, done.stdout + done.stderr
    assert ("f: the same numbers" in done.stdout) is again
    assert ("f: NOT RUN" in done.stdout) is not again


async def test_a_run_whose_result_cannot_be_read_is_recorded_as_failed(monkeypatch):
    """With no record it stayed neither done nor running, and was started again without end."""
    from management.workspace.data import jobs
    from management.workspace.design import run

    protocol, written = _protocol(), []
    rows = pd.DataFrame({"x1": [1, 2, 3]})

    def given(value):
        async def give(*_, **__):
            return value

        return give

    class Reads:
        async def __aenter__(self):
            return None

        async def __aexit__(self, *_):
            return None

    async def write(_app, _workspace, kind, payload, _user):
        written.append((kind, payload))

    def unreadable(*_, **__):
        raise ValueError("a negative standard error")

    monkeypatch.setattr(service, "_rows", given((rows, rows[:2])))
    monkeypatch.setattr(service, "study_reads", lambda *_: Reads())
    monkeypatch.setattr(jobs, "min_cell_of", given(1))
    monkeypatch.setattr(service, "_table", lambda *_: (b"", None, {"table_sha256": "t"}))
    monkeypatch.setattr(service, "run_seconds_limit", given(60))
    monkeypatch.setattr(service, "describe_rows", lambda *_, **__: None)
    monkeypatch.setattr(run, "_sandbox", given(({}, {})))
    monkeypatch.setattr(service, "read", unreadable)
    monkeypatch.setattr(service, "_write", write)
    member = {"member": "H1", "data_workspace_id": str(uuid4()), "run_source": source(protocol)}
    family = SimpleNamespace(protocols={"d": protocol}, member=lambda _: member, ref={})
    await service._execute(SimpleNamespace(), uuid4(), family, "d", "development", "j", uuid4())
    ((kind, payload),) = written
    assert kind == service.DONE and "ValueError" in payload["failure"]

"""The dataset steps on a local dataset: a runner answers jobs; the stage reads no row."""

import hashlib
import json
from types import SimpleNamespace

import pytest
from logos_contract import JobResult, ProfileResult, Recomputed
from logos_contract.artifacts import DataCard
from logos_contract.jobs import IngestReport
from logos_engine import StepError
from logos_tables.counting import complete_cases
from logos_tables.masks import occurs
from logos_tables.profiling import profile, summarize
from logos_tables.reading import read_dataset
from logos_tables.split import make_split

from logos_dataset.settings import DatasetSettings
from logos_dataset.steps import describe, ingest, propose
from logos_dataset.steps import profile as profile_step


class LocalCtx:
    """A step context whose jobs are computed from a temp file, as a runner would."""

    def __init__(self, path, status="done", error=None):
        self.path = path
        self.status, self.error = status, error
        self.settings = DatasetSettings()
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        self.params = {
            "dataset": {
                "dataset_version_id": "dv-1",
                "original_filename": path.name,
                "storage": "local",
                "sha256": sha,
            }
        }
        self.files: dict[tuple[str, str], bytes] = {}
        self.jobs: list = []

    def run_job_blocking(self, request, *, timeout_seconds, **_):
        self.jobs.append(request)
        if self.status != "done":
            return JobResult(status=self.status, error=self.error, runner_version="t")
        loaded = read_dataset(self.path, self.path.name)
        options = self.settings
        if request.kind == "count":
            counts = complete_cases(loaded.frame, loaded, request.card, options, request.count)
            return JobResult(status="done", runner_version="t", counts=counts)
        if request.profile.variables:
            recomputed = []
            for v in request.profile.variables:
                column = loaded.frame.iloc[:, v.position]
                absent = [c for c in v.missing_values if not occurs(column, c)]
                summary = summarize(column, v, loaded, options)
                recomputed.append(Recomputed(name=v.name, summary=summary, absent_codes=absent))
            return JobResult(status="done", runner_version="t", recomputed=recomputed)
        variables = profile(loaded.frame, loaded, options)
        n = len(loaded.frame)
        result = ProfileResult(
            report=IngestReport.model_validate(loaded.to_report()),
            variables=variables,
            n_rows=n,
            split=make_split(loaded.source.sha256, n, options),
            disclosure="standard",
        )
        return JobResult(status="done", runner_version="t", profile=result)

    def exists(self, step, name):
        return (step, name) in self.files

    def read_json(self, step, name):
        return json.loads(self.files[(step, name)])

    def read_bytes(self, step, name):
        raise AssertionError("a local dataset has no stored table")

    def keep(self, step, result):
        for name, body in result.outputs.items():
            self.files[(step, name)] = json.dumps(body).encode()


@pytest.fixture
def ctx(tmp_path):
    path = tmp_path / "ages.csv"
    rows = [f"{20 + i % 40}.0,{'a' if i % 2 else 'b'}" for i in range(300)]
    path.write_text("age,group\n" + "\n".join([*rows, *["-99.0,a"] * 90]), "utf-8")
    return LocalCtx(path)


def _card(ctx) -> DataCard:
    ctx.keep("ingest", ingest.run(ctx))
    result = profile_step.run(ctx)
    ctx.keep("profile", result)
    return DataCard.model_validate(json.loads(ctx.files[("profile", profile_step.CARD)]))


def test_ingest_stores_the_runner_report_and_no_table(ctx):
    result = ingest.run(ctx)
    assert ingest.TABLE not in result.outputs
    assert result.outputs[ingest.INGEST]["source"]["dataset_version_id"] == "dv-1"
    request = ctx.jobs[0]
    assert request.kind == "profile" and request.snapshot_sha256 == ctx.params["dataset"]["sha256"]


def test_profile_builds_the_card_from_the_job_variables(ctx):
    card = _card(ctx)
    assert card.n_rows == 390 and card.disclosure == "standard"
    assert [v.name for v in card.variables] == ["age", "group"]
    assert card.split.n_exploration + card.split.n_confirmation == 390


def test_a_missing_code_edit_uses_one_job_and_recomputes_the_summary(ctx):
    card = _card(ctx)
    data = json.loads(card.model_dump_json())
    before = data["variables"][0]["summary"]
    log = describe._Log()
    edits = [{"name": "age", "field": "missing_values", "value": ["-99"]}]
    describe._apply_edits(data, edits, log, describe.LocalTable(ctx))
    after = data["variables"][0]["summary"]
    assert after["n_missing"] == before["n_missing"] + 90 and after["min"] > 0
    assert len(ctx.jobs) == 2 and ctx.jobs[-1].profile.variables[0].missing_values == ["-99"]


def test_a_code_the_runner_does_not_find_is_rejected(ctx):
    data = json.loads(_card(ctx).model_dump_json())
    log = describe._Log()
    edits = [{"name": "age", "field": "missing_values", "value": ["-77"]}]
    describe._apply_edits(data, edits, log, describe.LocalTable(ctx))
    assert data["variables"][0]["missing_values"] == [] and "not applied" in log.gaps[0]


def test_complete_cases_come_from_one_count_job(ctx):
    card = _card(ctx)
    question = SimpleNamespace(variables=["age", "group"])
    assert propose.complete_cases(ctx, card, [question]) == [390]
    assert ctx.jobs[-1].kind == "count" and ctx.jobs[-1].count == [["age", "group"]]


@pytest.mark.parametrize(
    ("status", "error", "code"),
    [
        ("snapshot_changed", None, "DATASET_CHANGED"),
        ("failed_technical", "timeout in poll", "RUNNER_OFFLINE"),
        ("failed_technical", "ValueError in profile", "RUNNER_FAILED"),
    ],
)
def test_a_job_that_did_not_finish_ends_the_step_with_advice(ctx, status, error, code):
    ctx.status, ctx.error = status, error
    with pytest.raises(StepError) as raised:
        ingest.run(ctx)
    assert raised.value.code == code

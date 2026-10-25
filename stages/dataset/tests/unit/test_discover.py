"""discover and fetch: the dataset choice gate, the import of the chosen file, and its trace."""

import json
from types import SimpleNamespace

import pytest
from logos_contract import GateAnswer
from logos_contract.artifacts.discovery import Candidate, Candidates
from logos_engine import StepError
from logos_engine.publish import PlatformClosed, PlatformError

from logos_dataset import gates
from logos_dataset.settings import DatasetSettings
from logos_dataset.steps import describe, discover, fetch, ingest
from tests.fakes import BRIEF, candidate, case_params, manual
from tests.fixtures import make


class Ctx:
    """The parts of a run context that the gates and steps use, kept in memory."""

    def __init__(self, found: list[dict] | None = None, passes: int = 1, **settings):
        self.files: dict[tuple[str, str], bytes] = {}
        self.attempt = 1
        self.passes = passes
        self.params: dict = {}
        self.settings = DatasetSettings(**settings)
        self.assumed: list[tuple] = []
        self.imports: list = []
        self.downloads: list = []
        self.import_error: Exception | None = None
        self.step_key = "discover"
        if found is not None:
            body = Candidates.model_validate({"brief": BRIEF, "candidates": found})
            self.put("discover", "candidates.json", body.model_dump(mode="json", by_alias=True))

    def put(self, step: str, name: str, value) -> None:
        self.files[(step, name)] = value if isinstance(value, bytes) else json.dumps(value).encode()

    def input(self, schema_id):
        return None

    def exists(self, step, name):
        return (step, name) in self.files

    def read_bytes(self, step, name):
        return self.files[(step, name)]

    def read_json(self, step, name):
        return json.loads(self.files[(step, name)])

    def write(self, name, value):
        self.put(self.step_key, name, value)

    def passes_left(self, target):
        return self.passes

    def assume(self, question, options, default, reason):
        self.assumed.append((question, options, default, reason))
        return default

    def import_dataset_blocking(self, body):
        self.imports.append(body)
        if self.import_error:
            raise self.import_error
        return SimpleNamespace(artifact_id="dv-9")

    def download_blocking(self, ref):
        self.downloads.append(ref)
        return make.so_csv_bytes(30)


def answer(option_id: str, text: str | None = None) -> GateAnswer:
    return GateAnswer(action="answer", option_id=option_id, text=text, actor="user")


def test_the_prompt_lists_every_candidate_and_the_options_only_the_open_ones():
    ctx = Ctx([candidate(1), manual(2), candidate(3, license=None, coverage=None)])
    prompt, options = gates.dataset_payload(ctx)
    lines = prompt.splitlines()
    assert "C1: Survey 1 (Harvard Dataverse); access open; CC0 1.0; coverage 3/4;" in lines[2]
    assert lines[2].endswith("Measures income and health.")
    assert "needs access: Sign a data use agreement" in lines[3]
    assert "license unknown; coverage no column list" in lines[4]
    labels = {o.option_id: o.label for o in options}
    assert labels["C1"] == "C1: Survey 1 (Harvard Dataverse, CC0 1.0, coverage 3/4)"
    assert (
        labels["C3"] == "C3: Survey 3 (Harvard Dataverse, license unknown, coverage no column list)"
    )
    assert "C2" not in labels and "needs access" not in " ".join(labels.values())


def test_search_again_is_offered_only_while_a_pass_is_left_and_none_always():
    found = [candidate(1), candidate(2)]
    ids = [o.option_id for o in gates.dataset_payload(Ctx(found, passes=1))[1]]
    assert ids == ["C1", "C2", "search_again", "none"]
    ids = [o.option_id for o in gates.dataset_payload(Ctx(found, passes=0))[1]]
    assert ids == ["C1", "C2", "none"]
    ids = [o.option_id for o in gates.dataset_payload(Ctx([manual(1)], passes=1))[1]]
    assert ids == ["search_again", "none"]


def test_the_gate_opens_only_when_there_is_a_candidate_to_pick_or_a_search_left():
    assert not gates.dataset_needed(Ctx(None))
    assert gates.dataset_needed(Ctx([candidate(1)], passes=0))
    assert gates.dataset_needed(Ctx([manual(1)], passes=1))
    assert not gates.dataset_needed(Ctx([manual(1)], passes=0))


def test_an_open_candidate_is_recorded_as_the_choice():
    ctx = Ctx([candidate(1), candidate(2)])
    assert gates.dataset_apply(ctx, answer("C2")) is None
    assert ctx.read_json("discover", "choice.json") == {"candidate_id": "C2"}


def test_search_again_writes_the_note_and_returns_to_discover():
    ctx = Ctx([candidate(1)])
    assert gates.dataset_apply(ctx, answer("search_again", "use Dutch panels")) == "discover"
    assert ctx.read_json("discover", "feedback.json") == {"attempt": 1, "text": "use Dutch panels"}


@pytest.mark.parametrize("option", ["none", "C2"])
def test_none_and_a_manual_candidate_end_the_step_with_the_error(option):
    ctx = Ctx([candidate(1), manual(2)])
    with pytest.raises(StepError) as raised:
        gates.dataset_apply(ctx, answer(option))
    assert raised.value.code == "NO_DATASET_CHOSEN"
    assert str(raised.value) == (
        "No public dataset was chosen. Request access to a suggested dataset or upload your own, "
        "then start a new run."
    )


def test_fetch_imports_the_chosen_candidate_and_keeps_the_bytes_and_the_trace():
    ctx = Ctx([candidate(1), candidate(2)])
    ctx.put("discover", "choice.json", {"candidate_id": "C2"})
    result = fetch.run(ctx)
    body = ctx.imports[0]
    assert (body.file_url, body.filename, body.record_id, body.source) == (
        "https://example.org/2.csv",
        "2.csv",
        "rec-2",
        "dataverse",
    )
    assert body.citation == "Survey 2. Harvard Dataverse. https://doi.org/10.7910/DVN/2"
    assert ctx.downloads and result.outputs["2.csv"] == make.so_csv_bytes(30)
    assert result.outputs["dataset.json"] == {
        "dataset_version_id": "dv-9",
        "original_filename": "2.csv",
        "file": "2.csv",
        "license": "CC0 1.0",
        "citation": body.citation,
        "source_url": "https://dataverse.harvard.edu/dataset.xhtml?id=2",
    }
    assert ctx.assumed == []


def test_without_a_gate_fetch_takes_the_first_open_candidate_and_records_it():
    ctx = Ctx([manual(1), candidate(2), candidate(3)])
    fetch.run(ctx)
    assert ctx.imports[0].record_id == "rec-2"
    question, options, default, reason = ctx.assumed[0]
    assert (options, default) == (["C2", "C3"], "C2")
    assert "Survey 2 (Harvard Dataverse, CC0 1.0)" in reason


def test_a_record_without_a_doi_has_no_citation():
    assert fetch.citation_of(Candidate.model_validate(candidate(1, doi=None))) is None


def test_no_open_candidate_ends_fetch_with_the_error():
    with pytest.raises(StepError) as raised:
        fetch.run(Ctx([manual(1)]))
    assert raised.value.code == "NO_DATASET_CHOSEN"


@pytest.mark.parametrize(
    "code",
    [
        "IMPORT_HOST_NOT_ALLOWED",
        "DATASET_TOO_LARGE",
        "IMPORT_DOWNLOAD_FAILED",
        "DATASET_FILE_TYPE_NOT_ALLOWED",
    ],
)
def test_a_platform_refusal_becomes_the_step_error_that_asks_for_another_candidate(code):
    ctx = Ctx([candidate(1)])
    ctx.import_error = PlatformError("refused", code)
    with pytest.raises(StepError) as raised:
        fetch.run(ctx)
    assert raised.value.code == code
    assert "Pick another candidate or upload the file yourself." in str(raised.value)


def test_a_run_that_got_a_dataset_meanwhile_is_told_to_start_a_new_run():
    ctx = Ctx([candidate(1)])
    ctx.import_error = PlatformError("refused", "RUN_HAS_DATASET")
    with pytest.raises(StepError) as raised:
        fetch.run(ctx)
    assert raised.value.code == "RUN_HAS_DATASET" and "Start a new run" in str(raised.value)


def test_a_closed_stage_and_an_unknown_error_propagate():
    for error in (PlatformClosed("closed", "STAGE_CLOSED"), PlatformError("down")):
        ctx = Ctx([candidate(1)])
        ctx.import_error = error
        with pytest.raises(PlatformError) as raised:
            fetch.run(ctx)
        assert raised.value is error


def test_a_file_name_becomes_a_safe_output_name():
    assert fetch.stored_name("dir/my data (1).csv") == "my_data__1_.csv"
    assert fetch.stored_name("dataset.json") == "file_dataset.json"
    assert fetch.stored_name("..hidden.csv") == "file__hidden.csv"


def test_ingest_of_a_fetched_file_fills_the_license_and_the_citation():
    ctx = Ctx([candidate(1)])
    for name, value in fetch.run(ctx).outputs.items():
        ctx.put("fetch", name, value)
    result = ingest.run(ctx)
    source = result.outputs[ingest.INGEST]["source"]
    assert source["license"] == "CC0 1.0" and source["citation"].startswith("Survey 1.")
    assert source["dataset_version_id"] == "dv-9" and source["filename"] == "1.csv"


def test_ingest_without_input_or_fetched_file_asks_for_a_dataset():
    with pytest.raises(StepError) as raised:
        ingest.run(Ctx(None))
    assert raised.value.code == "VALIDATION_ERROR"


def test_discover_without_the_setting_ends_without_a_search():
    with pytest.raises(StepError) as raised:
        discover.run(Ctx(None, discover=False))
    assert raised.value.code == "NO_DATASET_CHOSEN"


def test_discover_with_an_input_and_fetch_with_an_input_write_nothing():
    ctx = Ctx(None)
    ctx.input = lambda schema_id: object()
    assert discover.run(ctx).outputs == {} and fetch.run(ctx).outputs == {}


def test_discover_failure_names_the_reason(monkeypatch):
    def broken(*args, **kwargs):
        raise discover.DiscoveryError("the search brief failed: no answer")

    monkeypatch.setattr(discover, "discover", broken)
    ctx = Ctx(None)
    ctx.params = case_params("Does salary change satisfaction?", kind="test")
    with pytest.raises(StepError) as raised:
        discover.run(ctx)
    assert raised.value.code == "DISCOVERY_FAILED"
    assert "the search brief failed: no answer" in str(raised.value)
    assert "upload your own dataset" in str(raised.value)


def test_the_public_caveat_is_added_once_and_only_for_a_fetched_dataset():
    assert describe.PUBLIC_CAVEAT.startswith("public dataset: others may have analysed it")
    fetched = Ctx(None)
    fetched.put("fetch", "dataset.json", {})
    data = {"caveats": []}
    for _ in range(2):
        describe.add_public_caveat(fetched, data)
    assert data["caveats"] == [describe.PUBLIC_CAVEAT]
    uploaded = {"caveats": []}
    describe.add_public_caveat(Ctx(None), uploaded)
    assert uploaded["caveats"] == []

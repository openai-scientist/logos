import json

import httpx
import pytest
from logos_contract import JobRequest, LocalDatasetRegistered
from logos_contract import paths as wire
from logos_contract.jobs import ProfileAsk, ProfileOptions

from logos_runner.__main__ import main
from logos_runner.datasets import DatasetList, LocalDataset
from logos_runner.disclosure import round_count
from logos_runner.firewall import FirewallError, check
from logos_runner.profile import profile
from logos_runner.settings import Settings, SettingsError
from logos_runner.worker import Worker
from tests.helpers import FILENAME, N_ROWS

VERSION = "00000000-0000-0000-0000-000000000001"
JOB_ID = "11111111-2222-3333-4444-555555555555"
TOKEN = "runner-token"


def ask_request(sha256, disclosure="standard", variables=()) -> JobRequest:
    return JobRequest(
        kind="profile",
        dataset_version_id=VERSION,
        snapshot_sha256=sha256,
        profile=ProfileAsk(options=ProfileOptions(), filename=FILENAME, variables=list(variables)),
        disclosure=disclosure,
    )


class LocalPlatform:
    def __init__(self, request: JobRequest):
        self.body = {"job_id": JOB_ID, "request": request.model_dump(mode="json", by_alias=True)}
        self.queued = True
        self.bodies: list[bytes] = []
        self.results: list[dict] = []
        self.auth: set[str | None] = set()

    def handle(self, http: httpx.Request) -> httpx.Response:
        self.auth.add(http.headers.get("Authorization"))
        self.bodies.append(http.content)
        if http.url.path == wire.RUNNER_CLAIM:
            if not self.queued:
                return httpx.Response(204)
            self.queued = False
            return httpx.Response(200, json=self.body)
        if http.url.path == wire.RUNNER_RESULT.format(job_id=JOB_ID):
            self.results.append(json.loads(http.content))
            return httpx.Response(200, json={"job_id": JOB_ID, "state": "finished"})
        if http.url.path == wire.RUNNER_DATASETS:
            registered = LocalDatasetRegistered(
                dataset_id="d1", dataset_version_id=VERSION, version_number=1
            )
            return httpx.Response(200, json=registered.model_dump())
        return httpx.Response(404)

    def client(self) -> httpx.Client:
        return httpx.Client(
            base_url="http://platform",
            headers={"Authorization": f"Bearer {TOKEN}"},
            transport=httpx.MockTransport(self.handle),
        )


def local_worker(platform, tmp_path, path, sha256, disclosure="standard") -> Worker:
    datasets = DatasetList(tmp_path / "home")
    datasets.add(VERSION, LocalDataset(str(path), sha256, disclosure))
    return Worker(platform.client(), datasets)


def test_profile_reads_the_file_and_builds_the_split(dataset):
    path, sha256, _ = dataset
    result, tails = profile(ask_request(sha256), path)
    assert result.status == "done"
    assert result.profile.n_rows == N_ROWS
    split = result.profile.split
    assert split.n_exploration + split.n_confirmation == N_ROWS
    assert {v.name for v in result.profile.variables} == {"group", "age", "y", "liked"}
    low, high = tails["age"]
    assert low < high


def test_profile_with_variables_recomputes_and_names_absent_codes(dataset):
    path, sha256, card = dataset
    y = card.variable("y").model_copy(update={"missing_values": ["-99", "-77"]})
    result, _ = profile(ask_request(sha256, variables=[y]), path)
    (item,) = result.recomputed
    assert item.name == "y" and item.absent_codes == ["-77"]
    assert item.summary.n_missing >= N_ROWS // 20


def test_a_changed_file_answers_snapshot_changed(dataset):
    path, _, _ = dataset
    assert profile(ask_request("0" * 64), path)[0].status == "snapshot_changed"


def test_standard_local_top_codes_the_extremes(dataset, tmp_path):
    path, sha256, _ = dataset
    platform = LocalPlatform(ask_request(sha256))
    assert local_worker(platform, tmp_path, path, sha256).run_once()
    (posted,) = platform.results
    age = next(v for v in posted["profile"]["variables"] if v["name"] == "age")
    assert "top_coded" in age["flags"]
    plain, _ = profile(ask_request(sha256), path)
    true_age = next(v for v in plain.profile.variables if v.name == "age")
    assert age["summary"]["min"] > true_age.summary.min
    assert age["summary"]["max"] < true_age.summary.max
    assert platform.auth == {f"Bearer {TOKEN}"}


def test_strict_local_rounds_counts_and_hides_quantiles(dataset, tmp_path):
    path, sha256, _ = dataset
    platform = LocalPlatform(ask_request(sha256, "strict"))
    local_worker(platform, tmp_path, path, sha256, "strict").run_once()
    posted = platform.results[0]["profile"]
    assert posted["n_rows"] % 10 == 0
    assert len([g for g in posted["report"]["gaps"] if g.startswith("Strict")]) == 3
    for v in posted["variables"]:
        s = v["summary"]
        assert all(s[k] is None for k in ("min", "p25", "median", "p75", "max"))
        assert s["n_valid"] % 10 == 0 and s["n_missing"] % 10 == 0
        assert all(x["count"] is None or x["count"] % 10 == 0 for x in v["values"])


def test_an_unknown_dataset_is_a_technical_failure(dataset, tmp_path):
    _, sha256, _ = dataset
    platform = LocalPlatform(ask_request(sha256))
    Worker(platform.client(), DatasetList(tmp_path / "empty")).run_once()
    assert platform.results[0]["error"] == "UnknownDataset in claim"


def test_the_firewall_refuses_values_of_a_free_text_variable(dataset):
    path, sha256, _ = dataset
    request = ask_request(sha256)
    result, _ = profile(request, path)
    bad = result.profile.variables[0].model_copy(update={"kind": "free_text"})
    forged = result.model_copy(
        update={"profile": result.profile.model_copy(update={"variables": [bad]})}
    )
    with pytest.raises(FirewallError):
        check(forged, request)


def test_the_cli_add_registers_and_saves_the_path(dataset, tmp_path, monkeypatch, capsys):
    path, sha256, _ = dataset
    platform = LocalPlatform(ask_request(sha256))
    real = httpx.Client
    monkeypatch.setattr(
        httpx, "Client", lambda **kw: real(**kw, transport=httpx.MockTransport(platform.handle))
    )
    home = tmp_path / "home"
    monkeypatch.setenv("RUNNER_PLATFORM_URL", "http://platform")
    monkeypatch.setenv("RUNNER_TOKEN", TOKEN)
    monkeypatch.setenv("RUNNER_HOME", str(home))
    assert main(["add", str(path), "--name", "Survey", "--disclosure", "strict"]) == 0
    assert capsys.readouterr().out.strip() == VERSION
    sent = json.loads(platform.bodies[0])
    assert sent["row_count"] == round_count(N_ROWS) and sent["sha256"] == sha256
    saved = DatasetList(home).get(VERSION)
    assert saved.path == str(path.resolve()) and saved.disclosure == "strict"


def test_settings_need_the_token_and_the_home():
    base = {"RUNNER_PLATFORM_URL": "http://p"}
    settings = Settings.from_environment({**base, "RUNNER_TOKEN": "t", "RUNNER_HOME": "h"})
    assert settings.token == "t"
    with pytest.raises(SettingsError):
        Settings.from_environment({**base, "RUNNER_TOKEN": "t"})
    with pytest.raises(SettingsError):
        Settings.from_environment({**base, "RUNNER_HOME": "h"})


def test_profile_splits_a_repeated_unit_whole(tmp_path):
    import numpy as np
    import pandas as pd
    from logos_tables.split import exploration_mask

    from tests.helpers import survey, write_csv

    ids = np.repeat([f"u{i}" for i in range(N_ROWS // 2)], 2)
    path, sha256 = write_csv(survey().assign(user_id=ids), tmp_path)
    result, _ = profile(ask_request(sha256), path)
    split = result.profile.split
    assert (split.method, split.unit_column) == ("by_unit", "user_id")
    mask = exploration_mask(N_ROWS, split, pd.Series(ids))
    assert pd.Series(mask).groupby(ids).nunique().max() == 1
    assert int(mask.sum()) == split.n_exploration
    (tmp_path / "plain").mkdir()
    plain_path, plain_sha = write_csv(survey(), tmp_path / "plain")
    plain, _ = profile(ask_request(plain_sha), plain_path)
    assert (plain.profile.split.method, plain.profile.split.unit_column) == ("random_rows", None)


def test_profile_draws_the_copies_of_a_row_once(tmp_path):
    import numpy as np
    import pandas as pd
    from logos_tables.reading import read_dataset
    from logos_tables.split import exploration_mask, mask_sha256

    from tests.helpers import write_csv

    rng = np.random.default_rng(5)
    base = pd.DataFrame(
        {
            "row_id": np.arange(5000),
            "age": rng.integers(18, 80, 5000),
            "pay": rng.normal(50, 10, 5000).round(3),
            "hours": rng.normal(40, 5, 5000).round(3),
        }
    )
    again = base.iloc[:45].copy()
    again["row_id"] = np.arange(5000, 5045)  # the same record entered again under a new number
    path, sha256 = write_csv(pd.concat([base, again], ignore_index=True), tmp_path)
    result, _ = profile(ask_request(sha256), path)
    split = result.profile.split
    table = read_dataset(path, FILENAME).frame
    assert result.profile.n_rows == 5045
    assert mask_sha256(exploration_mask(5045, split, None, table)) == split.mask_sha256
    # Positive control: drawn row by row, the table gives another digest.
    assert mask_sha256(exploration_mask(5045, split)) != split.mask_sha256

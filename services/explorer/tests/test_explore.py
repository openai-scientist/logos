import sys
import types

import pytest
from fastapi.testclient import TestClient

LEASE = "lease-secret-123"
CALLS: dict = {}


class FakeWorkspace:
    def __init__(self, *args, **kwargs):
        pass

    def write_parquet(self, frame, name):
        CALLS["table_rows"] = len(frame)
        CALLS.setdefault("table_names", []).append(name)


class FakeClient:
    def __init__(self, *args):
        self.args = args

    def get_completion(self, messages=None, **kwargs):
        return "done"


def _result():
    return {
        "status": "ok",
        "code": "result_df = df",
        "content": {"rows": [{"a": 1}], "virtual": {"row_count": 1}},
        "refined_goal": {"chart": "bar", "output_variable": "result_df"},
        "dialog": [{"role": "user", "content": "q"}],
    }


class FakeAgent:
    fail = False

    def __init__(self, **kwargs):
        CALLS["init"] = kwargs
        self.client = kwargs["client"]

    def _ask(self):
        self.client.get_completion(
            messages=[{"role": "user", "content": "Sample Data (first 5 rows)\nx"}]
        )
        if FakeAgent.fail:
            return [{"status": "error", "content": f"bad key {LEASE}"}]
        return [_result()]

    def run(self, tables, question):
        CALLS["run"] = (tables, question)
        return self._ask()

    def followup(self, tables, dialog, sample, question):
        CALLS["followup"] = (tables, dialog, sample, question)
        return self._ask()


@pytest.fixture
def client(monkeypatch):
    CALLS.clear()
    FakeAgent.fail = False
    modules = {}
    for name in (
        "data_formulator",
        "data_formulator.agents",
        "data_formulator.agents.agent_data_transform",
        "data_formulator.agents.client_utils",
        "data_formulator.datalake",
        "data_formulator.datalake.workspace",
        "data_formulator.sandbox",
        "data_formulator.sandbox.local_sandbox",
    ):
        modules[name] = types.ModuleType(name)
    modules["data_formulator.agents.agent_data_transform"].DataTransformationAgent = FakeAgent
    modules["data_formulator.agents.client_utils"].Client = FakeClient
    modules["data_formulator.datalake.workspace"].Workspace = FakeWorkspace
    pool = types.SimpleNamespace(_lock=_NoLock(), _available=[], _all=[])
    modules["data_formulator.sandbox.local_sandbox"]._worker_pool = pool
    for name, mod in modules.items():
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.delitem(sys.modules, "app", raising=False)
    monkeypatch.syspath_prepend(str(__import__("pathlib").Path(__file__).parents[1]))
    import app

    monkeypatch.setattr(app.metadata, "version", lambda name: "0.7.0")
    return TestClient(app.app)


class _NoLock:
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def _body(**extra):
    return {
        "table": [{"a": 1}],
        "table_name": "t",
        "question": "how many?",
        "gateway_base": "http://gw",
        "lease": LEASE,
        "model": "m",
        **extra,
    }


def test_rules_reach_the_agent(client):
    client.post("/explore", json=_body(coding_rules="R", language_instruction="L"))
    assert CALLS["init"]["agent_coding_rules"] == "R"
    assert CALLS["init"]["language_instruction"] == "L"


def test_multiple_tables_preserve_rules_and_measured_output(client):
    body = _body(coding_rules="R", language_instruction="L")
    del body["table"]
    del body["table_name"]
    body["tables"] = [{"name": "a", "table": [{"a": 1}]}, {"name": "b", "table": [{"b": 2}]}]
    out = client.post("/explore", json=body).json()
    assert out["status"] == "ok"
    assert CALLS["table_names"] == ["a", "b"]
    assert CALLS["run"][0] == [{"name": "a"}, {"name": "b"}]
    assert CALLS["init"]["agent_coding_rules"] == "R"
    assert out["model_saw"]["calls"] == 1


def test_explanation_call_does_not_change_agent_prompt_measurement(client, monkeypatch):
    import app

    def explain(client, *args):
        client.get_completion(messages=[{"role": "user", "content": "explanation"}])
        return "An explanation."

    monkeypatch.setattr(app, "_passes_through", lambda *args: False)
    monkeypatch.setattr(app, "_explain", explain)
    out = client.post("/explore", json=_body()).json()
    assert out["explanation"] == "An explanation."
    assert out["model_saw"]["calls"] == 1


def test_without_dialog_runs(client):
    out = client.post("/explore", json=_body()).json()
    assert out["status"] == "ok"
    assert "run" in CALLS and "followup" not in CALLS


def test_with_dialog_follows_up_with_ten_sample_rows(client):
    sample = [{"a": i} for i in range(25)]
    client.post("/explore", json=_body(dialog=[{"role": "user"}], sample=sample))
    assert "run" not in CALLS
    assert CALLS["followup"][2] == sample[:10]
    assert CALLS["followup"][3] == "how many?"


def test_answer_shape(client):
    out = client.post("/explore", json=_body()).json()
    for key in ("code", "rows", "row_count", "columns", "chart", "refined_goal", "df_version"):
        assert key in out
    assert out["dialog"] == [{"role": "user", "content": "q"}]
    assert len(out["dialog_digest"]) == 64
    assert out["output_variable"] == "result_df"
    assert out["model_saw"]["sample_rows"] == 5
    assert out["model_saw"]["calls"] == 1
    assert out["model_saw"]["prompt_chars"] > 0


def test_lease_is_masked_in_errors(client):
    FakeAgent.fail = True
    out = client.post("/explore", json=_body()).json()
    assert out["status"] == "error"
    assert LEASE not in out["message"]
    assert "[lease]" in out["message"]


def test_a_histogram_answer_comes_back_as_counts_per_bin(client, monkeypatch):
    import pandas as pd

    ages = pd.DataFrame({"age": [20 + i % 60 for i in range(4521)]})
    FakeWorkspace.read_data_as_df = lambda self, name: CALLS.setdefault("read", name) and ages
    histogram = {
        **_result(),
        "content": {
            "rows": ages.head(200).to_dict("records"),
            "virtual": {"row_count": 4521, "table_name": "d-age"},
        },
        "refined_goal": {"chart": {"chart_type": "Histogram", "encodings": {"x": "age"}}},
    }
    monkeypatch.setattr(FakeAgent, "_ask", lambda self: [histogram])
    try:
        out = client.post("/explore", json=_body()).json()
    finally:
        del FakeWorkspace.read_data_as_df
    assert CALLS["read"] == "d-age"
    assert out["chart"]["chart_type"] == "Bar Chart" and out["columns"] == ["age", "count"]
    assert out["row_count"] == len(out["rows"]) < 200
    assert sum(row["count"] for row in out["rows"]) == 4521
    assert out["refined_goal"]["binned"]["rows"] == 4521

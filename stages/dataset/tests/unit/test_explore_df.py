"""The real Data Formulator analyst on the survey fixture and a scripted stage client (no network).

Run with ``pytest -m df`` and the ``df`` extra installed; skipped when it is not. Slow: importing
the analyst alone takes about ten seconds."""

import json
import time

import pytest
from logos_engine import Reply, ToolCall, Usage

from logos_dataset.steps import explore
from tests.unit.test_explore import Context, Stage, built  # noqa: F401

pytestmark = [pytest.mark.df, pytest.mark.slow]

EXPLORE_CODE = (
    "import pandas as pd\n"
    "df = pd.read_parquet('data/survey.parquet')\n"
    "print(df.groupby('RemoteWork')['JobSat'].mean())"
)
VIZ_CODE = (
    "import pandas as pd\n"
    "df = pd.read_parquet('data/survey.parquet')\n"
    "result_df = df.groupby('RemoteWork', as_index=False)['JobSat'].mean()"
)
VIZ_ARGS = {
    "title": "Mean job satisfaction by remote-work type",
    "subtitle": "",
    "display_instruction": "JobSat by RemoteWork",
    "input_tables": ["survey"],
    "code": VIZ_CODE,
    "output_variable": "result_df",
    "chart": {
        "chart_type": "Bar Chart",
        "encodings": {"x": "RemoteWork", "y": "JobSat"},
        "config": {},
    },
    "field_metadata": {"RemoteWork": "Category", "JobSat": "Number"},
    "field_display_names": {},
}


def call(name, args):
    return Reply(tool_calls=(ToolCall(f"call-{name}", name, json.dumps(args)),), usage=Usage(5, 5))


def test_the_real_analyst_runs_code_and_the_report_holds_it(built, settings):  # noqa: F811
    pytest.importorskip("data_formulator")
    loaded, card = built
    stage = Stage(
        call(
            "execute_python_script", {"purpose": "mean JobSat by RemoteWork", "code": EXPLORE_CODE}
        ),
        call("visualize", VIZ_ARGS),
        Reply(content="Hybrid workers report the highest mean satisfaction.", usage=Usage(5, 5)),
    )
    one = settings.model_copy(
        update={"explore": True, "explore_questions": 1, "explore_max_iterations": 3}
    )
    started = time.monotonic()
    report = explore.explore(Context(one, stage), card, loaded.frame, loaded)
    print(f"\ndf explore seconds: {time.monotonic() - started:.1f}")
    assert report["status"] == "ran" and report["n_errors"] == 0, report
    item = report["questions"][0]
    assert "groupby('RemoteWork')" in item["code_blocks"][0]["code"]
    assert "stdout" not in item["code_blocks"][0]
    table = item["tables"][0]
    assert table["n_columns"] == 2 and table["n_rows"] > 0 and "rows" not in table
    assert "Hybrid workers" in item["summary"]
    assert "Executed code" in explore.render_markdown(report)

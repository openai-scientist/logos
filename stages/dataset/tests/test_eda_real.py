"""The picture story on the Bank, Concrete and Wine tables as their authors publish them: eight to
twelve charts covering every layer, each chart and each finding explained in three levels, every
spec honest, valid Vega-Lite 5 and made of summaries only, the chart of the outcome and the lineup
included.

The files are those ``task bench:s1 -- fetch`` downloads into ``.cache/bench/s1/raw`` (or the
folder ``LOGOS_S1_RAW`` names); without them these tests are skipped."""

import os
from pathlib import Path

import pytest

from logos_data.record import MemoryRecord
from logos_dataset import charts, eda, explain
from logos_dataset.layers import ingest
from logos_dataset.profile import profile
from logos_dataset.seal import SealGate
from logos_dataset.study import check

pytestmark = pytest.mark.slow

RAW = Path(os.environ.get("LOGOS_S1_RAW", Path(__file__).parents[3] / ".cache/bench/s1/raw"))
TABLES = {
    "bank": ("x/bank/bank-additional/bank-additional/bank-additional-full.csv", "y", "yes"),
    "concrete": (
        "x/concrete/Concrete_Data.xls",
        "Concrete compressive strength(MPa, megapascals)",
        None,
    ),
    "wine": ("x/wine/wine.data", "c0", None),  # no header: the class is the first column
}


def _sealed(name):
    relative, outcome, positive = TABLES[name]
    path = RAW / relative
    if not path.exists():
        pytest.skip(f"{path} is not fetched")
    record = MemoryRecord()
    rec = profile(ingest(path, record), outcome).recommendation
    seal_text = f"{rec.method}:{rec.fraction}:{','.join(rec.columns)}"
    checked = check(path, record, outcome=outcome, positive=positive, seal_text=seal_text)
    gate = SealGate(ingest(path, record).frame, checked.seal, record)
    return checked, gate, positive


@pytest.mark.parametrize("name", sorted(TABLES))
def test_the_story_of_a_published_table(name):
    checked, gate, positive = _sealed(name)
    story = eda.story(checked.profile, checked.findings)
    assert 8 <= len(story.charts) <= 12
    states = {s["layer"]: s["state"] for s in story.layers}
    assert states == {layer: "gated" if layer == "outcome" else "shown" for layer in eda.LAYERS}
    view = checked.profile.view
    first = view.features[0]
    outcome = eda.outcome_view(checked.profile, gate, expected=[first], findings=checked.findings)
    entry, lineup = eda.lineup(checked.profile, gate, outcome.above[0]["column"], positive=positive)
    items = [*story.items, *story.more, outcome.item]
    for item in items:
        assert all(item.explanation.as_dict().values()), item.title
    for finding in checked.findings:
        assert all(explain.finding(finding).as_dict().values()), finding.kind
    specs = [i.spec for i in items if i.spec is not None] + [lineup]
    rows = len(view.raw)
    for spec in specs:
        assert charts.honesty(spec) == [], spec["title"]
        assert charts.schema_errors(spec) == [], spec["title"]
        values = charts.data_values(spec)
        assert {k for v in values for k in v} <= charts.FIELDS
        assert len(values) <= charts.MAX_VALUES
        if rows > charts.MAX_VALUES:
            assert len(values) < rows  # a spec of the Bank table cannot hold its rows
    assert outcome.item.part == ("all" if checked.seal.method == "none" else "exploration")

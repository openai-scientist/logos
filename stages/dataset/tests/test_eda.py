"""The picture story of a table: about ten honest charts in layer order, each explained in three
levels, none carrying a row of the table or telling anything of the outcome; the chart of the
outcome opens only after the seal and a prediction, as a recorded look based on the prediction;
the lineup hides the real chart among shuffled copies and records the pick."""

import json

import numpy as np
import pandas as pd
import pytest

from logos_data.objects import Lineup, LineupChoice, Look, Prediction
from logos_data.params import Params
from logos_data.record import MemoryRecord
from logos_dataset import charts, eda
from logos_dataset.layers import ingest
from logos_dataset.seal import NotSealed, SealGate
from logos_dataset.study import check
from tests.bank_like import copy_of

FAST = Params(permutations=40)


def _table(n=800, seed=1):
    rng = np.random.default_rng(seed)
    age = rng.normal(45, 12, n).round(1)
    job = rng.choice(["admin", "services", "student", "retired"], n).astype(object)
    job[:40] = "unknown"
    x1 = rng.normal(0, 1, n)
    y = np.where(rng.random(n) < 1 / (1 + np.exp(-(age - 45) / 6)), "yes", "no")
    return pd.DataFrame(
        {
            "age": age,
            "income": np.exp(rng.normal(9, 1.4, n)).round(2),
            "job": job,
            "town": rng.choice([f"t{i}" for i in range(18)], n),
            "flag": rng.choice(["on", "off"], n),
            "visits": rng.poisson(2, n),
            "score_a": x1.round(4),
            "score_b": (x1 * 0.9 + rng.normal(0, 0.3, n)).round(4),
            "level": (np.linspace(0, 3, n) + rng.normal(0, 0.5, n)).round(3),
            "y": y,
        }
    )


#: What the check of each table gave, by the seal and the bytes of its file (see ``bank_like``).
_CHECKED = {}


def _checked(tmp_path, seal_text=None, frame=None):
    path = tmp_path / "table.csv"
    (frame if frame is not None else _table()).to_csv(path, index=False)
    key = (seal_text, path.read_bytes())
    if key not in _CHECKED:
        record = MemoryRecord()
        checked = check(path, record, outcome="y", positive="yes", seal_text=seal_text, p=FAST)
        _CHECKED[key] = (checked, ingest(path, record).frame, record)
    checked, read, record = _CHECKED[key]
    record = copy_of(record)
    return checked, record, SealGate(read, checked.seal, record)


def _specs(story):
    return [i.spec for i in [*story.items, *story.more] if i.spec is not None]


def test_the_story_has_about_ten_honest_charts_in_layer_order(tmp_path):
    checked, record, _ = _checked(tmp_path)
    looks = record.count(Look)
    story = eda.story(checked.profile, checked.findings)
    assert 8 <= len(story.charts) <= 12
    order = [eda.LAYERS.index(i.layer) for i in story.items]
    assert order == sorted(order)
    states = {s["layer"]: s["state"] for s in story.layers}
    assert states["outcome"] == "gated"
    assert all(states[layer] == "shown" for layer in eda.LAYERS if layer != "outcome")
    for item in [*story.items, *story.more]:
        assert all(item.explanation.as_dict().values())
        if item.spec is not None:
            assert charts.honesty(item.spec) == []
            assert charts.schema_errors(item.spec) == []
            assert item.spec["usermeta"]["logos"]["n"] == item.n
    json.dumps(story.as_dict(), allow_nan=False)
    assert record.count(Look) == looks  # the story reads no outcome


def test_no_chart_before_the_gate_carries_a_row_or_tells_of_the_outcome(tmp_path):
    frame = _table()
    checked, _, _ = _checked(tmp_path, "random:0.2", frame)
    story = eda.story(checked.profile, checked.findings)
    for spec in _specs(story):
        for value in charts.data_values(spec):
            assert set(value) <= charts.FIELDS  # summaries only, no record keyed by a column
    for item in [*story.items, *story.more]:
        if item.layer == "outcome":
            assert item.spec is None and item.gated
            continue
        assert "y" not in item.columns
        said = " ".join(item.explanation.as_dict().values())
        assert "beyond what chance" not in said and "row order follows" not in said


def test_the_chart_of_a_column_follows_its_kind(tmp_path):
    checked, _, _ = _checked(tmp_path)
    view = checked.profile.view
    kinds = {c: eda.column_item(view, c, checked.findings) for c in view.features}
    assert kinds["visits"].kind == "value_bars"
    assert kinds["flag"].kind == "shares"
    assert kinds["job"].kind == "level_bars"
    town = kinds["town"].spec
    assert town["usermeta"]["logos"]["merged_levels"] == 7  # 18 towns, 11 bars and "other"
    assert charts.merged_note(7) in town["title"]["subtitle"]
    income = kinds["income"].spec
    assert income["usermeta"]["logos"]["log_scale"] is True
    assert "log scale" in income["vconcat"][0]["encoding"]["x"]["title"]
    assert "unknown" in kinds["job"].explanation.see


def test_a_long_tail_or_a_rare_level_keeps_its_chart_with_no_cell_under_the_rule(tmp_path):
    """The publishing rule blanks a count of 1 to min_cell - 1 rows, which drops the chart: the
    tail bins, the rare values and a small "other" are merged or left out before."""
    from logos_contract.disclosure import small_cells

    frame = _table()
    n = len(frame)
    frame["campaign"] = np.r_[np.ones(n - 6), [9, 14, 20, 27, 33, 41]]  # 1 row per tail value
    frame["previous"] = np.r_[np.zeros(n - 4), [1, 1, 2, 7]].astype(int)  # few values, rare ones
    frame["pdays"] = np.r_[np.full(n - 3, 999.0), [3.0, 6.0, 12.0]]  # a heavy tail of 3 rows
    frame["default"] = np.r_[["no"] * (n - 3), ["yes"] * 3]  # one level of 3 rows
    checked, _, _ = _checked(tmp_path, frame=frame)
    view = checked.profile.view
    story = eda.story(checked.profile, checked.findings)
    specs = [
        *(eda.column_item(view, c, checked.findings).spec for c in
          ("campaign", "previous", "pdays", "default")),
        *_specs(story),
    ]  # fmt: skip
    min_cell = Params().min_cell
    for spec in specs:
        assert spec is not None
        assert small_cells(charts.data_values(spec), min_cell) == []


def test_the_chart_of_the_outcome_is_refused_before_the_seal(tmp_path):
    checked, record, gate = _checked(tmp_path)
    with pytest.raises(NotSealed):
        eda.outcome_view(checked.profile, gate, expected=["age"], p=FAST)
    assert record.count(Look) == 0 and record.count(Prediction) == 0


def test_a_chart_of_the_outcome_without_a_prediction_says_so(tmp_path):
    checked, record, gate = _checked(tmp_path, "random:0.2")
    looks = record.count(Look)
    view = eda.outcome_view(checked.profile, gate, p=FAST, note="  ")
    assert eda.NO_PREDICTION in json.dumps(view.as_dict(), default=str)
    # the look is recorded all the same, based on the empty prediction
    assert record.count(Look) == looks + 1 and record.count(Prediction) == 1


def test_a_predicted_look_gives_the_chart_with_its_noise_bar(tmp_path):
    checked, record, gate = _checked(tmp_path, "random:0.2")
    looks = record.count(Look)
    view = eda.outcome_view(
        checked.profile, gate, expected=["age", "town"], note="older people say yes",
        findings=checked.findings, p=FAST,
    )  # fmt: skip
    assert record.count(Look) == looks + 1
    (prediction,) = record.items(Prediction)
    assert prediction.expected == ["age", "town"] and prediction.seal == checked.seal.id
    look = list(record.items(Look))[-1]
    assert look.based_on == [checked.seal.id, prediction.id]
    entries = [e for e in record.items() if e.id in (prediction.id, look.id)]
    assert [type(e) for e in entries] == [Prediction, Look]  # the prediction came first
    spec = view.item.spec
    assert charts.honesty(spec) == [] and charts.schema_errors(spec) == []
    rule = [unit for unit in spec["layer"] if unit["mark"] != "bar"]
    assert rule and rule[0]["data"]["values"][0]["noise_bar"] > 0
    assert eda.EXPLORATORY in spec["title"]["subtitle"]
    assert view.item.part == "exploration" and view.item.n == checked.seal.exploration_rows
    assert "age" in view.against_prediction["beat_the_bar"]
    assert view.questions
    assert {q["form"] for q in view.questions} <= {"describe", "predict", "compare"}
    assert all(q["note"] == eda.AFTER_LOOKING for q in view.questions)
    json.dumps(view.as_dict(), allow_nan=False)


def test_the_lineup_hides_the_real_chart_and_records_the_pick(tmp_path):
    checked, record, gate = _checked(tmp_path, "random:0.2")
    entry, spec = eda.lineup(checked.profile, gate, "age", positive="yes", p=FAST)
    assert charts.honesty(spec) == [] and charts.schema_errors(spec) == []
    panels = {v["panel"] for v in charts.data_values(spec)}
    assert panels == set(range(1, eda.LINEUP_PANELS + 1))
    (look,) = [k for k in record.items(Look) if k.id == entry.look]
    assert look.check == "eda_lineup" and record.count(Lineup) == 1
    real = eda.real_panel(record, entry)
    # the real panel is the one whose shares follow age: the oldest group says yes most often
    by_panel = {}
    for v in charts.data_values(spec):
        by_panel.setdefault(v["panel"], []).append(v["value"])
    spread = {p: max(v) - min(v) for p, v in by_panel.items()}
    assert max(spread, key=spread.get) == real
    choice = eda.choose(record, entry.id, real)
    assert choice.found and record.count(LineupChoice) == 1
    with pytest.raises(eda.LineupError):
        eda.choose(record, entry.id, 1)


def test_a_level_of_fewer_rows_than_a_small_cell_is_merged_not_named(tmp_path):
    frame = _table()
    frame.loc[3, "job"] = "Nguyen Van A 1980-01-01"  # one row's own value
    checked, _, gate = _checked(tmp_path, "random:0.2", frame=frame)
    story = eda.story(checked.profile, checked.findings)
    text = json.dumps([*_specs(story)])
    assert "Nguyen Van A" not in text
    entry, spec = eda.lineup(checked.profile, gate, "job", positive="yes", p=FAST)
    assert "Nguyen Van A" not in json.dumps(spec)
    job = next(i for i in [*story.items, *story.more] if i.columns == ["job"] and i.spec)
    assert charts.honesty(job.spec) == []


def test_no_relation_chart_tells_of_a_group_or_a_cell_of_too_few_rows(tmp_path):
    frame = _table()
    for row, own in [(3, "astronaut"), (4, "diver"), (5, "pilot")]:
        frame.loc[row, "job"] = own  # three levels of one row each: "other" holds three rows
    checked, _, gate = _checked(tmp_path, "none", frame=frame)
    view = checked.profile.view
    made = [
        eda._pair_item(view, "job", "age", "groups", 0.5),
        eda._pair_item(view, "job", "flag", "levels", 0.5),
        eda._pair_item(view, "job", "town", "levels", 0.5),
        eda._pair_item(view, "income", "visits", "numbers", 0.5),
    ]
    story = eda.story(checked.profile, checked.findings)
    specs = [i.spec for i in made]
    specs += [i.spec for i in [*story.items, *story.more] if i.layer == "relations" and i.spec]
    _, lineup = eda.lineup(checked.profile, gate, "job", positive="yes", p=FAST)
    for spec in [*specs, lineup]:
        assert charts.honesty(spec) == [], spec["title"]
        for value in charts.data_values(spec):
            assert value.get("count", eda.SMALL_CELL) >= eda.SMALL_CELL, (spec["title"], value)
    assert eda.OTHER not in {v["group"] for v in charts.data_values(made[0].spec)}
    assert eda.OTHER not in {v["group"] for v in charts.data_values(lineup)}
    for spec in [*(i.spec for i in made), lineup]:  # what was left out is counted, not named
        assert "too few rows" in json.dumps(spec["title"]), spec["title"]


def test_a_chart_that_breaks_the_honesty_rules_is_held_back_with_its_reason(
    tmp_path, monkeypatch, caplog
):
    import logging

    checked, _, _ = _checked(tmp_path)
    honest = eda._structure

    def without_n(profile, findings):  # the subtitle that states n and the rows read is lost
        item = honest(profile, findings)
        item.spec = {**item.spec, "title": {"text": item.spec["title"]["text"]}}
        return item

    monkeypatch.setattr(eda, "_structure", without_n)
    with caplog.at_level(logging.WARNING, logger="logos_dataset.eda"):
        story = eda.story(checked.profile, checked.findings)
    shown = [i for i in story.items if i.layer == "structure"]
    assert shown == []
    (held,) = [i for i in story.more if i.layer == "structure"]
    assert held.spec is None and any("no_n_or_part" in r for r in held.held_back)
    assert held.as_dict()["held_back"] == held.held_back
    assert all(charts.honesty(i.spec) == [] for i in [*story.items, *story.more] if i.spec)
    layer = next(x for x in story.as_dict()["layers"] if x["layer"] == "structure")
    assert layer["state"] == "held_back"
    assert any("no_n_or_part" in r.getMessage() for r in caplog.records)


def test_histogram_bins_follow_numpy_freedman_diaconis_between_5_and_60():
    rng = np.random.default_rng(0)
    x = rng.normal(0, 1, 2000)
    assert np.allclose(eda._edges(x, False), np.histogram_bin_edges(x, bins="fd"))
    few = len(eda._edges(x, False)) - 4  # a cap below the rule of Freedman and Diaconis
    assert len(eda._edges(x, False, Params(hist_max_bins=few))) - 1 == few
    wide = np.concatenate([x, [1e9]])  # numpy alone would lay out billions of bins
    assert len(eda._edges(wide, False)) == 61
    assert len(eda._edges(np.array([1.0, 1.0, 1.0, 2.0]), False)) == 6

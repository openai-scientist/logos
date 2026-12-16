"""Knowledge out of the code: the Skills load with their frontmatter, a 0 or an end code keeps
every reading open, thresholds are the Workspace's own ``Params`` with a bound on the integrity
rules, the unit of observation and the missing mechanism carry their readings, and the context of
the data and its valid ranges rest on evidence of the record."""

import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from logos_data.numeric_anomalies import suspect_codes
from logos_data.objects import DataContext, NumberWarning, ParamsChange
from logos_data.params import INTEGRITY, Params, ParamsRefused, change_params, params_of
from logos_data.record import MemoryRecord
from logos_data.scales import read_scale
from logos_dataset.cleaning import Cleaning
from logos_dataset.context import (
    UNKNOWN,
    ContextRefused,
    add_range_check,
    context_of,
    correct_context,
    settle_context,
)
from logos_dataset.dictionary import add_document
from logos_dataset.findings import READINGS, SKILLS
from logos_dataset.runs import add_run
from logos_dataset.study import check

STARTING = {
    "unit-of-observation",
    "missing-mechanisms",
    "codes-and-zeros",
    "leakage-and-timing",
    "structured-text",
    "dataset-context",
    "survey-design",
    "choosing-a-research-target",
    "cleaning-decisions",
    "exploring-and-mining",
}
SRC = Path(__file__).resolve().parents[1] / "src"
#: the shared data core the Workspace's modules build on
CORE = Path(__file__).resolve().parents[3] / "packages" / "data" / "src"


class _Skill:
    """A Skill file read as the agents' loader reads it: frontmatter of name and when, a body."""

    def __init__(self, path: Path) -> None:
        lines = path.read_text(encoding="utf-8").splitlines()
        assert lines[0] == "---", path.name
        end = lines.index("---", 1)
        fields = dict(line.split(":", 1) for line in lines[1:end] if ":" in line)
        self.name = fields.get("name", "").strip()
        self.when = fields.get("when", "").strip()
        self.text = "\n".join(lines[end + 1 :]).strip()
        self.path = path


def read_skills(directory: Path, strict: bool = True) -> list[_Skill]:
    return [_Skill(p) for p in sorted(directory.glob("*.md"))]


def test_every_skill_loads_with_its_name_and_when():
    skills = read_skills(SKILLS, strict=True)
    assert {s.name for s in skills} == STARTING
    for skill in skills:
        assert skill.when and len(skill.text) > 200, skill.name
        assert skill.path.stem == skill.name
    used = {skill for _, skill in READINGS.values()}
    assert used <= STARTING  # every finding points to a Skill that exists


def test_the_five_roles_of_teaching_live_in_the_skill_not_in_the_code():
    from logos_agent.platform_skills import SKILLS as PLATFORM_SKILLS

    # one teaching Skill for every stage: the platform's, not the data stage's own
    (beginner,) = [s for s in read_skills(PLATFORM_SKILLS) if s.name == "explaining-to-a-beginner"]
    assert "stages:" not in beginner.path.read_text(encoding="utf-8").split("---")[1]
    for role in ("Model", "Coach", "Scaffold", "predict", "explain back"):
        assert role in beginner.text
    code = "\n".join(p.read_text(encoding="utf-8") for p in SRC.rglob("*.py"))
    assert "Scaffold" not in code


def _coded(tmp_path, n=400, seed=5):
    rng = np.random.default_rng(seed)
    visits = rng.integers(1, 30, n).astype(float)
    visits[:20] = 999  # a code or a real count: the table does not say
    glucose = rng.normal(100, 12, n).round(1)
    glucose[20:28] = 0  # a rare 0 below every other value
    frame = pd.DataFrame({"visits": visits, "glucose": glucose, "x": rng.normal(size=n)})
    path = tmp_path / "coded.csv"
    frame.to_csv(path, index=False)
    return check(path, MemoryRecord())


def test_a_zero_and_an_end_code_keep_both_readings_and_stay_unknown(tmp_path):
    checked = _coded(tmp_path)
    code = next(f for f in checked.findings if f.kind == "end_code" and f.columns == ["visits"])
    zero = next(f for f in checked.findings if f.kind == "zero_at_end")
    for finding in (code, zero):
        assert finding.status == "unknown"
        readings = finding.statistics["readings"]
        assert len(readings) >= 2
        assert any("real" in r for r in readings)  # a real value is always one of them
        assert any("code" in r or "not taken" in r for r in readings)
        assert finding.statistics["skill"] == "codes-and-zeros"
    assert code.statistics["value"] == 999 and code.counts["n_rows"] == 20
    assert zero.counts["n_rows"] == 8


def test_a_minus_one_beside_zero_below_a_column_of_no_other_negative_is_an_end_code(tmp_path):
    rng = np.random.default_rng(3)
    waits = rng.integers(0, 60, 400).astype(float)
    waits[:100] = -1  # "not recorded", one step below the real zeros
    change = rng.integers(-5, 6, 400).astype(float)  # a measure that is negative by itself
    path = tmp_path / "waits.csv"
    pd.DataFrame({"waits": waits, "change": change, "x": rng.normal(size=400)}).to_csv(
        path, index=False
    )
    found = check(path, MemoryRecord()).findings
    (code,) = [f for f in found if f.kind == "end_code" and f.columns == ["waits"]]
    assert code.statistics["value"] == -1 and code.counts["n_rows"] == 100
    assert code.status == "unknown" and len(code.statistics["readings"]) >= 2
    assert not [f for f in found if f.kind == "end_code" and f.columns == ["change"]]


def test_no_module_freezes_params_and_the_functions_take_p():
    frozen = re.compile(r"^_?[A-Z_]+ = Params\(\)", re.M)
    for path in [*(SRC / "logos_dataset").rglob("*.py"), *(CORE / "logos_data").rglob("*.py")]:
        assert not frozen.search(path.read_text(encoding="utf-8")), path.name
    frame = pd.DataFrame({"v": [1.0, 2.0, 3.0, 4.0, 5.0] * 20 + [999.0] * 6})
    assert suspect_codes(frame, ["v"], {}, 1)  # six rows share 999: a suspect by default
    fewer = Params(min_code_rows=10)
    assert suspect_codes(frame, ["v"], {}, 1, p=fewer) == []
    labels = ["Never", "Sometimes", "Always"]
    assert read_scale(labels) is not None
    assert read_scale(labels, p=Params(scale_min_levels=4)) is None


def test_a_change_of_params_needs_a_reason_is_recorded_and_keeps_the_integrity_bounds():
    record = MemoryRecord()
    with pytest.raises(ParamsRefused, match="reason"):
        change_params(record, "min_cell", 10, "  ", "user-1")
    with pytest.raises(ParamsRefused, match="integrity rule"):
        change_params(record, "min_cell", 4, "smaller cells", "user-1")
    with pytest.raises(ParamsRefused, match="integrity rule"):
        change_params(record, "missing_model_alpha", 0.05, "looser", "user-1")
    with pytest.raises(ParamsRefused, match="no threshold"):
        change_params(record, "nothing", 1, "why", "user-1")
    assert INTEGRITY["min_cell"] == ("min", 5)
    made = change_params(record, "min_cell", 10, "a small study: wider cells", "user-1")
    assert (made.field, made.old, made.new, made.by, made.number) == (
        "min_cell", 5, 10, "user-1", 1,
    )  # fmt: skip
    stricter = change_params(record, "missing_model_alpha", 0.001, "many tests", "user-1")
    assert stricter.number == 2
    assert params_of(record).min_cell == 10 and params_of(record).missing_model_alpha == 0.001
    assert [c.field for c in record.items(ParamsChange)] == ["min_cell", "missing_model_alpha"]


def _people(tmp_path, n_people=80, visits=4, seed=11):
    rng = np.random.default_rng(seed)
    person = np.repeat(np.arange(n_people), visits)
    age = np.repeat(rng.integers(20, 80, n_people), visits)
    sex = np.repeat(rng.choice(["f", "m"], n_people), visits)
    level = np.repeat(rng.normal(0, 3, n_people), visits) + rng.normal(0, 1, n_people * visits)
    score = level + rng.normal(0, 1, len(level))
    score[rng.random(len(score)) < 0.2] = np.nan
    frame = pd.DataFrame(
        {"person": person, "age": age, "sex": sex, "level": level.round(2), "score": score}
    )
    path = tmp_path / "people.csv"
    frame.to_csv(path, index=False)
    return check(path, MemoryRecord())


def test_the_unit_of_observation_carries_its_intraclass_correlation_and_readings(tmp_path):
    checked = _people(tmp_path)
    unit = next(f for f in checked.findings if f.kind == "unit_candidate")
    assert unit.columns == ["person"] and unit.counts["n_units"] == 80
    assert unit.statistics["icc_median"] > 0.5  # a person's rows are alike
    assert unit.statistics["skill"] == "unit-of-observation"
    assert len(unit.statistics["readings"]) == 2


@pytest.mark.parametrize(
    "code",
    [lambda i: 100_000 + 7 * i, lambda i: f"P{i:04d}", lambda i: f"{i:08x}-aa"],
    ids=["number", "text", "hex"],
)
def test_the_unit_is_the_same_whatever_the_code_of_its_rows_looks_like(tmp_path, code):
    """A panel of 300 people seen up to 5 times: the person is the unit and the seal keeps a
    person's rows together, whether the code is a number, a text such as P0001 or a hex string."""
    rng = np.random.default_rng(3)
    rows = []
    for i in range(300):
        age, sex, base = int(rng.integers(20, 70)), str(rng.choice(["F", "M"])), rng.normal()
        for wave in range(1, (3 if i % 5 == 0 else 5) + 1):
            income = round(30000 + 5000 * base + 800 * wave + rng.normal(0, 2000), 2)
            rows.append({"pid": code(i), "wave": wave, "age": age, "sex": sex, "income": income})
    path = tmp_path / "panel.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    checked = check(path, MemoryRecord())
    units = [f.columns for f in checked.profile.findings if f.kind == "unit_candidate"]
    assert units == [["pid"]]
    assert checked.profile.recommendation.method == "by_group"
    assert checked.profile.recommendation.columns == ["pid"]


def test_a_measure_with_fractions_is_no_key_and_a_code_is(tmp_path):
    rng = np.random.default_rng(5)
    frame = pd.DataFrame(
        {"id": np.arange(1, 401), "income": rng.uniform(1e4, 1e5, 400).round(2), "y": [0, 1] * 200}
    )
    path = tmp_path / "keys.csv"
    frame.to_csv(path, index=False)
    keys = [
        f.columns[0]
        for f in check(path, MemoryRecord()).profile.findings
        if f.kind == "key_candidate"
    ]
    assert keys == ["id"]


def _version(record):
    from logos_data.objects import DatasetVersion

    return next(iter(record.items(DatasetVersion)))


@pytest.fixture
def worked(tmp_path):
    rng = np.random.default_rng(2)
    frame = pd.DataFrame({"age": rng.integers(18, 90, 200), "calls": rng.integers(0, 9, 200)})
    frame.loc[:2, "age"] = 140
    path = tmp_path / "clients.csv"
    frame.to_csv(path, index=False)
    record = MemoryRecord()
    check(path, record)
    return record, Cleaning(record, _version(record))


def test_a_context_needs_evidence_of_the_record(worked):
    record, _ = worked
    with pytest.raises(ContextRefused, match="evidence"):
        settle_context(record, domain="clients", evidence=[], certainty="settled", by="agent:a")
    with pytest.raises(ContextRefused, match="no column"):
        settle_context(
            record, domain="bank clients", evidence=[{"ref": "column:salary"}],
            certainty="settled", by="agent:a",
        )  # fmt: skip
    with pytest.raises(ContextRefused, match="no object"):
        settle_context(
            record, domain="bank clients", evidence=[{"ref": "finding-nothing"}],
            certainty="settled", by="agent:a",
        )  # fmt: skip
    doc = add_document(record, "openml:1 description", "Clients of a bank called by phone.", "x")
    with pytest.raises(ContextRefused, match="quote"):
        settle_context(
            record, domain="bank clients",
            evidence=[{"ref": doc.sha256, "quote": "clients of an insurer"}],
            certainty="settled", by="agent:a",
        )  # fmt: skip
    dated = settle_context(
        record, domain="bank clients called in 1987",
        evidence=[{"ref": doc.sha256, "quote": "called by phone"}],
        certainty="settled", by="agent:a",
    )  # fmt: skip
    assert [(w.about, w.numbers) for w in record.items(NumberWarning)] == [(dated.id, ["1987"])]
    with pytest.raises(ContextRefused, match="why it was set aside"):
        settle_context(
            record, domain="bank clients", evidence=[{"ref": "column:age"}],
            certainty="settled", by="agent:a", alternatives=[{"reading": "insurance"}],
        )  # fmt: skip


def test_the_agent_settles_without_an_answer_and_a_correction_is_a_new_version(worked):
    record, _ = worked
    first = settle_context(
        record,
        domain="clients of a bank called by phone",
        evidence=[{"ref": "column:age"}, {"ref": "column:calls"}],
        certainty="uncertain",  # the researcher could not say; settled all the same
        by="agent:assistant",
        alternatives=[{"reading": "a survey", "why_not": "calls counts contacts, not answers"}],
        datasheet={"unit_of_observation": "one client"},
        unknowns=[{"what": "who collected the calls", "implication": "the sampling is unknown"}],
    )
    assert first.certainty == "uncertain" and first.by == "agent:assistant"
    # read from the columns alone: inferred, and its history unknown without evidence
    assert first.domain_source == "inferred" and first.history == "unknown"
    assert first.datasheet["unit_of_observation"] == "one client"
    assert first.datasheet["creator"] == UNKNOWN
    with pytest.raises(ContextRefused, match="settles the context again"):
        correct_context(record, by="agent:assistant", reason="I changed my mind")
    fixed = correct_context(
        record, by="user-1", reason="It is our own CRM export.", datasheet={"creator": "our bank"}
    )
    assert fixed.based_on == [first.id] and fixed.certainty == "settled"
    assert fixed.domain == first.domain and fixed.datasheet["creator"] == "our bank"
    assert fixed.datasheet["unit_of_observation"] == "one client"
    assert context_of(record).id == fixed.id
    assert len(list(record.items(DataContext))) == 2


def _run(record, version_id, output):
    return add_run(
        record,
        command="python3 -c '...'",
        image="logos-data-sandbox:test",
        status="ok",
        version_id=version_id,
        tables={},
        output=output,
    )


def test_a_valid_range_the_agent_writes_is_a_finding_with_its_source(worked):
    record, cleaning = worked
    run = _run(record, cleaning.version.id, {"low": 0, "high": 120, "outside": {"n": 3}})
    with pytest.raises(ContextRefused, match="needs its source"):
        add_range_check(
            cleaning, column="age", low=0, high=120, source={}, evidence=[run.id],
            reason="Ages above the range.",
        )  # fmt: skip
    with pytest.raises(ContextRefused, match="writes the reasoning out"):
        add_range_check(
            cleaning, column="age", low=0, high=120, source={"kind": "reasoning"},
            evidence=[run.id], reason="Ages above the range.",
        )  # fmt: skip
    with pytest.raises(ContextRefused, match="no context"):
        add_range_check(
            cleaning, column="age", low=0, high=120, source={"kind": "context", "ref": "x"},
            evidence=[run.id], reason="Ages above the range.",
        )  # fmt: skip
    made = add_range_check(
        cleaning, column="age", low=0, high=120,
        source={"kind": "reasoning", "said": "no person is older than 120 years"},
        evidence=[run.id], reason="3 ages above the range.", counts={"n_outside": 3},
    )  # fmt: skip
    assert made.kind == "out_of_range" and made.source == "agent" and made.status == "unknown"
    assert made.statistics["range_source"]["kind"] == "reasoning"
    assert (made.statistics["low"], made.statistics["high"]) == (0, 120)
    assert len(made.statistics["readings"]) == 3
    assert run.id in made.based_on
    assert (cleaning.frame["age"] == 140).sum() == 3  # nothing in the data changed
    # no value outside the range: the check passed, and there is nothing to classify
    wide = add_range_check(
        cleaning, column="age", low=0, high=200, source={"kind": "reasoning", "said": "wide"},
        evidence=[run.id], reason="No age outside.",
    )  # fmt: skip
    assert wide.kind == "clear" and wide.statistics["range_source"]["kind"] == "reasoning"
    with pytest.raises(ContextRefused, match="no column"):
        add_range_check(
            cleaning, column="nope", low=0, high=1, source={"kind": "reasoning", "said": "x"},
            evidence=[run.id], reason="x",
        )  # fmt: skip


def test_raw_rests_on_what_a_document_says_and_never_on_the_absence_of_traces(worked):
    record, _ = worked
    base = {
        "domain": "clients of a bank called by phone", "certainty": "settled",
        "evidence": [{"ref": "column:age"}], "by": "agent:assistant",
    }  # fmt: skip
    with pytest.raises(ContextRefused, match="uncertain context names"):
        settle_context(record, **{**base, "certainty": "uncertain"})
    # no trace of processing in the columns says nothing of what was done before
    with pytest.raises(ContextRefused, match="not what was done to it"):
        settle_context(record, **base, history="raw", history_evidence=[{"ref": "column:age"}])
    with pytest.raises(ContextRefused, match="raw needs evidence"):
        settle_context(record, **base, history="raw")
    with pytest.raises(ContextRefused, match="at least one operation"):
        settle_context(record, **base, history="cleaned")
    said = "The file is the export of the call centre as recorded, nothing removed."
    doc = add_document(record, "readme", said, "upload")
    item = {"ref": doc.sha256, "quote": "as recorded, nothing removed"}
    raw = settle_context(record, **{**base, "evidence": [item]}, history="raw",
                         history_evidence=[item])  # fmt: skip
    assert raw.history == "raw" and raw.domain_source == "documented"
    cleaned = settle_context(
        record, **base, history="cleaned",
        prior_processing=[{"operation": "rows with a missing age were removed",
                           "evidence": [{"ref": "column:age"}]}],
    )  # fmt: skip
    assert cleaned.history == "cleaned" and cleaned.prior_processing[0]["evidence"]


def test_the_context_is_settled_once_every_topic_is_understood_with_evidence(worked):
    from logos_dataset.context import UNDERSTANDING, understood

    record, version = worked
    base = {
        "domain": "clients of a bank called by phone", "certainty": "settled",
        "evidence": [{"ref": "column:age"}], "by": "agent:assistant",
    }  # fmt: skip

    def item(topic, **over):
        return {"topic": topic, "conclusion": f"{topic} read from the columns",
                "evidence": [{"ref": "column:age"}], "confidence": "high",
                "implication": "the analysis reads it so", **over}  # fmt: skip

    with pytest.raises(ContextRefused, match="names what is unknown"):
        settle_context(record, **base, understanding=[item("entity", confidence="low")])
    with pytest.raises(ContextRefused, match="rests on evidence"):
        settle_context(record, **base, understanding=[item("entity", evidence=[])])
    partial = settle_context(record, **base, understanding=[item("entity")])
    assert "provenance" in understood(partial)
    full = settle_context(
        record, **base,
        understanding=[
            item(t) if t != "provenance"
            else item(t, conclusion="not known", confidence="low",
                      unknowns=["who exported the file"],
                      implication="the sampling cannot be judged")
            for t in UNDERSTANDING
        ],
    )  # fmt: skip
    assert understood(full) == []
    assert {x["topic"] for x in full.understanding} == set(UNDERSTANDING)

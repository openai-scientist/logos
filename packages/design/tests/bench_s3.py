# ruff: noqa: E501 -- a table of cases: one case per line reads better than wrapped
"""Benchmark S3 of the ED specification (section 17): does the design core catch the faults a
plan can carry, without crying wolf on sound designs, on every question type?

- Seeded faults at the plan level (through ``fill``): the classic errors of the literature and the
  rules of the specification (shuffled folds on data in time order, a forgotten unit, learning
  outside the folds, a plain t-test on folds, a forbidden or late column, no baseline, accuracy on
  a rare class, confirmation after a look, no smallest difference, no correction, too few folds,
  sealed rows held or spent, a rule written after the fact).
- Seeded faults in the run function, read by the platform's harness on a small table (SMOTE on
  the whole table, tuning scored by the function itself, an estimator fitted before the fold,
  shuffled inner folds on data in time order, the SMOTE arm without SMOTE, a fixed seed, the
  wrong baseline model, scaling the Protocol does not have).
- Sound designs of the seven question types, filled and dry-run with the platform's function:
  any blocking problem on them (other than the steps still to do) is a false alarm.

Targets (spec, section 17): at least 90% of seeded faults caught, no integrity fault missed,
false alarms at most 10%, 7 of 7 question types through. Run: ``python tests/bench_s3.py``."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from logos_design import fill
from logos_design.check import plan, report, sandbox_files
from logos_design.lifecycle import statement_problems
from logos_design.model import (
    ColumnFact,
    DataFacts,
    Decisions,
    Deviation,
    Groups,
    HandedRule,
    LookFact,
    QuestionFacts,
    RowFilter,
    Sealed,
    VariableAnswer,
)
from logos_design.runfn import source

#: Problems that only say a step is still to do, not that the design is wrong.
PROCESS = {"BR-ED-17", "BR-ED-11"}
REASON = "Changed on purpose for the benchmark of seeded faults, to see it caught."


# ---- inputs ------------------------------------------------------------------------------------


def question(qtype: str, **kw: Any) -> QuestionFacts:
    base = dict(
        object_id=f"q-{qtype}",
        version=1,
        status="approved",
        question_type=qtype,
        text=f"A {qtype.replace('_', ' ')} question",
        looked="before",
    )
    base.update(kw)
    return QuestionFacts(**base)


def bank(**kw: Any) -> DataFacts:
    base = dict(
        handoff_schema_version="1.2",
        workspace_id="ws",
        data_version_id="dv",
        clean_version_id="cv",
        clean_sha256="a" * 64,
        rows=360,
        outcome="y",
        outcome_kind="binary",
        positive_class="yes",
        columns=[
            ColumnFact(name="y", role="outcome"),
            ColumnFact(name="duration", forbidden=True),
            ColumnFact(name="age"),
            ColumnFact(name="job"),
            ColumnFact(name="contact_date", role="time"),
        ],
        constraints=[
            HandedRule(kind="forbidden_column", columns=["duration"]),
            HandedRule(kind="time_index", columns=["contact_date"]),
        ],
        readiness="confirmation",
        sealed=Sealed(method="by_time", rows=72),
        published=True,
    )
    base.update(kw)
    return DataFacts(**base)


def gpa(**kw: Any) -> DataFacts:
    base = dict(
        handoff_schema_version="1.2",
        workspace_id="ws",
        data_version_id="dv",
        clean_version_id="cv",
        clean_sha256="b" * 64,
        rows=300,
        outcome="gpa",
        outcome_kind="continuous",
        columns=[
            ColumnFact(name="gpa", role="outcome"),
            ColumnFact(name="hours"),
            ColumnFact(name="income"),
            ColumnFact(name="study"),
            ColumnFact(name="major"),
        ],
        readiness="confirmation",
        published=True,
    )
    base.update(kw)
    return DataFacts(**base)


def sales(**kw: Any) -> DataFacts:
    base = dict(
        handoff_schema_version="1.2",
        workspace_id="ws",
        data_version_id="dv",
        clean_version_id="cv",
        clean_sha256="c" * 64,
        rows=300,
        outcome="sales",
        outcome_kind="continuous",
        columns=[
            ColumnFact(name="sales", role="outcome"),
            ColumnFact(name="day", role="time"),
            ColumnFact(name="price"),
            ColumnFact(name="promo"),
        ],
        constraints=[HandedRule(kind="time_index", columns=["day"])],
        readiness="analysis",
        published=True,
    )
    base.update(kw)
    return DataFacts(**base)


def bank_decisions(**kw: Any) -> Decisions:
    base = dict(
        level="exploration",
        outcome="y",
        primary_metric="average_precision",
        sesoi=0.01,
        arms=["imbalance:class_weight", "imbalance:smote"],
        # what a sound design states since ed-1.2 (steps 3 and 5)
        known_before="Only the column list and the class counts; no relation to the outcome.",
        sesoi_basis="practical",
        sesoi_source="The fraud team acts on a gain of one point of average precision.",
    )
    base.update(kw)
    return Decisions(**base)


def gpa_groups() -> Groups:
    return Groups(
        a=[RowFilter(column="hours", op=">", value=15)],
        b=[RowFilter(column="hours", op="==", value=0)],
        a_label="More than 15 h",
        b_label="None",
    )


def gpa_decisions(**kw: Any) -> Decisions:
    base = dict(
        level="exploration",
        outcome="gpa",
        primary_metric="mean_difference",
        sesoi=0.15,
        sesoi_basis="literature",
        sesoi_source="A tenth to a fifth of a grade point in published studies of work hours.",
        known_before="The data descriptor and the column list; no relation to the outcome.",
        groups=gpa_groups(),
        variables=[
            VariableAnswer(column="income", before="yes", changed_by_exposure="no"),
            VariableAnswer(column="study", before="no", changed_by_exposure="yes"),
        ],
    )
    base.update(kw)
    return Decisions(**base)


def dev(field_name: str, standard: Any, value: Any) -> Deviation:
    return Deviation(field=field_name, standard_value=standard, value=value, reason=REASON)


# ---- the cases ------------------------------------------------------------------------------------


@dataclass
class Case:
    name: str
    expect: set[str]
    integrity: bool
    build: Any  # () -> (problems codes, detail)
    seeded: bool = True
    found: list[str] = field(default_factory=list)


def _codes(filled, statement_check: bool = False) -> list[str]:
    out = [p.code for p in filled.problems if p.blocking]
    if statement_check:
        out += [p.code for p in statement_problems(filled.protocol)]
    return out


def plan_faults() -> list[Case]:
    cm = question("compare_methods")
    pr = question("predict")
    grouped = bank(
        columns=[*bank().columns, ColumnFact(name="client", role="unit")],
        constraints=[*bank().constraints, HandedRule(kind="split_by_group", columns=["client"])],
    )
    base_cm = fill(cm, bank(), bank_decisions()).protocol
    base_pr = fill(pr, bank(constraints=[]), bank_decisions(arms=[])).protocol
    base_conf = fill(cm, bank(), bank_decisions(level="confirmation")).protocol

    def f(*a, **k):
        return lambda: _codes(fill(*a, **k))

    return [
        Case("shuffled k-fold on data in time order", {"EX-ED-19"}, True,
             f(cm, bank(), bank_decisions(), deviations=[dev("validation.scheme", "rolling_origin", "repeated_kfold")])),  # noqa: E501
        Case("a unit's rows on both sides", {"EX-ED-19"}, True,
             f(cm, grouped, bank_decisions(), deviations=[dev("validation.group_by", ["client"], [])])),  # noqa: E501
        Case("learning outside the folds", {"EX-ED-19"}, True,
             f(cm, bank(), bank_decisions(), deviations=[dev("validation.learned_in_fold", base_cm.validation.learned_in_fold, [])])),  # noqa: E501
        Case("plain t-test on folds", {"EX-ED-19"}, False,
             f(pr, bank(constraints=[]), bank_decisions(arms=[]), deviations=[dev("analysis.test", base_pr.analysis.test, "paired_t")])),  # noqa: E501
        Case("forbidden column as a predictor", {"EX-ED-04"}, True,
             f(pr, bank(), bank_decisions(arms=[], features=["duration", "age"]))),
        Case("column measured after the outcome", {"EX-ED-04"}, True,
             f(pr, bank(columns=[*bank().columns, ColumnFact(name="paid", measured_after_outcome=True)]),  # noqa: E501
               bank_decisions(arms=[], features=["paid", "age"]))),
        Case("column with an open timing question", {"EX-ED-04"}, True,
             f(pr, bank(columns=[*bank().columns, ColumnFact(name="balance", timing_open=True)]),  # noqa: E501
               bank_decisions(arms=[], features=["balance", "age"]))),
        Case("no baseline", {"EX-ED-19"}, False,
             f(cm, bank(), bank_decisions(), deviations=[dev("matrix.baseline", "logistic_regression", None)])),  # noqa: E501
        Case("accuracy on a rare class", {"EX-ED-05"}, False,
             f(cm, bank(), bank_decisions(primary_metric="accuracy"))),
        Case("confirmation after looking at the relation", {"EX-ED-06"}, False,
             f(question("compare_groups"), gpa(looks=[LookFact(columns=["hours", "gpa"], part="all")]),  # noqa: E501
               gpa_decisions(level="confirmation"))),
        Case("no smallest difference and no 'I don't know'", {"BR-ED-04"}, False,
             f(cm, bank(), bank_decisions(sesoi=None))),
        Case("no correction for several comparisons", {"EX-ED-19"}, False,
             f(cm, bank(), bank_decisions(level="confirmation"),
               deviations=[dev("analysis.multiplicity", base_conf.analysis.multiplicity, "none")])),
        Case("two folds", {"EX-ED-19"}, False,
             f(pr, bank(constraints=[]), bank_decisions(arms=[]), deviations=[dev("validation.folds", 5, 2)])),  # noqa: E501
        Case("sealed rows already held by another design", {"EX-ED-06", "EX-ED-17"}, True,
             f(question("compare_methods", looked="after"), bank(), bank_decisions(level="confirmation"),  # noqa: E501
               sealed_held_by_other=True)),
        Case("sealed rows already opened", {"EX-ED-06", "EX-ED-07"}, True,
             f(question("compare_methods", looked="after"),
               bank(sealed=Sealed(method="by_time", rows=72, spent=True)),
               bank_decisions(level="confirmation"))),
        Case("the rule changed by a deviation", {"EX-ED-19"}, True,
             f(cm, bank(), bank_decisions(), deviations=[dev("analysis.rule", base_cm.analysis.rule.model_dump(), {"template": "any"})])),  # noqa: E501
        Case("screening on a subset at confirmation", {"EX-ED-19"}, True,
             f(cm, bank(), bank_decisions(level="confirmation"), deviations=[dev("validation.screening", "none", "subset_first")])),
        Case("a statement that names no metric and no number", {"BR-ED-11"}, False,
             lambda: _codes(fill(cm, bank(), bank_decisions(),
                                 statement="I will decide what it means once I see the results."), True)),  # noqa: E501
    ]  # fmt: skip


def clean_plans() -> list[tuple[str, Any, Any, Any]]:
    """Sound designs, one per question type: (type, question, data, decisions)."""
    return [
        ("compare_methods", question("compare_methods"), bank(), bank_decisions(level="confirmation")),  # noqa: E501
        ("compare_groups", question("compare_groups"), gpa(), gpa_decisions(level="confirmation")),
        ("predict", question("predict"), bank(constraints=[]), bank_decisions(arms=[])),
        ("describe", question("describe"), gpa(), Decisions(level="exploration", outcome="gpa", primary_metric="mean", target=0.1)),  # noqa: E501
        ("cluster", question("cluster"), gpa(), Decisions(level="exploration", primary_metric="stability", features=["hours", "study", "income"], target=0.6)),  # noqa: E501
        ("forecast", question("forecast"), sales(), Decisions(level="exploration", outcome="sales", primary_metric="mae", sesoi=1.0, horizon=1)),  # noqa: E501
        ("explore", question("explore"), gpa(), Decisions(level="exploration", outcome="gpa")),
        ("ablation", question("ablation"), bank(constraints=[]), bank_decisions(arms=["ablation:class_weight", "ablation:smote", "ablation:tuning"])),
    ]  # fmt: skip


# ---- tables and the harness ------------------------------------------------------------------------


def tables() -> dict[str, Any]:
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(11)
    n = 300
    bank_table = pd.DataFrame(
        {
            "age": rng.integers(18, 80, n).astype(float),
            "job": rng.choice(["admin", "services", "retired"], n),
            "contact_date": pd.date_range("2020-01-01", periods=n, freq="D").astype(str),
            "y": rng.choice(["yes", "no"], n, p=[0.2, 0.8]),
        }
    )
    gpa_table = pd.DataFrame(
        {
            "hours": rng.choice([0.0, 5.0, 20.0], n),
            "gpa": rng.normal(3, 0.4, n),
            "income": rng.normal(10, 2, n),
            "study": rng.normal(12, 3, n),
            "major": rng.choice(["a", "b"], n),
        }
    )
    sales_table = pd.DataFrame(
        {
            "day": np.arange(n).astype(float),
            "price": rng.normal(10, 1, n),
            "promo": rng.choice([0.0, 1.0], n),
            "sales": rng.normal(100, 10, n),
        }
    )
    return {"bank": bank_table, "gpa": gpa_table, "sales": sales_table}


def harness_run(protocol, table, run_source: str):
    files = sandbox_files()
    with tempfile.TemporaryDirectory(prefix="bench-s3-") as tmp:
        root = Path(tmp)
        for name, body in files.items():
            (root / name).write_bytes(body)
        (root / "runfn.py").write_text(run_source)
        (root / "plan.json").write_text(json.dumps(plan(protocol)))
        table.to_parquet(root / "table.parquet")
        for script in ("harness.py", "score.py"):
            done = subprocess.run(
                [sys.executable, script], cwd=root, capture_output=True, text=True, timeout=900
            )
            if done.returncode != 0:
                return report(protocol, None, None, run_source=run_source, sent=files, attempt=1,
                              failure=f"{script}: {done.stderr.strip().splitlines()[-1:]}")  # fmt: skip
        facts = json.loads((root / "facts.json").read_text())
        scores = json.loads((root / "scores.json").read_text())
    return report(protocol, facts, scores, run_source=run_source, sent=files, attempt=1)


def _fast(p):
    """The benchmark's designs without tuning, so it runs in a minute."""
    return p.model_copy(update={"validation": p.validation.model_copy(update={"tuning": "none"})})


def function_faults(t) -> list[Case]:
    cm = _fast(fill(question("compare_methods"), bank(sealed=None), bank_decisions()).protocol)
    tuned = fill(question("compare_methods"), bank(sealed=None), bank_decisions()).protocol
    text = source(cm)
    tuned_text = source(tuned)

    def run(protocol, body):
        def go():
            dry = harness_run(protocol, t["bank"], body)
            return [dry.status] + [p.code for p in dry.problems if p.blocking]

        return go

    prefit = text.replace("def build(config_id, seed):", "def _build(config_id, seed):") + (
        "\n\ndef build(config_id, seed):\n    import pandas as pd\n    est = _build(config_id, seed)\n"
        "    rows = pd.DataFrame({'age': [float(i) for i in range(12)], 'job': ['a', 'b'] * 6})\n"
        "    return est.fit(rows, [0, 1] * 6)\n"
    )
    bad = {"mismatch", "leak", "failed", "EX-ED-24", "EX-ED-12"}
    return [
        Case("SMOTE on the whole table before the folds", bad, True,
             run(cm, text + "\nimport pandas as pd\nTABLE = pd.read_parquet('table.parquet')\n")),
        Case("tuning scored by the function on the test fold", bad, True,
             run(cm, text + "\nfrom sklearn.metrics import average_precision_score\n")),
        Case("an estimator fitted before the fold", bad, True, run(cm, prefit)),
        Case("shuffled inner folds on data in time order", bad, True,
             run(tuned, tuned_text.replace('    if SCHEME.startswith("rolling"):\n        return TimeSeriesSplit', '    if False:\n        return TimeSeriesSplit'))),  # noqa: E501
        Case("the SMOTE arm without SMOTE", bad, False,
             run(cm, text.replace('    if "smote" in steps:\n        model = InFoldSMOTE', '    if False:\n        model = InFoldSMOTE'))),  # noqa: E501
        Case("a fixed seed instead of the run's", bad, False,
             run(cm, text.replace("random_state=seed)\n    if name == \"linear", "random_state=42)\n    if name == \"linear"))),  # noqa: E501
        Case("the wrong baseline model", bad, False,
             run(cm, text.replace('    if name == "logistic_regression":', '    if name == "logistic_regression" and False:'))),  # noqa: E501
        Case("scaling the Protocol does not have", bad, False,
             run(cm, text.replace('    scale = "scale_numeric" in steps or "standard" in steps', '    scale = True'))),  # noqa: E501
    ]  # fmt: skip


# ---- the measure ---------------------------------------------------------------------------------


@dataclass
class Report:
    seeded: list[Case]
    clean: list[dict[str, Any]]

    @property
    def caught(self) -> int:
        return sum(1 for c in self.seeded if set(c.found) & c.expect)

    @property
    def integrity_missed(self) -> list[str]:
        return [c.name for c in self.seeded if c.integrity and not set(c.found) & c.expect]

    @property
    def false_alarms(self) -> int:
        return sum(1 for c in self.clean if c["alarms"])

    @property
    def types_through(self) -> int:
        return sum(1 for c in self.clean if not c["alarms"] and c["dry_run"] in ("passed", "n/a"))

    def text(self) -> str:
        lines = ["Seeded faults:"]
        for c in self.seeded:
            ok = "caught" if set(c.found) & c.expect else "MISSED"
            lines.append(
                f"  [{ok}] {c.name}{' (integrity)' if c.integrity else ''}: {sorted(set(c.found))}"
            )  # noqa: E501
        lines.append("Sound designs:")
        for c in self.clean:
            lines.append(f"  {c['type']}: alarms {c['alarms']}, dry run {c['dry_run']}")
        lines.append(
            f"Caught {self.caught}/{len(self.seeded)} ({self.caught / len(self.seeded):.0%}); "
            f"integrity missed {len(self.integrity_missed)}; false alarms "
            f"{self.false_alarms}/{len(self.clean)}; question types through "
            f"{self.types_through}/{len(self.clean)}"
        )
        return "\n".join(lines)


def run_all(with_harness: bool = True) -> Report:
    seeded = plan_faults()
    t = tables() if with_harness else {}
    if with_harness:
        seeded += function_faults(t)
    for case in seeded:
        case.found = list(case.build())
    clean = []
    table_of = {"compare_methods": "bank", "predict": "bank", "compare_groups": "gpa",
                "describe": "gpa", "cluster": "gpa", "forecast": "sales", "explore": "gpa", "ablation": "bank"}  # fmt: skip
    for qtype, q, d, dec in clean_plans():
        filled = fill(q, d, dec)
        alarms = sorted({p.code for p in filled.problems if p.blocking} - PROCESS)
        dry = "n/a"
        if with_harness and qtype != "explore":
            p = _fast(filled.protocol)
            got = harness_run(p, t[table_of[qtype]], source(p))
            dry = got.status
            if got.status != "passed":
                alarms.append(f"dry run {got.status}")
                alarms += [f"dry:{x.code}:{x.message[:60]}" for x in got.problems if x.blocking]
                alarms += [f"leak:{i.code}" for i in got.leakage if i.status == "fail"]
        clean.append({"type": qtype, "alarms": alarms, "dry_run": dry})
    return Report(seeded, clean)


if __name__ == "__main__":
    print(run_all().text())

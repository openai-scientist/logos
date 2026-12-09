"""Fairness of the benches: the same information to every system, the cost beside the verdict,
and an official synthetic set that shares no error shape with the development one."""

import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest

from logos_eval.s1 import api, clean, fetch, key, mapping, person, plain, planted, tables
from logos_eval.s1.adapters import fake
from logos_eval.s1.run import render, run_system
from logos_eval.s1.score import score
from logos_eval.value_bench import arms, decide, run, sets, synth

KEY_SHA256 = "f1cf78db53dfd11aa6b605212dd2409aae87ec02c1ce9efb0c9a9d566cd2bc7a"
STAMP = {"tier": "toy", "commit": "c", "scorer_sha256": "s", "answers_sha256": "a"}


def test_the_report_counts_the_findings_that_match_no_item():
    items = [{"id": "classes", "level": "must_find", "truth": {}}]
    spec = {"files": {}, "items": items}

    def adapter(paths, spec, connection):
        return {"findings": [{"kind": "classes"}, {"kind": "my own words"}]}

    rows = run_system("sys", adapter, {"datasets": {"toy": spec}}, Path("."))
    assert rows[0]["unmatched"] == {"count": 1, "of": 2}
    text = render([{**STAMP, **row} for row in rows])
    assert "Findings that match no item of the key: 1 of 2" in text
    assert "Cost over every run:" in text and "must_find caught per dollar:" in text


def test_the_clean_datasets_have_their_own_hash_and_leave_the_key_alone(tmp_path):
    datasets, digest = clean.write(tmp_path)
    assert digest == clean.CLEAN_SHA256 != KEY_SHA256
    assert key.load_answers()[1] == KEY_SHA256
    answers = {"datasets": datasets}
    assert len(datasets) == 2 and key.file_problems(answers, tmp_path) == []
    for name, spec in datasets.items():
        paths = key.dataset_paths(spec, tmp_path)
        assert mapping.dataset_of([p.name for p in paths.values()]) == name
        person.verify(name, tables.documents(paths))
        frame = tables.table(next(iter(paths.values())))
        assert not frame.duplicated().any() and not (frame == "").any().any()
        assert score(spec, {"findings": [{"kind": "odd"}]})["false_alarms"] == 1
    rows = run_system("fake", fake, answers, tmp_path)
    assert "false alarm 0 of 2" in render([{**STAMP, **row} for row in rows])


def test_the_official_variants_share_no_error_shape_with_the_development_set():
    development = asdict(synth.DEV_VARIANT)
    for name, choices in synth.OFFICIAL_CHOICES.items():
        assert development[name] not in choices, name
    made = synth.generate("dev", 1, 600, "classification", 1)
    for seed in range(5):
        variant = synth.official_variant(hashlib.sha256(str(seed).encode()).hexdigest())
        assert variant == synth.official_variant(hashlib.sha256(str(seed).encode()).hexdigest())
        other = synth.generate("official", 1, 600, "classification", 1, variant)
        assert _shapes(made).isdisjoint(_shapes(other))
        assert made.answers["hidden_feature"] != other.answers["hidden_feature"]


def _shapes(made):
    """Each planted error as what was done to the true value."""
    shapes = set()
    for row in made.ledger.to_dict("records"):
        kind, dirty, truth = row["kind"], row["dirty"], row["truth"]
        if kind in ("disguised_missing", "keep_code"):
            shapes.add((kind, dirty))
        elif kind == "unit":
            shapes.add((kind, round(float(dirty) / float(truth))))
        elif kind == "decimal_comma":
            shapes.add((kind, "".join(c for c in dirty if c not in "-0123456789.")))
        elif kind == "label_variant":
            word = dirty.strip(" ._")
            case = "upper" if word.isupper() else "title" if word.istitle() else "lower"
            shapes.add((kind, dirty.replace(word, "x"), case))
    return shapes


def test_the_library_arm_reads_the_facts_for_the_forbidden_columns_and_the_split(small_folder):
    submission = arms.library(small_folder)
    assert synth.POST_EVENT in submission["drop"] and submission["cv"] == "random"
    assert synth.POST_EVENT in submission["recipe"]

    columns = ["month", "patient", "duration", "y"]
    facts = "\n".join(
        f'- documentation.md: "{s}"'
        for s in (
            "duration is not known before a call is performed.",
            "A patient has more than one row.",
        )
    )
    found = arms.fact_constraints(facts, columns, "y")
    assert {"kind": "forbidden_column", "columns": ["duration"]} in found
    assert arms.split_of(found) == "group:patient"
    ordered = arms.fact_constraints('- d: "Rows are ordered by month."', columns, "y")
    assert arms.split_of(ordered) == "order:month"


@pytest.fixture
def small_folder(tmp_path):
    made = synth.generate("t", 7, 300, "classification", 1)
    folder = tmp_path / "arm" / "t"
    folder.mkdir(parents=True)
    made.dirty.to_csv(folder / "data.csv", index=False)
    (folder / "task.json").write_text(
        json.dumps({"outcome": "y", "facts": sets.facts(made.script)}),
        encoding="utf-8",
    )
    return folder


def _row(arm, dataset, holdout, usd, **more):
    return {
        "arm": arm,
        "dataset": dataset,
        "repeat": 1,
        "metric": "auc",
        "gap": 0.01 if arm == "logos" else 0.05,
        "holdout_score": holdout,
        "cost": {"usd": usd, "input_tokens": 1000, "output_tokens": 100, "arm_seconds": 5},
        **more,
    }


def test_the_cost_stands_beside_the_verdict_and_few_datasets_are_preliminary():
    rows = []
    for i in range(4):
        rows += [
            _row("logos", f"d{i}", 0.9 if i else 0.6, 0.5),
            _row("plain_agent", f"d{i}", 0.8, 0.25),
            _row("library", f"d{i}", 0.7, 0.0),
        ]
    text = "\n".join(run.decision_lines(rows))
    assert "(bằng chứng sơ bộ, 4 datasets)" in text
    assert "95% interval [" in text and "1 of 4 datasets of the other sign" in text
    assert "| logos | 4 | 2.0000 | 4000/400 | 20.0 | 1.3000 | 0.65 |" in text
    assert "| library | 4 | 0.0000 | 4000/400 | 20.0 | 0.8000 | free |" in text
    assert text.index("Verdict:") < text.index("points per dollar")

    crashed = {**_row("logos", "d9", 0.0, 0.7), "error": "boom"}
    undecided = "\n".join(run.decision_lines([*rows, crashed]))
    assert "Not decided" in undecided and "| logos | 5 | 2.7000 |" in undecided


def test_enough_datasets_are_not_called_preliminary():
    differences = {"d": np.linspace(0.1, 0.2, 30)}
    assert decide.strength(differences, 30)["label"] == decide.STRONG


#: the situations of answer items, as they would read in an instruction: the column names and
#: the story of Bank Marketing and Concrete (``duration`` alone is also a structured-text kind)
ANSWER_SITUATIONS = (
    "call's length", "subscribed", "is duration", "pdays", "poutcome", "euribor",
    "nr.employed", "bank marketing", "slag", "flyash", "fly ash", "superplasticizer", "concrete",
)  # fmt: skip
ROOT = Path(__file__).resolve().parents[2]
#: what the agents of the data Workspace read as instructions: prompts, tool texts and Skills
INSTRUCTION_SOURCES = (
    "services/management/src/management/workspace/data",
    "services/management/src/management/workspace/turns.py",
    "packages/agent/src/logos_agent/runtime.py",
    "stages/dataset/src/logos_dataset/skills",
)


def test_no_instruction_gives_the_agent_an_answer_item():
    """An example in a prompt or a Skill that tells the situation of an answer item makes the
    check of that item worthless (generality audit, section 3.10)."""
    found = []
    for source in INSTRUCTION_SOURCES:
        path = ROOT / source
        for file in [path] if path.is_file() else sorted(path.rglob("*")):
            if file.suffix not in (".py", ".md"):
                continue
            text = file.read_text(encoding="utf-8").lower()
            found += [f"{file.relative_to(ROOT)}: {s}" for s in ANSWER_SITUATIONS if s in text]
    assert found == []


def test_what_a_system_gets_of_a_planted_table_names_no_error(tmp_path):
    datasets, _ = planted.write(tmp_path)
    words = {*synth.generate("t", 1, 600, "classification", 1).ledger["kind"], *mapping.VOCABULARY}
    words |= {w for r in mapping.PLANTED_RULES for w in (r.item, *r.kinds)}
    for name, spec in datasets.items():
        paths = key.dataset_paths(spec, tmp_path)
        files = {tables.basename(f): path for f, path in paths.items()}
        documents = tables.documents(paths)
        sent = [plain.instructions(), plain.task_text(name, files, documents), api.REQUEST]
        sent += [*files, *documents, *documents.values()]
        text = "\n".join(sent).lower()
        # one-word names ("unit", "skipped") are English words a task may use
        assert [w for w in words if "_" in w and w in text] == [], name
        assert "benchmark" not in text and "planted" not in text and "synthetic" not in text, name


def test_what_a_system_is_told_of_each_of_the_60_topics_names_no_answer():
    answers, _ = key.load_answers(key.P60_DIR, key.P60_ANSWERS)
    words = {*mapping.VOCABULARY, *(w for r in mapping.P60_RULES for w in (r.item, *r.kinds))}
    assert len(answers["datasets"]) == 60
    written = {**fetch.WRITTEN, **fetch.POINTS}
    for topic, entry in answers["datasets"].items():
        file = f"{entry['data']}.csv"
        told = (entry["title"], entry["design"])
        document = written.get(entry["data"], "")
        asked = api.request_text([file], file, f"{entry['data']}.names", document, told)
        files = {file: Path(file)}
        other = plain.task_text(f"p60_{entry['data']}", files, {}, told)
        # both are told the same topic
        assert all(part in asked and part in other for part in told), topic
        text = "\n".join([plain.instructions(), asked, other]).lower()
        # one-word names ("unit", "skipped") are English words a task may use
        assert [w for w in words if "_" in w and w in text] == [], topic
        claims = [i["claim"].lower() for i in entry["items"]]
        assert [c for c in claims if c in text] == [], topic

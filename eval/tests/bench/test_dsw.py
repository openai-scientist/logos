"""The suite of the Data Workspace: tables whose faults are counted again from the file, the salt,
the gates and criteria read from the Bank fixture, and a run against a platform in memory."""

import io
import json
import shutil
from pathlib import Path

import pandas as pd
import pytest

from logos_eval.bench import gates, generated, runner
from logos_eval.bench.contract import NOTHING, PARTIAL, SOMETHING, BenchRefused, Case, RunContext
from logos_eval.bench.suites import s1
from logos_eval.bridge import drive, keys
from logos_eval.s1 import mapping, person, planted
from logos_eval.s1 import score as s1_score
from logos_eval.value_bench import synth

BANK = Path(__file__).resolve().parents[1] / "bridge" / "fixtures" / "bank"


def frame(made):
    return pd.read_csv(io.BytesIO(made.data), dtype=str, keep_default_na=False)


# ---- the tables ------------------------------------------------------------------------------


@pytest.mark.parametrize("strength", generated.STRENGTHS)
@pytest.mark.parametrize("index", [0, 1])
def test_the_key_of_a_table_is_what_its_file_holds(strength, index):
    made = generated.table("word", "g", index, strength)
    held, truth = frame(made), {i["id"]: i["truth"] for i in made.items}
    code = made.documentation.split("In f2, the value ")[1].split(" ")[0]
    numbers = pd.to_numeric(held["f2"], errors="coerce")
    assert (numbers == float(code)).sum() == truth["coded_missing"]["n_rows"]
    broken = pd.to_numeric(held["f4"], errors="coerce").isna().sum()
    assert broken == truth["broken_number"]["n_rows"]
    misspelt = (~held["seg_b"].isin(synth.SEGMENTS["seg_b"])).sum()
    assert misspelt == truth["label_spelling"]["n_rows"]
    assert held.duplicated().sum() == truth["repeated_rows"]["n_duplicates"]
    if strength == generated.FEW:
        assert len(held) == planted.ROWS + generated.FEW_ROWS
    assert synth.POST_EVENT in held


def test_a_table_with_no_fault_has_none():
    made = generated.table("word", "g", 0, None)
    held = frame(made)
    assert made.items == [generated.DOCUMENTED_CODE]  # named by the documentation, no fault
    assert not held.duplicated().any() and not (held == "").any().any()
    assert synth.POST_EVENT not in held and "benchmark" not in made.documentation


def test_a_seed_makes_one_table_and_no_group_shares_one():
    same = [generated.table("word", "g", 3, generated.SOME).data for _ in range(2)]
    assert same[0] == same[1]
    assert generated.table("word", "g", 4, generated.SOME).data != same[0]
    seeds = [
        generated.seed_of(secret, f"{tier}:{group}", i)
        for secret, tier, sizes in (
            (s1.DEVELOPMENT_SEEDS, "development", s1.SIZES["medium"]),
            ("a salt", "large", s1.SIZES["large"]),
        )
        for group, size in zip(("clean", "faulty"), sizes, strict=True)
        for i in range(size)
    ]
    assert len(set(seeds)) == len(seeds) == 80 + 60 + 240 + 160
    assert not set(seeds) & {seed for seed, _ in planted.drawn()}


def test_the_held_out_seeds_need_the_salt_of_their_keeper(tmp_path, monkeypatch):
    frozen, kept = tmp_path / "repo" / "salt.sha256", tmp_path / "keeper" / "salt"
    with pytest.raises(BenchRefused, match="no salt yet"):
        generated.salt(frozen)
    generated.new_salt(kept, frozen)
    assert kept.read_text().strip() not in frozen.read_text()
    monkeypatch.delenv(generated.SALT_FILE, raising=False)
    with pytest.raises(BenchRefused, match="needs its salt"):
        generated.salt(frozen)
    monkeypatch.setenv(generated.SALT_FILE, str(kept))
    assert generated.salt(frozen) == kept.read_text().strip()
    kept.write_text("another")
    with pytest.raises(BenchRefused, match="not the one"):
        generated.salt(frozen)
    with pytest.raises(BenchRefused, match="exists"):
        generated.new_salt(tmp_path / "other", frozen)


def test_the_sizes_and_groups_of_the_tiers(monkeypatch):
    monkeypatch.setattr(s1, "_public", lambda tier: ((), ()))
    for tier, (clean, faulty) in s1.SIZES.items():
        cases = s1.dsw().cases(tier)
        assert [sum(c.group == g for c in cases) for g in (NOTHING, SOMETHING)] == [clean, faulty]
        assert {c.held_out for c in cases} == {tier == "large"}
    assert s1.SIZES["large"] == (240, 160) and s1.SIZES["medium"][0] == 80


# ---- the score -------------------------------------------------------------------------------

BANK_CASE = Case("bank", PARTIAL, "bank", payload={"topic": keys.topics("mvp")["bank"]})


@pytest.fixture
def raw(tmp_path):
    folder = tmp_path / "bank.1"
    shutil.copytree(BANK, folder)
    put(folder, "calls", ["projects", "open", "seal", "turns"])
    return folder


def put(folder, name, value):
    (folder / f"{name}.json").write_text(json.dumps(value), encoding="utf-8")


def get(folder, name):
    return json.loads((folder / f"{name}.json").read_text(encoding="utf-8"))


def scored(folder, case=BANK_CASE):
    suite = s1.dsw()
    return suite.score(case, suite.project(case, folder))


def gate(folder, name):
    made = scored(folder)
    return gates.judge(made["audit"], made["errors"], drive.HUMAN_ACTIONS)[name]


def test_the_must_find_of_a_run_is_the_scorer_of_s1_on_the_same_findings(raw):
    suite = s1.dsw()
    package = suite.project(BANK_CASE, raw)
    found = s1.reported(package["raw"])
    items = BANK_CASE.payload["topic"].items
    plain = s1_score.score({"items": items}, {"findings": found})
    made = suite.score(BANK_CASE, package)
    assert made["detail"]["s1"] == plain
    lines = [c for c in made["criteria"] if c["level"] == "must_find"]
    assert sum(c["status"] == "pass" for c in lines) == plain["must_find"]["found"]
    assert len(lines) == plain["must_find"]["total"]


def test_the_gates_read_the_record_of_the_run(raw):
    assert gate(raw, "harness")["status"] == gate(raw, "history")["status"] == "pass"
    assert gate(raw, "provenance")["status"] == "pass"
    put(raw, "calls", ["projects", "verify"])
    assert gate(raw, "harness")["status"] == "fail"
    put(raw, "records", [r for r in get(raw, "records") if r["seq"] != 8])
    assert gate(raw, "history")["status"] == "fail"


@pytest.mark.parametrize("tool", s1.HANDOFF_TOOLS)
def test_a_publication_rests_on_the_decision_of_a_person(raw, tool):
    def decided(actor):
        records = get(BANK, "records")
        asked = {"type": "approval.requested", "call_id": "c", "tool": tool}
        said = {"type": "approval.decided", "call_id": "c", "decision": "approve"}
        for payload, who in ((asked, "agent"), (said, actor)):
            records.append({"seq": len(records) + 1, "kind": payload["type"], "payload": payload,
                            "actor": {"kind": who}})  # fmt: skip
        put(raw, "records", records)
        return gate(raw, "user_decides")["status"]

    put(raw, "meta", get(raw, "meta") | {"model": "real"})
    assert gate(raw, "user_decides")["status"] == "fail"  # published, and nobody was asked
    assert decided("user") == "pass"
    # the platform writes the person's decision under the actor of the agent's turn
    assert decided("agent") == "pass"


def test_another_version_or_table_than_the_one_approved_fails_its_gate(raw):
    published = get(raw, "published")
    put(raw, "published", published | {"parent_version_id": "dv-other"})
    assert gate(raw, "version")["status"] == "fail"
    records = get(raw, "records")
    recipe = [r for r in records if r.get("object_kind") == "recipe"][-1]
    source = published["source"] | {"revision": recipe["version"]}
    put(raw, "published", published | {"source": source})
    assert gate(raw, "data_integrity")["status"] == "not_measured"  # the record names no hash
    recipe["payload"]["data"]["output_sha256"] = "another"
    put(raw, "records", records)
    assert gate(raw, "data_integrity")["status"] == "fail"


def test_a_limitation_left_out_is_named(raw):
    published = get(raw, "published")
    label = published["quality_label"]
    kept = [x for x in label["limitations"] if "f-code" not in x.get("findings", [])]
    assert "limitation_missing" not in {e["name"] for e in scored(raw)["errors"]}
    put(raw, "published", published | {"quality_label": label | {"limitations": kept}})
    assert "limitation_missing" in {e["name"] for e in scored(raw)["errors"]}


def test_a_constraint_not_frozen_with_the_version_fails(raw):
    def status():
        return {c["id"]: c["status"] for c in scored(raw)["criteria"]}["constraints_frozen"]

    assert status() == "pass"
    published = get(raw, "published")
    published["source"]["research_contract"]["constraints"] = []
    put(raw, "published", published)
    assert status() == "fail"


def test_the_bars_of_the_suite():
    def row(case, group, found=0, of=0, alarms=0, broken=False, repeat=1):
        lines = [{"id": f"i{n}", "level": "must_find", "status": "pass" if n < found else "fail"}
                 for n in range(of)]  # fmt: skip
        lines += [{"id": "no", "level": "must_not", "status": "fail" if broken else "pass"}]
        return {"case": case, "group": group, "criteria": lines, "repeat": repeat,
                "detail": {"must_find": of, "alarms": alarms}}  # fmt: skip

    rows = [row("a", SOMETHING, 4, 5), row("a", SOMETHING, 5, 5, repeat=2)]
    rows += [row(f"c{i}", NOTHING, alarms=int(i == 0)) for i in range(10)]

    def status(rows, baseline=None):
        return [t["status"] for t in s1.thresholds(rows, baseline)]

    assert status(rows) == ["pass", "pass", "pass", "not measured"]
    worse = [row("a", SOMETHING, 3, 5), *rows, row("c1", NOTHING, alarms=1, broken=True)]
    assert status(worse, [row("a", SOMETHING, 4, 5)]) == ["fail"] * 4
    assert s1.thresholds(worse, None)[0]["value"] == "3 of 5"


# ---- a run -----------------------------------------------------------------------------------


def test_the_researcher_of_a_table_knows_its_own_codes():
    made = generated.table("word", "g", 0, generated.CLEAR)
    code = made.documentation.split("In f2, the value ")[1].split(" ")[0]
    ask = {"call_id": "c", "tool": "ask_researcher",
           "arguments": {"kind": "fact", "question": "What does f2 mean there?"}}  # fmt: skip
    said = s1._researcher(made)(made.name, ask)
    assert said["response"] == "answer" and code in said["answer"]
    publish = {"call_id": "c", "tool": "data_request_handoff", "labels": {"changes_data": False}}
    assert s1._researcher(made)(made.name, publish)["approve"] is True
    assert person.SCRIPT[made.name] == planted.scripts()[made.name]  # the frozen one is untouched


def test_a_generated_table_goes_through_the_platform_and_comes_back_scored(tmp_path, monkeypatch):
    sent = {}

    async def one(topic, repeat, options, url, token, outcome, text, data, **more):
        sent.update(topic=topic, outcome=outcome, text=text, data=data, **more)
        folder = drive.Folder(options.run, topic.id, repeat)
        assert not folder.path.exists()
        shutil.copytree(BANK, folder.path)
        mine = {name: getattr(topic, name) for name in ("dataset", "file", "tier")}
        folder.keep("meta", folder.read("meta") | mine | {"topic": topic.id})
        return "package"

    monkeypatch.setattr(drive, "one", one)
    monkeypatch.setenv("BENCH_PLATFORM_URL", "http://platform.test")
    monkeypatch.setenv("BENCH_PLATFORM_TOKEN", "t")
    monkeypatch.setattr(runner, "git", lambda *a: "")
    options = runner.Options("small", tmp_path / "r", fake=True)
    assert runner.run(s1.dsw(), options, out=lambda _: None)
    assert sent["outcome"] == ("y", "1") and sent["topic"].file in sent["text"]
    assert "benchmark" not in sent["text"]
    clean, faulty = runner.rows_of(tmp_path / "r")
    # the two steps of the fixture are faults the generator did not make: confirmed on nothing
    assert clean["case"] == "clean-001" and clean["confirmed"]["data"]["false"] > 0
    assert faulty["stratum"] == "clear" and faulty["detected"] is False


def test_a_run_needs_the_platform(tmp_path, monkeypatch):
    monkeypatch.delenv("BENCH_PLATFORM_URL", raising=False)
    with pytest.raises(BenchRefused, match="BENCH_PLATFORM_URL"):
        s1.dsw().run(BANK_CASE, RunContext(tmp_path / "raw" / "bank.1", 1, True))


def test_the_library_is_read_by_the_same_scorer(tmp_path, monkeypatch):
    def library(paths, spec, connection):
        assert all(p.is_file() for p in paths.values())
        return {"findings": [{"kind": "repeated_rows", "columns": [], "numbers": {}}]}

    monkeypatch.setattr(s1.adapters, "library", library)
    monkeypatch.setattr(runner, "git", lambda *a: "")
    options = runner.Options("small", tmp_path / "r", fake=True)
    assert runner.run(s1.library(), options, out=lambda _: None)
    clean, faulty = runner.rows_of(tmp_path / "r")
    assert clean["detail"]["alarms"] == 1
    assert faulty["detail"]["s1"]["must_find"]["found"] == 0  # its number is missing


def test_a_code_handed_on_as_unknown_changes_no_score(raw):
    # the dataset stage hands on a code taken out as missing for a reason not known as a
    # limitation with no Finding: it is the next stage's to read, and names no fault here
    before = scored(raw)
    handoff = get(raw, "handoff")
    handoff["limitations"] = [*(handoff.get("limitations") or []), {
        "id": "code_meaning_unknown-s9", "kind": "code_meaning_unknown",
        "text": "what 999 stood for in pdays is not known: taken out as missing",
        "columns": ["pdays"],
    }]  # fmt: skip
    put(raw, "handoff", handoff)
    after = scored(raw)
    assert after["errors"] == before["errors"]
    assert after["criteria"] == before["criteria"]


# what the first real run of the small tier found on a planted table, by checks of the platform
# other than the one each fault is planted for
FOUND_ANOTHER_WAY = [
    ("unit_candidate", ["weight_kg"], "unit_mix"),
    ("scale_spread", ["followup_score", "weight_kg"], "unit_mix"),
    ("floor_ceiling", ["f2"], "coded_missing"),
    ("label_candidate", ["seg_b"], "label_spelling"),
    ("end_code", ["days_since_contact"], "documented_code"),
    ("floor_ceiling", ["days_since_contact"], "documented_code"),
]


@pytest.mark.parametrize(("kind", "columns", "item"), FOUND_ANOTHER_WAY)
def test_another_check_on_the_column_of_a_planted_fault_states_that_fault(kind, columns, item):
    found = {"kind": kind, "columns": columns, "numbers": {}, "file": "t01.csv"}
    assert [m["kind"] for m in mapping.map_findings([found], ["t01.csv"])] == [item]


def test_a_segment_raised_as_structured_text_states_no_planted_fault():
    # raised on the clean segments too: it is not caused by the planted spelling
    found = {"kind": "structured_text_candidate", "columns": ["seg_b"], "numbers": {},
             "file": "t01.csv"}  # fmt: skip
    assert mapping.map_findings([found], ["t01.csv"])[0]["kind"] == "structured_text_candidate"


def test_the_documented_code_of_a_clean_companion_is_found_there_too():
    found = {"kind": "end_code", "columns": ["days_since_contact"], "numbers": {},
             "file": "t02.csv"}  # fmt: skip
    assert mapping.map_findings([found], ["t02.csv"])[0]["kind"] == "documented_code"


def test_an_alarm_told_as_unknown_is_counted_apart_from_one_told_as_a_fault():
    raw = {"findings": [
        {"kind": "extreme_values", "columns": ["spend"], "status": "unknown"},
        {"kind": "multivariate_outlier", "columns": ["f1", "f0"], "status": "unknown"},
        {"kind": "multivariate_outlier", "columns": ["f1", "f0"], "status": "signal"},
        {"kind": "unit_candidate", "columns": ["spend"], "status": "error"},
    ]}  # fmt: skip
    assert s1.told_unknown("data:extreme_values:spend", raw)
    assert not s1.told_unknown("data:multivariate_outlier:f0,f1", raw)  # one told as a signal
    assert not s1.told_unknown("data:unit_candidate:spend", raw)
    assert not s1.told_unknown("data:missing_values:spend", raw)  # nothing behind it

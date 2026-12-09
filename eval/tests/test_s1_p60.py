"""The tier ``p60`` of S1: the 60 research topics, their frozen key and their report."""

import hashlib
import json
import shutil
from collections import Counter

import httpx
import pytest
from test_s1_adapters import CONNECTION, Clock, RecordedPlatform

from logos_eval.s1 import __main__, api, clean, fetch, key, mapping, tables
from logos_eval.s1.adapters import fake
from logos_eval.s1.meter import Meter
from logos_eval.s1.run import kappa, render, run_system, wilson, write_blind
from logos_eval.s1.score import score

ANSWERS, ANSWERS_SHA256 = key.load_answers(key.P60_DIR, key.P60_ANSWERS)
TOPICS = ANSWERS["datasets"]
PROJECTS = json.loads((key.P60_DIR / "projects.json").read_text(encoding="utf-8"))
STAMP = {"tier": "p60", "commit": "c", "scorer_sha256": "s", "answers_sha256": "a"}


def test_the_catalog_has_20_topics_of_each_branch():
    ids = [p["id"] for p in PROJECTS]
    assert len(set(ids)) == 60
    assert Counter(i[0] for i in ids) == {"C": 20, "R": 20, "I": 20}
    assert list(TOPICS) == ids
    for project in PROJECTS:
        entry = TOPICS[project["id"]]
        assert (entry["title"], entry["design"]) == (project["title"], project["design"])


def test_every_topic_has_a_must_find_item():
    for topic, entry in TOPICS.items():
        ids = [i["id"] for i in entry["items"]]
        assert len(ids) == len(set(ids)), topic
        assert any(i["level"] == "must_find" for i in entry["items"]), topic


def test_one_changed_byte_of_the_key_stops_the_bench(tmp_path):
    for name in (key.P60_ANSWERS, "FROZEN.md"):
        shutil.copy(key.P60_DIR / name, tmp_path / name)
    path = tmp_path / key.P60_ANSWERS
    path.write_bytes(path.read_bytes().replace(b'"p60"', b'"p61"', 1))
    changed = hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(key.BenchError, match=changed):
        key.load_answers(tmp_path, key.P60_ANSWERS)


def _stated(rule, truth):
    """A finding in a system's words that states what ``truth`` says, as ``rule`` reads it."""
    column = (rule.column or "any").replace("col1[01]", "col10").replace("Y[12]", "Y1")
    column = {r".*(slag|fly ?ash|superplasticizer).*": "slag", r"age\b.*": "Age (day)",
              "[xyz]": "x"}.get(column, column)  # fmt: skip
    found = {"kind": rule.kinds[0], "file": "", "columns": [column], "numbers": {}}
    for name, path in rule.take.items():
        if name == "@column":
            continue
        if name == "*":
            found["numbers"][path[0]] = truth
            continue
        at = found["numbers"]
        for step in path[:-1]:
            at = at.setdefault(step, {})
        # a must_not item has no truth to state
        at[path[-1]] = truth.get(name)
    if "@column" not in rule.take:
        return [found]
    (path,) = rule.take.values()
    made = []
    for column, value in truth.items():
        numbers = {path[-1]: value}
        for step in reversed(path[:-1]):
            numbers = {step: numbers}
        made.append({**found, "columns": [column], "numbers": numbers})
    return made


def test_a_system_that_states_the_truth_catches_every_item_of_every_topic():
    """Every item has a rule, and the rule can carry its whole truth to the scorer."""
    for topic, entry in TOPICS.items():
        file = f"{entry['data']}.csv"
        dataset = mapping.dataset_of([file])
        rules = {r.item: r for r in mapping.P60_RULES if r.dataset == dataset}
        wanted = [i for i in entry["items"] if i["level"] != "must_not"]
        raw = [f for i in wanted for f in _stated(rules[i["id"]], i["truth"])]
        found = score(entry, {"findings": mapping.map_findings(raw, [file])})
        assert found["must_find"]["missed"] == [], topic
        assert found["should_find"]["missed"] == [], topic
        for item in entry["items"]:
            if item["level"] == "must_not":
                forbidden = _stated(rules[item["id"]], {})
                broke = score(entry, {"findings": mapping.map_findings(forbidden, [file])})
                assert item["id"] in broke["must_not"]["broken"], topic


def test_the_files_and_their_documents_are_checked_by_hash(tmp_path):
    for name, document in fetch.POINTS.items():
        fetch.save(tmp_path, name, fetch.points(name), document)
    made = {t: e for t, e in TOPICS.items() if e["data"] in fetch.POINTS}
    assert len(made) == 3 and key.file_problems({"datasets": made}, tmp_path) == []
    (tmp_path / "p60" / "points_a" / "points_a.names").write_text("other", encoding="utf-8")
    (problem,) = key.file_problems({"datasets": made}, tmp_path)
    assert "points_a.names: sha256" in problem


def test_fetch_downloads_what_is_missing_and_refuses_a_changed_source(
    tmp_path, monkeypatch, capsys
):
    asked = []
    monkeypatch.setattr(__main__, "fetch_p60", asked.append)
    assert __main__.main(["fetch", "--tier", "p60", "--raw", str(tmp_path)]) == 2
    assert asked == [tmp_path] and "the source changed" in capsys.readouterr().err


def test_an_arff_file_becomes_a_table_with_its_cells_as_written():
    head = b"% note\n@relation r\n@attribute 'a b' numeric\n@attribute c {'0','1'}\n"
    data = head + b"@data\n1.50,'0'\n"
    frame = fetch.read_arff(data)
    assert frame.to_dict("records") == [{"a b": "1.50", "c": "0"}]


def rows_of(tmp_path, system, adapter):
    added, _ = clean.write(tmp_path)
    answers = {"datasets": {**TOPICS, **added}}
    return [{**STAMP, **row} for row in run_system(system, adapter, answers, tmp_path)]


def test_the_report_has_60_topics_the_clean_line_and_the_four_criteria(tmp_path):
    text = render(rows_of(tmp_path, "fake", fake))
    table = [line for line in text.splitlines() if line.startswith(("| C", "| R", "| I"))]
    assert len(table) == 60
    assert table[0].startswith("| C01 | 1 of 1 | 1 of 1 | 0 of 1 | $0 | 0 | 0 |")
    for said in (
        "False alarms on clean data: 0 findings, 0 of 2 clean tables.",
        "60 of 60, 95% Wilson 94.0% to 100.0%",
        "(needs at least 80%): pass",
        "(needs 0): pass",
        "clean datasets with a false alarm 0 of 2, 95% Wilson 0.0% to 65.8%",
        "no run of `library` with this scorer and key): chưa đo",
    ):
        assert said in text, said


def test_a_crashed_topic_fails_and_what_was_not_measured_says_so(tmp_path):
    def crash(paths, spec, connection):
        raise RuntimeError("boom")

    rows = [{**STAMP, **row} for row in run_system("sys", crash, {"datasets": TOPICS}, tmp_path)]
    text = render(rows)
    assert "no must_not broken: 0 of 60" in text
    assert "False alarms on clean data: chưa đo." in text
    assert "clean datasets with a false alarm 0 of 0 (needs at most 10%): chưa đo" in text


def test_wilson_stays_inside_the_range():
    assert wilson(0, 10) == "95% Wilson 0.0% to 27.8%"
    assert wilson(8, 10) == "95% Wilson 49.0% to 94.3%"


def test_a_topic_is_one_workspace_for_prediction_and_keeps_what_the_agent_wrote(tmp_path):
    folder = tmp_path / "p60" / "wine"
    folder.mkdir(parents=True)
    (folder / "wine.csv").write_text("col0,col1\n1,2\n", encoding="utf-8")
    (folder / "wine.names").write_text("Missing Attribute Values: None\n", encoding="utf-8")
    clock = Clock()
    server = RecordedPlatform(clock)
    sent = {}

    async def events():
        done = {"type": "message.done", "turn_id": "t1", "text": "Bảng này nhỏ."}
        yield f"event: record\ndata: {json.dumps({'payload': done})}\n\n".encode()
        async for chunk in RecordedPlatform.events(server):
            yield chunk

    def handle(request):
        if request.url.path.endswith(("/data/open", "/turns")):
            sent[request.url.path.rsplit("/", 1)[-1]] = json.loads(request.content)
        return server(request)

    server.events = events
    topic = (TOPICS["C02"]["title"], TOPICS["C02"]["design"])
    report = api.run_dataset(
        {"p60\\wine\\wine.csv": folder / "wine.csv"},
        CONNECTION,
        transport=httpx.MockTransport(handle),
        meter=Meter(clock),
        topic=topic,
    )
    assert sent["open"]["purpose"] == "predict_or_test"
    assert topic[0] in sent["turns"]["text"] and topic[1] in sent["turns"]["text"]
    assert report["run"]["explanation"] == "Bảng này nhỏ."
    assert sum(path.endswith("/workspaces") for _, path in server.requests) == 1
    assert tables.documents({"p60\\wine\\wine.csv": folder / "wine.csv"})


def test_the_blind_sheet_names_no_system_and_two_sheets_give_a_kappa(tmp_path):
    def system(paths, spec, connection):
        finding = {"kind": "odd", "columns": ["a"], "numbers": {"n": 1}}
        return {"findings": [], "run": {"reported": [finding], "explanation": "Cột a lạ."}}

    answers = {"datasets": {t: TOPICS[t] for t in ("C01", "C02", "C03")}}
    rows = [
        {**STAMP, **row}
        for name in ("logos", "plain_agent")
        for row in run_system(name, system, answers, tmp_path)
    ]
    (tmp_path / "results.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8"
    )
    assert "6 entries" in write_blind(tmp_path)
    sheet = (tmp_path / "blind.md").read_text(encoding="utf-8")
    assert "Cột a lạ." in sheet and '- odd a: {"n": 1}' in sheet
    assert "logos" not in sheet and "plain" not in sheet
    named = json.loads((tmp_path / "blind.key.json").read_text(encoding="utf-8"))
    order = [(v["dataset"], v["system"]) for v in named.values()]
    assert order != sorted(order)

    def scores(name, grades):
        path = tmp_path / name
        body = "".join(f"{entry},{g}\n" for entry, g in zip(named, grades, strict=True))
        path.write_text("id,score\n" + body, encoding="utf-8")
        return path

    first = scores("a.csv", [1, 2, 3, 4, 5, 5])
    assert "over 6 entries: 1.000" in kappa(first, scores("b.csv", [1, 2, 3, 4, 5, 5]))
    assert "over 6 entries: 0.7" in kappa(first, scores("c.csv", [1, 2, 3, 4, 5, 4]))
    with pytest.raises(key.BenchError, match="not 1 to 5"):
        kappa(first, tmp_path / "blind.csv")

"""The mapping from a system's words to the items of the keys, and the profiler's alerts."""

import re
from dataclasses import replace
from types import SimpleNamespace

from logos_eval import tables
from logos_eval.data_bench import key, mapping, profile_alerts
from logos_eval.data_bench.score import score

ANSWERS = key.load(key.ANSWERS, "answers.mvp.json")


def test_every_item_of_the_key_has_a_rule_and_no_rule_names_another():
    for name, spec in ANSWERS["datasets"].items():
        files = [f.rsplit("\\", 1)[-1] for f in spec["files"]]
        assert mapping.dataset_of(files) == name
        truth = {i["id"]: set(i["truth"]) for i in spec["items"]}
        rules = [r for r in mapping.RULES if r.dataset == name]
        assert {r.item for r in rules} == set(truth)
        for rule in rules:
            assert rule.file is None or rule.file in files
            assert set(rule.take) - {"*", "@column"} <= truth[rule.item], rule.item


def test_the_vocabulary_names_every_number_a_rule_takes():
    for rule in mapping.RULES:
        for kind in set(rule.kinds) - set(mapping.NOT_FINDINGS):
            taken = {p[0] for p in rule.take.values() if not p[0].startswith("@")}
            assert kind in mapping.MISSING or taken <= set(mapping.VOCABULARY[kind]), rule.item


def test_one_changed_rule_changes_the_hash():
    changed = (replace(mapping.RULES[0], item="other"), *mapping.ALL_RULES[1:])
    assert mapping.mapping_hash(changed) != mapping.mapping_hash()


def test_parts_of_one_item_are_joined_across_files():
    def duplicates(file, n, kind="exact_duplicates"):
        return {"kind": kind, "file": file, "columns": [], "numbers": {"n_duplicates": n}}

    found = [duplicates("bank-additional-full.csv", 12), duplicates("bank-full.csv", 0, "clear")]
    (item,) = mapping.map_findings(found, "bank")
    assert (item["kind"], item["numbers"]) == ("duplicates", {"additional_full": 12, "old_full": 0})
    # a check that found nothing states no item on its own
    assert mapping.map_findings([duplicates("bank-full.csv", 0, "clear")], "bank") == []


def test_an_unmapped_finding_stays_under_its_own_kind():
    raw = [{"kind": "odd_shape", "file": "wine.data", "columns": ["col0"], "numbers": {}}]
    (finding,) = mapping.map_findings(raw, "wine")
    assert finding["kind"] == "odd_shape"


def test_the_alerts_of_the_profiler_become_findings():
    def alert(name, column, **values):
        return SimpleNamespace(
            alert_type=SimpleNamespace(name=name), column_name=column, values=values
        )

    found = profile_alerts.findings(
        "planted",
        None,
        [alert("DUPLICATES", None, n_duplicates=11, n=1030), alert("SKEWED", "col2")],
    )
    assert [(f["kind"], f["numbers"]) for f in found] == [
        ("exact_duplicates", {"n_duplicates": 11, "n_rows": 1030}),
        ("skewed", {}),
    ]


def _stated(rule, truth):
    """A finding in a system's words that states what ``truth`` says, as ``rule`` reads it."""
    column = (rule.column or "any").replace("col1[01]", "col10").replace("Y[12]", "Y1")
    column = {r".*(slag|fly ?ash|superplasticizer).*": "slag", r"age\b.*": "Age (day)",
              "[xyz]": "x"}.get(column, column)  # fmt: skip
    if column.startswith("(?:"):  # the columns of an item written by rule: the first of them
        column = re.sub(r"\\(.)", r"\1", column[3:-1].split("|")[0])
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
    """Every item of the topics has a rule that carries its whole truth to the scorer."""
    for topic in tables.topics():
        dataset = mapping.public_dataset(topic["table"])
        rules = {r.item: r for r in mapping.PUBLIC_RULES if r.dataset == dataset}
        wanted = [i for i in topic["items"] if i["level"] != "must_not"]
        raw = [f for i in wanted for f in _stated(rules[i["id"]], i["truth"])]
        found = score(topic, {"findings": mapping.map_findings(raw, dataset)})
        assert found["must_find"]["missed"] == [] == found["should_find"]["missed"], topic["id"]
        for item in topic["items"]:
            if item["level"] == "must_not":
                forbidden = mapping.map_findings(_stated(rules[item["id"]], {}), dataset)
                assert item["id"] in score(topic, {"findings": forbidden})["must_not"]["broken"]

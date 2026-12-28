"""The package's own check computes what the platform computed, with no code in common: the same
tests behind a rule, the same adjustments and the same conclusions."""

from __future__ import annotations

import ast
import hashlib
import json
import random
from pathlib import Path

import pytest
from logos_design import rules

from logos_execution import package, recount, rerun_package, verify_package
from logos_execution.decide import Claimed, adjust, behind, conclude, decide
from logos_execution.evidence import bootstrap, corrected_t, registered

RULES = [
    rules.comparison(sesoi=0.02, higher_is_better=True, compared="B", reference="A"),
    rules.comparison(sesoi=None, higher_is_better=True, compared="B", reference="A"),
    rules.comparison(sesoi=0.5, higher_is_better=False, compared="B", reference="A"),
]


def _evidences():
    rng = random.Random(3)
    yield registered(0.01, -0.01, 0.03, n=200)
    yield registered(-0.4, -0.9, 0.1, n=80)
    yield corrected_t([rng.gauss(0.02, 0.01) for _ in range(25)], 1 / 4)
    yield corrected_t([rng.gauss(-0.6, 0.3) for _ in range(10)], 1 / 9)
    yield bootstrap(0.03, [rng.gauss(0.03, 0.012) for _ in range(2000)], n=500)
    yield bootstrap(0.0, [rng.gauss(0.0, 0.4) for _ in range(500)], n=90)


@pytest.mark.parametrize("rule", RULES)
@pytest.mark.parametrize("evidence", list(_evidences()))
def test_the_tests_behind_a_rule_are_the_platforms(rule, evidence):
    mine = verify_package.tests_of(rule.model_dump(mode="json"), evidence.model_dump(mode="json"))
    theirs = behind(rule, evidence)
    assert mine == pytest.approx(theirs, abs=1e-12)
    assert verify_package.conclusion_of(mine, 0.05) == conclude(theirs, 0.05)


@pytest.mark.parametrize("method", ["holm", "benjamini_hochberg", "bonferroni", "none"])
def test_the_adjustments_are_the_platforms(method):
    rng = random.Random(11)
    for _ in range(50):
        p = {f"k{i}": rng.random() ** 3 for i in range(rng.randint(1, 7))}
        assert verify_package.adjusted(p, method) == pytest.approx(adjust(p, method))


@pytest.mark.parametrize("script", [verify_package, rerun_package, recount])
def test_a_script_of_the_package_imports_nothing_of_logos(script):
    """At the top or inside a function: the reader of a package has no logos to import."""
    found = set()
    for node in ast.walk(ast.parse(Path(script.__file__).read_text("utf-8"))):
        if isinstance(node, ast.Import):
            found |= {name.name for name in node.names}
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, "a relative import needs the package around it"
            found.add(node.module)
    assert found and not [name for name in found if name.startswith("logos")]


def _code_step(code: str | None, digest: str) -> dict:
    params = {"code_sha256": digest} | ({} if code is None else {"code": code})
    return {"step": 1, "kind": "code", "params": params}


def test_the_check_reads_each_cleaning_step_written_as_code_against_its_hash(tmp_path):
    code = "def step(df):\n    return df\n"
    digest = hashlib.sha256(code.encode()).hexdigest()
    (tmp_path / "readings.json").write_text("[]", "utf-8")
    found = {}
    for case, step in {"kept": _code_step(code, digest), "changed": _code_step(code + "#", digest),
                       "left_out": _code_step(None, digest)}.items():  # fmt: skip
        contents_json = {"data": {"cleaning": [step]}}
        (tmp_path / "contents.json").write_text(json.dumps(contents_json), "utf-8")
        (tmp_path / "SHA256SUMS").write_text("".join(
            f"{hashlib.sha256((tmp_path / name).read_bytes()).hexdigest()}  {name}\n"
            for name in ("contents.json", "readings.json")
        ), "utf-8")  # fmt: skip
        lines, ok = verify_package.check(tmp_path)
        found[case] = [line for line in lines if "sha256 " not in line or "code" in line], ok
    assert found["kept"] == (["match         cleaning step 1 (code): the text has its code_sha256"],
                             True)  # fmt: skip
    assert found["changed"][1] is False
    assert found["left_out"][1] is True and "not rechecked" in found["left_out"][0][0]


def test_a_table_kept_apart_is_listed_with_the_packages_other_files():
    made = package.assemble(
        title="t", description="d", created_at="2026-12-13", files={"report.md": b"0.05"},
        products=[], actions=[], apart={"data/clean.parquet": ("a" * 64, 9)},
    )  # fmt: skip
    assert f"{'a' * 64}  data/clean.parquet" in made["SHA256SUMS"].decode().splitlines()
    crate = json.loads(made["ro-crate-metadata.json"])
    assert "data/clean.parquet" in {e["@id"] for e in crate["@graph"]}


def test_a_package_changed_after_the_fact_is_found(tmp_path):
    """Every hash of the list is made again after each change, as a careful forger would."""
    rule, ev = RULES[0], registered(0.05, 0.03, 0.07, n=200)
    claim = Claimed(key="D0/development/E1", design="D0", member="H1", rule=rule, evidence=ev)
    (said,) = decide([claim], within={}, family=None, level="exploration")
    plan = {"analysis": {"rule": rule.model_dump(mode="json")}, "level": "confirmation",
            "ceiling": {"basis": "sealed_part"}}  # fmt: skip
    result = {"items": [{"key": "E1", "evidence": ev.model_dump(mode="json")}]}
    reading = {"key": "D0/development/E1", "design": "D0", "part": "development",
               "level": "exploration", "decision": said.model_dump(mode="json")}  # fmt: skip
    products = [
        {"kind": kind, "sha256": verify_package._canonical(body)}
        for kind, body in (("design.protocol", plan), ("execution.result", result))
    ]
    sound = {
        "protocols/D0.json": plan, "results/D0-development.json": result,
        "readings.json": [reading], "products.json": products, "report.md": "0.05",
    }  # fmt: skip

    def check(change=None, unlisted=()):
        files = json.loads(json.dumps(sound))
        if change:
            change(files)
        sums = ""
        for name, body in files.items():
            path = tmp_path / name
            path.parent.mkdir(exist_ok=True)
            path.write_text(json.dumps(body), "utf-8")
            if name not in unlisted:
                sums += f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {name}\n"
        (tmp_path / "SHA256SUMS").write_text(sums, "utf-8")
        return verify_package.check(tmp_path)[1]

    assert check()
    assert not check(unlisted=["report.md"])
    assert not check(lambda f: f["readings.json"][0]["decision"].update(estimate=0.5))
    assert not check(lambda f: f["readings.json"][0]["decision"].update(interval=[0.04, 0.06]))
    assert not check(lambda f: f["readings.json"][0].update(level="confirmation"))
    assert not check(lambda f: f["protocols/D0.json"]["analysis"]["rule"].update(sesoi=0.021))

    def unread(files):  # a result nobody reads, its hash made again
        held = files["results/D0-development.json"]
        held["items"].append(held["items"][0] | {"key": "E2"})
        files["products.json"][1]["sha256"] = verify_package._canonical(held)

    assert not check(unread)

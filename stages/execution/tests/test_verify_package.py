"""The package's own check computes what the platform computed, with no code in common: the same
tests behind a rule, the same adjustments and the same conclusions."""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

import pytest
from logos_design import rules

from logos_execution import verify_package
from logos_execution.decide import adjust, behind, conclude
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


def test_the_check_imports_nothing_of_logos():
    text = Path(verify_package.__file__).read_text("utf-8")
    assert "logos" not in "".join(
        line for line in text.splitlines() if line.startswith(("import ", "from "))
    )


def _code_step(code: str | None, digest: str) -> dict:
    params = {"code_sha256": digest} | ({} if code is None else {"code": code})
    return {"step": 1, "kind": "code", "params": params}


def test_the_check_reads_each_cleaning_step_written_as_code_against_its_hash(tmp_path):
    code = "def step(df):\n    return df\n"
    digest = hashlib.sha256(code.encode()).hexdigest()
    (tmp_path / "SHA256SUMS").write_text("", "utf-8")
    (tmp_path / "readings.json").write_text("[]", "utf-8")
    found = {}
    for case, step in {"kept": _code_step(code, digest), "changed": _code_step(code + "#", digest),
                       "left_out": _code_step(None, digest)}.items():  # fmt: skip
        contents_json = {"data": {"cleaning": [step]}}
        (tmp_path / "contents.json").write_text(json.dumps(contents_json), "utf-8")
        found[case] = verify_package.check(tmp_path)
    assert found["kept"] == (["match         cleaning step 1 (code): the text has its code_sha256"],
                             True)  # fmt: skip
    assert found["changed"][1] is False
    assert found["left_out"][1] is True and "not rechecked" in found["left_out"][0][0]

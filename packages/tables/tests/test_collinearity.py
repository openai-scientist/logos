import json
from pathlib import Path

import pandas as pd
import pytest
from logos_contract.jobs import TableAsk, TableCall

from logos_tables.firewall import answer_screened
from logos_tables.ops import OPS
from logos_tables.tiers import InfoTier, refused_before_unseal, tier_of

REFERENCE = json.loads(
    (Path(__file__).parent / "fixtures" / "collinearity_reference.json").read_text(encoding="utf-8")
)


def column(name: str, kind: str = "numeric") -> dict:
    return {"name": name, "kind": kind}


def args(exposure: str, covariates: list[str], **more) -> dict:
    return {
        "exposure": column(exposure),
        "covariates": [column(c, "categorical" if c == "group" else "numeric") for c in covariates],
        "min_cell": 5,
        "max_levels": 30,
        **more,
    }


def run(frame: pd.DataFrame, call_args: dict) -> dict:
    return OPS["collinearity"](frame, call_args)["collinearity"]


@pytest.mark.parametrize("case", REFERENCE["cases"], ids=lambda c: "+".join(c["vif"]))
def test_each_factor_matches_statsmodels(case):
    names = [*case["numeric"], *case["categorical"]]
    found = run(pd.DataFrame(REFERENCE["table"]), args(names[0], names[1:]))
    got = {v["column"]: v["vif"] for v in found["vif"]}
    assert set(got) == set(case["vif"]) and found["n"] == len(REFERENCE["table"]["base"])
    for name, expected in case["vif"].items():
        assert got[name] == pytest.approx(expected, rel=1e-5), name


def test_the_call_reads_no_outcome_so_it_runs_before_unseal():
    call = TableCall(op="collinearity", args=args("a", ["b", "c"]))
    assert tier_of(call, outcome="y", exposure="a") == InfoTier.I1
    ask = TableAsk(filename="t.csv", calls=[call], outcome="y", exposure="a", unsealed=False)
    assert refused_before_unseal(ask) == [False]
    # positive control: the same reads with the outcome among them are an outcome read
    named = TableCall(op="collinearity", args=args("a", ["y"]))
    assert tier_of(named, outcome="y", exposure="a") == InfoTier.I4


def test_the_answer_passes_the_output_firewall():
    frame = pd.DataFrame(REFERENCE["table"])
    call = TableCall(op="collinearity", args=args("base", ["copy", "free"]))
    ask = TableAsk(filename="t.csv", calls=[call], outcome="y", exposure="base")
    (answer,) = answer_screened(frame, ask)
    assert "error" not in answer and len(answer["collinearity"]["vif"]) == 3

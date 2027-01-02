"""Each threat that applies is read for the hypotheses whose result it could change: each claim's
card meets the threats on its findings among its rebuttals, and the Discussion weighs first, for
each finding, the strongest other explanation of it."""

from __future__ import annotations

from types import SimpleNamespace

from logos_writing.steps.toulmin import claim_threats, threat_rebuttals
from logos_writing.threat_reading import bearing, strongest


def _t(tid, coverage="none", status="draft", bears_on=(), direction="toward no effect"):
    return {
        "threat": tid,
        "name": tid.split(".")[-1].title(),
        "applies": "yes",
        "coverage": coverage,
        "status": status,
        "bears_on": list(bears_on),
        "direction": direction,
        "mechanism": "m",
    }


TABLE = [
    _t("vt.power", coverage="none"),
    _t("vt.confounding", coverage="partial", status="approved"),
    _t("vt.measure", coverage="none", status="approved", bears_on=["H2"]),
    {**_t("vt.other"), "applies": "no"},
    {**_t("vt.checked"), "coverage": "full"},
]


def test_a_threat_bears_only_on_the_hypotheses_its_reading_names_gravest_first():
    assert [t["threat"] for t in bearing(TABLE, {"H1"})] == ["vt.power", "vt.confounding"]
    assert [t["threat"] for t in bearing(TABLE, {"H2"})] == [
        "vt.measure",
        "vt.power",
        "vt.confounding",
    ]
    assert strongest(TABLE, "H2")["threat"] == "vt.measure"
    assert strongest(TABLE, "H1")["threat"] == "vt.power"


class Ctx:
    def exists(self, step, name):
        return True

    def read_json(self, step, name):
        return {"threats": TABLE}


def test_a_claim_meets_the_threats_of_the_findings_it_is_drawn_from():
    statements = {
        "F2": SimpleNamespace(type="finding", hypothesis_id="H2", links_from=[]),
        "C1": SimpleNamespace(type="conclusion", hypothesis_id=None, links_from=["F2"]),
    }
    found = [t["threat"] for t in claim_threats(Ctx(), statements, "C1")]
    assert found == ["vt.measure", "vt.power", "vt.confounding"]
    said = ["Power: the rows are few."]
    added = threat_rebuttals(bearing(TABLE, {"H2"}), said)
    assert added == [
        "Measure: if it holds, toward no effect",
        "Confounding: if it holds, toward no effect",
    ]

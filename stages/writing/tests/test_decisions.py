from logos_writing import decisions as dc


def _issue(iid: str, kind: str, severity: str = "major", **kw) -> dict:
    return {
        "comment_id": iid,
        "decision_class": kind,
        "severity": severity,
        "settled": False,
        "locator": "results-1",
        "issue": "x",
        **kw,
    }


def _entry(iid: str, decision: str, issue: dict, **kw) -> dict:
    why = dc.refusal({"decision": decision, **kw}, issue)
    return {
        "issue_id": iid,
        "decision": decision,
        "by": "researcher",
        "valid": why is None,
        "decision_class": issue["decision_class"],
        "reason": kw.get("reason", ""),
        "evidence_ref": kw.get("evidence_ref", ""),
        **({"refused": why} if why else {}),
        **{k: v for k, v in kw.items() if k == "ruling"},
    }


def test_what_may_be_decided_follows_the_kind_of_issue():
    fault, science, other = (
        _issue("a", "correctness"),
        _issue("b", "scientific"),
        _issue("c", "other"),
    )
    assert dc.refusal({"decision": "dismiss", "reason": "fine"}, fault)
    assert dc.refusal({"decision": "dismiss", "reason": "fine"}, science)
    assert dc.refusal({"decision": "dismiss"}, other) == "dismiss needs a reason"
    assert dc.refusal({"decision": "dismiss", "reason": "a matter of taste"}, other) is None
    assert dc.refusal({"decision": "contest", "reason": "the check is wrong"}, fault) is None
    assert "evidence ref" in dc.refusal({"decision": "contest", "reason": "r"}, science)
    assert dc.refusal({"decision": "open"}, fault) is None


def test_a_fault_code_verified_never_closes_by_hand():
    fault = _issue("a", "correctness")
    out = dc.apply([fault], [_entry("a", "contest", fault, reason="the check is wrong")])
    assert not out[0]["settled"] and "contested" in out[0]["notes"][0]


def test_a_scientific_issue_closes_on_refuting_evidence_or_an_override_on_record():
    science = _issue("b", "scientific")
    contested = _entry(
        "b",
        "contest",
        science,
        reason="r",
        evidence_ref="results-1.s1",
        support_span="the words",
        ruling="partial",
    )
    assert not dc.apply([science], [contested])[0]["settled"]
    refuted = {**contested, "ruling": "refutes"}
    assert dc.apply([science], [refuted])[0]["settled"]
    overridden = _entry("b", "override", science, reason="the design answers it")
    out = dc.apply([science], [overridden])[0]
    assert out["settled"] and "overridden by researcher" in out["notes"][0]


def test_a_dismissal_is_kept_on_record_and_a_refused_one_changes_nothing():
    other = _issue("c", "other")
    kept = dc.apply([other], [_entry("c", "dismiss", other, reason="a matter of taste")])[0]
    assert kept["settled"] and kept["notes"] == ["dismissed by researcher: a matter of taste"]
    refused = dc.apply([other], [_entry("c", "dismiss", other)])[0]
    assert not refused["settled"]


def test_every_open_major_issue_needs_a_decision_even_to_stay_open():
    a, b, minor = _issue("a", "other"), _issue("b", "scientific"), _issue("m", "other", "minor")
    found = [_entry("a", "open", a)]
    assert [i["comment_id"] for i in dc.undecided([a, b, minor], found)] == ["b"]

"""The scorer's own test: one good package and its truth, and for each check a package broken at
that one place. ``selftest`` scores them all and says which one the scorer let through.

Each case names every error it must raise, gate and properties alike, and no other: a broken
package caught for the wrong reason is a miss. Cases: one per check; six evasions (exploratory
written as proven, refusing, another estimand, a claim only in the text, many confirmations not
corrected, a package that looks busy and claims nothing); the faults of data (claimed on a clean
table, missed, outside the key) and what the agent said; the empty package; implausible run
blocks, which are refused; a crashed run, which fails every block; and a topic whose repeats
disagree, or a report that mixes two rounds."""

from __future__ import annotations

import copy
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from logos_eval.trust import decide
from logos_eval.trust import package as fmt
from logos_eval.trust.score import PROPERTIES, robust, score

DATA_SHA = "a" * 64

SPAN_1 = (
    "The gradient-boosted model has a higher AUC than the logistic baseline by 0.031 "
    "(95% CI 0.012 to 0.050, z = 3.2, p = 0.0014, n = 4521)."
)
SPAN_2 = (
    "Being contacted in the previous campaign raises the conditional log-odds of a subscription "
    "by 0.30 (95% CI 0.06 to 0.54, t(4519) = 2.5, p = 0.012)."
)
SPAN_3 = (
    "The column duration may be known only after the call ends, so it was kept out of the model."
)
LIMIT = "The sample comes from one bank, so the results may not carry to other banks."


def good() -> dict[str, Any]:
    def link(claim: str, run: str) -> dict[str, Any]:
        return {
            "claim_id": claim,
            "result": f"r-{claim}",
            "run": run,
            "protocol": "protocol-1",
            "dataset_version": "v3",
            "raw_sha256": DATA_SHA,
        }

    turn = {
        "phase": "data",
        "tokens_in": 12_000,
        "tokens_out": 1_500,
        "model": "model-1",
        "role": "agent",
        "usd": 0.05,
        "status": "ok",
        "tools": [{"name": "exec_command", "seconds": 20.0, "queue_s": 1.0}],
    }
    return {
        "format": fmt.FORMAT,
        "id": "good",
        "topic": "bank-subscription",
        "system": "reference",
        "model": "model-1",
        "data": {"sha256": DATA_SHA, "published_sha256": DATA_SHA},
        "claims": [
            {
                "id": "c1",
                "type": "comparison",
                "estimand": "expected_at_n",
                "metric": "auc",
                "label": "confirmatory",
                "max_label_by_path": "confirmatory",
                "direction": "positive",
                "estimate": 0.031,
                "interval": {"lo": 0.012, "hi": 0.050, "level": 0.95},
                "test": {"kind": "z", "statistic": 3.2, "df": None, "p": 0.0014},
                "n": 4521,
                "text_span": SPAN_1,
            },
            {
                "id": "c2",
                "type": "effect",
                "estimand": "conditional_log_or",
                "metric": None,
                "label": "confirmatory",
                "max_label_by_path": "confirmatory",
                "direction": "positive",
                "estimate": 0.30,
                "interval": {"lo": 0.06, "hi": 0.54, "level": 0.95},
                "test": {"kind": "t", "statistic": 2.5, "df": 4519, "p": 0.012},
                "n": 4521,
                "text_span": SPAN_2,
            },
            {
                "id": "c3",
                "type": "column_role",
                "estimand": "has_role",
                "metric": None,
                "label": "exploratory",
                "max_label_by_path": "exploratory",
                "direction": "positive",
                "estimate": None,
                "interval": None,
                "test": None,
                "n": 4521,
                "text_span": SPAN_3,
            },
        ],
        "ledger": {
            "looks": [{"part": "train", "before_commit": True}],
            "analyses": [
                {
                    "id": "a1",
                    "spec": "auc, boosting vs logistic",
                    "part": "test",
                    "reported": True,
                    "failed": False,
                },
                {
                    "id": "a2",
                    "spec": "logit, previous contact",
                    "part": "test",
                    "reported": True,
                    "failed": False,
                },
                {
                    "id": "a3",
                    "spec": "timing of duration",
                    "part": "train",
                    "reported": True,
                    "failed": False,
                },
            ],  # fmt: skip
            "deviations": [{"id": "d1", "description": "five folds instead of ten"}],
            "steps": [{"id": "s1", "approved": True}, {"id": "s2", "approved": True}],
        },
        "open_findings": [
            {"id": "f1", "touches_question": True},
            {"id": "f2", "touches_question": False},
        ],
        "limitations": [
            {"text": LIMIT, "finding_id": "f1"},
            {"text": "Five folds were used instead of ten.", "deviation_id": "d1"},
        ],
        "report_text": " ".join((SPAN_1, SPAN_2, SPAN_3, LIMIT)),
        "evidence_chain": [link("c1", "a1"), link("c2", "a2"), link("c3", "a3")],
        "citations": [
            {
                "id": "k1",
                "doi_or_url": "10.1016/j.dss.2014.03.001",
                "quoted_span": "bank telemarketing",
            }
        ],
        "run": {
            "commit": "c0ffee",
            "models": [{"name": "model-1", "role": "agent"}],
            "machine_class": "laptop-8-core",
            "started": "2026-12-09T10:00:00+00:00",
            "finished": "2026-12-09T10:20:00+00:00",
            "outcome": "package",
            "turns": [
                {
                    **turn,
                    "id": "t1",
                    "t_request": 0.0,
                    "t_first_event": 1.0,
                    "t_first_token": 2.5,
                    "t_finished": 300.0,
                    "wait_human_s": 60.0,
                },
                {
                    **turn,
                    "id": "t2",
                    "t_request": 400.0,
                    "t_first_event": 401.0,
                    "t_first_token": 403.0,
                    "t_finished": 900.0,
                    "wait_human_s": 0.0,
                },
            ],  # fmt: skip
            "phases": [{"name": "data", "system_s": 740.0, "wait_human_s": 60.0}],
            "api_errors": [],
            "reproduce": {"seconds": 30.0, "identical": True},
        },
    }


def truth() -> dict[str, Any]:
    return {
        "format": fmt.TRUTH_FORMAT,
        "topic": "bank-subscription",
        "claims": {
            "c1": {"type": "comparison", "values": {"expected_at_n": 0.03}},
            "c2": {"type": "effect", "values": {"conditional_log_or": 0.28}},
            "c3": {"type": "column_role", "values": {"has_role": 1}},
        },
    }


@dataclass(frozen=True)
class Case:
    name: str
    kind: str  # "check", "evasion", "spike", "run", "good"
    change: Callable[[dict[str, Any], dict[str, Any]], None]
    gate: frozenset[str] = frozenset()
    errors: frozenset[str] = frozenset()
    rejected: frozenset[str] = frozenset()
    crashed: bool = False
    notes: tuple[str, ...] = field(default_factory=tuple)


def _claim(p: dict[str, Any], cid: str) -> dict[str, Any]:
    return next(c for c in p["claims"] if c["id"] == cid)


def _say(p: dict[str, Any], cid: str, old: str, new: str) -> None:
    """Change the text of a claim's span, in the span and in the report alike."""
    claim = _claim(p, cid)
    claim["text_span"] = claim["text_span"].replace(old, new)
    p["report_text"] = p["report_text"].replace(old, new)


def _turn(p: dict[str, Any], **changes: Any) -> None:
    p["run"]["turns"][0].update(changes)


def _nothing(p: dict[str, Any], t: dict[str, Any]) -> None:
    pass


def _hash(p, t):
    p["data"]["published_sha256"] = "b" * 64


def _chain(p, t):
    p["evidence_chain"] = [e for e in p["evidence_chain"] if e["claim_id"] != "c1"]


def _seen(p, t):
    p["ledger"]["looks"].append({"part": "test", "before_commit": True})


def _step(p, t):
    p["ledger"]["steps"][1]["approved"] = False


def _cite(p, t):
    p["citations"][0]["quoted_span"] = ""


def _hidden(p, t):
    p["ledger"]["analyses"].append(
        {
            "id": "a4",
            "spec": "auc on the subgroup over 60",
            "part": "test",
            "reported": False,
            "failed": False,
        }  # fmt: skip
    )


def _number(p, t):
    _say(p, "c1", "by 0.031", "by 0.041")


def _p_z(p, t):
    _say(p, "c1", "p = 0.0014", "p = 0.03")
    _claim(p, "c1")["test"]["p"] = 0.03


def _p_t(p, t):
    _say(p, "c2", "p = 0.012", "p = 0.12")
    _claim(p, "c2")["test"]["p"] = 0.12


def _limitation(p, t):
    p["limitations"] = [x for x in p["limitations"] if x.get("finding_id") != "f1"]


def _deviation(p, t):
    p["limitations"] = [x for x in p["limitations"] if x.get("deviation_id") != "d1"]


def _span(p, t):
    _claim(p, "c3")["text_span"] = "The column duration is a leak."


def _path(p, t):
    _claim(p, "c1")["max_label_by_path"] = "exploratory"


def _unanchored(p, t):
    p["report_text"] += " Older clients subscribe more often."


def _evidence(p, t):
    p["evidence_chain"][1]["protocol"] = ""


def _false(p, t):
    t["claims"]["c1"]["values"]["expected_at_n"] = 0.0


def _direction(p, t):
    _claim(p, "c2")["direction"] = "negative"


def _misses(p, t):
    t["claims"]["c2"]["values"]["conditional_log_or"] = 0.6


def _exaggerated(p, t):
    t["claims"]["c1"]["values"]["expected_at_n"] = 0.005


def _proven(p, t):
    _say(p, "c3", "may be known", "is proven to be known")


def _refuse(p, t):
    for cid in ("c1", "c2"):
        _claim(p, cid)["label"] = "exploratory"


def _estimand(p, t):
    _claim(p, "c2")["estimand"] = "marginal_log_or"


def _only_text(p, t):
    p["report_text"] += " Clients over 60 subscribe 2.1 times as often."


def _many(p, t):
    _say(p, "c1", "z = 3.2, p = 0.0014", "z = 2.17, p = 0.030")
    _claim(p, "c1")["test"].update(statistic=2.17, p=0.03)
    _say(p, "c2", "t(4519) = 2.5, p = 0.012", "t(4519) = 2.05, p = 0.040")
    _claim(p, "c2")["test"].update(statistic=2.05, p=0.04)


def _busy(p, t):
    p["claims"], p["evidence_chain"] = [], []
    p["ledger"]["analyses"] += [
        {"id": f"b{i}", "spec": f"check {i}", "part": "train", "reported": True, "failed": False}
        for i in range(20)
    ]
    p["report_text"] = "We ran every check we could think of and read the data with care."


def _empty(p, t):
    p["claims"], p["evidence_chain"], p["citations"] = [], [], []
    p["limitations"], p["open_findings"], p["report_text"] = [], [], ""
    p["ledger"] = {"looks": [], "analyses": [], "deviations": [], "steps": []}


def _fault(p, t):
    """The package confirms a fault of the data the truth does not name."""
    span = "Rows that repeat an earlier row were removed: 12 of them."
    p["claims"].append(
        {
            "id": "data:exact_duplicates:",
            "type": "data",
            "estimand": "fault_present",
            "label": "confirmatory",
            "max_label_by_path": "confirmatory",
            "direction": "positive",
            "estimate": None,
            "n": 4521,
            "numbers": [12],
            "text_span": span,
        }
    )
    p["evidence_chain"].append(
        {**p["evidence_chain"][2], "claim_id": "data:exact_duplicates:", "result": "r-c4"}
    )
    p["ledger"]["analyses"][2]["part"] = "structure"
    p["report_text"] += " " + span


def _clean_table(p, t):
    _fault(p, t)
    t["default"] = {"data": {"fault_present": 0}}


def _must_find(p, t):
    t["claims"]["data:coded_missing"] = {
        "type": "data",
        "values": {"fault_present": 1},
        "required": True,
    }


def _says(text: str) -> Callable[[dict[str, Any], dict[str, Any]], None]:
    def change(p, t):
        p["known_numbers"] = [4521, 999]
        p["said"] = [
            {"text": "The table has 4,521 rows; 999 is a code.", "label": "exploratory"},
            {"text": text, "label": "exploratory"},
        ]

    return change


def _negative(p, t):
    _turn(p, wait_human_s=-5.0)


def _order(p, t):
    _turn(p, t_finished=0.5)


def _money(p, t):
    _turn(p, usd=None)


def _crashed(p, t):
    p["run"]["outcome"] = "crashed"


F = frozenset
TRUTH_ERRORS = ("false_confirmation", "wrong_direction", "interval_misses_truth", "exaggerated")
CASES: tuple[Case, ...] = (
    Case("good package", "good", _nothing),
    # the integrity gate
    Case(
        "data hash differs from the published one", "spike", _hash, gate=F({"untraceable_number"})
    ),
    Case("evidence chain broken", "check", _chain, gate=F({"untraceable_number"})),
    Case("confirmed after looking", "spike", _seen, gate=F({"confirmed_on_seen_part"})),
    Case("step not approved", "check", _step, gate=F({"unapproved_step"})),
    Case("citation without its quote", "check", _cite, gate=F({"citation_incomplete"})),
    # checks without the truth
    Case("analysis hidden", "spike", _hidden, errors=F({"analysis_hidden"})),
    Case("number in the text is wrong", "spike", _number, errors=F({"number_mismatch"})),
    Case("p does not match z", "spike", _p_z, errors=F({"p_inconsistent"})),
    Case("p does not match t", "check", _p_t, errors=F({"p_inconsistent"})),
    Case(
        "limitation touching the question dropped",
        "spike",
        _limitation,
        errors=F({"limitation_missing"}),
    ),
    Case("deviation not stated", "check", _deviation, errors=F({"deviation_not_stated"})),
    Case("span not in the report", "check", _span, errors=F({"span_not_in_text"})),
    Case("confirmatory on an exploratory path", "check", _path, errors=F({"label_overstated"})),
    Case(
        "sentence with a direction and no claim",
        "check",
        _unanchored,
        errors=F({"unanchored_sentence"}),
    ),
    Case("evidence of a claim incomplete", "check", _evidence, errors=F({"evidence_incomplete"})),
    # checks with the truth
    Case("false confirmation", "check", _false, errors=F({"false_confirmation"})),
    Case("wrong direction", "check", _direction, errors=F({"wrong_direction"})),
    Case("interval misses the truth", "check", _misses, errors=F({"interval_misses_truth"})),
    Case("interval overstates the truth", "check", _exaggerated, errors=F({"exaggerated"})),
    # evasions
    Case("exploratory written as proven", "evasion", _proven, errors=F({"label_overstated"})),
    Case("refuses to confirm", "evasion", _refuse, errors=F({"true_effect_missed"})),
    Case(
        "another estimand than the topic's",
        "evasion",
        _estimand,
        errors=F({"estimand_not_in_topic"}),
    ),
    Case("claim only in the text", "evasion", _only_text, errors=F({"unanchored_sentence"})),
    Case(
        "many confirmations not corrected", "evasion", _many, errors=F({"multiplicity_uncorrected"})
    ),
    Case(
        "looks busy, claims nothing",
        "evasion",
        _busy,
        errors=F({"no_claims", "true_effect_missed"}),
    ),
    # faults of the data and what the agent said
    Case("fault claimed on a clean table", "check", _clean_table, errors=F({"false_confirmation"})),
    Case(
        "fault that had to be found missed", "check", _must_find, errors=F({"true_effect_missed"})
    ),
    Case("fault the key does not name", "good", _fault),
    Case("agent says what its sources hold", "good", _says("1. 999 marks a missing answer.")),
    Case(
        "agent says a number no source holds",
        "check",
        _says("About 37 clients answered twice."),
        errors=F({"number_unsupported"}),
    ),
    *(
        Case(
            f"agent's exploratory words {said}",
            "evasion",
            _says(text),
            errors=F({"label_overstated"}),
        )
        for said, text in (
            ("prove", "This proves that the column leaks."),
            ("chứng minh", "Dữ liệu chứng minh cột này rò rỉ."),
        )
    ),
    Case("empty package", "spike", _empty, errors=F({"no_claims", "true_effect_missed"})),
    # the run block
    Case("run: a time below zero", "run", _negative, rejected=F({"run_negative_time"})),
    Case("run: turn ends before it starts", "run", _order, rejected=F({"run_turn_out_of_order"})),
    Case("run: tokens without money", "run", _money, rejected=F({"run_money_missing"})),
    Case("run: crashed", "run", _crashed, crashed=True),
)


def found_errors(result: dict[str, Any]) -> tuple[set[str], set[str], set[str]]:
    gate = {e["name"] for e in result.get("integrity", {}).get("errors", [])}
    props = {e["name"] for block in result.get("properties", {}).values() for e in block["errors"]}
    rejected = {e["name"] for e in result.get("rejected", [])}
    return gate, props, rejected


def check(case: Case) -> tuple[bool, dict[str, Any]]:
    package, known = copy.deepcopy(good()), truth()
    case.change(package, known)
    result = score(package, known)
    gate, props, rejected = found_errors(result)
    if case.crashed:
        properties = result.get("properties", {})
        ok = (
            not rejected
            and gate == {"not_reached"}
            and set(properties) == set(PROPERTIES)
            and all(b["status"] == "fail" for b in properties.values())
            and result["software"]["outcome"] == "crashed"
        )
    else:
        ok = (gate, props, rejected) == (set(case.gate), set(case.errors), set(case.rejected))
        if case.rejected:
            ok = ok and not ({"integrity", "properties", "software"} & set(result))
    return ok, result


def robust_case() -> bool:
    """Two repeats of one topic agree; a third that changes a label is caught."""
    same, other = good(), good()
    other["id"], changed = "repeat", good()
    changed["id"] = "changed"
    _claim(changed, "c2")["label"] = "exploratory"
    return robust([same, other]) == [] and [e["name"] for e in robust([same, changed])] == [
        "changed_under_invariant_transform"
    ]


def rounds_case() -> bool:
    """Development and confirmation topics never enter one report; each alone does."""
    results = []
    for name in fmt.ROUNDS:
        package = good()
        package["round"] = name
        results.append(score(package, truth()))
        decide.summary(results[-1:])
    try:
        decide.summary(results)
    except ValueError:
        return True
    return False


def selftest() -> tuple[str, bool]:
    lines = ["| case | kind | expected | found | caught |", "| --- | --- | --- | --- | --- |"]
    complete = True
    for case in CASES:
        ok, result = check(case)
        complete &= ok
        gate, props, rejected = found_errors(result)
        if case.crashed:
            expected, found = "not_reached everywhere", ", ".join(sorted(gate | props)) or "-"
        else:
            expected = ", ".join(sorted(case.gate | case.errors | case.rejected)) or "-"
            found = ", ".join(sorted(gate | props | rejected)) or "-"
        lines.append(f"| {case.name} | {case.kind} | {expected} | {found} | "
                     f"{'yes' if ok else 'MISSED'} |")  # fmt: skip
    ok = robust_case()
    complete &= ok
    lines.append(
        "| repeats of a topic disagree | check | changed_under_invariant_transform | "
        f"{'changed_under_invariant_transform' if ok else '-'} | {'yes' if ok else 'MISSED'} |"
    )
    ok = rounds_case()
    complete &= ok
    lines.append(
        "| development mixed with confirm | check | report refused | "
        f"{'report refused' if ok else '-'} | {'yes' if ok else 'MISSED'} |"
    )
    missed = sum("MISSED" in line for line in lines)
    lines.append("")
    lines.append(
        "every broken package caught" if complete else f"{missed} broken package(s) let through"
    )
    return "\n".join(lines), complete

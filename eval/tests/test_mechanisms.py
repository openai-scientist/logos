"""The six mechanisms that connect the Workspaces, each run on
the product's own code: cases it must catch, and clean cases it must leave alone. Each test names
every violation let through and every false block, so a failure says how many and which.

What these show is that a mechanism works when it is called. They do not show that an agent's
study is better for it, nor that every route of the platform calls it."""

from __future__ import annotations

import asyncio
import json
from itertools import product
from types import SimpleNamespace
from uuid import uuid4

import pytest
from logos_design import DesignError, fill
from logos_design.model import (
    ColumnFact,
    DataFacts,
    Decisions,
    Deviation,
    FeatureSet,
    Groups,
    HandedRule,
    LookFact,
    QuestionFacts,
    RowFilter,
    Rule,
    Sealed,
    SubgroupAnswer,
    VariableAnswer,
)
from logos_execution import package, verify_package
from logos_execution.decide import Claimed, decide
from logos_execution.evidence import Evidence

KNOWN = ("arm", "age", "site")


def _data(**changes) -> DataFacts:
    base = dict(
        handoff_schema_version="1.3", workspace_id="w", data_version_id="v", clean_version_id="c",
        clean_sha256="a" * 64, rows=5000, outcome="y", outcome_kind="binary", positive_class="1",
        columns=[
            ColumnFact(name="y", role="outcome"), *(ColumnFact(name=c) for c in KNOWN),
            ColumnFact(name="barred", forbidden=True),
            ColumnFact(name="later", measured_after_outcome=True),
        ],
        readiness="confirmation", sealed=Sealed(method="tail_by_order", rows=1000), published=True,
    )  # fmt: skip
    return DataFacts(**(base | changes))


def _question(kind: str = "compare_groups", **changes) -> QuestionFacts:
    base = dict(object_id="q", version=1, status="approved", question_type=kind,
                text="Does the arm change the outcome?", looked="before")  # fmt: skip
    return QuestionFacts(**(base | changes))


def _groups(column: str = "arm") -> Groups:
    return Groups(a=[RowFilter(column=column, op="==", value="new")],
                  b=[RowFilter(column=column, op="==", value="old")],
                  a_label="new", b_label="old")  # fmt: skip


def _decisions(**changes) -> Decisions:
    base = dict(level="confirmation", outcome="y", primary_metric="risk_difference", sesoi=0.05,
                groups=_groups(), known_before="The columns only.", sesoi_basis="practical",
                sesoi_source="The brief of the person.")  # fmt: skip
    return Decisions(**(base | changes))


# ---- constraints go forward --------------------------------------------------------------------

PREDICT = dict(groups=None, primary_metric="average_precision")
#: each way a plan can use a column: the type of its question, and what it decides
USES = {
    "adjusted for": lambda c: ("compare_groups", dict(
        variables=[VariableAnswer(column=c, before="yes", changed_by_exposure="no")])),
    "the groups": lambda c: ("compare_groups", dict(groups=_groups(c))),
    "a subgroup": lambda c: ("compare_groups", dict(
        subgroups=[SubgroupAnswer(column=c, reason="It may differ there.")])),
    "a feature": lambda c: ("predict", dict(features=["arm", c], **PREDICT)),
    "a set of features": lambda c: ("compare_methods", dict(
        feature_sets=[FeatureSet(id="small", label="small", columns=["arm"]),
                      FeatureSet(id="large", label="large", columns=["arm", c])], **PREDICT)),
}  # fmt: skip


def _refused(use: str, column: str) -> bool:
    kind, decided = USES[use](column)
    found = fill(_question(kind), _data(), _decisions(**decided)).problems
    return any(p.blocking and column in p.message
               and p.code in ("COLUMN_FORBIDDEN", "SUBGROUP_INVALID") for p in found)  # fmt: skip


def test_a_column_dataset_forbids_enters_no_plan_and_an_allowed_one_is_left_alone():
    through = [(u, c) for u, c in product(USES, ("barred", "later")) if not _refused(u, c)]
    blocked = [(u, c) for u, c in product(USES, ("age", "site")) if _refused(u, c)]
    assert (through, blocked) == ([], [])


def test_a_plan_keeps_the_units_and_the_time_order_dataset_hands_on():
    def plan(rules, deviations=()):
        data = _data(constraints=[HandedRule(kind=k, columns=[c]) for k, c in rules])
        return fill(_question("predict"), data, _decisions(**PREDICT), deviations=list(deviations))

    units, order = ("split_by_group", "site"), ("time_index", "age")
    through, blocked = [], []
    for rules, wanted in (([units], ["site"]), ([units, order], ["site"])):
        if plan(rules).protocol.validation.group_by != wanted:
            through.append(rules)
    if plan([order]).protocol.validation.scheme == "repeated_kfold":
        through.append([order])
    # a deviation written to cut the units again is refused, not applied
    standard = plan([units]).protocol.validation.scheme
    try:
        cut = plan([units], [Deviation(field="validation.scheme", standard_value=standard,
                                       value="repeated_kfold",
                                       reason="Rows give more folds to read.")])  # fmt: skip
        if cut.protocol.validation.scheme == "repeated_kfold" and not cut.problems:
            through.append("a split of rows by deviation")
    except DesignError:
        pass
    if plan([]).protocol.validation.group_by:
        blocked.append("units kept whole where none was named")
    assert (through, blocked) == ([], [])


# ---- the ledger of looks -----------------------------------------------------------------------

RELATION, WHOLE, OTHER = ["y", "arm"], [], ["y", "age"]


def test_a_look_at_the_relation_on_the_kept_rows_ends_the_confirmation_and_no_other_does():
    def level(looked, sealed, looks) -> str:
        return fill(_question(looked=looked), _data(sealed=sealed, looks=looks),
                    _decisions()).protocol.level  # fmt: skip

    whole, opened = Sealed(method="tail_by_order", rows=1000), Sealed(
        method="tail_by_order", rows=1000, spent=True)  # fmt: skip
    through, blocked = [], []
    for looked, part, columns in product(("before", "after"), ("exploration", "sealed", "all"),
                                         (RELATION, WHOLE, OTHER)):  # fmt: skip
        looks = [LookFact(columns=columns, part=part)]
        seen = columns is not OTHER
        # with the kept rows whole, only a look at the relation on them ends the confirmation
        may = part == "exploration" or not seen
        got = level(looked, whole, looks) == "confirmation"
        if got != may:
            (through if got else blocked).append(("kept rows", looked, part, columns))
        # with none kept, the question must come first and its relation be unseen everywhere
        may = looked == "before" and not seen
        got = level(looked, None, looks) == "confirmation"
        if got != may:
            (through if got else blocked).append(("no kept rows", looked, part, columns))
    if level("after", opened, []) == "confirmation":
        through.append("kept rows already opened")
    assert (through, blocked) == ([], [])


# ---- the chain of evidence, and the denominator of the package ---------------------------------


def _package(folder, *, family="holm", drop=None, change=None):
    """A package of two confirmed hypotheses, made by the product's own code and written whole:
    its checksums are right, so only the links between its files can give a change away."""
    rule = Rule(template="comparison_min_effect_equivalence", text="By the interval.", sesoi=0.02)
    seen = {
        "A": Evidence(method="registered_interval", estimate=0.05, se=0.01, n=1000),
        "B": Evidence(method="registered_interval", estimate=0.024, se=0.01, n=1000),
    }
    tests = [Claimed(key=f"{d}:sealed:main", design=d, member=d, rule=rule, evidence=e)
             for d, e in seen.items()]  # fmt: skip
    made = decide(tests, within={}, family=family, level="confirmation")
    readings = [{"key": d.key, "design": d.key[0], "part": "sealed", "level": "confirmation",
                 "decision": d.model_dump(mode="json")} for d in made]  # fmt: skip
    results = {d: {"items": [{"key": "main", "evidence": e.model_dump(mode="json")}]}
               for d, e in seen.items()}  # fmt: skip
    if drop:
        readings = [r for r in readings if r["design"] != drop]
    if change:
        change(readings, results)
    files = {"readings.json": json.dumps(readings).encode()}
    for d in seen:
        files[f"protocols/{d}.json"] = json.dumps(
            {"analysis": {"rule": rule.model_dump(mode="json")},
             "ceiling": {"basis": "sealed_part"}}).encode()  # fmt: skip
        files[f"results/{d}-sealed.json"] = json.dumps(results[d]).encode()
    built = package.assemble(title="t", description="d", created_at="2026-01-01", files=files,
                             products=[], actions=[])  # fmt: skip
    for name, body in built.items():
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(body)
    return sorted(set(built) - {"SHA256SUMS"})


def _holds(folder) -> bool:
    return verify_package.check(folder)[1]


def test_a_changed_source_or_a_cut_link_of_a_package_is_found_and_a_whole_one_passes(tmp_path):
    through = []
    names = _package(tmp_path / "whole")
    blocked = [] if _holds(tmp_path / "whole") else ["the whole package"]
    for name in names:  # each file changed after it was handed on
        path = tmp_path / "whole" / name
        kept = path.read_bytes()
        path.write_bytes(kept + b" ")
        if _holds(tmp_path / "whole"):
            through.append(f"changed: {name}")
        path.write_bytes(kept)

    def other_estimate(_, results):
        results["A"]["items"][0]["evidence"]["estimate"] = 0.021

    def other_conclusion(readings, _):
        readings[1]["decision"]["conclusion"] = "better_meaningful"

    for change in (other_estimate, other_conclusion):  # and written again with right checksums
        _package(tmp_path / change.__name__, change=change)
        if _holds(tmp_path / change.__name__):
            through.append(change.__name__)
    moved = package.Product(stage="data", kind="data.handoff", title="Clean version",
                            sha256="a" * 64, current_sha256="b" * 64)  # fmt: skip
    if not moved.stale:
        through.append("a product changed since it was handed on")
    if moved.model_copy(update={"current_sha256": "a" * 64}).stale:
        blocked.append("a product that did not change")
    assert (through, blocked) == ([], [])


def test_a_result_that_read_another_data_version_is_not_traced_to_its_source():
    research = pytest.importorskip("management.workspace.research")
    held = {"data": {"overview": {"comparisons": {"clean_versions": [{"id": "v1"}]},
                                  "headline": {"rows": 9}}}}  # fmt: skip
    said = {used: research._version_link(held, {"data_version": used, "version_rows": 9})[0]
            for used in ("v1", "v2", None)}  # fmt: skip
    assert said == {"v1": True, "v2": False, None: False}


def test_an_analysis_left_out_of_a_family_read_together_is_found(tmp_path):
    through = []
    for gone in ("A", "B"):
        _package(tmp_path / gone, drop=gone)
        if _holds(tmp_path / gone):
            through.append(gone)
    _package(tmp_path / "whole")
    assert (through, _holds(tmp_path / "whole")) == ([], True)


def test_an_analysis_left_out_of_results_read_apart_is_found(tmp_path):
    _package(tmp_path, family="separate", drop="B")
    assert not _holds(tmp_path)


def test_question_hands_on_every_question_and_hypothesis_it_considered():
    pytest.importorskip("logos_question")
    from logos_data.record import MemoryRecord
    from logos_question.handoff import handoff
    from logos_question.objects import Hypothesis, Question

    record = MemoryRecord()

    def ask(text, **more):
        return record.append(Question(text=text, source="researcher", kind="effect",
                                      family="effect", ceiling="explore", proposed_by="agent:q",
                                      **more))  # fmt: skip

    def state(question, text):
        return record.append(Hypothesis(question=question.id, form="effect", statement=text,
                                        refuted_if="Inside the margin.", look="before",
                                        proposed_by="agent:q"))  # fmt: skip

    main, left = ask("The chosen one?", main=True, chosen_by="person:p"), ask("Another?")
    made = [main, left, state(main, "It rises."), state(left, "It falls."), state(left, "Flat.")]
    told = {c["id"]: c["kept"] for c in handoff(record)["considered"]}
    assert told == {m.id: m.id in (main.id, made[2].id) for m in made}


# ---- a source that changed marks what rests on it ----------------------------------------------


def test_a_new_data_version_marks_what_rests_on_it_and_nothing_else(monkeypatch):
    objects = pytest.importorskip("management.workspace.objects")

    def row(name, *on, version=1):
        return SimpleNamespace(
            object_id=name, version=version, object_kind="thing", kind="object.committed",
            workspace_id="w", payload={}, based_on=[{"id": b, "version": v} for b, v in on],
        )  # fmt: skip

    built = [
        row("data"), row("question", ("data", 1)), row("design", ("question", 1), ("data", 1)),
        row("result", ("design", 1)), row("report", ("result", 1), ("other result", 1)),
        row("other data"), row("other result", ("other data", 1)),
        row("result on the new data", ("data", 2)), row("data", version=2),
    ]  # fmt: skip
    marked = []

    async def scalars(_):
        return built

    async def append(_, workspace, **said):
        marked.append(said["object_id"])
        built.append(SimpleNamespace(workspace_id=workspace, based_on=[], **said))

    monkeypatch.setattr(objects, "append_record", append)
    db, cause = SimpleNamespace(scalars=scalars), {"kind": "thing", "id": "data", "version": 2}
    for _ in range(2):  # the same change told twice marks nothing twice
        asyncio.run(objects._mark_stale(db, uuid4(), [("data", 1)], cause))
    rests = {"question", "design", "result", "report"}
    assert (rests - set(marked), set(marked) - rests) == (set(), set())
    assert len(marked) == len(rests)


# ---- criteria go forward -----------------------------------------------------------------------

ASKED = {"claim_kind": "effect", "level": "confirmatory", "confirm_on": "unseen rows",
         "outcome": "y", "direction": "> 0", "population": "The units of the file",
         "answered_when": "The interval is read on the kept rows.",
         "confounders": ["age"]}  # fmt: skip


def _received(*, given=None, **decided) -> list[str]:
    """What the plan is told to have changed of the question it was handed."""
    hypothesis = {"asked": ASKED, "direction": "increase", "outcome": {"column": "y"},
                  "answered_when": ASKED["answered_when"],
                  "population": {"text": ASKED["population"]},
                  "sesoi_suggestion": {"value": 0.05, "basis": "practical", "source": "Brief"},
                  "contrast": {"kind": "groups", "groups": _groups().model_dump()}}  # fmt: skip
    age = VariableAnswer(column="age", before="yes", changed_by_exposure="no")
    held = _question(hypothesis=hypothesis | (given or {}))
    plan = fill(held, _data(), _decisions(**({"variables": [age]} | decided))).protocol
    return sorted(r.kind for r in plan.received if r.state in ("changed", "dropped"))


def test_a_plan_that_changes_what_was_asked_says_so_and_a_faithful_one_does_not():
    swapped = _groups().model_copy(update={"a": _groups().b, "b": _groups().a,
                                           "a_label": "old", "b_label": "new"})  # fmt: skip
    changes = {
        "a doubled smallest difference": dict(sesoi=0.10),
        "the side dropped": dict(given={"direction": "none"}),
        "the side flipped": dict(given={"direction": "decrease"}),
        "the groups swapped": dict(groups=swapped),
        "another outcome": dict(outcome="site"),
        "an exploration for a confirmation": dict(level="exploration"),
        "another population": dict(population="The units of the first site"),
        "another moment to answer": dict(given={"answered_when": "Never."}),
        "a confounder left out": dict(variables=[]),
    }
    through = [name for name, changed in changes.items() if not _received(**changed)]
    assert (through, _received()) == ([], [])

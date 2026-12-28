"""A family of two locked designs of one plan, run once as Execution runs it: the platform's
harness and scorer in a folder (here in this process, which loads the libraries once), every fold of
the development rows, then the one scoring of the sealed rows with its paired bootstrap; each result
read with its level, the family adjusted by Holm, the report written and the package assembled
with its checksums."""

from __future__ import annotations

import contextlib
import hashlib
import json
import runpy
import warnings
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")
pytest.importorskip("sklearn")

from logos_design import fill  # noqa: E402
from logos_design.check import sandbox_files  # noqa: E402
from logos_design.lifecycle import lock_hash  # noqa: E402
from logos_design.model import (  # noqa: E402
    ColumnFact,
    DataFacts,
    Decisions,
    Deviation,
    FamilyFacts,
    FamilyMember,
    HandedRule,
    QuestionFacts,
    Sealed,
)
from logos_design.runfn import source  # noqa: E402

from logos_execution import contents, package, report  # noqa: E402
from logos_execution.family import Member, after_reading, read_family  # noqa: E402
from logos_execution.label import Deviation as Departure  # noqa: E402
from logos_execution.label import label  # noqa: E402
from logos_execution.measured import CURVES, describe  # noqa: E402
from logos_execution.plan import pairs, run_plan  # noqa: E402
from logos_execution.results import read  # noqa: E402

DEV, SEALED = 360, 240
#: what each run's figures are drawn from, by (design, part), as Execution keeps them
SHOWN: dict[tuple[str, str], dict] = {}

pytestmark = pytest.mark.slow


def _protocols():
    data = DataFacts(
        handoff_schema_version="1.2", workspace_id="ws", data_version_id="dv",
        clean_version_id="cv", clean_sha256="a" * 64, rows=DEV + SEALED, outcome="y",
        outcome_kind="binary", positive_class="yes",
        columns=[ColumnFact(name="y", role="outcome"), *(ColumnFact(name=f"x{i}") for i in (1, 2))],
        constraints=[HandedRule(kind="sealed_part", columns=[])], readiness="confirmation",
        sealed=Sealed(method="random", rows=SEALED), looks=[], published=True,
    )  # fmt: skip
    family = FamilyFacts(
        key="fam-1",
        members=[
            FamilyMember(id=h, statement=f"{h}: a model beats the baseline", primary=True,
                         claim="predictive")
            for h in ("H1", "H2")
        ],
    )  # fmt: skip
    made = {}
    for h in ("H1", "H2"):
        question = QuestionFacts(
            object_id=f"q-{h}", version=1, status="approved", question_type="predict",
            text="Can x1 and x2 predict y better than the baseline?", looked="before",
            family=family, hypothesis={"id": h},
        )  # fmt: skip
        decisions = Decisions(
            level="confirmation", outcome="y", primary_metric="average_precision", sesoi=0.01,
            known_before="Only the column list.", sesoi_basis="practical",
            sesoi_source="The team acts on a gain of one point.",
        )  # fmt: skip
        # two recorded deviations keep the test quick: no inner search, two repeats of the folds
        quick = [
            Deviation(field="validation.tuning", standard_value="small_random_search",
                      value="none", reason="A test of Execution, not of the tuning: no search."),
            Deviation(field="validation.repeats", standard_value=5, value=2,
                      reason="A test of Execution: two repeats keep it within a minute."),
        ]  # fmt: skip
        made[f"D-{h}"] = fill(question, data, decisions, deviations=quick).protocol
    return made


def _table() -> pd.DataFrame:
    rng = np.random.default_rng(3)
    n = DEV + SEALED
    x1, x2 = rng.normal(size=n), rng.normal(size=n)
    # a relation a tree finds and a line misses: the forest should beat the logistic baseline
    signal = 2.5 * (x1 * x2 > 0) - 1.2
    y = np.where(rng.random(n) < 1 / (1 + np.exp(-signal)), "yes", "no")
    return pd.DataFrame({"x1": x1, "x2": x2, "y": y})


def _run(folder: Path, plan: dict, table: pd.DataFrame, run_source: str):
    folder.mkdir()
    for name, body in sandbox_files().items():
        (folder / name).write_bytes(body)
    (folder / "runfn.py").write_text(run_source)
    if plan.get("paired"):  # enough draws to read an interval; production draws more
        plan = {**plan, "paired": {**plan["paired"], "draws": 500}}
    (folder / "plan.json").write_text(json.dumps(plan))
    table.to_parquet(folder / "table.parquet")
    (folder / "curves.py").write_bytes(CURVES.read_bytes())
    (folder / "curves_plan.json").write_text(json.dumps({"min_rows": 10}))
    for script in ("harness.py", "score.py", "curves.py"):
        with contextlib.chdir(folder), warnings.catch_warnings():
            runpy.run_path(script, run_name="__main__")
    return (
        json.loads((folder / "facts.json").read_text()),
        json.loads((folder / "scores.json").read_text()),
        json.loads((folder / "curves.json").read_text()),
    )


@pytest.fixture(scope="module")
def family_run(tmp_path_factory):
    protocols = _protocols()
    table = _table()
    (one, code), *others = [(p, source(p)) for p in protocols.values()]
    members = []
    for part, rows, extra in (
        ("development", table.iloc[:DEV], {}),
        ("sealed", table, {"train_rows": DEV}),
    ):
        # the two designs differ by their hypothesis only: the same plan and code run once
        plan = run_plan(one, part, **extra)
        assert all(run_plan(p, part, **extra) == plan and c == code for p, c in others)
        facts, scores, curves = _run(
            tmp_path_factory.mktemp("run") / part, plan, rows.reset_index(drop=True), code
        )
        for design, protocol in protocols.items():
            member = protocol.question.hypothesis["id"]
            scored = table.iloc[DEV:] if part == "sealed" else table.iloc[:DEV]
            SHOWN[(design, part)] = {
                "rows": describe(protocol, scored, rows_total=DEV + SEALED, rows_sealed=SEALED,
                                 min_rows=10, part=part),
                "folds": scores["configs"],
                "curves": curves,
            }  # fmt: skip
            result = read(protocol, design=design, member=member, part=part, facts=facts,
                          scores=scores)  # fmt: skip
            members.append(Member(design=design, protocol=protocol, result=result,
                                  label=label(protocol, part)))  # fmt: skip
    return protocols, members


def test_each_design_runs_every_fold_then_scores_the_sealed_rows_once(family_run):
    protocols, members = family_run
    p = protocols["D-H1"]
    assert pairs(p) == [("C2", "C1"), ("C3", "C1")]
    dev = next(m for m in members if m.design == "D-H1" and m.result.part == "development")
    sealed = next(m for m in members if m.design == "D-H1" and m.result.part == "sealed")
    folds = (p.validation.folds or 0) * (p.validation.repeats or 1)
    assert [i.evidence.method for i in dev.result.items] == ["corrected_resampled_t"] * 2
    assert all(i.evidence.n == folds for i in dev.result.items)
    assert [i.evidence.method for i in sealed.result.items] == ["paired_bootstrap"] * 2
    assert sealed.result.rows == DEV + SEALED and not sealed.result.not_computed
    assert all(i.evidence.n == SEALED for i in sealed.result.items)
    assert dev.label.level == "exploration" and sealed.label.level == "confirmation"
    assert sealed.result.environment and sealed.result.hashes["harness.py"]


def test_the_family_is_read_together_and_the_forest_beats_the_baseline(family_run):
    _, members = family_run
    readings = read_family(members)
    confirmed = [r for r in readings if r.level == "confirmation"]
    assert len(confirmed) == 4  # two comparisons in each of two designs, on the sealed rows
    assert {r.decision.adjusted_by for r in confirmed} == {"holm"}
    assert all(len(r.decision.read_with) == 3 for r in confirmed)
    forest = next(r for r in confirmed if r.key == "D-H1/sealed/C2-C1")
    assert forest.decision.estimate > 0.05
    assert forest.decision.conclusion == "better_meaningful"
    leads = [r for r in readings if r.level == "exploration"]
    assert leads and all(r.decision.adjusted_by in ("holm", "none") for r in leads)
    assert all(len(r.decision.read_with) <= 1 for r in leads)  # within its own design only


def test_a_hypothesis_not_handed_on_still_counts_and_is_named(family_run):
    """H1 locked and H2 never planned: H1 is corrected for both, as its plan was locked."""
    protocols, members = family_run
    whole = {r.key: r for r in read_family(members)}
    alone = [r for r in read_family([m for m in members if m.design == "D-H1"])
             if r.level == "confirmation"]  # fmt: skip
    for r in alone:
        assert r.decision.adjusted_by == "holm" and "H2" in r.decision.read_with
        assert all(r.decision.p_adjusted[t] >= min(1.0, 2 * p) for t, p in r.decision.p.items()
                   if p == min(x.decision.p[t] for x in alone))  # fmt: skip
        assert r.decision.interval == whole[r.key].decision.interval
    said = [x["text"] for x in _limited("D-H1", protocols["D-H1"]) if x["source"] == "plan"]
    assert any("H2: a model beats the baseline" in t and "read once" in t for t in said)


def test_a_deviation_after_the_results_turns_the_confirmation_into_a_lead(family_run):
    _, members = family_run
    late = Departure(
        design="D-H1", what="Dropped x2 from the models", why="It looked noisy after the results.",
        after_results=True, changes_test=True, by="person:test", at="2026-12-13T10:00:00Z",
    )  # fmt: skip
    before = [r for r in read_family(members) if r.part == "sealed"]
    after = after_reading(before, [late])
    # its hypothesis alone comes down, and the other is still read with it
    assert {r.design: r.level for r in after} == {"D-H1": "exploration", "D-H2": "confirmation"}
    assert [r.decision for r in after] == [r.decision for r in before]
    assert label(members[0].protocol, "sealed", code_check="mismatch").level == "not_usable"


def test_the_package_names_every_product_by_hash_and_writes_the_report(family_run):
    protocols, members = family_run
    readings = read_family(members)
    products = [
        package.Product(stage="data", kind="data.handoff", title="Clean version 3",
                        sha256="a" * 64),
        package.Product(stage="question", kind="question.handed", title="Question handoff",
                        sha256="b" * 64, current_sha256="c" * 64),
        *(package.Product(stage="design", kind="design.protocol", title=d, sha256=lock_hash(p))
          for d, p in protocols.items()),
    ]  # fmt: skip
    text = report.render(
        held={"title": "Can x predict y?", "guidelines": ["TRIPOD+AI"]}, products=products,
        protocols=protocols, readings=readings, deviations=[], not_computed=[],
        conclusions={"H1": "The forest finds what the line misses."},
    )  # fmt: skip
    assert "Stale" in text and "Better by a meaningful amount" in text
    assert "TRIPOD+AI" in text and "(the researcher's own words)" in text
    # a design of models says how its sealed rows are scored; an estimate of groups would not
    assert "paired bootstrap interval" in text
    from logos_design.model import Config

    one = next(iter(protocols.values()))
    groups = one.model_copy(
        update={"matrix": [Config(id="E1", role="estimate", model="registered:risk_difference")]}
    )
    assert not report._models(groups) and report._models(one)
    results = json.dumps([r.model_dump(mode="json") for r in readings]).encode()
    files = package.assemble(
        title="Can x predict y?", description="A test package", created_at="2026-12-13",
        files={"report.md": text.encode(), "results.json": results}, products=products,
        actions=[package.Action(id="run-D-H1-sealed", name="D-H1 on the sealed rows",
                                reads=["#data-aaaaaaaaaaaaaaaa"], ran_with={"harness.py": "d" * 64},
                                made=["results.json"], ended_at="2026-12-13T10:00:00Z")],
    )  # fmt: skip
    sums = files["SHA256SUMS"].decode().splitlines()
    assert {line.split("  ")[1] for line in sums} == set(files) - {"SHA256SUMS"}
    crate = json.loads(files["ro-crate-metadata.json"])
    ids = {e["@id"] for e in crate["@graph"]}
    assert {"report.md", "results.json", "#run-D-H1-sealed"} <= ids
    assert package.stopped_at(products) == "design"


@pytest.mark.parametrize("second", ["passed", "mismatch", "not handed on"])
def test_the_package_checks_itself_without_logos(family_run, tmp_path, second):
    """The package's verify.py recomputes every tested reading from the frozen evidence and the
    locked rule, and a reading changed after the fact is caught."""
    from logos_execution import verify_package

    protocols, members = family_run
    if second == "not handed on":
        protocols = {"D-H1": protocols["D-H1"]}
        members = [m for m in members if m.design == "D-H1"]
    else:  # a hypothesis whose code check failed still counts in the family
        members = [
            m.model_copy(update={"label": label(m.protocol, m.result.part, code_check=second)})
            if m.design == "D-H2" else m for m in members
        ]  # fmt: skip
    readings = read_family(members)
    others = 2 if second == "not handed on" else 3  # a hypothesis with no plan is one test
    assert all(len(r.decision.read_with) == others for r in readings
               if r.level == "confirmation")  # fmt: skip
    files = {
        "readings.json": json.dumps([r.model_dump(mode="json") for r in readings]).encode(),
        **{f"protocols/{d}.json": json.dumps(p.model_dump(mode="json")).encode()
           for d, p in protocols.items()},
        **{f"results/{m.design}-{m.result.part}.json": json.dumps(
            m.result.model_dump(mode="json")).encode() for m in members},
    }  # fmt: skip
    built = package.assemble(title="t", description="d", created_at="2026-12-13", files=files,
                             products=[], actions=[])  # fmt: skip
    for name, body in built.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_bytes(body)
    lines, ok = verify_package.check(tmp_path)
    assert ok, lines
    assert any(line.startswith("match") and "conclusion" in line for line in lines)
    tested = next(r for r in readings if r.decision and r.decision.p)
    changed = [r.model_dump(mode="json") for r in readings]
    for r in changed:
        if r["key"] == tested.key:
            r["decision"]["conclusion"] = "better_meaningful" if tested.decision.conclusion != (
                "better_meaningful") else "inconclusive"  # fmt: skip
    (tmp_path / "readings.json").write_text(json.dumps(changed), encoding="utf-8")
    lines, ok = verify_package.check(tmp_path)
    assert not ok
    assert any(line.startswith("MISMATCH") and "readings.json" in line for line in lines)
    assert any(line.startswith("MISMATCH") and "conclusion" in line for line in lines)


def _limited(design, protocol):
    """The limitations of a package that holds this one plan."""
    work = contents.Work(protocols={design: protocol}, members={design: "H1"}, runs={}, readings=[])
    return contents.limitations(work, contents.Sources(), contents._reader(contents.Sources()))


def test_a_warning_locked_with_the_plan_stays_with_its_result(family_run):
    """What the plan already said limits a result (a dry run's warning, a design too weak for its
    margin, an analysis planned and not run, a departure from the standard) is printed with it."""
    from logos_design.model import Deviation as Locked
    from logos_design.model import Diagnosis, DryRun, Fork, LeakItem

    protocols, members = family_run
    design, protocol = next(iter(protocols.items()))
    warned = protocol.model_copy(update={
        "dry_run": DryRun(
            plan_hash="a" * 64, run_function_sha256="b" * 64, status="passed", rows=100,
            leakage=[LeakItem(
                code="L1.4", text="No row of the scoring fold is a copy of a training row.",
                status="warn", detail="12 scoring rows repeat a training row.")]),
        "diagnosis": Diagnosis(method="twin_folds", power_at_sesoi=0.04, note="weak"),
        "forks": [Fork(id="no_tuning", name="no tuning", change="Library defaults.",
                       why="Another way.", source="standard")],
        "deviations": [Locked(field="validation.tuning", standard_value="small_random_search",
                                 value="none", reason="A short test of the flow, on purpose.")],
    })  # fmt: skip
    readings = read_family(members)
    text = report.render(
        held={"title": "t", "limitations": _limited(design, warned)}, products=[],
        protocols={design: warned}, readings=readings, deviations=[], conclusions={},
        not_computed=[],
    )  # fmt: skip
    assert "locked with the plan before any result" in text and "small_random_search" in text
    assert "if it is there: 4%" in text and "12 scoring rows repeat" in text


@pytest.mark.parametrize(
    ("method", "low", "source", "displayed"),
    [
        ("analytic", None, "From group sizes and outcome spread.", "58%"),
        ("twin_folds", 0.23, "From shuffled-outcome folds.", "58% (23% if the"),
    ],
)
def test_the_report_keeps_the_planning_diagnosis_method_and_power_band(
    method, low, source, displayed
):
    from logos_design.model import Diagnosis

    protocol = _protocols()["D-H1"]
    planned = protocol.model_copy(update={"diagnosis": Diagnosis(
        method=method, power_at_sesoi=0.58, power_at_sesoi_low=low, note=source,
    )})  # fmt: skip
    diagnostic = next(
        report._limit(x) for x in _limited("D-H1", planned) if x["source"] == "diagnosis"
    )
    assert f"if it is there: {displayed}" in diagnostic
    assert source in diagnostic


def test_the_forks_a_design_locked_run_beside_it_and_say_whether_the_conclusion_holds(
    family_run, tmp_path
):
    """The recheck on unseen seeds runs through the same harness with seeds development never
    used; the Bayesian correlated t is read from the main folds; no tuning is the main analysis
    when nothing is tuned. Each is read by the locked rule, unadjusted, beside the main one."""
    from logos_execution.forks import SEED_SHIFT, plan_of, read_forks, variants

    protocols, members = family_run
    p = protocols["D-H1"]
    kinds = {v.id: v.kind for v in variants(p)}
    assert kinds["unseen_seeds_recheck"] == "run" and kinds["no_tuning"] == "same"
    readings = read_family(members)
    main = {r.key.rsplit("/", 1)[1]: r.decision.conclusion for r in readings
            if r.design == "D-H1" and r.part == "sealed"}  # fmt: skip
    recheck = next(v for v in variants(p) if v.id == "unseen_seeds_recheck")
    plan = plan_of(p, recheck, run_plan(p, "sealed", train_rows=DEV))
    assert plan["seed_base"] == run_plan(p, "sealed", train_rows=DEV)["seed_base"] + SEED_SHIFT
    table = _table()
    facts, scores, _ = _run(tmp_path / "recheck", plan, table, source(p))
    same = read(p, design="D-H1", member="H1", part="sealed", facts=facts, scores=scores)
    sealed = next(m for m in members if m.design == "D-H1" and m.result.part == "sealed")

    def rechecks(got):
        found = read_forks(p, design="D-H1", member="H1", part="sealed", main=sealed.result,
                           main_conclusions=main, runs={"unseen_seeds_recheck": got},
                           alpha=0.05)  # fmt: skip
        return [f for f in found if f.fork == "unseen_seeds_recheck" and f.key]

    # a seed that changes no model repeats the main analysis: that is no check of it
    for f in rechecks(same):
        unchanged = f.decision.estimate == next(
            i.evidence.estimate for i in sealed.result.items if i.key == f.key
        )
        assert (f.holds is None) == unchanged and bool(f.why) == unchanged
    got = same.model_copy(update={"items": [
        i.model_copy(update={"evidence": i.evidence.model_copy(
            update={"estimate": i.evidence.estimate + 1e-6})})
        for i in same.items]})  # fmt: skip
    rechecked = rechecks(got)
    assert len(rechecked) == 2 and all(f.holds is not None for f in rechecked)
    assert all(f.decision.adjusted_by == "none" for f in rechecked)
    # the forest's gain is large: it holds on seeds never used
    forest = [f for f in rechecked if "forest" in f.item]
    assert forest and all(f.holds for f in forest), [(f.item, f.main) for f in rechecked]
    dev = next(m for m in members if m.design == "D-H1" and m.result.part == "development")
    # a predict design plans no Bayesian t; one that does reads it from the main folds
    from logos_design.model import Fork

    with_bayes = p.model_copy(update={"forks": [*p.forks, Fork(
        id="bayesian_correlated_t", name="bayesian correlated t", change="Benavoli et al.",
        why="Beside the main analysis.", source="standard")]})  # fmt: skip
    bayes = read_forks(with_bayes, design="D-H1", member="H1", part="development",
                       main=dev.result, main_conclusions={}, runs={}, alpha=0.05)  # fmt: skip
    posterior = next(f for f in bayes if f.fork == "bayesian_correlated_t" and f.key)
    assert abs(sum(posterior.posterior.values()) - 1) < 1e-9
    same = next(f for f in bayes if f.fork == "no_tuning")
    assert same.kind == "same" and same.why


def _contents(family_run, question=None, sources=None, **more):
    from logos_execution.results import Result

    protocols, members = family_run
    work = contents.Work(
        protocols=protocols,
        members={d: p.question.hypothesis["id"] for d, p in protocols.items()},
        runs={
            (m.design, m.result.part): contents.Run(
                Result.model_validate(m.result.model_dump()), SHOWN[(m.design, m.result.part)]
            )
            for m in members
        },
        readings=read_family(members),
        **more,
    )
    sources = sources or contents.Sources(
        question=question, question_why=None if question else "typed_in", data_why="not_published"
    )
    return contents.build(work, sources, title="Can x predict y?", trace={})


def test_the_contents_deliver_each_figure_the_plan_promised_or_say_why(family_run):
    found = _contents(family_run)
    promised = {(f.key, d) for d, p in family_run[0].items() for f in p.figures}
    assert {(x["key"], x["design"]) for x in found["figures"]} == promised
    for x in found["figures"] + found["tables"]:
        assert x["state"] == "delivered" or x["why"], x["id"]
    by_key = {x["key"]: x for x in found["figures"] if x["design"] == "D-H1"}
    # the curves were computed beside the scores, from the predictions, for every model
    assert by_key["pr_curve"]["state"] == "delivered"
    assert {r["config"] for r in by_key["pr_curve"]["rows"]} == {"C1", "C2", "C3"}
    assert {r["part"] for r in by_key["pr_curve"]["rows"]} == {"development", "sealed"}
    assert by_key["calibration"]["state"] == "delivered"
    effect = by_key["effect"]
    assert {r["kind"] for r in effect["references"]} >= {"zero", "smallest_difference"}
    assert all(r["low"] <= r["estimate"] <= r["high"] for r in effect["rows"])
    flow = next(x for x in found["figures"] if x["key"] == "flow" and x["design"] == "D-H1")
    sealed = [r for r in flow["rows"] if r["part"] == "sealed"]
    assert sealed[0]["rows"] == DEV + SEALED and sealed[-1]["rows"] == SEALED
    # every promise is in the ledger, and none is left without a state
    assert {p["state"] for p in found["promises"]} <= {
        "delivered",
        "not_delivered",
        "not_applicable",
    }
    assert found["question"] == {"state": "not_delivered", "why": "typed_in"}
    assert found["data"]["state"] == "not_delivered"
    files = contents.exported(found)
    assert "contents.json" in files
    assert any(name.startswith("figures/D-H1/") for name in files)


def test_the_contents_carry_the_question_workspace_without_its_ids(family_run):
    doc = {
        "question": {"id": "q-1", "text": "Does x predict y?", "family": "predict"},
        "hypotheses": [{"id": "hyp-1", "statement": "A forest beats the line (look-464f60ad30585c11)",  # noqa: E501
                        "chain": {"theory_grounds": ["sourcecard-fdf532abbcd31135"]}}],
        "evidence": {
            "cards": [{"id": "sourcecard-fdf532abbcd31135", "title": "Trees and lines",
                       "included": True, "quote": "Trees find it.", "quote_checked": True,
                       "reason": "Same task as sourcecard-fdf532abbcd31135."}],
            "gaps": [{"id": "gap-1", "text": "No study on y", "cards":
                      ["sourcecard-fdf532abbcd31135"]}],
        },
    }  # fmt: skip
    q = _contents(family_run, doc)["question"]
    assert q["hypotheses"][0]["statement"] == "A forest beats the line"
    assert q["hypotheses"][0]["grounds"] == ["paper 1"]
    assert q["papers"][0]["why"] == "Same task as paper 1."
    assert q["gaps"][0]["papers"] == ["paper 1"]
    assert "sourcecard-" not in json.dumps(q) and "look-" not in json.dumps(q)


def test_the_contents_carry_the_persons_own_words_and_their_size_with_its_unit(family_run):
    words = "I run a diamond shop.\nIs a video worth filming (look-464f60ad30585c11)?"
    size = {"value": 250.0, "metric": "USD per stone", "source": "It costs me about 250"}
    doc = {"question": {"id": "q", "text": "?"}, "hypotheses": [{"id": "h", "sesoi": size}]}
    kept = [{"workspace": "data", "what": "problem", "text": words, "record": 12}]
    found = _contents(family_run, sources=contents.Sources(question=doc, person=kept))
    assert found["person"] == kept
    assert found["question"]["hypotheses"][0]["smallest_difference"] == size


def test_a_conclusion_stays_as_written_and_the_ids_in_it_are_named_beside(family_run):
    doc = {"question": {"id": "q", "text": "?"}, "hypotheses": [{"id": "hyp-1"}, {"id": "hyp-12"}]}
    said = {"H1": "As hyp-12 says, video pays."}
    found = _contents(family_run, sources=contents.Sources(question=doc), conclusions=said)
    assert found["conclusions"] == said
    assert found["named_in_conclusions"] == {"H1": {"hyp-12": "hypothesis 2"}}


def test_the_contents_carry_the_text_of_a_cleaning_step_written_as_code(family_run):
    code = "def step(df):\n    return df[df['x'] > 0]\n"
    step = {
        "kind": "code",
        "columns": ["x"],
        "reason": "drop the zero widths",
        "params": {"code": code, "code_sha256": hashlib.sha256(code.encode()).hexdigest()},
    }
    sources = contents.Sources(question_why="typed_in", data={}, recipe=[step])  # fmt: skip
    (listed,) = _contents(family_run, sources=sources)["data"]["cleaning"]
    assert listed["params"] == step["params"]

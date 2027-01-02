"""What the writer of a paper on several studies is given: one review of prior work, the results
the text may need, what the locked secondary analyses show, and the locked plans themselves. The
record is that of the joint paper of 25 December 2026 (three data sets, one shared design)."""

import gzip
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

from logos_contract import PLATFORM_EXPERIMENT_RESULT
from logos_contract.artifacts import ExperimentResultPackage
from logos_contract.artifacts.locked_plans import PLATFORM_LOCKED_PLANS

from logos_writing import studies
from logos_writing.evidence import EXPLORED_WHY, build_evidence, explored_why, secondary_obligations
from logos_writing.free import leads_of
from logos_writing.journal import GENERIC, with_review_in_introduction
from logos_writing.package import supplement
from logos_writing.paper import Frame
from logos_writing.steps.axis import seed
from logos_writing.steps.common import (
    base_profile,
    left_to_supplement,
    locked_plans_of,
    writing_ledger,
)

HERE = Path(__file__).parent / "fixtures"
PKG = ExperimentResultPackage.model_validate(
    json.loads(gzip.decompress((HERE / "joint_erp.json.gz").read_bytes()))
)
EVIDENCE = build_evidence(PKG)
SEEDS = {s.statement_id: s for s in seed(EVIDENCE, [])}
FRAME = Frame(EVIDENCE, GENERIC, [], set(), set(), SEEDS, cards=True)


def _ctx(tmp_path, pkg=None, plans=None, **settings):
    files = {}
    if pkg is not None:
        files[PLATFORM_EXPERIMENT_RESULT] = tmp_path / "erp.json"
        files[PLATFORM_EXPERIMENT_RESULT].write_text(pkg, encoding="utf-8")
    if plans is not None:
        files[PLATFORM_LOCKED_PLANS] = tmp_path / "plans.json"
        files[PLATFORM_LOCKED_PLANS].write_text(json.dumps({"plans": plans}), encoding="utf-8")
    return SimpleNamespace(
        exists=lambda *_: False,
        input=lambda schema: (
            SimpleNamespace(path=str(files[schema]), name=files[schema].name, sha256="")
            if schema in files
            else None
        ),
        settings=SimpleNamespace(
            **{"journal_profile": "generic", "review_in_introduction": "joint", **settings}
        ),
    )


def test_the_introduction_takes_the_words_and_the_guidance_of_related_work():
    joined = with_review_in_introduction(GENERIC)
    before, taken = GENERIC.section("introduction"), GENERIC.section("related_work")
    after = joined.section("introduction")
    assert joined.section("related_work") is None and joined.review_in_introduction
    assert after.words[1] == before.words[1] + taken.words[1]
    assert before.guidance in after.guidance and taken.guidance in after.guidance
    others = [s.section_id for s in GENERIC.sections if s.section_id != "related_work"]
    assert [s.section_id for s in joined.sections] == others
    # a profile that has no such section stays as it is
    assert with_review_in_introduction(joined) is joined


def test_only_a_paper_on_several_studies_reviews_prior_work_in_its_introduction(tmp_path):
    several = PKG.model_dump_json(by_alias=True)
    assert base_profile(_ctx(tmp_path, several)).section("related_work") is None
    kept = base_profile(_ctx(tmp_path, several, review_in_introduction="never"))
    assert kept.section("related_work") is not None
    assert base_profile(_ctx(tmp_path)) is GENERIC


def test_the_writer_is_not_given_what_only_the_supplement_tells():
    left = left_to_supplement(FRAME)
    given, whole = len(writing_ledger(FRAME)), len(EVIDENCE.ledger)
    assert left and given < whole / 2
    # a planned secondary analysis is never left out, nor is an estimate with an interval
    planned = {a.analysis_id for a in PKG.protocol.specification.analyses if a.secondary}
    for d in PKG.results.descriptives:
        if d.analysis_id in planned or studies.with_interval(d):
            assert d.descriptive_id not in left, d.descriptive_id
    # nothing is taken out of the record: the supplement still prints every one of them
    assert left <= set(EVIDENCE.ledger)


def test_an_exploratory_lead_is_given_only_where_a_statement_carries_it():
    assert len(leads_of(FRAME)) < 30


def test_each_question_the_plans_share_is_owed_once_with_every_study():
    owed = {o.obligation_id: o for o in secondary_obligations(PKG)}
    letters = {s.study_id for s in PKG.studies}
    shared = [o for o in owed.values() if len({k[0][:3][-1] for k in o.requires}) == len(letters)]
    assert len(shared) >= 4
    assert len(owed) == len(studies.same_question(
        a for a in PKG.protocol.specification.analyses if a.secondary
    ))  # fmt: skip


def test_the_misfit_of_the_tested_form_is_owed_before_what_the_other_form_leaves():
    """An outside review: no sentence said that the straight-line model fits two of the three
    data sets poorly, though the record holds both scores."""
    curved = next(o for o in secondary_obligations(PKG) if "in another form" in o.what)
    assert "how well the tested form fits those data" in curved.what
    for s in PKG.studies:
        assert f"D-LR-NONE-sealed-{s.study_id}" in curved.what
    own = [r for r in curved.requires if all(not studies.with_interval(d) for d in _rows(r))]
    assert len(own) == len(PKG.studies)
    # an analysis that keeps the tested form owes no such sentence
    assert sum("in another form" in o.what for o in secondary_obligations(PKG)) == 1


def _rows(ids):
    held = {d.descriptive_id: d for d in PKG.results.descriptives}
    return [held[i] for i in ids]


def test_what_the_added_analyses_say_of_why_is_owed_as_exploratory():
    (owed,) = explored_why(PKG)
    assert owed.obligation_id == EXPLORED_WHY and "as exploratory" in owed.what
    assert all(studies.with_interval(d) for r in owed.requires for d in _rows(r))
    assert f"N-{EXPLORED_WHY}" in SEEDS


def _plan(study, hypothesis, body, digest=None):
    return {
        "study": study,
        "hypothesis": hypothesis,
        "sha256": digest or hashlib.sha256(body.encode()).hexdigest(),
        "body": body,
    }


def test_the_package_holds_each_locked_plan_byte_for_byte(tmp_path):
    body = '{"margin": 0.004,\n "treatment": "SMOTE \u2212 plain"}\n'
    plans = [
        _plan("Pen Digits", "H1b", body),
        _plan("Pen Digits", "H2b", body, digest="0" * 64),
    ]
    files = locked_plans_of(_ctx(tmp_path, plans=plans))
    assert files["plans/pen-digits-h1b.json"] == body.encode()
    # a file that is not the one its digest is of is no locked plan
    assert "plans/pen-digits-h2b.json" not in files
    digest = hashlib.sha256(body.encode()).hexdigest()
    assert files["plans/SHA256SUMS"].decode() == f"{digest}  pen-digits-h1b.json\n"
    assert locked_plans_of(_ctx(tmp_path)) == {}
    text = supplement.supplementary(EVIDENCE, plans=files)
    s4 = text.split("Supplementary Table S4", 1)[1].split("## Supplementary Table S5", 1)[0]
    assert f"| plans/pen-digits-h1b.json | {digest} |" in s4
    assert "as it was locked" not in text
    assert "plans/" not in supplement.supplementary(EVIDENCE)


def test_a_fault_the_abstract_makes_with_the_rest_is_told_while_it_can_be_mended(monkeypatch):
    """The joint paper's revised abstract answered seven remarks and was dropped whole for one
    value it printed in another form than the body, which its writer was never told of."""
    from logos_writing.paper import Paper
    from logos_writing.steps import revision

    title, keywords = "A title long enough", ["one", "two", "three"]
    paper = Paper(
        title=title, abstract="Old words.", keywords=keywords, sections=[], back_matter=[]
    )
    asked = []

    def ask(ctx, name, *, check, schema, task, **_):
        first = schema(title="Another long title", abstract="A broken line.", responses=[])
        asked.append(check(first, False))
        return schema(title="Another long title", abstract="A sound line.", responses=[]), []

    monkeypatch.setattr(revision, "ask", ask)
    monkeypatch.setattr(revision, "front_problems", lambda front, frame: [])
    monkeypatch.setattr(revision, "front_left_out", lambda *a: [])
    monkeypatch.setattr(revision, "_responses", lambda *a: [])
    monkeypatch.setattr(revision, "writing_ledger", lambda frame: [])
    monkeypatch.setattr(revision, "brief", lambda *a: {})
    monkeypatch.setattr(revision, "case_of", lambda ctx: None)
    monkeypatch.setattr(
        revision,
        "broken_form",
        lambda before, after, faults: "one value, two forms" if "broken" in after.abstract else "",
    )
    mine = [{"comment_id": "1", "locator": "abstract", "issue": "x"}]
    done, _, _, left = revision.revise_front(None, paper, mine, FRAME, 1, lambda p: [])
    assert asked == [["one value, two forms"]]
    # no issue names the title, so it stays; the mended abstract is taken
    assert (done.title, done.abstract, left) == (title, "A sound line.", [])


def test_the_checker_reads_of_the_explored_notes_what_the_writer_is_given():
    from logos_writing.verify import values_of

    note = SEEDS[f"N-{EXPLORED_WHY}"]
    held = {d.descriptive_id: d for d in PKG.results.descriptives}
    mine = [held[k] for k in values_of(note, FRAME) if k in held]
    assert mine and all(studies.with_interval(d) for d in mine)
    # a secondary analysis the plan locked keeps every value it found, with an interval or not
    planned = next(s for i, s in SEEDS.items() if i == "N-P1a")
    given = {k for k in values_of(planned, FRAME) if k in held}
    assert given == {
        d.descriptive_id for d in held.values() if d.analysis_id in planned.analysis_ids
    }


def test_a_margin_every_plan_shares_is_told_with_each_plan_s_word_for_its_rows():
    """The first plan's words alone gave all three data sets "a random positive animal"."""
    from logos_writing.verbalize_studies import _margins

    said = next(x for x in _margins(PKG, []) if x.startswith("The margin of H3"))
    assert "a random positive animal, drawing or image" in said
    # two words apart are two reasons, never one
    assert studies.in_one_text(["a red car", "a blue bus"], a_word=True) is None
    assert studies.in_one_text(["a red car", "a blue car"]) is None

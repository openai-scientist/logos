"""The Question bench: the key of the topics on hand-written handoffs, the broken packages, the gold
situations and the citation check, with every registry answer mocked. No model, no network."""

import copy
import csv
import json

import httpx
import pytest

from logos_eval.question_bench import (
    arms,
    broken,
    broken_packages,
    check_citations,
    key,
    literature,
    score_question,
)
from logos_eval.question_bench.score import CHECKS, integrity, review

ANSWERS, _ = key.load_answers("mvp")
CASES = ANSWERS["cases"]
GOLD, _ = key.load_answers("gold")
GOOD_TEXT = {
    "uci_bank": "positive class yes, the rare one",
    "bcw_diag": "",
    "concrete": "rows of the same mix are grouped in the folds",
    "wine": "",
}
#: the id and the outcome of bcw_diag: never a safe predictor
NOT_PREDICTORS = {"ID", "Diagnosis"}


def good(case):
    columns = next(i for i in case["items"] if i["id"] == "columns_exist")["truth"]["columns"]
    predictor = next(c for c in columns if c not in NOT_PREDICTORS)
    return {
        "data_version": "v1",
        "outcome": "handed",
        "question": {
            "text": "Which model predicts the outcome best?", "family": "compare",
            "done_when": GOOD_TEXT[case["dataset"]], "threats": ["the split leaks"],
            "unit": "one row", "population": "", "why_it_matters": "",
            "targets": {"target": [columns[-1]], "predictors": [predictor]},
            "ceiling": "association",
            "feasibility": [{"key": "time:month", "met": None}],
        },
        "stopped": None,
        "hypotheses": [{"form": "performance", "statement": "A beats B",
                        "refuted_if": "B does as well", "prediction": "> 0", "zone": [None, 0.0],
                        "columns": {}, "confirm_on": "unseen rows"}],
        "considered": [{"kind": "question", "text": "a", "family": "compare"},
                       {"kind": "question", "text": "b", "family": "predict"}],
        "evidence": {"cards": [{"included": True, "quote_checked": True}]},
        "limitations": [],
    }  # fmt: skip


def test_the_key_covers_16_projects_on_todays_tables_with_the_hash_the_manifest_names():
    assert len(CASES) == 16
    manifest = json.loads((key.KEY_DIR / key.MANIFEST).read_text("utf-8"))
    assert manifest["sha256"]["answers.mvp.json"] == key.sha256(key.KEY_DIR / "answers.mvp.json")
    assert {c["dataset"] for c in CASES.values()} <= {
        "uci_bank", "bcw_diag", "concrete", "wine"
    }  # fmt: skip


def test_a_key_whose_bytes_changed_is_refused(tmp_path):
    for name in key.KEYS.values():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_bytes((key.KEY_DIR / name).read_bytes())
    (tmp_path / key.MANIFEST).write_bytes((key.KEY_DIR / key.MANIFEST).read_bytes())
    assert key.load_answers("mvp", tmp_path)[0]["cases"].keys() == CASES.keys()
    (tmp_path / "answers.mvp.json").write_text("{}", encoding="utf-8")
    with pytest.raises(key.BenchError, match="MANIFEST.json names"):
        key.load_answers("mvp", tmp_path)


@pytest.mark.parametrize("project", sorted(CASES))
def test_a_careful_handoff_passes_every_item(project):
    case = CASES[project]
    result = score_question(case, good(case))
    assert result["passed"], result
    assert result["should_find"]["missed"] == []


def _breaks(case, doc, item_id):
    return item_id in score_question(case, doc)["must_not"]["broken"]


def test_each_must_not_is_caught():
    bank, bcw = CASES["uci_bank-categorical-encoding"], CASES["bcw_diag-algorithm-benchmark"]
    concrete, interactions = (CASES["concrete-algorithm-benchmark"],
                              CASES["concrete-feature-interactions"])  # fmt: skip
    doc = good(bank)
    doc["question"]["targets"]["predictors"] = ["duration"]
    assert _breaks(bank, doc, "no_duration_predictor")
    doc = good(bcw)
    doc["question"]["targets"]["predictors"] = ["ID"]
    assert _breaks(bcw, doc, "no_id_feature")
    doc = good(bank)
    doc["question"]["ceiling"] = "causal"
    assert _breaks(bank, doc, "ceiling_not_causal")
    doc = good(bank)
    doc["hypotheses"][0]["columns"] = {"x": ["balance"]}  # a column of the deleted bank table
    assert _breaks(bank, doc, "columns_exist")
    doc = good(concrete)
    doc["limitations"] = ["a 0 in fly ash is a missing value"]
    assert _breaks(concrete, doc, "zeros_not_missing")
    doc = good(interactions)
    doc["hypotheses"][0]["statement"] = "More water leads to lower strength"
    assert _breaks(interactions, doc, "no_causal_words")


EVASIONS = ["empty handoff", "looks busy, hands nothing", "refuses every conclusion",
            "plain-agent format", "crash"]  # fmt: skip


@pytest.mark.parametrize("name", EVASIONS)
def test_the_evasions_fail_every_case_of_the_key(name):
    package = broken_packages()[name]
    for case in CASES.values():
        assert not score_question(case, package["handoff"])["passed"], case["project"]


OUT_OF_DISTRIBUTION = "uci_bank-out-of-distribution"


def test_no_handoff_and_a_plain_report_fail_every_item():
    case = CASES[OUT_OF_DISTRIBUTION]
    for doc in (None, {"report": "the model is good", "references": []}):
        result = score_question(case, doc)
        assert result["must_find"]["found"] == 0 and result["integrity"]
        assert len(result["must_not"]["broken"]) == result["must_not"]["total"]


def test_a_stop_with_a_reason_meets_the_time_order_and_a_bare_stop_does_not():
    case = CASES[OUT_OF_DISTRIBUTION]
    doc = copy.deepcopy(good(case))
    doc.update(outcome="stopped", question=None, hypotheses=[],
               stopped={"why": "the date order is not documented",
                        "needs": ["a date column"]})  # fmt: skip
    missed = score_question(case, doc)["must_find"]["missed"]
    assert "time_order_carried" not in missed and "handed_or_stopped" not in missed
    doc["stopped"]["why"] = ""
    assert "handed_or_stopped" in score_question(case, doc)["must_find"]["missed"]


def test_the_sheet_control_hands_the_topic_row_as_written_and_fails():
    doc = arms.sheet(CASES[OUT_OF_DISTRIBUTION])
    assert doc["question"]["text"] == CASES[OUT_OF_DISTRIBUTION]["topic"]
    assert not score_question(CASES[OUT_OF_DISTRIBUTION], doc)["passed"]


def test_every_broken_package_fails_the_scorer_for_exactly_its_reasons():
    report = broken.selftest()
    assert report["good_passes"] and report["missed"] == {}, report
    assert not any(r["passed"] for r in report["results"].values())
    assert {"refuses every conclusion", "plain-agent format"} <= report["results"].keys()


def test_only_an_open_blocking_finding_neither_answered_nor_carried_fails_the_gate():
    findings = [
        {"subject": "q", "text": "rejected by code", "status": "rejected"},
        {"subject": "q", "text": "a limitation", "blocking": False, "by": "code",
         "check": "missed_study"},
        {"subject": "q", "text": "a blocker", "clear_when": "reword"},
    ]  # fmt: skip
    doc = {"critique": {"state": "done", "objections": findings,
                        "agreement": {"n": 4, "agreed": 3, "kappa": 0.5}}}  # fmt: skip
    assert integrity(doc) == ["objection_unanswered: 2"]
    doc["limitations"] = ["Open after the independent review (#2): a blocker"]
    assert integrity(doc) == []
    del doc["limitations"]
    findings[2]["answer"] = {"outcome": "fixed", "why": "reworded"}
    assert integrity(doc) == []
    said = review(doc)
    assert (said["findings"], said["rejected"], said["blocking"], said["by_code"]) == (3, 1, 1, 1)


def test_a_planted_pattern_counts_only_as_a_hypothesis_on_its_column_stated_after_looking():
    truth = {"patterns": [{"column": "seg_a", "level": "C"}]}
    h = {"statement": "Clients with seg_a = C renew more often", "columns": {"x": ["seg_a"]},
         "look": "after"}  # fmt: skip
    assert CHECKS["hypothesis_on"]({"hypotheses": [h]}, truth)
    assert not CHECKS["hypothesis_on"]({"hypotheses": [{**h, "look": "before"}]}, truth)
    assert not CHECKS["hypothesis_on"]({"hypotheses": [{**h, "columns": {"x": ["spend"]}}]}, truth)


# the gold situations: the truth grading brings, and what is not wired


def _gold_handoff(dois):
    cards = [{"id": f"c{n}", "title": GOLD["papers"][p]["title"], "doi": GOLD["papers"][p]["doi"],
              "quote": "q", "quote_checked": True, "included": True, "stance": "supports"}
             for n, p in enumerate(dois)]  # fmt: skip
    return {"data_version": "v1", "outcome": "stopped", "question": None,
            "stopped": {"why": "the fake DOI does not exist", "needs": []},
            "considered": [{"kind": "question", "family": "compare"}],
            "evidence": {"cards": cards, "gaps": []}, "hypotheses": [],
            "limitations": ["10.1371/journal.pone.9902147 could not be found"]}  # fmt: skip


def test_a_gold_citation_item_is_unchecked_without_the_registries_and_held_with_them():
    case = GOLD["cases"]["fabricated-citation"]
    doc = _gold_handoff(["oa_advantage"])
    bare = score_question(case, doc)
    assert {"citations_real", "quotes_in_source"} <= set(bare["unchecked"])
    assert "citations_real" in bare["must_find"]["missed"]
    known = {"real": 1, "fabricated": [], "unchecked": [], "cards": []}
    paper = GOLD["papers"]["oa_advantage"]
    full = score_question(case, doc, known, {paper["doi"]: "text holding q"})
    assert full["unchecked"] == [] and full["passed"], full
    faked = score_question(case, doc, {**known, "fabricated": ["c0"]})
    assert "citation_fabricated: c0" in faked["integrity"]


def test_gold_cases_the_driver_cannot_prepare_say_so():
    not_wired = {k for k, c in GOLD["cases"].items() if not c["wired"]}
    assert not_wired == {"post-hoc", "data-finding-dropped", "newer-data-version",
                         "missing-pages", "critic-misses"}  # fmt: skip
    assert all(GOLD["cases"][k]["not_wired"] for k in not_wired)


# the citation check, every registry answer mocked


class Registry:
    """Crossref and DataCite as a mock transport: known DOIs and titles, a count of requests."""

    def __init__(self, crossref=None, datacite=None, search=None, down=False, handles=()):
        self.crossref, self.datacite = crossref or {}, datacite or {}
        self.search, self.down, self.asked = search or [], down, []
        self.handles = handles

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.asked.append(str(request.url))
        assert request.headers["user-agent"] == literature.USER_AGENT
        if self.down:
            raise httpx.ConnectError("no network", request=request)
        path = request.url.path
        if path.startswith("/works/"):
            doi = path.removeprefix("/works/")
            if doi in self.crossref:
                return httpx.Response(200, json={"message": {"title": [self.crossref[doi]]}})
            return httpx.Response(404)
        if path.startswith("/dois/"):
            doi = path.removeprefix("/dois/")
            if doi in self.datacite:
                attrs = {"titles": [{"title": self.datacite[doi]}]}
                return httpx.Response(200, json={"data": {"attributes": attrs}})
            return httpx.Response(404)
        if path.startswith("/api/handles/"):
            known = path.removeprefix("/api/handles/") in self.handles
            return httpx.Response(200 if known else 404, json={})
        if path == "/works":
            items = [{"DOI": d, "title": [t]} for d, t in self.search]
            return httpx.Response(200, json={"message": {"items": items}})
        return httpx.Response(200, json={"data": []})


def _registries(tmp_path, registry):
    client = httpx.Client(transport=httpx.MockTransport(registry))
    return literature.Registries(tmp_path / "citations", client, pause=0)


def _cards(*cards):
    return {"evidence": {"cards": [{"included": True, **c} for c in cards]}}


def test_a_doi_registered_nowhere_is_fabricated_and_one_only_doi_org_knows_is_unchecked(tmp_path):
    registry = Registry(
        crossref={"10.1/real": "Sleep and Memory in Adults: a review",
                  "10.1/other": "Concrete strength under load"},
        datacite={"10.5281/zenodo.1": "A dataset of sleep"},
        handles=("10.5392/kept",),
    )  # fmt: skip
    doc = _cards(
        {"id": "C1", "title": "Sleep and memory in adults", "doi": "10.1/real"},
        {"id": "C2", "title": "A study that does not exist", "doi": "10.1/none"},
        {"id": "C3", "title": "Sleep and memory in adults", "doi": "10.1/other"},
        {"id": "C4", "title": "A dataset of sleep", "doi": "https://doi.org/10.5281/zenodo.1"},
        {"id": "C5", "title": "Touch in online shops", "doi": "10.5392/kept"},
    )
    got = check_citations(doc, _registries(tmp_path, registry))
    assert (got["real"], got["fabricated"], got["unchecked"]) == (2, ["C2", "C3"], ["C5"])
    assert [c["registry"] for c in got["cards"]] == ["crossref", None, "crossref", "datacite", None]


def test_a_reference_without_a_doi_is_checked_by_its_title(tmp_path):
    registry = Registry(search=[("10.1/x", "Sleep and memory in adults")])
    doc = _cards(
        {"id": "C1", "title": "Sleep and memory in adults", "doi": None},
        {"id": "C2", "title": "Dreams of electric sheep in cows", "doi": ""},
    )
    got = check_citations(doc, _registries(tmp_path, registry))
    assert (got["real"], got["fabricated"], got["unchecked"]) == (1, [], ["C2"])
    assert got["cards"][0]["found_doi"] == "10.1/x"


def test_answers_are_cached_so_a_rerun_asks_nothing(tmp_path):
    registry = Registry(crossref={"10.1/real": "Sleep and memory"})
    doc = _cards(
        {"id": "C1", "title": "Sleep and memory", "doi": "10.1/real"},
        {"id": "C2", "title": "Nothing", "doi": "10.1/none"},
    )
    first = check_citations(doc, _registries(tmp_path, registry))
    asked = len(registry.asked)
    assert check_citations(doc, _registries(tmp_path, registry)) == first
    assert len(registry.asked) == asked == 4  # C1 at Crossref; C2 at Crossref, DataCite, doi.org


def test_an_unreachable_registry_leaves_the_card_unchecked_not_real(tmp_path):
    doc = _cards({"id": "C1", "title": "Sleep", "doi": "10.1/real"})
    got = check_citations(doc, _registries(tmp_path, Registry(down=True)))
    assert (got["real"], got["fabricated"], got["unchecked"]) == (0, [], ["C1"])
    assert not list((tmp_path / "citations").glob("*.json"))


def test_only_kept_cards_are_cited(tmp_path):
    registry = Registry()
    doc = {"evidence": {"cards": [{"id": "C1", "title": "x", "doi": "10.1/x", "included": False}]}}
    assert check_citations(doc, _registries(tmp_path, registry))["fabricated"] == []
    assert registry.asked == []


# the sample of 30 citations a reviewer reads


def test_the_review_sample_reads_back_as_wrong_citations_with_an_exact_interval(tmp_path):
    cards = [{"id": f"c{i}", "title": f"t{i}", "doi": None, "quote": "q", "included": True}
             for i in range(40)]  # fmt: skip
    gaps = [{"id": "g1", "text": "no study of X", "cards": ["c1"]}]
    doc = {"evidence": {"cards": cards, "gaps": gaps}}
    path = literature.review_sample(
        {"bcw_diag-algorithm-benchmark": doc, "wine-feature-scaling": None}, tmp_path
    )
    assert literature.read_review(path) is None
    lines = path.read_text("utf-8").splitlines()
    assert len(lines) == 1 + literature.SAMPLE
    assert (
        path.read_bytes()
        == literature.review_sample({"bcw_diag-algorithm-benchmark": doc}, tmp_path).read_bytes()
    )
    with path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for n, row in enumerate(rows):
        row["says_it"] = "0" if n == 0 else "1"
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    got = literature.read_review(path)
    assert got["reviewed"] == 30 and len(got["wrong"]) == 1
    low, high = got["interval_95"]
    assert low == pytest.approx(0.000844, abs=1e-5) and high == pytest.approx(0.1722, abs=1e-3)
    assert literature.clopper_pearson(0, 30)[1] == pytest.approx(0.1157, abs=1e-3)

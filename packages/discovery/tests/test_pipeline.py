from dataclasses import replace

import pytest

from logos_discovery.pipeline import WIDENED, DiscoveryError, discover
from tests.support import FakeSource, ScriptedModel, columns, file, hit, make_host, screen_all

LIMITS = {"per_source": 10, "max_shown": 10, "max_bytes": 5000}
PROBLEM = {"text": "Does income affect health?"}


def run(model, *sources, **overrides):
    return discover(make_host(model), PROBLEM, sources=list(sources), **{**LIMITS, **overrides})


def titles(result):
    return [c.title for c in result.candidates]


def answer(fits):
    """A screen that gives each hit the fit named for its title and no columns."""

    def screen(task):
        return [
            {
                "id": h["id"],
                "concept_columns": {},
                "fit": fits[h["title"]],
                "why": "x.",
                "limits": "",
            }
            for h in task["hits"]
        ]

    return screen


def test_the_same_doi_or_title_is_one_candidate_and_open_beats_manual():
    manual = hit("Wage panel", access="manual", doi="10.1/ABC", files=(), source_url="https://a/1")
    same_doi = hit("Another name", doi="10.1/abc", source_url="https://b/2")
    same_title = hit("  wage PANEL!! ", source_url="https://c/3", record_id="z")
    other = hit("Unrelated survey", source_url="https://d/4")
    source = FakeSource("fake", {"*": [manual, same_doi, same_title, other]})
    result = run(ScriptedModel(), source)
    assert titles(result) == ["Another name", "Unrelated survey"]
    assert all(c.access == "open" for c in result.candidates)


def test_the_same_source_url_is_one_candidate_and_the_first_seen_is_kept():
    first = hit("First", source_url="https://same/1")
    second = hit("Second", source_url="https://same/1")
    result = run(ScriptedModel(), FakeSource("fake", {"*": [first, second]}))
    assert titles(result) == ["First"]


def test_the_largest_file_under_the_limit_is_chosen_and_an_oversize_hit_dropped():
    big = file("big.csv", 9000)
    mid = file("mid.csv", 4000)
    small = file("small.csv", 10)
    unsized = file("unsized.csv", None)
    kept = hit("Has files", files=(big, small, mid, unsized))
    only_big = hit("Too big", files=(big,), source_url="https://x/2")
    result = run(ScriptedModel(), FakeSource("fake", {"*": [kept, only_big]}))
    assert titles(result) == ["Has files"]
    assert result.candidates[0].file.filename == "mid.csv"


def test_an_open_hit_without_a_readable_file_is_dropped_and_a_manual_hit_stays():
    pdf = hit("Report", files=(file("report.pdf", 10, fmt="pdf"),), source_url="https://x/1")
    manual = hit(
        "Restricted",
        access="manual",
        access_note="Sign the agreement.",
        files=(),
        source_url="https://x/2",
    )
    result = run(ScriptedModel(), FakeSource("fake", {"*": [pdf, manual]}))
    assert titles(result) == ["Restricted"]
    assert result.candidates[0].file is None
    assert result.candidates[0].access_note == "Sign the agreement."


def test_coverage_is_computed_by_code_from_the_columns():
    wages = hit("Wages", columns=columns("income", "age"))
    result = run(ScriptedModel(), FakeSource("fake", {"*": [wages]}))
    candidate = result.candidates[0]
    assert candidate.concept_columns == {"income": "income", "health": None}
    assert candidate.coverage == 0.5
    assert candidate.n_columns == 2


def test_an_invented_column_is_set_to_none_and_recorded():
    def invent(task):
        columns_given = {"income": "INVENTED", "health": "bmi"}
        return [
            {
                "id": "H1",
                "concept_columns": columns_given,
                "fit": "strong",
                "why": "x.",
                "limits": "",
            }
        ]

    source = FakeSource("fake", {"*": [hit("Wages", columns=columns("bmi"))]})
    result = run(ScriptedModel(invent), source)
    candidate = result.candidates[0]
    assert candidate.concept_columns == {"income": None, "health": "bmi"}
    assert candidate.coverage == 0.5
    assert any("INVENTED" in gap for gap in result.gaps)


def test_a_hit_with_no_columns_has_no_coverage_and_is_capped_at_partial():
    def overclaim(task):
        return [
            {
                "id": "H1",
                "concept_columns": {"income": "inc"},
                "fit": "strong",
                "why": "x.",
                "limits": "",
            }
        ]

    result = run(ScriptedModel(overclaim), FakeSource("fake", {"*": [hit("Bare")]}))
    candidate = result.candidates[0]
    assert candidate.fit == "partial"
    assert candidate.concept_columns == {}
    assert candidate.coverage is None
    assert any("lowered to partial" in gap for gap in result.gaps)


def test_a_long_why_is_cut_to_two_sentences():
    def long_why(task):
        return [
            {
                "id": "H1",
                "concept_columns": {},
                "fit": "partial",
                "why": "One. Two. Three.",
                "limits": "A! B? C.",
            }
        ]

    result = run(ScriptedModel(long_why), FakeSource("fake", {"*": [hit("Bare")]}))
    assert result.candidates[0].why == "One. Two."
    assert result.candidates[0].limits == "A! B?"


def test_weak_candidates_are_dropped_and_ids_follow_the_rank():
    fits = {"Good": "strong", "Meh": "weak", "Fine": "partial"}
    hits = [
        hit(t, source_url=f"https://x/{t}", columns=columns("income"))
        for t in ("Meh", "Fine", "Good")
    ]
    result = run(ScriptedModel(answer(fits)), FakeSource("fake", {"*": hits}))
    assert [(c.candidate_id, c.title) for c in result.candidates] == [
        ("C1", "Good"),
        ("C2", "Fine"),
    ]


def test_the_search_widens_once_without_a_strong_match():
    source = FakeSource("fake", {"*": [hit("Only partial", columns=columns("income"))]})
    model = ScriptedModel(screen_all("partial"))
    result = run(model, source)
    assert WIDENED in result.gaps
    assert source.queries == ["income health", "earnings", "wellbeing", "wages"]
    assert len(model.tasks) == 1  # the second pass found nothing new to screen


def test_the_search_does_not_widen_with_a_strong_match():
    source = FakeSource("fake", {"*": [hit("Strong", columns=columns("income", "health"))]})
    result = run(ScriptedModel(), source)
    assert WIDENED not in result.gaps
    assert source.queries == ["income health"]


def test_the_second_pass_screens_only_new_hits_and_merges_with_the_first():
    first = hit("First", source_url="https://x/1", columns=columns("income"))
    second = hit("Second", source_url="https://x/2", columns=columns("income", "health"))
    source = FakeSource("fake", {"income health": [first], "earnings": [first, second]})
    model = ScriptedModel(answer({"First": "partial", "Second": "strong"}))
    result = run(model, source)
    assert WIDENED in result.gaps
    assert [h["title"] for h in model.tasks[1]["hits"]] == ["Second"]
    assert titles(result) == ["Second", "First"]
    assert [c.candidate_id for c in result.candidates] == ["C1", "C2"]


def test_a_failing_source_adds_one_gap_and_the_others_still_answer():
    broken = FakeSource("broken", fails=True)
    good = FakeSource("good", {"*": [hit("Wages", columns=columns("income", "health"))]})
    result = run(ScriptedModel(), broken, good)
    assert titles(result) == ["Wages"]
    assert result.gaps == ["broken: ConnectError"]
    assert broken.queries == ["income health"]  # not asked again after it failed


def test_a_source_that_fails_in_both_passes_gives_one_gap():
    result = run(ScriptedModel(), FakeSource("broken", fails=True))
    assert result.candidates == []
    assert result.gaps.count("broken: ConnectError") == 1
    assert WIDENED in result.gaps


def test_enrich_adds_columns_before_the_screen():
    bare = hit("Wages")
    full = replace(bare, columns=columns("income", "health"))
    source = FakeSource("fake", {"*": [bare]}, enriched={"Wages": full})
    result = run(ScriptedModel(), source)
    assert result.candidates[0].coverage == 1.0


def test_an_enrich_error_keeps_the_hit_and_adds_a_gap():
    class Failing(FakeSource):
        def enrich(self, client, hit):
            raise ValueError("bad")

    result = run(ScriptedModel(), Failing("fake", {"*": [hit("Wages")]}))
    assert titles(result) == ["Wages"]
    assert "enrich fake: ValueError" in result.gaps


def test_a_screen_that_cannot_be_repaired_leaves_the_hits_out_with_a_gap():
    model = ScriptedModel(lambda task: [{"id": "H9", "fit": "strong"}])
    result = run(model, FakeSource("fake", {"*": [hit("Wages")]}))
    assert result.candidates == []
    assert any(gap.startswith("screen: ") for gap in result.gaps)


def test_a_rejected_screen_is_repaired():
    calls = []

    def flaky(task):
        calls.append(1)
        if len(calls) == 1:
            return [{"id": "H7", "concept_columns": {}, "fit": "strong", "why": "x", "limits": ""}]
        return screen_all()(task)

    result = run(ScriptedModel(flaky), FakeSource("fake", {"*": [hit("Wages")]}))
    assert titles(result) == ["Wages"]
    assert len(calls) == 2


def test_an_unknown_concept_key_is_rejected_then_repaired():
    calls = []

    def flaky(task):
        calls.append(1)
        if len(calls) == 1:
            return [
                {"id": "H1", "concept_columns": {"luck": None}, "fit": "partial", "why": "x.",
                 "limits": ""}
            ]  # fmt: skip
        return screen_all()(task)

    result = run(ScriptedModel(flaky), FakeSource("fake", {"*": [hit("Wages")]}))
    assert titles(result) == ["Wages"]
    assert len(calls) == 2


def test_the_model_sees_at_most_1000_description_characters_and_200_columns():
    names = [f"c{i}" for i in range(300)]
    long = hit("Wages", description="x" * 5000, columns=columns(*names))
    model = ScriptedModel()
    run(model, FakeSource("fake", {"*": [long]}))
    sent = model.tasks[0]["hits"][0]
    assert len(sent["description"]) == 1000
    assert len(sent["columns"]) == 200


def test_an_unusable_brief_stops_the_search():
    model = ScriptedModel(brief={"concepts": [], "queries": []})
    with pytest.raises(DiscoveryError):
        run(model, FakeSource("fake"))


def test_one_screen_reads_at_most_40_hits_and_the_rest_is_a_gap():
    hits = [hit(f"Study {i}", doi=f"10.1/{i}", source_url=f"https://x.org/{i}") for i in range(45)]
    model = ScriptedModel()
    result = run(model, FakeSource("fake", {"*": hits}), per_source=50)
    assert len(model.tasks[0]["hits"]) == 40
    assert "screened the first 40 of 45 hits" in result.gaps

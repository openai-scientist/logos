from __future__ import annotations

from typing import Any

from logos_engine.harness import Actor, Workspace, bound_workspace

from logos_hypothesis.evidence.models import Concept, Peco, Protocol
from logos_hypothesis.evidence.protocol import (
    ACCEPT_PROTOCOL,
    DRAFT_PROTOCOL,
    PROTOCOL_DRAFT,
    SELECTED_SET,
    NoArgs,
    WriteProtocolArgs,
    _criteria_changed,
    _lost_concepts,
    _refusal,
    _terms,
    aimed,
    brief_queries,
    cells_to_search,
    check_protocol,
    completed,
    compose_queries,
    frozen_after_selection,
    names_cell,
    protocol_draft,
    protocol_tools,
)


class _Host:
    def write(self, name: str, value: Any) -> None:
        pass


class _Ctx:
    def __init__(self, **settings: Any):
        from logos_hypothesis.settings import HypothesisSettings

        self.settings = HypothesisSettings(**settings)


def _concept(key: str, label: str, terms: list[str], columns: list[str] | None = None) -> Concept:
    return Concept(key=key, label=label, terms=terms, columns=columns or [])


EXPOSURES = [_concept("remote", "Remote work", [" remote work ", "REMOTE WORK", "telework"])]
OUTCOMES = [_concept("satisfaction", "Job satisfaction", ["job satisfaction", "well being"])]
PECO = Peco(
    kind_of_person="developers",
    exposure="work setting",
    comparator="office",
    outcome="satisfaction",
)


def _args(**over: Any) -> WriteProtocolArgs:
    values: dict[str, Any] = {
        "question": "Does setting relate to satisfaction?",
        "peco": PECO,
        "exposures": EXPOSURES,
        "outcomes": OUTCOMES,
        "inclusion": ["empirical"],
        "exclusion": ["editorial"],
        "year_min": 2010,
    }
    return WriteProtocolArgs(**{**values, **over})


def _protocol() -> Protocol:
    return Protocol(
        version=1,
        question="Does setting relate to satisfaction?",
        peco=PECO,
        exposures=EXPOSURES,
        outcomes=OUTCOMES,
        inclusion=["empirical"],
        exclusion=["editorial"],
        sources=["openalex"],
        search_strings=["remote work job satisfaction"],
        year_min=2010,
        locked=True,
    )


def test_protocol_query_helpers_filter_terms_and_cover_dataset_cells_and_brief_aims():
    exposure = _concept("e", "Exposure label", ["  alpha  ", "ALPHA", "β", "beta"], ["E"])
    outcome = _concept("o", "Outcome label", ["outcome", "result"], ["O"])
    assert names_cell("an exposure label and RESULT", exposure, outcome)
    assert not names_cell("only alpha", exposure, outcome)
    assert _terms(exposure) == ["alpha", "beta"]
    assert cells_to_search([exposure], [outcome], True) == [(exposure, outcome)]
    no_columns = _concept("n", "No data", ["none"])
    assert cells_to_search([no_columns], [outcome], True) == []
    assert compose_queries([exposure], [outcome], True) == [
        "alpha outcome",
        "alpha result",
        "beta outcome",
        "beta result",
    ]
    assert aimed(exposure, outcome) == [
        "alpha outcome confounding",
        "alpha outcome mechanism",
        "alpha outcome meta-analysis",
    ]
    assert brief_queries([exposure], [outcome], True)[-3:] == aimed(exposure, outcome)


def test_completed_keeps_previous_eligibility_fields_and_first_versions_default_year_zero():
    no_year = _args(year_min=None)
    assert completed(no_year, None).year_min == 0
    previous = _protocol().model_dump(mode="json")
    amendment = _args(question=None, peco=None, inclusion=None, exclusion=None, year_min=None)
    filled = completed(amendment, previous)
    assert filled.question == previous["question"]
    assert filled.peco == PECO
    assert _criteria_changed(previous, _args()) == []
    assert "question" in _criteria_changed(previous, _args(question="A different question"))


def test_lost_concepts_names_removed_concepts_and_removed_columns():
    previous = {
        "exposures": [{"key": "remote", "columns": ["RemoteWork", "Hours"]}],
        "outcomes": [{"key": "satisfaction", "columns": ["JobSat"]}],
    }
    now = [
        _concept("remote", "Remote", ["remote"], ["RemoteWork"]),
        _concept("new", "New", ["new"]),
    ]
    assert _lost_concepts(previous, now) == [
        "remote lost the columns Hours",
        "satisfaction is gone",
    ]


def test_protocol_refusal_explains_missing_peco_duplicates_dataset_columns_and_terms():
    ws = Workspace(_Host())  # type: ignore[arg-type]
    assert "question" in _refusal(ws, _args(question=None))
    empty_peco = Peco(kind_of_person="", exposure="", comparator="", outcome="")
    assert "PECO elements are empty" in _refusal(ws, _args(peco=empty_peco))
    repeated_key = _args(
        exposures=[_concept("same", "A", ["a"])], outcomes=[_concept("same", "B", ["b"])]
    )
    assert "keys must be unique" in _refusal(ws, repeated_key)
    repeated_column = _args(
        exposures=[_concept("a", "A", ["a"], ["X"])], outcomes=[_concept("b", "B", ["b"], ["X"])]
    )
    assert "belongs to at most one" in _refusal(ws, repeated_column)
    assert "no dataset" in _refusal(
        ws, _args(exposures=[_concept("a", "A", ["a"], ["X"])], outcomes=OUTCOMES)
    )
    ws.put("snapshot", {"dictionary": [{"column": "Known"}]}, Actor.code)
    assert "not in the dataset dictionary" in _refusal(
        ws, _args(exposures=[_concept("a", "A", ["a"], ["Unknown"])], outcomes=OUTCOMES)
    )
    assert "no English search term" in _refusal(
        ws, _args(exposures=[_concept("a", "A", [], [])], outcomes=OUTCOMES)
    )
    assert "must be English" in _refusal(
        ws, _args(exposures=[_concept("a", "A", ["alpha", "é"], [])], outcomes=OUTCOMES)
    )


def test_protocol_refusal_requires_amendment_reason_and_preserves_existing_concepts():
    ws = Workspace(_Host())  # type: ignore[arg-type]
    ws.put("protocol", _protocol().model_dump(mode="json"), Actor.agent)
    ws.put("screening", [{"record_id": "r1"}], Actor.agent)
    assert "amendment_reason" in _refusal(ws, _args(amendment_reason=""))
    dropped = _args(
        amendment_reason="remove a concept",
        exposures=[_concept("other", "Other", ["other"])],
    )
    assert "Dropped or changed" in _refusal(ws, dropped)


def test_protocol_tools_write_and_lock_versions_and_report_protocol_drafts():
    ws = Workspace(_Host())  # type: ignore[arg-type]
    ctx = _Ctx(literature_sources=["openalex"], review_depth="brief")
    with bound_workspace(ws):
        assert protocol_draft(ws) == ""
        written = protocol_tools()[0].tool.run(
            ctx, _args(exposures=[_concept("remote", "Remote", ["remote"], [])], outcomes=OUTCOMES)
        )
    assert written["ok"] and written["version"] == 1
    assert ws.get("protocol")["locked"] is False
    with bound_workspace(ws):
        locked = protocol_tools()[1].tool.run(ctx, NoArgs())
    assert locked == {"ok": True, "version": 1, "locked": True}
    assert check_protocol(ws).ok
    ws2 = Workspace(_Host())  # type: ignore[arg-type]
    ws2.put(PROTOCOL_DRAFT, {"question": "draft"}, Actor.agent)
    assert "write_protocol arguments" in protocol_draft(ws2)
    ws2.put("protocol", _protocol().model_dump(mode="json"), Actor.agent)
    assert protocol_draft(ws2) == ""


def test_protocol_write_amendment_reports_criteria_change_and_lock_without_protocol_is_an_error():
    ws = Workspace(_Host())  # type: ignore[arg-type]
    ctx = _Ctx(literature_sources=["openalex"])
    with bound_workspace(ws):
        no_protocol = protocol_tools()[1].tool.run(ctx, NoArgs())
    assert "no protocol" in no_protocol["error"]
    ws.put("protocol", _protocol().model_dump(mode="json"), Actor.agent)
    ws.put("screening", [{"record_id": "r1"}], Actor.agent)
    amendment = _args(
        question="A changed question",
        amendment_reason="the first wording was unclear",
        exposures=[_concept("remote", "Remote", ["remote"], [])],
        outcomes=OUTCOMES,
    )
    with bound_workspace(ws):
        result = protocol_tools()[0].tool.run(ctx, amendment)
    assert "eligibility criteria" in result["note"] and "question" in result["note"]


def test_protocol_freezes_draft_and_lock_actions_after_the_selected_set_exists():
    ws = Workspace(_Host())
    ws.put(SELECTED_SET, {"ids": ["H1"]}, Actor.user)
    with bound_workspace(ws):
        assert frozen_after_selection(DRAFT_PROTOCOL, {})
        assert frozen_after_selection(type("Other", (), {"name": "other"})(), {}) is None
        assert frozen_after_selection(type("Other", (), {"name": ACCEPT_PROTOCOL})(), {})

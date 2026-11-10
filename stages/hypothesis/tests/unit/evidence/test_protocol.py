from typing import Any

import pytest
from logos_engine.harness import Actor, Workspace, bound_workspace
from pydantic import ValidationError

from logos_hypothesis.evidence.protocol import check_protocol, protocol_tools
from logos_hypothesis.settings import HypothesisSettings

SNAPSHOT = {"dictionary": [{"column": "AIUsage"}, {"column": "JobSat"}]}


class Ctx:
    def __init__(self) -> None:
        self.settings = HypothesisSettings()
        self.writes: dict[str, Any] = {}

    def write(self, name: str, value: Any) -> None:
        self.writes[name] = value


def _args(**changes: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "question": "Does AI use change job satisfaction?",
        "peco": {
            "population": "developers",
            "exposure": "AI tool use",
            "comparator": "no use",
            "outcome": "job satisfaction",
        },
        "exposures": [{"key": "ai_use", "label": "AI use", "columns": ["AIUsage"]}],
        "outcomes": [{"key": "job_sat", "label": "Job satisfaction", "columns": ["JobSat"]}],
        "inclusion": ["empirical study"],
        "exclusion": ["opinion piece"],
        "sources": ["openalex"],
    }
    return base | changes


class Run:
    def __init__(self, snapshot: dict[str, Any] | None = SNAPSHOT):
        self.ctx = Ctx()
        self.ws = Workspace(self.ctx)  # type: ignore[arg-type]
        if snapshot is not None:
            self.ws.put("snapshot", snapshot, Actor.agent)
        self.tools = {t.tool.name: t.tool for t in protocol_tools()}

    def call(self, name: str, **args: Any) -> dict[str, Any]:
        tool = self.tools[name]
        with bound_workspace(self.ws):
            return tool.run(self.ctx, tool.args(**args))


def test_versions_increase_and_lock_keeps_the_version() -> None:
    run = Run()
    assert run.call("write_protocol", **_args())["version"] == 1
    assert run.call("write_protocol", **_args(year_min=2015))["version"] == 2
    assert run.ws.get("protocol")["locked"] is False
    assert check_protocol(run.ws).ok is False

    assert run.call("lock_protocol")["version"] == 2
    protocol = run.ws.get("protocol")
    assert protocol["locked"] is True
    assert protocol["version"] == 2
    assert protocol["year_min"] == 2015
    assert check_protocol(run.ws).ok is True


def test_a_new_version_after_lock_is_unlocked() -> None:
    run = Run()
    run.call("write_protocol", **_args())
    run.call("lock_protocol")
    assert run.call("write_protocol", **_args())["version"] == 2
    assert check_protocol(run.ws).ok is False


def test_check_protocol_is_red_without_a_protocol() -> None:
    assert check_protocol(Run().ws).ok is False


def test_lock_without_a_protocol_is_refused() -> None:
    assert "error" in Run().call("lock_protocol")


def test_unknown_dataset_column_is_refused() -> None:
    run = Run()
    bad = _args(exposures=[{"key": "ai_use", "label": "AI use", "columns": ["Nope"]}])
    result = run.call("write_protocol", **bad)
    assert "Nope" in result["error"]
    assert run.ws.get("protocol") is None


def test_columns_without_a_dataset_are_refused() -> None:
    run = Run(snapshot=None)
    assert "no dataset" in run.call("write_protocol", **_args())["error"]
    plain = _args(
        exposures=[{"key": "ai_use", "label": "AI use"}],
        outcomes=[{"key": "job_sat", "label": "Job satisfaction"}],
    )
    assert run.call("write_protocol", **plain)["version"] == 1


def test_the_search_strings_are_composed_from_the_concepts_in_a_fixed_order() -> None:
    run = Run()
    args = _args(
        exposures=[
            {"key": "ai_use", "label": "AI use", "columns": ["AIUsage"], "terms": ["copilot"]}
        ],
        outcomes=[
            {
                "key": "job_sat",
                "label": "Job satisfaction",
                "columns": ["JobSat"],
                "terms": ["morale"],
            },
            {"key": "pay", "label": "Pay", "columns": ["JobSat"]},
        ],
    )
    expected = [
        "AI use Job satisfaction",
        "AI use morale",
        "copilot Job satisfaction",
        "copilot morale",
        "AI use Pay",
        "copilot Pay",
    ]
    first = run.call("write_protocol", **args)
    assert first["search_strings"] == expected
    assert run.ws.get("protocol")["search_strings"] == expected
    assert run.call("write_protocol", **args)["search_strings"] == expected


def test_a_search_string_written_by_the_agent_is_ignored() -> None:
    run = Run()
    result = run.call("write_protocol", **_args(search_strings=["anything else"]))
    assert result["search_strings"] == ["AI use Job satisfaction"]


def test_repeated_terms_make_one_string() -> None:
    run = Run()
    args = _args(
        exposures=[
            {"key": "ai_use", "label": "AI use", "columns": ["AIUsage"], "terms": ["ai  USE"]}
        ]
    )
    assert run.call("write_protocol", **args)["search_strings"] == ["AI use Job satisfaction"]


def test_more_than_two_terms_for_a_concept_are_refused() -> None:
    run = Run()
    many = _args(
        exposures=[{"key": "ai_use", "label": "AI use", "terms": ["a", "b", "c"]}],
    )
    with pytest.raises(ValidationError):
        run.call("write_protocol", **many)


def test_with_a_dataset_only_the_cells_whose_concepts_list_columns_are_searched() -> None:
    run = Run()
    untestable = _args(
        outcomes=[
            {"key": "job_sat", "label": "Job satisfaction", "columns": ["JobSat"]},
            {"key": "pay", "label": "Pay", "columns": []},
        ]
    )
    assert run.call("write_protocol", **untestable)["search_strings"] == ["AI use Job satisfaction"]


def test_a_dataset_with_no_testable_cell_searches_every_pair() -> None:
    run = Run()
    none_listed = _args(
        exposures=[{"key": "ai_use", "label": "AI use"}],
        outcomes=[{"key": "pay", "label": "Pay"}],
    )
    assert run.call("write_protocol", **none_listed)["search_strings"] == ["AI use Pay"]


def test_repeated_concept_key_across_exposures_and_outcomes_is_refused() -> None:
    run = Run()
    bad = _args(outcomes=[{"key": "ai_use", "label": "Same key"}])
    assert "ai_use" in run.call("write_protocol", **bad)["error"]


def test_source_outside_the_enabled_literature_sources_is_refused() -> None:
    run = Run()
    result = run.call("write_protocol", **_args(sources=["scopus"]))
    assert "scopus" in result["error"]


def test_an_edit_after_screening_is_an_amendment_that_keeps_every_version() -> None:
    run = Run()
    run.call("write_protocol", **_args())
    run.ws.put("screening", [{"record_id": "p-1"}], Actor.agent)
    result = run.call(
        "write_protocol",
        **_args(year_min=2020, amendment_reason="screening kept nothing from before 2020"),
    )
    assert result["version"] == 2 and "screens every record again" in result["note"]
    assert [p["version"] for p in run.ws.versions("protocol")] == [1, 2]
    assert run.ws.get("protocol")["amendment_reason"] == "screening kept nothing from before 2020"


@pytest.mark.parametrize("reason", ["", "   "])
def test_an_amendment_after_screening_without_a_reason_is_refused(reason: str) -> None:
    run = Run()
    assert run.call("write_protocol", **_args())["version"] == 1
    run.ws.put("screening", [{"record_id": "p-1"}], Actor.agent)
    result = run.call("write_protocol", **_args(inclusion=["any study"], amendment_reason=reason))
    assert "amendment_reason" in result["error"]
    assert run.ws.get("protocol")["version"] == 1


def test_the_first_version_needs_no_reason() -> None:
    run = Run()
    assert run.call("write_protocol", **_args())["version"] == 1
    assert run.ws.get("protocol")["amendment_reason"] == ""


@pytest.mark.parametrize("element", ["population", "exposure", "comparator", "outcome"])
@pytest.mark.parametrize("value", ["", "   "])
def test_an_empty_or_blank_peco_element_is_refused_and_named(element: str, value: str) -> None:
    run = Run()
    peco = _args()["peco"] | {element: value}
    result = run.call("write_protocol", **_args(peco=peco))
    assert element in result["error"] and "write" in result["error"]
    assert run.ws.get("protocol") is None


def test_every_empty_peco_element_is_named_at_once() -> None:
    run = Run()
    peco = {"population": "", "exposure": " ", "comparator": "no use", "outcome": ""}
    error = run.call("write_protocol", **_args(peco=peco))["error"]
    assert all(name in error for name in ("population", "exposure", "outcome"))
    assert "comparator" not in error

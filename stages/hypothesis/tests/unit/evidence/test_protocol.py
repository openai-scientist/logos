from types import SimpleNamespace
from typing import Any

import pytest
from logos_engine.harness import Actor, Workspace, bound_workspace
from pydantic import ValidationError

from logos_hypothesis.evidence.models import Protocol
from logos_hypothesis.evidence.protocol import (
    PROTOCOL_DRAFT,
    WriteProtocolArgs,
    check_protocol,
    draft_first_protocol,
    protocol_call,
    protocol_tools,
)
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


def test_the_drafted_protocol_is_written_then_locked_and_an_amendment_is_left_to_the_agent() -> (
    None
):
    run = Run()
    assert protocol_call(run.ws) is None  # control: no call before the model has answered
    run.ws.put(PROTOCOL_DRAFT, _args(), Actor.agent)
    name, args = protocol_call(run.ws)
    assert name == "write_protocol" and args.question == _args()["question"]
    assert run.call("write_protocol", **_args())["ok"]
    assert protocol_call(run.ws)[0] == "lock_protocol"
    assert run.call("lock_protocol")["ok"]
    assert protocol_call(run.ws) is None
    assert run.call("write_protocol", **_args())["version"] == 2
    assert protocol_call(run.ws) is None


def _answered(monkeypatch: pytest.MonkeyPatch, output: Any) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []

    def fake(_ctx: Any, name: str, **kw: Any) -> Any:
        calls.append({"name": name, **kw})
        return SimpleNamespace(output=output)

    monkeypatch.setattr("logos_hypothesis.evidence.protocol.run_call_blocking", fake)
    return calls


def test_one_call_stores_the_draft_and_a_resumed_run_makes_no_second(monkeypatch) -> None:
    run = Run()
    calls = _answered(monkeypatch, WriteProtocolArgs.model_validate(_args()))
    draft_first_protocol(run.ctx, run.ws, "the rules")  # type: ignore[arg-type]
    assert run.ws.get(PROTOCOL_DRAFT)["question"] == _args()["question"]
    assert calls[0]["system"] == "the rules"
    assert calls[0]["task"]["snapshot"]["dictionary"]  # the table it may name columns from
    draft_first_protocol(run.ctx, run.ws, "the rules")  # type: ignore[arg-type]
    assert len(calls) == 1


def test_a_call_without_an_answer_leaves_no_draft_for_the_agent_task(monkeypatch) -> None:
    run = Run()
    _answered(monkeypatch, None)
    draft_first_protocol(run.ctx, run.ws, "the rules")  # type: ignore[arg-type]
    assert run.ws.get(PROTOCOL_DRAFT) is None
    assert protocol_call(run.ws) is None


def test_a_failed_model_call_leaves_the_item_to_its_agent_task(monkeypatch) -> None:
    def fails(*_: Any, **__: Any) -> Any:
        raise RuntimeError("the gateway is down")

    monkeypatch.setattr("logos_hypothesis.evidence.protocol.run_call_blocking", fails)
    run = Run()
    draft_first_protocol(run.ctx, run.ws, "the rules")  # type: ignore[arg-type]
    assert run.ws.get(PROTOCOL_DRAFT) is None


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
    run = Run({"dictionary": [*SNAPSHOT["dictionary"], {"column": "Pay"}]})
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
            {"key": "pay", "label": "Pay", "columns": ["Pay"]},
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


def test_a_column_in_two_concepts_is_refused_and_named() -> None:
    two = [
        {"key": "ai_use", "label": "AI use", "columns": ["AIUsage"]},
        {"key": "ai_trust", "label": "AI trust", "columns": ["AIUsage"]},
    ]
    error = Run().call("write_protocol", **_args(exposures=two))["error"]
    assert "AIUsage" in error and "at most one concept" in error


def test_a_column_that_is_both_an_exposure_and_an_outcome_is_refused() -> None:
    both = [{"key": "job_sat", "label": "Job satisfaction", "columns": ["AIUsage"]}]
    assert "AIUsage" in Run().call("write_protocol", **_args(outcomes=both))["error"]


def test_positive_control_each_column_in_one_concept_is_accepted() -> None:
    assert Run().call("write_protocol", **_args())["version"] == 1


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
    assert result["version"] == 2
    assert "changes the eligibility criteria (year_min)" in result["note"]
    assert "the 1 screened records are screened again" in result["note"]
    assert [p["version"] for p in run.ws.versions("protocol")] == [1, 2]
    assert run.ws.get("protocol")["amendment_reason"] == "screening kept nothing from before 2020"


def test_an_amendment_that_leaves_the_criteria_out_keeps_them_and_the_screening() -> None:
    from logos_hypothesis.evidence.screening import valid_versions

    run = Run()
    run.call("write_protocol", **_args())
    run.call("lock_protocol")
    run.ws.put("screening", [{"record_id": "p-1"}], Actor.agent)
    terms = {"key": "ai_use", "label": "AI use", "terms": ["copilot"], "columns": ["AIUsage"]}
    kept = {k: v for k, v in _args().items() if k not in ("question", "peco", "inclusion",
                                                             "exclusion")}  # fmt: skip
    result = run.call(
        "write_protocol", **{**kept, "exposures": [terms], "amendment_reason": "a new term"}
    )
    assert result["version"] == 2 and "keeps the eligibility criteria" in result["note"]
    run.call("lock_protocol")
    now = Protocol.model_validate(run.ws.get("protocol"))
    assert now.peco.population == "developers" and now.inclusion == ["empirical study"]
    assert valid_versions(run.ws, now) == {1, 2}, "the screening of version 1 stays valid"
    # positive control: a reworded population is a new criterion, and version 1 is no longer valid
    reworded = _args(amendment_reason="reworded")
    reworded["peco"] = {**reworded["peco"], "population": "software developers"}
    run.call("write_protocol", **reworded)
    run.call("lock_protocol")
    again = Protocol.model_validate(run.ws.get("protocol"))
    assert valid_versions(run.ws, again) == {3}


def test_a_first_version_without_its_criteria_is_refused() -> None:
    first = {k: v for k, v in _args().items() if k != "inclusion"}
    assert "inclusion are missing" in Run().call("write_protocol", **first)["error"]


@pytest.mark.parametrize("reason", ["", "   "])
def test_an_amendment_after_screening_without_a_reason_is_refused(reason: str) -> None:
    run = Run()
    assert run.call("write_protocol", **_args())["version"] == 1
    run.ws.put("screening", [{"record_id": "p-1"}], Actor.agent)
    result = run.call("write_protocol", **_args(inclusion=["any study"], amendment_reason=reason))
    assert "amendment_reason" in result["error"]
    assert run.ws.get("protocol")["version"] == 1


@pytest.mark.parametrize(
    ("exposures", "named"),
    [
        ([{"key": "ai", "label": "AI use", "columns": ["AIUsage"]}], "ai_use is gone"),
        ([{"key": "ai_use", "label": "AI use", "columns": []}], "ai_use lost the columns AIUsage"),
    ],
)
def test_an_amendment_that_renames_a_concept_or_drops_its_column_is_refused(
    exposures: list[dict[str, Any]], named: str
) -> None:
    run = Run()
    run.call("write_protocol", **_args())
    run.ws.put("screening", [{"record_id": "p-1"}], Actor.agent)
    result = run.call("write_protocol", **_args(exposures=exposures, amendment_reason="a round"))
    assert named in result["error"]
    assert run.ws.get("protocol")["version"] == 1


def test_positive_control_an_amendment_that_adds_a_term_and_a_concept_is_accepted() -> None:
    run = Run()
    run.call("write_protocol", **_args())
    run.ws.put("screening", [{"record_id": "p-1"}], Actor.agent)
    more = [
        {"key": "ai_use", "label": "AI use", "terms": ["AI assistant"], "columns": ["AIUsage"]},
        {"key": "remote", "label": "Remote work"},
    ]
    result = run.call("write_protocol", **_args(exposures=more, amendment_reason="a round"))
    assert result["version"] == 2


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

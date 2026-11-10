"""A gate in plain words: a model's sentence is kept only when it matches the pattern code found."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from logos_dataset import gates

GATE: dict[str, Any] = {
    "id": "screen:gated_missing:JobSat:Employment",
    "check_id": "gated_missing",
    "category": "completeness",
    "columns": ["JobSat", "Employment"],
    "levels": ["Student", "Retired"],
    "counts": {"n_missing": 40, "n_closed": 38, "n_rows": 200},
    "statistic": {"name": "gated_share", "value": 0.95},
    "text": "No row whose Employment is Student or Retired has a value of JobSat.",
}
GOOD = (
    "JobSat is empty when Employment is Student or Retired, probably because it asks only people "
    "with a job."
)


def test_a_sentence_that_names_both_columns_and_every_level_is_kept():
    assert gates.problems(GATE, GOOD) == []


def test_each_way_to_break_the_match_is_refused():
    assert gates.problems(GATE, "Employment is Student or Retired, so people skip it.")
    assert gates.problems(GATE, "JobSat is empty when Student or Retired, since it was skipped.")
    assert gates.problems(GATE, GOOD.replace("or Retired", ""))
    assert gates.problems(GATE, GOOD.replace("people", "38 people"))
    assert gates.problems(GATE, GOOD.rstrip("."))
    assert gates.problems(GATE, GOOD + " " + "x" * gates.MAX_EXPLANATION)
    assert gates.problems(GATE, 7)


def test_only_a_gate_that_accounts_for_the_empty_cells_is_explained():
    assert gates._explains(GATE)
    weak = {**GATE, "statistic": {"name": "gated_share", "value": 0.5}}
    assert not gates._explains(weak)
    assert not gates._explains({**GATE, "explanation": GOOD})


def _workspace(stored: dict[str, Any]):
    return SimpleNamespace(
        get=lambda name: stored.get(name),
    )


def test_the_reading_is_stored_beside_the_finding_and_a_bad_one_is_dropped(monkeypatch):
    put: list[Any] = []
    monkeypatch.setattr(gates, "findings_of", lambda ws: [GATE])
    monkeypatch.setattr(gates, "put_findings", lambda ws, found, drop_prefix="": put.extend(found))
    ws = _workspace({"data_card": {"variables": [{"name": "JobSat", "label": "Job satisfaction"}]}})
    ctx = SimpleNamespace(settings=SimpleNamespace(explain_gates=True))
    answers = [
        {"column": "JobSat", "by": "Employment", "explanation": GOOD},
        {"column": "JobSat", "by": "Employment", "explanation": "It is empty."},
    ]

    def run_call_blocking(*args: Any, **kwargs: Any):
        validate = kwargs["finish"].validate
        final = SimpleNamespace(final=True, rejections=[])
        output, problems = validate({"explanations": answers[:1]}, final)
        assert problems == []
        return SimpleNamespace(output=output)

    monkeypatch.setattr(gates, "run_call_blocking", run_call_blocking)
    monkeypatch.setattr(gates, "nonce_for", lambda ctx, label: "n")
    gates.explain(ctx, ws)
    (stored,) = put
    assert stored.explanation == GOOD
    assert gates.READING in stored.text and stored.text.startswith(GATE["text"])

    put.clear()
    answers.reverse()
    gates.explain(ctx, ws)
    assert put == []  # the only sentence failed the match: the finding keeps code's words


def test_with_the_setting_off_no_model_is_asked(monkeypatch):
    def run_call_blocking(*args: Any, **kwargs: Any):
        raise AssertionError("no model call expected")

    monkeypatch.setattr(gates, "run_call_blocking", run_call_blocking)
    gates.explain(SimpleNamespace(settings=SimpleNamespace(explain_gates=False)), _workspace({}))


def test_the_limit_of_a_pair_carries_the_reading_of_a_gated_column():
    from logos_contract.handoff_dataset import Finding

    from logos_dataset.data import pair_fitness

    finding = Finding.model_validate({**GATE, "explanation": GOOD})
    facts = SimpleNamespace(findings=[finding])
    said = pair_fitness._empty_cell_kinds(["JobSat", "Age"], facts)
    assert said == [f"JobSat: a model reads its empty cells as follows: {GOOD}"]
    plain = SimpleNamespace(findings=[Finding.model_validate(GATE)])
    assert pair_fitness._empty_cell_kinds(["JobSat"], plain) == []

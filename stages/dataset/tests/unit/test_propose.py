"""propose: provenance is checked, content becomes concerns, and code orders the questions."""

import json
from types import SimpleNamespace

import pytest
from logos_contract.artifacts import DataCard, Question
from logos_contract.case import ResearchCase
from logos_engine import DirectoryLogStore, ProviderUnavailable, StepError

from logos_dataset.card import build_card
from logos_dataset.profiling import profile, settled_mask
from logos_dataset.reading import read_dataset
from logos_dataset.steps import propose
from tests.fakes import Call, Host, ScriptedLLM, case_params, host


@pytest.fixture
def card(so_csv, settings):
    loaded = read_dataset(so_csv, "so.csv")
    built = build_card(loaded, profile(loaded.frame, loaded, settings), settings, {}, [])
    return DataCard.model_validate(json.loads(built.model_dump_json()))


def ask(card, settings, llm, objective=None, **case):
    given = ResearchCase.from_params(case_params(objective, **case), settled=False)
    return propose.ask_questions(host(llm, settings), card, given, "")


def question(qid="Q1", **fields):
    base = {
        "id": qid,
        "text": "Does job satisfaction differ by remote work?",
        "variables": ["JobSat", "RemoteWork"],
        "rationale": "It shows whether remote work goes with satisfaction.",
    }
    return {**base, **fields}


def test_unknown_variable_is_repaired_then_dropped(card, settings):
    llm = ScriptedLLM(
        propose=lambda c: {
            "questions": [question("Q1"), question("Q2", variables=["JobSat", "Salary"])]
        }
    )
    accepted, log = ask(card, settings, llm)
    assert [q["id"] for q in accepted] == ["Q1"]
    assert [c.repair for c in llm.calls] == [False, True]
    assert "Salary" in llm.calls[1].messages[-1]["content"] and log["repairs"]


def test_a_repair_can_fix_a_question(card, settings):
    def reply(call: Call):
        fixed = question("Q2")
        return {
            "questions": [question("Q1"), fixed if call.repair else question("Q2", variables=[])]
        }

    accepted, _ = ask(card, settings, ScriptedLLM(propose=reply))
    assert [q["id"] for q in accepted] == ["Q1", "Q2"]


def test_the_model_is_asked_for_no_roles():
    item = propose.QUESTIONS_SCHEMA["properties"]["questions"]["items"]
    assert set(item["properties"]) == {"id", "text", "variables", "rationale", "matches_objective"}
    assert item["required"] == ["id", "text", "variables"]
    assert set(propose.QUESTIONS_SCHEMA["properties"]) == {"questions"}


@pytest.mark.parametrize(
    "bad",
    [{"text": "short"}, {"id": ""}, {"variables": "JobSat"}, {"variables": []}],
)
def test_shape_breaks_are_rejected(card, settings, bad):
    llm = ScriptedLLM(propose=lambda c: {"questions": [question(**bad)]})
    assert ask(card, settings, llm)[0] == []


def test_duplicate_ids_are_rejected(card, settings):
    llm = ScriptedLLM(propose=lambda c: {"questions": [question("Q1"), question("Q1")]})
    accepted, _ = ask(card, settings, llm)
    assert len(accepted) == 1


def test_a_reply_with_too_many_questions_is_cut(card, settings):
    settings.max_questions = 2
    llm = ScriptedLLM(propose=lambda c: {"questions": [question(f"Q{i}") for i in range(1, 5)]})
    assert len(ask(card, settings, llm)[0]) == 2


def test_the_most_questions_still_fit_the_question_gate(card, settings):
    """A live model proposed 5; with "rewrite" that broke the gate's 2–4 options."""
    from datetime import UTC, datetime

    from logos_contract import Gate, GateKind
    from pydantic import ValidationError

    from logos_dataset import gates
    from logos_dataset.settings import DatasetSettings

    with pytest.raises(ValidationError):
        DatasetSettings(max_questions=4)
    llm = ScriptedLLM(propose=lambda c: {"questions": [question(f"Q{i}") for i in range(1, 7)]})
    accepted, _ = ask(card, settings, llm)
    ctx = SimpleNamespace(read_json=lambda *_: {"questions": accepted}, passes_left=lambda _: 1)
    prompt, options = gates.question_payload(ctx)
    Gate(
        gate_id="g",
        kind=GateKind.question,
        step_key="propose",
        prompt=prompt,
        options=options,
        default_option_id=options[0].option_id,
        opened_at=datetime.now(UTC),
    )


def test_a_free_text_variable_is_kept_with_a_concern(card):
    q = Question.model_validate(question(variables=["JobSat", "Comment"]))
    assert propose.check_question(card, q.model_dump(), set()) == []
    assert any("free text" in c for c in propose.concerns(card, q))


def test_a_clean_question_has_no_concern(card):
    assert propose.concerns(card, Question.model_validate(question())) == []


def test_a_repair_after_a_reply_that_is_not_json_is_used(card, settings):
    def reply(call: Call):
        return {"questions": [question("Q1"), question("Q2")]} if call.repair else "not json"

    accepted, _ = ask(card, settings, ScriptedLLM(propose=reply))
    assert [q["id"] for q in accepted] == ["Q1", "Q2"]


def test_a_question_without_id_is_repaired_under_any_id(card, settings):
    def reply(call: Call):
        fixed = question("Q2")
        return {"questions": [question("Q1"), fixed if call.repair else {**fixed, "id": None}]}

    accepted, _ = ask(card, settings, ScriptedLLM(propose=reply))
    assert [q["id"] for q in accepted] == ["Q1", "Q2"]


def test_provider_unavailable_in_propose_propagates(card, settings):
    llm = ScriptedLLM(propose=lambda c: ProviderUnavailable("503"))
    with pytest.raises(ProviderUnavailable):
        ask(card, settings, llm)


def test_variable_names_in_question_text_become_concepts(card, settings):
    """Live: "How strongly are YearsCode and WorkExp associated?" sent the hypothesis stage
    searching the literature for column names; nothing on topic came back."""
    concepts = {"JobSat": "job satisfaction", "RemoteWork": "remote work arrangement"}
    card = card.model_copy(
        update={
            "variables": [
                v.model_copy(update={"concept": concepts.get(v.name, v.concept)})
                for v in card.variables
            ]
        }
    )
    llm = ScriptedLLM(
        propose=lambda c: {"questions": [question(text="Does JobSat differ by RemoteWork?")]}
    )
    accepted, _ = ask(card, settings, llm)
    assert accepted[0]["text"] == "Does job satisfaction differ by remote work arrangement?"
    assert accepted[0]["variables"] == ["JobSat", "RemoteWork"]
    assert "never their names" in llm.calls[0].messages[0]["content"]


def _with_concepts(card, concepts):
    return card.model_copy(
        update={
            "variables": [
                v.model_copy(update={"concept": concepts.get(v.name)}) for v in card.variables
            ]
        }
    )


def test_plain_text_is_one_pass_and_keeps_names_whose_concept_is_shared(card):
    """A second pass once rewrote "JobSat bracket" inside an inserted concept, and two
    variables with one concept became "job satisfaction and job satisfaction"."""
    names = [v.name for v in card.variables][:3]
    a, b, c = names
    card = _with_concepts(card, {a: f"{b} level", b: "shared idea", c: "shared idea"})
    assert propose.plain_text(card, f"Does {a} differ by {b} and {c}?") == (
        f"Does {b} level differ by {b} and {c}?"
    )


def test_settled_mask_counts_blank_zero_as_valid_and_new_missing_levels_as_missing():
    import pandas as pd

    column = pd.Series([None, "3", "I don't know", ""])
    valid = pd.Series([False, True, True, False])
    zero = SimpleNamespace(blank_means="0", missing_values=[])
    assert settled_mask(column, zero, valid).tolist() == [True, True, True, True]
    missing = SimpleNamespace(blank_means=None, missing_values=["I don't know"])
    assert settled_mask(column, missing, valid).tolist() == [False, True, False, False]


def test_settled_mask_counts_a_blank_written_as_na_as_zero_when_blank_means_is_set():
    # Live9: the SO file writes WorkExp's blanks as "NA", and "NA" is also the card's missing code.
    import pandas as pd

    column = pd.Series(["3", "NA", "", "-99"])
    valid = pd.Series([True, False, False, False])
    zero = SimpleNamespace(blank_means="0", missing_values=["NA", "-99"])
    assert settled_mask(column, zero, valid).tolist() == [True, True, True, False]
    kept = SimpleNamespace(blank_means=None, missing_values=["NA"])
    assert settled_mask(column, kept, valid).tolist() == [True, False, False, False]


def test_settled_mask_matches_a_missing_code_in_a_float_column():
    # SPSS and Stata give float columns: the code "99" is the cell 99.0.
    import pandas as pd

    column = pd.Series([1.0, 99.0, None, 2.5])
    valid = pd.Series([True, True, False, True])
    coded = SimpleNamespace(blank_means=None, missing_values=["99"])
    assert settled_mask(column, coded, valid).tolist() == [True, False, False, True]
    text = pd.Series(["1", "99", None, "x"])
    assert settled_mask(text, coded, valid).tolist() == [True, False, False, True]


class _RunContext(Host):
    """The parts of the step context that ``propose.run`` reads."""

    def __init__(self, card, settings, llm, loaded, objective, kind="explore_dataset"):
        super().__init__(llm, settings)
        self.params = case_params(objective, kind=kind)
        self.attempt = 1
        self.request = SimpleNamespace(inputs=SimpleNamespace(feedback=[]))
        self._files = {
            ("describe", propose.CARD): card.model_dump(mode="json"),
            ("ingest", propose.INGEST): loaded.to_report(),
        }
        self._table = loaded.frame.to_parquet()

    def exists(self, step, name):
        return False

    def read_json(self, step, name):
        return self._files[(step, name)]

    def read_bytes(self, step, name):
        return self._table


def _run(so_csv, settings, objective):
    loaded = read_dataset(so_csv, "so.csv")
    built = build_card(loaded, profile(loaded.frame, loaded, settings), settings, {}, [])
    card = DataCard.model_validate(json.loads(built.model_dump_json()))
    ctx = _RunContext(card, settings, ScriptedLLM(), loaded, objective)
    return propose.run(ctx).outputs[propose.QUESTIONS]


@pytest.mark.parametrize("kind", ["test", "compare", "explain"])
def test_a_run_that_is_not_exploring_proposes_nothing_and_calls_no_model(so_csv, settings, kind):
    loaded = read_dataset(so_csv, "so.csv")
    built = build_card(loaded, profile(loaded.frame, loaded, settings), settings, {}, [])
    card = DataCard.model_validate(json.loads(built.model_dump_json()))
    llm = ScriptedLLM()
    ctx = _RunContext(card, settings, llm, loaded, "Does salary change satisfaction?", kind=kind)
    assert propose.run(ctx).outputs == {} and llm.calls == []


def test_every_proposed_question_is_in_card_variables_with_a_code_counted_n(so_csv, settings):
    doc = _run(so_csv, settings, None)
    assert all(set(q) >= {"id", "text", "variables", "n_complete"} for q in doc["questions"])
    assert all("family" not in q and "outcome" not in q for q in doc["questions"])


def test_no_objective_means_no_match_even_when_the_model_says_so(so_csv, settings):
    # The fake model answers matches_objective: true for Q2 whatever the run asked.
    doc = _run(so_csv, settings, None)
    assert doc["objective"] is None
    assert all("matches_objective" not in q for q in doc["questions"])


def test_with_an_objective_the_match_is_kept(so_csv, settings):
    doc = _run(so_csv, settings, "How does coding experience relate to satisfaction?")
    assert [q["matches_objective"] for q in doc["questions"]].count(True) == 1


def test_a_rerun_replays_the_call_with_the_same_questions_and_log(card, settings, tmp_path):
    llm = ScriptedLLM(
        propose=lambda c: {
            "questions": [question("Q1"), question("Q2", variables=["JobSat", "Salary"])]
        }
    )
    logs = DirectoryLogStore(tmp_path)
    first = propose.ask_questions(
        host(llm, settings, logs), card, ResearchCase.from_params(case_params(), settled=False), ""
    )
    assert len(llm.calls) == 2  # the answer and its repair
    again = propose.ask_questions(
        host(llm, settings, logs), card, ResearchCase.from_params(case_params(), settled=False), ""
    )
    assert len(llm.calls) == 2 and again == first
    assert [q["id"] for q in again[0]] == ["Q1"] and again[1]["repairs"]


def first_try_then(repair):
    """Q1 is valid on the first try and Q2 is not; ``repair`` answers the repair."""

    def reply(call: Call):
        bad = question("Q2", variables=["JobSat", "Salary"])
        return repair if call.repair else {"questions": [question("Q1"), bad]}

    return reply


def test_a_repair_with_only_broken_questions_keeps_the_first_tries_valid_ones(card, settings):
    broken = {"questions": [question("Q2", variables=["JobSat", "Salary"])]}
    accepted, log = ask(card, settings, ScriptedLLM(propose=first_try_then(broken)))
    assert [q["id"] for q in accepted] == ["Q1"] and log["repairs"]


def test_a_repair_that_renumbers_a_question_does_not_repeat_it(card, settings):
    # Q1 of the first try comes back as Q2, with other spacing and case.
    again = question("Q2", text="  does JOB satisfaction differ  by remote work? ")
    accepted, _ = ask(card, settings, ScriptedLLM(propose=first_try_then({"questions": [again]})))
    assert [q["id"] for q in accepted] == ["Q2"]


def test_a_repair_that_reuses_an_id_for_another_question_keeps_both(card, settings):
    other = question(
        "Q1",
        text="Does experience rise with years of coding?",
        variables=["JobSat", "YearsCode"],
    )
    accepted, _ = ask(card, settings, ScriptedLLM(propose=first_try_then({"questions": [other]})))
    assert [q["id"] for q in accepted] == ["Q1", "Q2"]
    assert [q["text"] for q in accepted] == [other["text"], question()["text"]]


def test_a_provider_error_on_the_repair_keeps_the_first_tries_valid_questions(card, settings):
    llm = ScriptedLLM(propose=first_try_then(RuntimeError("boom")))
    accepted, log = ask(card, settings, llm)
    assert [q["id"] for q in accepted] == ["Q1"] and log["errors"]


def test_the_intent_and_the_context_reach_the_propose_prompt(card, settings):
    llm = ScriptedLLM()
    ask(
        card,
        settings,
        llm,
        "Does salary change satisfaction?",
        kind="compare",
        intent="Choose between two pay schemes for our team",
        context="A small team of remote developers",
        domains=("software engineering",),
    )
    (call,) = llm.of("propose")
    assert "Researcher's intent (compare): Choose between two pay schemes for our team" in call.user
    assert "Context: A small team of remote developers" in call.user
    assert "Objective: Does salary change satisfaction?" in call.user
    assert 'Domains: ["software engineering"]' in call.user


def test_the_clarifications_reach_the_propose_prompt_only_when_there_are_any(card, settings):
    llm = ScriptedLLM()
    ask(card, settings, llm, context="A small team", clarifications=(("Which team?", "Backend"),))
    ask(card, settings, llm)
    with_answers, without = llm.of("propose")
    assert "Context: A small team\nResearcher's clarifications: Q: Which team? A: Backend" in (
        with_answers.user
    )
    assert "clarifications" not in without.user and "Context: none" in without.user


def test_a_case_without_a_problem_gives_no_objective_and_an_empty_context(card, settings):
    llm = ScriptedLLM()
    ask(card, settings, llm)
    (call,) = llm.of("propose")
    assert "Objective: No objective was given" in call.user and "Context: none" in call.user


def test_a_question_without_a_rationale_is_a_concern_not_a_rejection(card):
    q = Question.model_validate(question(rationale="  "))
    assert any("rationale" in c for c in propose.concerns(card, q))


def test_a_missing_or_invalid_case_fails_the_step(so_csv, settings):
    loaded = read_dataset(so_csv, "so.csv")
    built = build_card(loaded, profile(loaded.frame, loaded, settings), settings, {}, [])
    card = DataCard.model_validate(json.loads(built.model_dump_json()))
    for params in ({}, {"case": {"intent": {"kind": "test", "text": "short"}}}):
        ctx = _RunContext(card, settings, ScriptedLLM(), loaded, None)
        ctx.params = params
        with pytest.raises(StepError) as raised:
            propose.run(ctx)
        assert raised.value.code == "VALIDATION_ERROR" and "case" in str(raised.value)

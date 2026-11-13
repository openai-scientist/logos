"""What the spans of a whole run say about how the stage uses the harness."""

from __future__ import annotations

import asyncio
import threading
import time
from collections import Counter

from logos_dataset.engine import build_spec
from tests.flow.test_dataset_engine import POLICY, SETTINGS, create_inputs, flow, start


def _spans(h) -> list[dict]:
    return [e.payload for e in h.platform.of_type("dataset.span")]


async def test_the_description_of_the_columns_is_one_fan_out_with_a_span_per_batch(tmp_path):
    h, model, _ = await flow(tmp_path, fresh=True)
    kinds = Counter(s["kind"] for s in _spans(h))
    # one batch of the standard table: the describe call ran through the harness fan-out, which
    # emits its own span beside the span of the call
    assert model.structured["describe"] == 1
    assert kinds["fanout"] == 1
    assert [s["name"] for s in _spans(h) if s["kind"] == "fanout"] == ["describe[0]"]


async def test_the_screening_computes_in_the_background_and_ends_on_an_accepted_result(tmp_path):
    h, _, _ = await flow(tmp_path, fresh=True)
    derived = [s for s in _spans(h) if s["kind"] == "derive"]
    assert derived and {s["name"] for s in derived} == {"description", "screening"}
    # a result whose inputs changed under it is dropped (cancelled) and computed again; the last
    # computation of the run is the one the findings come from
    assert {s["result"] for s in derived} <= {"accepted", "cancelled"}
    assert derived[-1]["result"] == "accepted"
    # the description derives again when its inputs change but then finds nothing left to describe:
    # the model was asked once
    assert Counter(s["kind"] for s in _spans(h))["fanout"] == 1


class _SlowDescription:
    """The standard script with a slow first description of the columns, which records when each
    description call began and ended."""

    def __init__(self, model, seconds: float) -> None:
        self.model, self.seconds = model, seconds
        self.began: list[float] = []
        self.ended: list[float] = []

    def __getattr__(self, name):
        return getattr(self.model, name)

    def complete(self, messages, tools, **kwargs):
        before = self.model.structured["describe"]
        began = time.monotonic()
        reply = self.model.complete(messages, tools, **kwargs)
        if self.model.structured["describe"] == before:
            return reply
        self.began.append(began)
        time.sleep(self.seconds)
        self.ended.append(time.monotonic())
        return reply


async def _first_question_and_description(tmp_path, monkeypatch, concurrency: int):
    from logos_dataset import confirmations, population
    from logos_dataset.items import dictionary_call

    shown = {"sent": False}
    real = confirmations.pending

    def two_words(ws):
        """Two suggestions of code that need no model: they make a card to ask as soon as the
        prelude is done."""
        if shown["sent"] or dictionary_call(ws) is None:
            return real(ws)
        return [
            {
                "kind": "na_word",
                "column": c,
                "answer": {"word": "NA", "answer": "missing"},
                "line": f"{c}: the word 'NA' means no answer",
            }
            for c in ("A", "B")
        ]

    monkeypatch.setattr(confirmations, "pending", two_words)
    # this test is about the confirmation card: no question for who the question is about comes
    # before it
    monkeypatch.setattr(population, "question_of", lambda ws: None)
    h, model = await start(tmp_path)
    slow = _SlowDescription(model, 1.0)
    h = type(h)(
        build_spec(),
        tmp_path / "runs2",
        client_factory=lambda role, _config, _usage, _settings: slow,
        settings={**SETTINGS, "concurrency": concurrency},
    )
    async with await h.start() as h:
        run = await h.create("light", inputs=create_inputs(h), permission_policy=POLICY)
        opened = None
        for _ in range(600):
            state = await h.state(run)
            if state["phase"] == "awaiting_researcher":
                opened = time.monotonic()
                header = state["open_gate"]["header"]
                break
            await asyncio.sleep(0.02)
        else:
            raise AssertionError("no question came")
        return header, opened, slow


async def test_the_first_question_opens_while_the_columns_are_still_being_described(
    tmp_path, monkeypatch
):
    header, opened, slow = await _first_question_and_description(tmp_path, monkeypatch, 2)
    assert header == "Confirm"
    # the description began and had not ended when the card was put to the researcher
    assert slow.began and not slow.ended


async def test_the_outcome_question_opens_while_the_screening_is_still_computing(
    tmp_path, monkeypatch
):
    from logos_dataset import screen

    release, done = threading.Event(), threading.Event()
    start_screening = screen.start_background

    def held(ws, compute):
        """The screening of the prelude, held until the test lets it go."""

        def slow():
            release.wait(60)
            try:
                return compute()
            finally:
                done.set()

        start_screening(ws, slow)

    monkeypatch.setattr(screen, "start_background", held)
    h, _ = await start(tmp_path)
    headers: list[str] = []
    try:
        async with h:
            run = await h.create("light", inputs=create_inputs(h), permission_policy=POLICY)
            for _ in range(600):
                state = await h.state(run)
                assert state["phase"] not in ("published", "failed", "cancelled"), state
                if state["phase"] == "awaiting_researcher":
                    gate = state["open_gate"]
                    headers.append(gate["header"])
                    if gate["header"] == "Outcome":
                        break
                    answered = await h.answer(
                        run, gate["gate_id"], action="answer", option_id=gate["default_option_id"]
                    )
                    assert answered.status_code == 200, answered.text
                await asyncio.sleep(0.02)
            else:
                raise AssertionError(f"no Outcome question while the screening ran: {headers}")
            # the question reads the map and the dictionary, not the findings: it did not wait
            assert not done.is_set()
            assert headers == ["Audience", "Outcome"]
    finally:
        release.set()

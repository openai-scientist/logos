import asyncio
import json
from types import SimpleNamespace
from uuid import uuid4

import pytest

from management.core.errors import APIError
from management.explore import ask_progress, paper_answers
from management.explore.paper_answers import cited_sentences, grounded_markdown, support
from management.papers.citations import normalize_citations


def test_cited_sentence_filter_keeps_decimal_and_post_punctuation_citations():
    assert cited_sentences("Accuracy is 78.4. [1] An unsupported claim. Another finding [2].") == [
        "Accuracy is 78.4. [1]",
        "Another finding [2].",
    ]


def test_support_is_a_lexical_indicator():
    assert support("accuracy score 78", "The accuracy score was 78") == "strong"
    assert support("unrelated topic", "The accuracy score was 78") == "weak"


def test_grounded_markdown_retains_table_structure_and_removes_uncited_rows():
    source = (
        "A cited introduction [1]. An unsupported claim.\n\n"
        "| Claim [1] | Evidence [1] |\n"
        "|---|---|\n"
        "| Retrieved paper excerpt [1] | Attention is used by the Transformer. [1] |\n"
        "| Unsupported value | 123 [9] |\n\n"
        "Another cited finding [1]."
    )
    normalized, _ = normalize_citations(source, 1)
    text, supported = grounded_markdown(normalized)
    assert text == (
        "A cited introduction [1].\n\n"
        "| Claim [1] | Evidence [1] |\n"
        "|---|---|\n"
        "| Retrieved paper excerpt [1] | Attention is used by the Transformer. [1] |\n\n"
        "Another cited finding [1]."
    )
    assert len(supported) == 3


def test_table_header_citation_does_not_justify_uncited_body():
    text, supported = grounded_markdown("| Result [1] | Value |\n|---|---|\n| Claim | 100 |")
    assert text == "" and supported == []


def test_prose_keeps_a_citation_on_the_following_line():
    text, supported = grounded_markdown("First claim.\n[1]\n\nSecond claim [2].")
    assert text == "First claim.\n[1]\n\nSecond claim [2]."
    assert supported == ["First claim.\n[1]", "Second claim [2]."]


@pytest.mark.asyncio
async def test_verification_rejects_contradiction_uncited_cell_and_inexact_quote(monkeypatch):
    async def complete(*_args, **_kwargs):
        return json.dumps(
            {
                "claims": [
                    {"id": 0, "status": "contradicted", "evidence": []},
                    {"id": 1, "status": "supported", "spans": ["1:999"]},
                    {
                        "id": 2,
                        "status": "supported",
                        "spans": ["1:0"],
                    },
                ]
            }
        )

    monkeypatch.setattr(paper_answers, "complete", complete)
    text, quotes = await paper_answers.verify_claims(
        None,
        None,
        "The score is not 78 [1].\n| Claim | Value |\n|---|---|\n"
        "| Score is 99 [1] | 99% |\n| Score is 78 [1] | Missing |",
        [{"content": "The score is 78."}],
    )
    assert "not 78" not in text and "Score is 99" not in text and "99%" not in text
    assert "Score is 78 [1]" in text
    assert quotes == {1: "The score is 78."}


@pytest.mark.asyncio
async def test_answer_deadline_includes_verification_and_is_distinct(monkeypatch):
    async def slow(*_args):
        await asyncio.Event().wait()

    monkeypatch.setattr(paper_answers, "_answer", slow)
    state = SimpleNamespace(settings=SimpleNamespace(explorer_timeout_seconds=0.01))
    with pytest.raises(APIError) as error:
        await paper_answers.answer(state, None, None, [], "question")
    assert error.value.code == "PAPER_MODEL_ERROR"
    assert error.value.reason == "request_timeout"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure,remaining,attempts",
    [
        ("provider_transient", 60, 2),
        ("provider_transient", 1, 1),
        (None, 60, 1),
        ("cancel", 60, 1),
    ],
)
async def test_verification_retry_is_bounded_and_cancellable(
    monkeypatch, failure, remaining, attempts
):
    calls = 0

    async def complete(*_args, **_kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            if failure == "cancel":
                raise asyncio.CancelledError
            raise APIError(502, "PAPER_MODEL_ERROR", "failed", reason=failure)
        return "verified"

    monkeypatch.setattr(paper_answers, "complete", complete)
    token = paper_answers._paper_deadline.set(asyncio.get_running_loop().time() + remaining)
    try:
        if attempts == 2:
            assert await paper_answers._verify_completion(None, None, "", "") == "verified"
        elif failure == "cancel":
            with pytest.raises(asyncio.CancelledError):
                await paper_answers._verify_completion(None, None, "", "")
        else:
            with pytest.raises(APIError):
                await paper_answers._verify_completion(None, None, "", "")
        assert calls == attempts
    finally:
        paper_answers._paper_deadline.reset(token)


@pytest.mark.asyncio
async def test_verification_retry_stops_after_two_failures(monkeypatch):
    calls = 0

    async def complete(*_args, **_kwargs):
        nonlocal calls
        calls += 1
        raise APIError(502, "PAPER_MODEL_ERROR", "failed", reason="provider_transient")

    monkeypatch.setattr(paper_answers, "complete", complete)
    token = paper_answers._paper_deadline.set(asyncio.get_running_loop().time() + 60)
    try:
        with pytest.raises(APIError):
            await paper_answers._verify_completion(None, None, "", "")
        assert calls == 2
    finally:
        paper_answers._paper_deadline.reset(token)


@pytest.mark.asyncio
async def test_verification_progress_is_emitted_once_only_when_claims_are_checked(monkeypatch):
    events = []
    attempts = 0

    async def complete(*_args, **_kwargs):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise APIError(502, "PAPER_MODEL_ERROR", "failed", reason="provider_transient")
        return json.dumps({"claims": [{"id": 0, "status": "supported", "spans": ["1:0"]}]})

    monkeypatch.setattr(paper_answers, "complete", complete)
    tokens = ask_progress.bind(events.append, lambda: None)
    deadline = paper_answers._paper_deadline.set(asyncio.get_running_loop().time() + 60)
    try:
        assert await paper_answers.verify_claims(None, None, "No citations.", []) == ("", {})
        assert events == []
        ask_progress.emit("synthesize", "Generating an answer from retrieved excerpts")
        await paper_answers.verify_claims(None, None, "Score 78 [1].", [{"content": "Score 78."}])
        assert attempts == 2
        assert [(event["type"], event["label"]) for event in events] == [
            ("synthesize", "Generating an answer from retrieved excerpts"),
            ("verify", "Checking citations"),
        ]
    finally:
        paper_answers._paper_deadline.reset(deadline)
        ask_progress.reset(tokens)


@pytest.mark.asyncio
async def test_ambiguous_followup_requests_clarification_without_retrieval(monkeypatch):
    file_id = uuid4()
    row = SimpleNamespace(status="ready", sha256="hash", pipeline_version="v1")
    file = SimpleNamespace(id=file_id, original_filename="paper.pdf", sha256="hash")

    async def sources(*_args):
        return [(row, file)]

    class DB:
        async def get(self, *_args):
            return None

    monkeypatch.setattr(paper_answers, "sources", sources)
    result = await paper_answers._answer(None, DB(), uuid4(), [file_id], "What about it?")
    assert result["clarification"] is True
    assert result["not_found"] is False and result["citations"] == []


@pytest.mark.asyncio
async def test_table_context_source_identity_and_cross_paper_relation(monkeypatch):
    async def complete(*args, **_kwargs):
        data = json.loads(args[-1])
        assert data["claims"][0]["row"] == "Accuracy"
        assert data["claims"][0]["column"] == "Paper 1"
        assert [e["paper"] for e in data["evidence"]] == ["Paper 1", "Paper 2"]
        return json.dumps(
            {
                "claims": [
                    {"id": 0, "status": "supported", "spans": ["2:0"]},
                    {"id": 1, "status": "supported", "spans": ["1:0"]},
                    {"id": 2, "status": "supported", "spans": ["1:0"]},
                ]
            }
        )

    monkeypatch.setattr(paper_answers, "complete", complete)
    text, _ = await paper_answers.verify_claims(
        None,
        None,
        "| Metric | Paper 1 | Paper 2 |\n|---|---|---|\n"
        "| Accuracy | 92% [2] | 80% [1] |\nBoth papers use 80% [1].",
        [{"file_id": "a", "content": "80%"}, {"file_id": "b", "content": "92%"}],
        {"a": {"filename": "a.pdf"}, "b": {"filename": "b.pdf"}},
        "so sánh",
    )
    assert "| Accuracy | Chưa đủ bằng chứng | Chưa đủ bằng chứng |" in text
    assert "Both papers" not in text


@pytest.mark.asyncio
async def test_escaped_pipe_and_multiple_sentences_are_checked_as_one_cell(monkeypatch):
    async def complete(*args, **_kwargs):
        claims = json.loads(args[-1])["claims"]
        assert len(claims) == 1 and claims[0]["text"] == r"Uses A \| B. Then C [1]"
        return json.dumps({"claims": [{"id": 0, "status": "insufficient", "evidence": []}]})

    monkeypatch.setattr(paper_answers, "complete", complete)
    text, _ = await paper_answers.verify_claims(
        None,
        None,
        "| Dimension | Value |\n|---|---|\n| Method | Uses A \\| B. Then C [1] |",
        [{"content": "A or B"}],
    )
    assert text.endswith("| Method | Insufficient evidence |")


@pytest.mark.asyncio
async def test_canonical_row_labels_are_structural_but_factual_labels_are_not(monkeypatch):
    async def complete(*_args, **_kwargs):
        return json.dumps(
            {
                "claims": [
                    {"id": 0, "status": "supported", "spans": ["1:0"]},
                    {"id": 1, "status": "supported", "spans": ["1:0"]},
                ]
            }
        )

    monkeypatch.setattr(paper_answers, "complete", complete)
    text, _ = await paper_answers.verify_claims(
        None,
        None,
        "| Dimension | Paper |\n|---|---|\n"
        "| **Results:** | Score 78 [1] |\n| 99% accuracy | Score 78 [1] |",
        [{"content": "Score 78."}],
    )
    assert "| **Results:** | Score 78 [1] |" in text
    assert "99% accuracy" not in text and "| Insufficient evidence |" in text

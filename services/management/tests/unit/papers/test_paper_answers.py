import json

import pytest

from management.explore import paper_answers
from management.explore.paper_answers import grounded_markdown
from management.papers.citations import normalize_citations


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

from pathlib import Path

import pytest
from httpx import AsyncClient

from management.core.privacy import render_markdown
from tests.helpers.harness import ORIGIN, Harness

PRIVACY = "/api/v1/privacy"
DOCUMENT = Path(__file__).resolve().parents[5] / "docs" / "privacy.md"


def markdown_of(statement: dict) -> str:
    """The statement in the response, written the way the document is."""
    lines = [f"# {statement['title']}"]
    for section in statement["sections"]:
        lines += ["", f"## {section['heading']}"]
        for paragraph in section["paragraphs"]:
            lines += ["", paragraph]
        if section["points"]:
            lines += [""] + [f"- {point}" for point in section["points"]]
    return "\n".join(lines) + "\n"


@pytest.mark.asyncio
async def test_the_privacy_route_answers_without_sign_in_and_matches_the_document(
    harness: Harness,
) -> None:
    async with AsyncClient(transport=harness.transport, base_url=ORIGIN) as anonymous:
        response = await anonymous.get(PRIVACY)
    assert response.status_code == 200, response.text
    statement = response.json()["data"]

    assert DOCUMENT.is_file()
    assert markdown_of(statement) == DOCUMENT.read_text(encoding="utf-8")
    assert render_markdown() == DOCUMENT.read_text(encoding="utf-8")


@pytest.mark.asyncio
async def test_the_statement_names_what_leaves_and_where_it_goes(harness: Harness) -> None:
    async with AsyncClient(transport=harness.transport, base_url=ORIGIN) as anonymous:
        statement = (await anonymous.get(PRIVACY)).json()["data"]
    text = markdown_of(statement)
    for named in ("Column names", "Level labels", "Aggregates", "research case", "Literature"):
        assert named in text
    for service in ("Resend", "Cloudflare R2", "model gateway", "Dataset repositories"):
        assert service in text
    headings = [section["heading"] for section in statement["sections"]]
    for topic in ("Delete a project", "Retention", "Delete your account", "Keys"):
        assert topic in headings
    # It promises nothing about sensitive data staying on the machine, and names no router host.
    assert "does not promise that sensitive data never leaves" in text
    assert "oraltest" not in text and "9router" not in text

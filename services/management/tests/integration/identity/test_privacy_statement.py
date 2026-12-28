import pytest
from httpx import AsyncClient

from tests.helpers.harness import ORIGIN, Harness

PRIVACY = "/api/v1/privacy"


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
async def test_the_statement_names_what_leaves_and_where_it_goes(harness: Harness) -> None:
    async with AsyncClient(transport=harness.transport, base_url=ORIGIN) as anonymous:
        response = await anonymous.get(PRIVACY)
    assert response.status_code == 200, response.text  # no sign-in is needed
    statement = response.json()["data"]
    text = markdown_of(statement)
    for named in ("Column names", "Level labels", "Aggregates", "research context", "Literature"):
        assert named in text
    for service in ("Resend", "Cloudflare R2", "model gateway", "Dataset repositories"):
        assert service in text
    headings = [section["heading"] for section in statement["sections"]]
    for topic in ("Delete a project", "Retention", "Delete your account", "Keys"):
        assert topic in headings
    # It promises nothing about sensitive data staying on the machine, and names no router host.
    assert "does not promise that sensitive data never leaves" in text
    # It says that rows can reach a model, and when they are held back (`workspace/exposure.py`).
    assert "Rows and values of your table can reach a model" in text
    assert "never sees a row" not in text
    assert "oraltest" not in text and "9router" not in text

"""The privacy statement: what leaves the host, where it goes, and how delete and retention work.

The text lives here as data. `GET /privacy` returns it, and `docs/privacy.md` is the same text
rendered as Markdown (`render_markdown`); a test keeps the two equal. Change the text here, then
write the file again.
"""

from fastapi import APIRouter
from pydantic import BaseModel

from management.core.responses import ApiResponse, ok

TITLE = "Privacy statement"


class PrivacySection(BaseModel):
    heading: str
    paragraphs: list[str]
    points: list[str] = []


class PrivacyStatement(BaseModel):
    title: str
    sections: list[PrivacySection]


SECTIONS = [
    PrivacySection(
        heading="What this covers",
        paragraphs=[
            "This is what the Platform does with the data you add: your dataset files, your "
            "research case and the work of the research runs. It describes what the code does. "
            "It does not promise that sensitive data never leaves the machine that hosts the "
            "Platform: read the next sections before you add data that you may not share.",
        ],
    ),
    PrivacySection(
        heading="What leaves the host",
        paragraphs=[
            "A model never sees a row of your table. The following do leave the host, in "
            "requests to the services named in the next section:",
        ],
        points=[
            "Column names and the types the Platform finds for them.",
            "Level labels of a categorical column, only when at least 5 rows hold the level "
            "(the minimum cell count, 5 by default).",
            "Aggregates computed by code: counts, means, estimates and similar summaries.",
            "Your research case: the problem, the intent, the context and the references you "
            "wrote.",
            "Literature queries: the search terms a stage sends to a literature service.",
            "Your email address, to send you sign-in codes and notices.",
        ],
    ),
    PrivacySection(
        heading="Local data card releases",
        paragraphs=[
            "A Local Node releases a signed data card with column positions, types, fixed flags "
            "and rounded aggregate counts. Some releases contain only fixed bands. A data card "
            "may include a rounded mean and standard deviation when its disclosure floor permits.",
            "The card withholds category values, category labels, user-missing codes, "
            "multi-response separators, quantiles and extremes. Names may be positional aliases. "
            "The Platform uses the column names or aliases already shared at registration when "
            "it displays the released card.",
        ],
    ),
    PrivacySection(
        heading="Where it goes",
        paragraphs=["Each item goes only to the service that needs it:"],
        points=[
            "The model gateway that the administrator of this Platform chose. It receives the "
            "prompts of the stages and of the AI PI. Ask the administrator which provider "
            "stands behind it and under which terms.",
            "Literature services, to look up papers and check references.",
            "Dataset repositories, when a stage searches for or imports a public dataset.",
            "Resend, to deliver email.",
            "Cloudflare R2, to store files, when the administrator set it up. Otherwise files "
            "stay on the disk of the host.",
        ],
    ),
    PrivacySection(
        heading="Keys",
        paragraphs=[
            "Model keys that you or the administrator saved are stored encrypted by the "
            "Platform. A key travels with a request to an engine and is held in the memory of "
            "that engine only. Engines do not write keys to their run files.",
        ],
    ),
    PrivacySection(
        heading="Delete a project",
        paragraphs=[
            "Deleting a project removes its rows and its stored files from the Platform "
            "straight away. The engines and the AI PI keep their own working copy of each run: the "
            "table the dataset stage read, the inputs of each stage and the record of each "
            "consultation. The Platform asks each of them to delete its copy, and asks again "
            "until the service answers, so a service that is down delays the deletion but does "
            "not cancel it.",
            "The audit log keeps which actions happened in the project, under its id, and "
            "loses their details, such as project, dataset and file names. A dataset that a "
            "run used cannot be deleted alone; delete the project instead.",
        ],
    ),
    PrivacySection(
        heading="Retention",
        paragraphs=[
            "Ninety days after a research run ends, its engines delete their copy of the run "
            "(the administrator can change the number of days). The Platform keeps the run's "
            "record and its published artifacts until you delete the project. A later rerun "
            "of a stage whose engine copy is gone starts that stage from its first step.",
        ],
    ),
    PrivacySection(
        heading="Delete your account",
        paragraphs=[
            "You can delete your account while you own no project: delete your projects or "
            "hand them over first. Deleting the account erases your email address, your name, "
            "your picture and your Google link, ends all your sessions and removes you from the "
            "projects you joined. What you added to other people's projects stays there, shown "
            "as a deleted user. The audit log keeps your user id and no email address.",
        ],
    ),
    PrivacySection(
        heading="What this statement does not cover",
        paragraphs=[
            "Copies that the operator of the host makes, such as backups of the database and "
            "of the storage, and copies that a model, literature, repository, email or storage "
            "service keeps under its own terms. A flag on a column that may hold personal data "
            "is a warning to you: the Platform does not block the column.",
        ],
    ),
]

STATEMENT = PrivacyStatement(title=TITLE, sections=SECTIONS)


def render_markdown() -> str:
    """The statement as the Markdown file `docs/privacy.md`."""
    lines = [f"# {TITLE}"]
    for section in SECTIONS:
        lines += ["", f"## {section.heading}"]
        for paragraph in section.paragraphs:
            lines += ["", paragraph]
        if section.points:
            lines.append("")
            lines += [f"- {point}" for point in section.points]
    return "\n".join(lines) + "\n"


router = APIRouter(tags=["privacy"])


@router.get(
    "/privacy",
    response_model=ApiResponse[PrivacyStatement],
    summary="Read the privacy statement",
    description="Public: no sign-in is needed. The same text is in `docs/privacy.md`.",
)
async def privacy() -> ApiResponse[PrivacyStatement]:
    return ok(STATEMENT)

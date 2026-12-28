"""The privacy statement: what leaves the host, where it goes, and how delete and retention work.

The text lives here as data and `GET /privacy` returns it.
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
            "documents and the work in your Workspaces. It describes what the code does. "
            "It does not promise that sensitive data never leaves the machine that hosts the "
            "Platform: read the next sections before you add data that you may not share.",
        ],
    ),
    PrivacySection(
        heading="What leaves the host",
        paragraphs=[
            "Rows and values of your table can reach a model. The agents read the data as it is "
            "unless a column of the dataset is marked or found as personal data while the "
            "project masks personal data, or the dataset is classified confidential or "
            "restricted. For those datasets the agents get names, labels and summaries computed "
            "by code instead of rows. The following leave the host, in requests to the services "
            "named in the next section:",
        ],
        points=[
            "Rows and values of a dataset that is not held back as described above.",
            "Column names and the types the Platform finds for them.",
            "Level labels of a categorical column. For a dataset held back, only when at least 5 "
            "rows hold the level (the minimum cell count, 5 by default).",
            "Aggregates computed by code: counts, means, estimates and similar summaries.",
            "What you write to an agent, and the research context and documents it reads to "
            "answer.",
            "Literature queries: the search terms an agent sends to a literature service.",
            "Your email address, to send you sign-in codes and notices.",
        ],
    ),
    PrivacySection(
        heading="Where it goes",
        paragraphs=["Each item goes only to the service that needs it:"],
        points=[
            "The model gateway that the administrator of this Platform chose. It receives the "
            "prompts of the agents in your Workspaces. Ask the administrator which provider "
            "stands behind it and under which terms.",
            "Literature services, to look up papers and check references.",
            "Dataset repositories, when an agent searches for or imports a public dataset.",
            "Resend, to deliver email.",
            "Cloudflare R2, to store files, when the administrator set it up. Otherwise files "
            "stay on the disk of the host.",
        ],
    ),
    PrivacySection(
        heading="Keys",
        paragraphs=[
            "Model keys that you or the administrator saved are stored encrypted by the Platform.",
        ],
    ),
    PrivacySection(
        heading="Delete a project",
        paragraphs=[
            "Deleting a project removes its rows and its stored files from the Platform "
            "straight away.",
            "The audit log keeps which actions happened in the project, under its id, and "
            "loses their details, such as project, dataset and file names. A dataset that a "
            "Workspace works on cannot be deleted alone; delete the project instead.",
        ],
    ),
    PrivacySection(
        heading="Retention",
        paragraphs=[
            "The Platform keeps your work, its record and its files until you delete the project.",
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
            "service keeps under its own terms. The Platform finds columns of personal data by "
            "their names and values and can miss one: check the marks of a dataset before you "
            "use it.",
        ],
    ),
]

STATEMENT = PrivacyStatement(title=TITLE, sections=SECTIONS)


router = APIRouter(tags=["privacy"])


@router.get(
    "/privacy",
    response_model=ApiResponse[PrivacyStatement],
    summary="Read the privacy statement",
    description="Public: no sign-in is needed.",
)
async def privacy() -> ApiResponse[PrivacyStatement]:
    return ok(STATEMENT)

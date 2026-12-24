from httpx import AsyncClient

from tests.helpers.identity import mutation_headers
from tests.helpers.projects import PROJECTS, create_project

CSV = b"student_id,school,exam_score\n1,A,70\n2,B,81\n"


async def upload_dataset(
    client: AsyncClient,
    session: dict,
    project_id: str,
    *,
    name: str = "Exam scores",
    content: bytes = CSV,
    filename: str = "scores.csv",
):
    return await client.post(
        f"{PROJECTS}/{project_id}/datasets",
        data={"name": name},
        files={"file": (filename, content, "text/csv")},
        headers=mutation_headers(session["csrf_token"]),
    )


async def ready_project(client: AsyncClient, session: dict) -> tuple[dict, dict]:
    """A project with one dataset version."""
    project = await create_project(client, session)
    dataset = (await upload_dataset(client, session, project["id"])).json()["data"]
    return project, dataset["latest_version"]


async def intake_version(client: AsyncClient, project_id: str, dataset_id: str) -> str:
    """The version a Workspace opens: the intake the upload made of the original file."""
    answer = await client.get(
        f"{PROJECTS}/{project_id}/datasets/{dataset_id}/versions", params={"kind": "intake"}
    )
    (intake,) = answer.json()["data"]
    return intake["id"]


async def open_in_workspace(
    client: AsyncClient, session: dict, project_id: str, version_id: str
) -> None:
    """A data Workspace opened from the version: its recipe names the version from then on."""
    base = f"{PROJECTS}/{project_id}/workspaces"
    headers = mutation_headers(session["csrf_token"])
    made = await client.post(base, json={"kind": "data", "name": "Data"}, headers=headers)
    assert made.status_code == 201, made.text
    opened = await client.post(
        f"{base}/{made.json()['data']['id']}/data/open",
        json={"version_id": version_id, "purpose": "predict_or_test", "outcome": None},
        headers=headers,
    )
    assert opened.status_code == 201, opened.text


TABLE = {"type": "table", "schema": "public", "name": "scores"}


def stored_files(tmp_path) -> list:
    return [path for path in (tmp_path / "storage").rglob("*") if path.is_file()]


async def import_dataset(
    client: AsyncClient,
    session: dict,
    project_id: str,
    connection_id: str,
    source: dict = TABLE,
    *,
    name: str = "Exam scores",
    **more: object,
):
    return await client.post(
        f"{PROJECTS}/{project_id}/datasets/from-connection",
        json={"name": name, "connection_id": connection_id, "source": source, **more},
        headers=mutation_headers(session["csrf_token"]),
    )


async def import_version(
    client: AsyncClient,
    session: dict,
    project_id: str,
    dataset_id: str,
    connection_id: str,
    source: dict = TABLE,
):
    return await client.post(
        f"{PROJECTS}/{project_id}/datasets/{dataset_id}/versions/from-connection",
        json={"connection_id": connection_id, "source": source},
        headers=mutation_headers(session["csrf_token"]),
    )


async def save(client: AsyncClient, session: dict, project_id: str, section: str, **values):
    url = f"{PROJECTS}/{project_id}/settings"
    version = (await client.get(url)).json()["data"]["version"]
    response = await client.patch(
        f"{url}/{section}",
        json={"version": version, "values": values},
        headers=mutation_headers(session["csrf_token"]),
    )
    assert response.status_code == 200, response.text

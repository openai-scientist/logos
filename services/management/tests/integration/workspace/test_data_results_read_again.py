"""The results of a data Workspace read again give the same package, the first screen with it,
and a file made after them still holds it: a reader never changes what the next one is given."""

from tests.helpers.harness import Harness
from tests.integration.workspace.test_workspace_eda_gate import _checked_and_sealed


async def test_results_read_twice_keep_their_first_screen_and_the_files_hold_it(
    harness: Harness,
):
    async with harness.client() as client:
        s, ws, _ = await _checked_and_sealed(harness, client)
        url = f"{s.base}/{ws['id']}/results"
        first = (await client.get(url)).json()["data"]
        again = (await client.get(url)).json()["data"]
        assert first["first_screen"] and again["first_screen"] == first["first_screen"]
        printed = (await client.get(f"{url}/files/overview.md")).text
        assert "## First screen" in printed and "**What it is**" in printed
        report = (await client.get(f"{url}/files/report.md")).text
        assert first["first_screen"]["what_it_is"] in report

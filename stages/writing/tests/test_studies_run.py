"""The whole engine on a record of several studies, from its intake to the submission package."""

import asyncio
import gzip
import io
import json
import re
import zipfile
from pathlib import Path

import pytest
from logos_contract import PLATFORM_EXPERIMENT_RESULT
from logos_engine.testing import EngineHarness

from logos_writing.engine import build_spec

from .support.author import Script
from .support.record_author import CardSources, RecordAuthorFactory
from .test_engine import _published

pytestmark = pytest.mark.slow

FIXTURES = Path(__file__).parent / "fixtures"
INPUTS = json.loads(gzip.decompress((FIXTURES / "studies_inputs.json.gz").read_bytes()))


@pytest.fixture(scope="module")
def run(tmp_path_factory) -> tuple[dict[str, str], Script]:
    """The files of the submission package, and what the writer was asked."""
    runs = tmp_path_factory.mktemp("studies")
    script = Script()

    async def go() -> dict:
        h = EngineHarness(
            build_spec(runs, fetch_factory=lambda ctx: CardSources(INPUTS["evidence"])),
            runs,
            client_factory=RecordAuthorFactory(script),
            settings={"section_writing": "free"},
        )
        await h.start()
        try:
            record = gzip.decompress((FIXTURES / "studies_erp.json.gz").read_bytes())
            evidence = json.dumps(INPUTS["evidence"]).encode()
            given = [
                h.platform.add_input(PLATFORM_EXPERIMENT_RESULT, record, "erp-1"),
                h.platform.add_input("hypothesis.evidence/v1", evidence, "ev-1"),
            ]
            params = {"case": INPUTS["case"]}
            return await _published(
                h, await h.create("auto", inputs={"artifacts": given, "params": params})
            )
        finally:
            await h.stop()

    files = asyncio.run(go())
    with zipfile.ZipFile(io.BytesIO(files["SubmissionPackage.zip"][1])) as z:
        kept = {
            n: z.read(n).decode() if n.endswith((".md", ".json", ".tex")) else ""
            for n in z.namelist()
        }
    return kept, script


def test_the_paper_is_published_with_what_the_studies_share_said_once(run):
    files, _ = run
    paper = files["paper.md"]
    assert "They differ in size, from 997 to 48,839 rows, and in the share" in paper
    assert paper.count("found no missing value") == 1
    assert "figures/calibration.pdf" in files
    # one command reruns each study: it is named once, and its code once
    code = paper[paper.index("## Code availability") : paper.index("## Use of AI")]
    assert code.count("(rerun.py)") == 1 and "The analysis of each study" in code
    assert "grid in German Credit and Adult Income: C ∈" in files["ModelCard.md"]


def test_nothing_the_record_says_of_the_studies_is_left_as_a_fault(run):
    """What the double words is its own; what code says of the studies has to pass every check."""
    files, _ = run
    rows = re.findall(
        r"^\| \d+ \| (\w+) \| (.*?) \| (.*?) \| (.*) \|$", files["OpenIssues.md"], re.M
    )
    assert rows
    of_code = [r for r in rows if r[1].startswith(("data-", "methods-")) or r[0] == "exhibits"]
    assert of_code == []
    missing = {m[1] for r in rows if (m := re.search(r"(\S+ \w+) \(.*is not reported", r[3]))}
    assert not {x for x in missing if x.split()[-1] in ("5c", "12a", "21")}


def test_a_statement_of_the_plans_is_reworded_only_for_its_own_fault(run):
    """The studies' names opened each flag, so what the ethics answers say was read as a finding
    and eleven locked statements, the question among them, went back to be worded anew."""
    _, script = run
    asked = next(t for t in script.tasks if t["kind"] == "statements")
    assert set(asked["to_word"]) == {"H1b", "H1c", "BG-case"}

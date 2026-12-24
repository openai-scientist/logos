"""Source documents of a data Workspace through the API, with a scripted model: the researcher
uploads files (a scan is refused with why), the agent reads and
searches them without a row of data, and keeps what they say with checked quotes (UCI's own
description of Bank Marketing: the code 999 of pdays, the warning on duration). A person outside
the project is refused."""

import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
from agents.testing import assistant_message, function_call
from pypdf import PdfWriter

from management.workspace.data.jobs import jobs_of
from tests.helpers.datasets import upload_dataset
from tests.helpers.harness import Harness
from tests.helpers.identity import login
from tests.integration.workspace.helpers import at_phase, records, turn
from tests.integration.workspace.test_workspace_data_agent import (
    csv_bytes,
    job,
    ready,
    script,
    sent,
)

NAMES = Path(__file__).parents[2] / "fixtures" / "bank-additional-names.txt"
PDAYS = "999 means client was not previously contacted"
DURATION = "the duration is not known before a call is performed"
SAMPLE = "with 10% of the examples (4119), randomly selected from bank-additional-full.csv"


def bank(n: int = 300) -> pd.DataFrame:
    rng = np.random.default_rng(11)
    contacted = rng.random(n) < 0.15
    return pd.DataFrame(
        {
            "age": rng.integers(18, 80, n),
            "job": rng.choice(["admin.", "technician", "services"], n),
            "duration": rng.gamma(2.0, 120.0, n).round(0).astype(int),
            "pdays": np.where(contacted, rng.integers(0, 27, n), 999),
            "y": rng.choice(["no", "yes"], n, p=[0.8, 0.2]),
        }
    )


async def checked(harness, client, frame):
    """A data Workspace whose checks ran on ``frame``."""
    w = await ready(harness, client, [], data=False)
    up = await upload_dataset(
        client, w.s.session, w.s.project["id"], content=csv_bytes(frame), filename="bank.csv"
    )
    body = {
        "dataset_version_id": up.json()["data"]["latest_version"]["id"],
        "outcome": "y",
        "positive": "yes",
    }
    answer = await client.post(f"{w.base}/checks", json=body, headers=w.s.headers)
    await job(harness, client, w.base, answer)
    return w


async def upload(client, w, name: str, data: bytes):
    return await client.post(
        f"{w.base}/documents",
        files={"file": (name, data, "application/octet-stream")},
        headers=w.s.headers,
    )


def scanned_pdf() -> bytes:
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    out = io.BytesIO()
    writer.write(out)
    return out.getvalue()


async def test_an_uploaded_file_becomes_a_document_under_who_gave_it(harness: Harness):
    data = b"pdays: 999 means never"
    async with harness.client() as client, harness.client() as outsider:
        w = await checked(harness, client, bank())
        answer = await upload(client, w, "notes.txt", data)
        assert answer.status_code == 201, answer.text
        made = answer.json()["data"]
        assert made["file_sha256"] == hashlib.sha256(data).hexdigest()
        assert made["source"] == "upload" and made["characters"] > 0
        rows = await records(harness, w.ws["id"])
        (kept,) = [r for r in rows if r.object_kind == "data.document"]
        assert kept.payload["data"]["name"] == "notes.txt"
        assert kept.payload["data"]["text"] == data.decode()
        assert kept.actor_kind == "user" and kept.actor_user_id

        scan = await upload(client, w, "scan.pdf", scanned_pdf())
        assert scan.status_code == 409 and "scanned PDF" in scan.text

        small = {"field": "document_max_bytes", "value": 10, "reason": "test"}
        await client.post(f"{w.base}/params", json=small, headers=w.s.headers)
        large = await upload(client, w, "large.txt", b"x" * 11)
        assert large.status_code == 413, large.text

        await login(harness, outsider, uid="outsider", email="outsider@example.com")
        refused = await outsider.post(
            f"{w.base}/documents", files={"file": ("a.txt", b"x", "text/plain")}
        )
        assert refused.status_code in (403, 404)


async def test_the_agent_reads_the_bank_description_and_keeps_what_it_says(harness: Harness):
    async with harness.client() as client:
        frame = bank()
        w = await checked(harness, client, frame)
        made = await upload(client, w, "bank-additional-names.txt", NAMES.read_bytes())
        sha = made.json()["data"]["sha256"]
        row = ",".join(str(v) for v in frame.iloc[3])
        example = await upload(client, w, "readme.txt", f"An example row:\n{row}\n".encode())
        example_sha = example.json()["data"]["sha256"]

        def item(**args):
            return {"sha256": sha, "columns": [], "role": "", "unit": "", "code": "", **args}

        await at_phase(harness, w.ws["id"], "understand")
        settle_args = {
            "domain": "bank telemarketing",
            "certainty": "settled",
            "evidence_json": json.dumps([{"ref": "column:pdays"}]),
        }
        script(
            harness,
            w,
            [
                [function_call("data_search_document", {"sha256": sha, "query": "999 MEANS"},
                               call_id="search")],
                [function_call("data_read_document", {"sha256": sha, "start": 0, "length": 60},
                               call_id="read")],
                [function_call("data_read_document", {"sha256": example_sha},
                               call_id="read_row")],
                [function_call("data_search_document",
                               {"sha256": example_sha, "query": "example"},
                               call_id="search_row")],
                [function_call("data_settle_context", settle_args, call_id="context")],
                [function_call("data_extract_from_document", {"items": [
                    item(kind="column_meaning", content="Age of the client", columns=["age"],
                         role="measure", quote="the age of the client in years"),
                    item(kind="column_meaning", content="Days since the client was last contacted",
                         columns=["pdays"], role="measure", unit="days",
                         quote="number of days that passed by after the client was last "
                               "contacted"),
                    item(kind="code", content="999: not previously contacted", columns=["pdays"],
                         code="999", quote=PDAYS),
                    item(kind="timing", content="Known only after the call: leave it out",
                         columns=["duration"], quote=DURATION),
                    item(kind="sampling", content="A random 10% (4119) of the full file",
                         quote=SAMPLE),
                ]}, call_id="extract")],
                [assistant_message("done")],
            ],
        )  # fmt: skip
        await turn(harness, client, w.s, w.ws["id"], w.session["id"])
        await jobs_of(harness.app.state).settle()
        model = w.s.model

        search = json.loads(sent(model, "search"))
        assert search["matches"] == {"n": 1} and search["withheld"] == {"n": 0}
        ((at, passage),) = search["passages"].items()
        assert PDAYS in passage["label"] and int(at) > 0
        read = json.loads(sent(model, "read"))
        assert "Citation Request" in read["text"] and read["end"] == "60"
        # a line of a document that is a row of the data never reaches the model
        for call in ("read_row", "search_row"):
            got = sent(model, call)
            assert row not in got and json.loads(got)["withheld"] == {"n": 1}
        # one call keeps all four; the one whose quote is not in the document is refused alone
        kept_now = json.loads(sent(model, "extract"))
        assert kept_now["extracted"] == {"n": 4} and kept_now["refused"] == {"n": 1}
        assert "not in the document" in kept_now["why_refused"][0]
        assert kept_now["sourced"] == {"n": 1} and kept_now["findings"]["n"] >= 1

        book = (await client.get(f"{w.base}/dictionary")).json()["data"]
        (column,) = book["columns"]
        assert column["column"] == "pdays" and column["sourced"] and column["label"] == "sourced"
        kept = {e["kind"]: e for e in book["extracts"]}
        assert set(kept) == {"column_meaning", "code", "timing", "sampling"}
        assert kept["code"]["code"] == "999" and kept["code"]["quote"] == PDAYS
        assert kept["timing"]["columns"] == ["duration"] and kept["timing"]["start"] > 0

        found = (await client.get(f"{w.base}/findings")).json()["data"]
        explained = [f for f in found if f.get("documented")]
        assert explained and all(f["columns"] == ["pdays"] for f in explained)

        context = (await client.get(f"{w.base}/context")).json()["data"]
        assert context["datasheet"]["sampling"] == "A random 10% (4119) of the full file"
        assert {"ref": sha, "quote": SAMPLE} in context["evidence"]

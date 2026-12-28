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
from tests.integration.workspace.helpers import at_phase, read_names, records, turn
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
    await read_names(client, w.s, up.json()["data"]["id"])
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

        def says(quote: str) -> dict:
            return {"evidence": [{"ref": sha, "quote": quote}], "rests_on": "source"}

        await at_phase(harness, w.ws["id"], "understand")
        settle_args = {
            "domain": "bank telemarketing",
            "certainty": "settled",
            "evidence": [{"ref": "column:pdays"}, {"ref": sha, "quote": SAMPLE}],
            "datasheet": {"sampling": "A random 10% (4119) of the full file"},
        }
        script(
            harness,
            w,
            [
                [function_call("data_documents", {"sha256": sha, "query": "999 MEANS"},
                               call_id="search")],
                [function_call("data_documents", {"sha256": sha}, call_id="read")],
                [function_call("data_documents", {"sha256": example_sha}, call_id="read_row")],
                [function_call("data_documents",
                               {"sha256": example_sha, "query": "example"},
                               call_id="search_row")],
                [function_call("data_settle_context", settle_args, call_id="context")],
                [function_call("data_describe_columns", {"items": [
                    {"columns": ["age"], "meaning": "Age of the client", "role": "measure",
                     **says("the age of the client in years")},
                    {"columns": ["pdays"], "meaning": "Days since the client was last contacted",
                     "role": "measure", "unit": "days",
                     **says("number of days that passed by after the client was last contacted")},
                    {"columns": ["pdays"], "codes": [
                        {"value": "999", "means": "not previously contacted"}], **says(PDAYS)},
                    {"columns": ["duration"], "meaning": "Length of the call",
                     "known_before": False, "reason": "known only after the call",
                     **says(DURATION)},
                ]}, call_id="describe")],
                [assistant_message("done")],
            ],
        )  # fmt: skip
        await turn(harness, client, w.s, w.ws["id"], w.session["id"])
        await jobs_of(harness.app.state).settle()
        model = w.s.model

        (passage,) = json.loads(sent(model, "search"))["passages"]
        assert PDAYS in passage["text"] and passage["at"] > 0
        assert "Citation Request" in json.loads(sent(model, "read"))["text"]
        # a line of a document that is a row of the data never reaches the model
        for call in ("read_row", "search_row"):
            assert row not in sent(model, call)
        # one call writes them all; the one whose quote is not in the document is refused alone
        said = json.loads(sent(model, "describe"))
        assert "not in the document" in said["refused"]["age"]
        assert said["columns"]["pdays"]["sourced"] and said["columns"]["pdays"]["explains"]
        assert said["columns"]["duration"]["forbidden"] is True

        book = (await client.get(f"{w.base}/dictionary")).json()["data"]
        labels = {c["column"]: c["label"] for c in book["columns"]}
        assert labels == {"pdays": "sourced", "duration": "sourced"}
        (code,) = [e for e in book["extracts"] if e["kind"] == "code"]
        assert code["code"] == "999" and code["quote"] == PDAYS

        found = (await client.get(f"{w.base}/findings")).json()["data"]
        explained = [f for f in found if f.get("documented")]
        assert explained and all(f["columns"] == ["pdays"] for f in explained)

        context = (await client.get(f"{w.base}/context")).json()["data"]
        assert context["datasheet"]["sampling"] == "A random 10% (4119) of the full file"
        assert {"ref": sha, "quote": SAMPLE} in context["evidence"]

"""Source documents of a data Workspace through the API, with a scripted model: the researcher
uploads TXT, Markdown, HTML and PDF files (a scan is refused with why), the agent reads and
searches them without a row of data, and keeps what they say with checked quotes (UCI's own
description of Bank Marketing: the code 999 of pdays, the warning on duration). A dataset taken
from UCI keeps its description page. A person outside the project is refused."""

import hashlib
import io
import json
from pathlib import Path
from uuid import UUID

import httpx
import numpy as np
import pandas as pd
from agents.testing import assistant_message, function_call
from logos_dataset.dictionary import add_document
from pypdf import PdfWriter

from management.workspace.data.jobs import jobs_of
from management.workspace.record import Actor
from tests.helpers.datasets import upload_dataset
from tests.helpers.harness import Harness
from tests.helpers.identity import login
from tests.integration.workspace.helpers import at_phase, records, turn
from tests.integration.workspace.test_workspace_data_agent import (
    _network,
    csv_bytes,
    job,
    objects_of,
    ready,
    script,
    sent,
    table,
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


def pdf(words: str) -> bytes:
    """A one page PDF that holds ``words`` as text."""
    stream = f"BT /F1 12 Tf 20 100 Td ({words}) Tj ET".encode()
    bodies = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 400 200] /Contents 4 0 R "
        b"/Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length %d >>\nstream\n%s\nendstream" % (len(stream), stream),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out, offsets = b"%PDF-1.4\n", []
    for number, body in enumerate(bodies, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n%s\nendobj\n" % (number, body)
    table = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(bodies) + 1)
    out += b"".join(b"%010d 00000 n \n" % at for at in offsets)
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (
        len(bodies) + 1,
        table,
    )
    return out


def scanned_pdf() -> bytes:
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    out = io.BytesIO()
    writer.write(out)
    return out.getvalue()


async def test_uploaded_files_become_documents_under_who_gave_them(harness: Harness):
    files = {
        "notes.txt": b"pdays: 999 means never",
        "notes.md": b"# Notes\npdays: 999",
        "page.html": b"<html><body><p>pdays: 999 on the page</p></body></html>",
        "paper.pdf": pdf("pdays 999 in the paper"),
    }
    async with harness.client() as client, harness.client() as outsider:
        w = await checked(harness, client, bank())
        for name, data in files.items():
            answer = await upload(client, w, name, data)
            assert answer.status_code == 201, (name, answer.text)
            made = answer.json()["data"]
            assert made["file_sha256"] == hashlib.sha256(data).hexdigest()
            assert made["source"] == "upload" and made["characters"] > 0
        rows = await records(harness, w.ws["id"])
        kept = [r for r in rows if r.object_kind == "data.document"]
        assert [r.payload["data"]["name"] for r in kept] == list(files)
        assert all(r.actor_kind == "user" and r.actor_user_id for r in kept)
        assert all("999" in r.payload["data"]["text"] for r in kept)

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
        w = await checked(harness, client, bank())
        made = await upload(client, w, "bank-additional-names.txt", NAMES.read_bytes())
        sha = made.json()["data"]["sha256"]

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


async def test_a_row_of_the_data_in_a_document_never_reaches_the_model(harness: Harness):
    async with harness.client() as client:
        frame = table()
        w = await checked(harness, client, frame)
        row = ",".join(str(v) for v in frame.iloc[3])
        doc = await jobs_of(harness.app.state).run(
            harness.app.state,
            UUID(w.ws["id"]),
            lambda r: add_document(r, "readme.txt", f"An example row:\n{row}\n", "upload"),
            Actor("user", None, None),
        )
        script(
            harness,
            w,
            [
                [function_call("data_read_document", {"sha256": doc.sha256}, call_id="read")],
                [function_call("data_search_document",
                               {"sha256": doc.sha256, "query": "example"}, call_id="search")],
                [assistant_message("done")],
            ],
        )  # fmt: skip
        await turn(harness, client, w.s, w.ws["id"], w.session["id"])
        for call in ("read", "search"):
            got = sent(w.s.model, call)
            assert row not in got and "withheld" in got
            assert json.loads(got)["withheld"] == {"n": 1}


async def test_a_dataset_of_uci_keeps_its_description_page(harness: Harness):
    meta = {
        "status": 200,
        "data": {"uci_id": 222, "name": "Bank Marketing", "license": "CC BY 4.0",
                 "data_url": "https://archive.ics.uci.edu/static/public/222/bank.csv",
                 "variables": [{"name": "y", "role": "Target", "type": "Binary"}]},
    }  # fmt: skip
    page = b"<html><body><h1>Bank Marketing</h1><p>pdays: -1 means not contacted</p></body></html>"
    steps = [
        [function_call("data_intake", {"key": "uci:222"}, call_id="taken")],
        [assistant_message("taken in")],
    ]
    async with harness.client() as client:
        w = await ready(harness, client, steps, data=False)
        _network(
            harness,
            {
                "https://archive.ics.uci.edu/api/dataset?": httpx.Response(200, json=meta),
                "https://archive.ics.uci.edu/static/": httpx.Response(
                    200, content=csv_bytes(table())
                ),
                "https://archive.ics.uci.edu/dataset/222": httpx.Response(200, content=page),
            },
        )
        await turn(harness, client, w.s, w.ws["id"], w.session["id"])
        await jobs_of(harness.app.state).settle()
        assert json.loads(sent(w.s.model, "taken"))["taken_in"] == {"n": 1}
        documents = objects_of(await records(harness, w.ws["id"]), "data.document")
        (kept,) = [d for d in documents if d["name"] == "uci:222 page"]
        assert kept["text"] == "Bank Marketing\npdays: -1 means not contacted"
        assert kept["source"] == "catalogue"
        assert kept["file_sha256"] == hashlib.sha256(page).hexdigest()
